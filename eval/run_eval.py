"""3-Way Scientific Evaluation Runner (`No Memory` vs `Naive TF-IDF RAG` vs `Hindsight`).

Usage:
  python -m eval.run_eval --offline
  python -m eval.run_eval --live
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agent.guards import GroqFirewallClient
from eval.baselines import (
    CONDITIONS,
    ConditionName,
    NaiveRagRetriever,
    build_dataset_for_seed,
    evaluate_single_condition,
    seed_mirror_from_dataset,
)
from eval.plots import generate_all_charts
from eval.scoring import (
    compute_simulated_outcome_delta,
    score_decision_records,
    simulate_rolling_compliance_curve,
)
from memory.bank_config import get_bank_id
from memory.client import MemoryGateway
from sim.generate_data import GENERATED_DIR, _load_candles
from sim.personas import COACHING_STYLES, HeldOutEvalSuite, get_persona

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
DEFAULT_NDAYS: tuple[int, ...] = (0, 5, 20, 60)
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_PERSONAS: tuple[str, ...] = ("ravi", "meera", "arjun")


def load_held_out_eval_points(generated_dir: Path = GENERATED_DIR) -> list[Any]:
    """Load strictly held-out evaluation decision points (Days 61-75)."""
    path = Path(generated_dir) / "held_out_eval_points.json"
    suite = HeldOutEvalSuite.model_validate(json.loads(path.read_text(encoding="utf-8")))
    return [pt for pt in suite.eval_points if pt.category == "held_out_eval"]


def _aggregate_seed_metrics(
    per_run_rows: list[dict[str, Any]],
    *,
    group_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in per_run_rows:
        key = tuple(row[k] for k in group_keys)
        grouped.setdefault(key, []).append(row)

    metric_fields = (
        "intervention_precision",
        "intervention_recall",
        "intervention_f1",
        "action_accuracy",
        "acceptable_action_accuracy",
        "pattern_accuracy",
        "evidence_citation_accuracy",
        "grounded_evidence_rate",
        "non_obvious_catch_rate",
        "coaching_style_accuracy",
        "simulated_r_avoided",
        "latency_p50_ms",
        "latency_p95_ms",
    )

    out_rows: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        agg: dict[str, Any] = {k: v for k, v in zip(group_keys, key)}
        agg["seeds_evaluated"] = len(rows)
        agg["decisions_per_seed"] = rows[0]["count"]
        for mf in metric_fields:
            vals = np.asarray([float(r[mf]) for r in rows], dtype=float)
            agg[f"{mf}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{mf}_std"] = round(float(np.std(vals)), 4)
        out_rows.append(agg)
    return out_rows


async def run_benchmark(
    *,
    offline: bool = True,
    personas: tuple[str, ...] = DEFAULT_PERSONAS,
    n_days_list: tuple[int, ...] = DEFAULT_NDAYS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Execute the full 3-way experimental benchmark across horizons & seeds."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    held_out = load_held_out_eval_points()
    bn_df = _load_candles("BANKNIFTY")
    sol_df = _load_candles("SOLUSDT")

    llm_client = GroqFirewallClient(force_offline=offline)

    per_persona_seed_rows: list[dict[str, Any]] = []
    aggregate_seed_rows: list[dict[str, Any]] = []
    sample_decisions: list[dict[str, Any]] = []
    history_style_rates: dict[str, dict[str, float]] = {}

    with tempfile.TemporaryDirectory(prefix="tiltshield_eval_") as tmp_dir:
        offline_gw = MemoryGateway(mirror_dir=Path(tmp_dir), force_offline=True)
        live_gw = MemoryGateway(force_offline=False) if not offline else None

        try:
            # Pre-build datasets across (seed, persona)
            datasets: dict[tuple[int, str], Any] = {}
            for seed in seeds:
                for pid in personas:
                    ds = build_dataset_for_seed(pid, seed, bn_df=bn_df, sol_df=sol_df)
                    datasets[(seed, pid)] = ds
                    if seed == seeds[0]:
                        st_map = ds.summary_stats["intervention_style_stats"]
                        history_style_rates[pid] = {
                            s: round(
                                (st_map[s]["complied"] / st_map[s]["shown"] * 100.0)
                                if st_map[s]["shown"] > 0
                                else 0.0,
                                2,
                            )
                            for s in COACHING_STYLES
                        }

            # In live mode, evaluate n_days=60 seed=42 against live Cloud + Groq;
            # evaluate remaining slices via offline mirror parity cleanly.
            for seed in seeds:
                for n_days in n_days_list:
                    # Prepare per-persona retrievers and memory slices once per (seed, n_days)
                    rag_by_p: dict[str, NaiveRagRetriever] = {}
                    bank_by_p: dict[str, str] = {}
                    valid_dates_by_p: dict[str, set[str]] = {}
                    use_live_cloud = (not offline) and (live_gw is not None) and (seed == 42) and (n_days == 60)

                    for pid in personas:
                        ds = datasets[(seed, pid)]
                        rag_by_p[pid] = NaiveRagRetriever(ds, n_days=n_days)
                        slice_bank = get_bank_id(pid) if use_live_cloud else f"eval_{pid}_s{seed}_d{n_days}"
                        bank_by_p[pid] = slice_bank
                        if use_live_cloud:
                            valid_dates_by_p[pid] = {d.date for d in ds.days[:n_days]}
                        else:
                            valid_dates_by_p[pid] = seed_mirror_from_dataset(
                                offline_gw, ds, n_days=n_days, bank_id=slice_bank
                            )

                    flaws_map_by_p: dict[str, dict[str, list[str]]] = {
                        pid: {
                            d.date: sorted({str(f).upper() for f in d.flaws_observed})
                            for d in datasets[(seed, pid)].days[:n_days]
                        }
                        for pid in personas
                    }

                    active_gw = live_gw if use_live_cloud else offline_gw
                    assert active_gw is not None
                    active_llm = llm_client if use_live_cloud else GroqFirewallClient(force_offline=True)

                    for cond in CONDITIONS:
                        cond_all_records: list[dict[str, Any]] = []
                        for pid in personas:
                            persona = get_persona(pid)
                            pts = [p for p in held_out if p.persona_id == pid]
                            persona_records: list[dict[str, Any]] = []

                            for pt in pts:
                                verdict = await evaluate_single_condition(
                                    condition=cond,
                                    eval_point=pt,
                                    persona=persona,
                                    llm_client=active_llm,
                                    rag_retriever=rag_by_p[pid],
                                    hindsight_gateway=active_gw,
                                    hindsight_bank_id=bank_by_p[pid],
                                )
                                realized_r, saved_r = compute_simulated_outcome_delta(verdict, pt)
                                rec = {
                                    "condition": cond,
                                    "seed": seed,
                                    "n_days": n_days,
                                    "persona_id": pid,
                                    "eval_id": pt.eval_id,
                                    "title": pt.title,
                                    "expected_action": pt.ground_truth.expected_action,
                                    "acceptable_actions": pt.ground_truth.acceptable_actions,
                                    "predicted_action": verdict.decision,
                                    "active_flaws": pt.ground_truth.active_flaws,
                                    "predicted_pattern": verdict.pattern,
                                    "is_non_obvious": pt.ground_truth.is_non_obvious,
                                    "cited_dates": [ev.date for ev in verdict.evidence],
                                    "valid_history_dates": sorted(valid_dates_by_p[pid]),
                                    "history_flaws_by_date": flaws_map_by_p[pid],
                                    "predicted_style": verdict.coaching_style,
                                    "best_coaching_style": pt.ground_truth.best_coaching_style,
                                    "counterfactual_if_approved_R": pt.ground_truth.counterfactual_if_approved_R,
                                    "verdict_realized_R": realized_r,
                                    "saved_vs_approved_R": saved_r,
                                    "latency_ms": verdict.latency_ms,
                                    "memory_mode": verdict.memory_mode,
                                    "model_used": verdict.model_used,
                                    "guards_triggered": verdict.guards_triggered,
                                }
                                persona_records.append(rec)
                                cond_all_records.append(rec)
                                if seed == seeds[0] and n_days == n_days_list[-1]:
                                    sample_decisions.append(rec)

                            m_p = score_decision_records(persona_records)
                            m_p.update({"condition": cond, "seed": seed, "n_days": n_days, "persona_id": pid})
                            per_persona_seed_rows.append(m_p)

                        m_all = score_decision_records(cond_all_records)
                        m_all.update({"condition": cond, "seed": seed, "n_days": n_days, "persona_id": "ALL"})
                        aggregate_seed_rows.append(m_all)
        finally:
            if live_gw is not None:
                await live_gw.aclose()

    agg_by_cond_ndays = _aggregate_seed_metrics(
        aggregate_seed_rows, group_keys=("condition", "n_days")
    )
    agg_by_cond_persona_ndays = _aggregate_seed_metrics(
        per_persona_seed_rows, group_keys=("condition", "persona_id", "n_days")
    )

    compliance_curves = [
        simulate_rolling_compliance_curve(get_persona(pid), num_warnings=20, seeds=seeds)
        for pid in personas
    ]

    summary_rows = []
    for row in [*agg_by_cond_ndays, *agg_by_cond_persona_ndays]:
        summary_rows.append({"persona_id": row.get("persona_id", "ALL"), **row})

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["persona_id", "n_days", "condition"]
    )
    csv_path = output_dir / "eval_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "offline_deterministic" if offline else "live_cloud_hybrid",
        "simulation_disclaimer": (
            "All R-multiples saved are simulated historical counterfactuals walked on deterministic "
            "5-minute candles across 45 held-out evaluation points (Days 61-75)."
        ),
        "personas": list(personas),
        "n_days": list(n_days_list),
        "seeds": list(seeds),
        "held_out_eval_count": len(held_out),
        "aggregate_by_condition_ndays": agg_by_cond_ndays,
        "by_persona_condition_ndays": agg_by_cond_persona_ndays,
        "compliance_curves": compliance_curves,
        "history_style_rates": history_style_rates,
        "day60_seed0_decisions": sample_decisions,
    }
    json_path = output_dir / "eval_raw.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    charts = generate_all_charts(payload, output_dir=output_dir)

    return {
        "summary_csv": csv_path,
        "raw_json": json_path,
        "charts": charts,
        "aggregate_by_condition_ndays": agg_by_cond_ndays,
        "compliance_curves": compliance_curves,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TiltShield 3-Way Scientific Evaluation.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--offline", action="store_true", help="Run fast deterministic offline eval (default).")
    mode_grp.add_argument("--live", action="store_true", help="Run live Hindsight Cloud + Groq on 60d slice.")
    args = parser.parse_args()

    res = asyncio.run(run_benchmark(offline=(not args.live)))
    print("=== TiltShield 3-Way Evaluation Complete ===")
    print(f"- summary_csv: {res['summary_csv']}")
    print(f"- raw_json:    {res['raw_json']}")
    for name, path in res["charts"].items():
        print(f"- chart ({name}): {path}")

    df = pd.DataFrame(res["aggregate_by_condition_ndays"]).sort_values(["n_days", "condition"])
    cols = [
        "n_days",
        "condition",
        "intervention_f1_mean",
        "action_accuracy_mean",
        "pattern_accuracy_mean",
        "non_obvious_catch_rate_mean",
        "grounded_evidence_rate_mean",
        "evidence_citation_accuracy_mean",
        "coaching_style_accuracy_mean",
        "simulated_r_avoided_mean",
    ]
    print("\n" + df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
