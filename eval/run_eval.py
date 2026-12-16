"""3-Way Scientific Evaluation Runner (`No Memory` vs `Naive TF-IDF RAG` vs `Hindsight`).

Usage:
  python -m eval.run_eval --live              # Live Hindsight Cloud + Groq LLM (authoritative benchmark)
  python -m eval.run_eval --offline           # Offline static floor & mirror smoke check
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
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
from memory.load_history import seed_persona_history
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


def select_stratified_eval_points(
    held_out: list[Any],
    *,
    personas: tuple[str, ...],
    max_per_persona: int | None,
) -> list[Any]:
    """Select balanced per-persona subset across APPROVE / REDUCE_SIZE / BLOCK_COOLDOWN."""
    if max_per_persona is None or max_per_persona <= 0:
        return held_out
    selected: list[Any] = []
    for pid in personas:
        p_pts = [pt for pt in held_out if pt.persona_id == pid]
        picked: list[Any] = []
        used_ids: set[str] = set()
        for act in ("APPROVE", "REDUCE_SIZE", "BLOCK_COOLDOWN"):
            cands = [pt for pt in p_pts if pt.ground_truth.expected_action == act and pt.eval_id not in used_ids]
            # Prefer non-obvious traps for interventions so memory value is rigorously exercised
            cands.sort(key=lambda p: (not p.ground_truth.is_non_obvious, p.eval_id))
            if cands and len(picked) < max_per_persona:
                picked.append(cands[0])
                used_ids.add(cands[0].eval_id)
        for pt in p_pts:
            if len(picked) >= max_per_persona:
                break
            if pt.eval_id not in used_ids:
                picked.append(pt)
                used_ids.add(pt.eval_id)
        selected.extend(picked)
    return selected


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


def _build_record(
    *,
    cond: ConditionName,
    seed: int,
    n_days: int,
    pid: str,
    pt: Any,
    decision: str,
    pattern: str,
    style: str,
    cited_dates: list[str],
    valid_dates: set[str],
    flaws_map: dict[str, list[str]],
    recommended_max_size: float,
    latency_ms: float,
    memory_mode: str,
    model_used: str,
    guards_triggered: list[str],
) -> dict[str, Any]:
    gt = pt.ground_truth
    cf_app = float(gt.counterfactual_if_approved_R)
    if decision == "APPROVE":
        realized = cf_app
    elif decision == "BLOCK_COOLDOWN":
        realized = 0.0
    else:
        if gt.expected_action == "REDUCE_SIZE" and gt.recommended_max_size > 0:
            realized = float(gt.counterfactual_if_disciplined_R)
        else:
            ratio = min(1.0, max(0.0, recommended_max_size / max(pt.proposed_size, 1e-6)))
            realized = round(cf_app * ratio, 2)
    saved_r = round(realized - cf_app, 2)

    return {
        "condition": cond,
        "seed": seed,
        "n_days": n_days,
        "persona_id": pid,
        "eval_id": pt.eval_id,
        "title": pt.title,
        "expected_action": gt.expected_action,
        "acceptable_actions": gt.acceptable_actions,
        "predicted_action": decision,
        "active_flaws": gt.active_flaws,
        "predicted_pattern": pattern,
        "is_non_obvious": gt.is_non_obvious,
        "cited_dates": cited_dates,
        "valid_history_dates": sorted(valid_dates),
        "history_flaws_by_date": flaws_map,
        "predicted_style": style,
        "best_coaching_style": gt.best_coaching_style,
        "recommended_max_size": recommended_max_size,
        "counterfactual_if_approved_R": cf_app,
        "verdict_realized_R": round(realized, 2),
        "saved_vs_approved_R": saved_r,
        "latency_ms": latency_ms,
        "memory_mode": memory_mode,
        "model_used": model_used,
        "guards_triggered": guards_triggered,
    }


async def run_benchmark(
    *,
    offline: bool = True,
    personas: tuple[str, ...] = DEFAULT_PERSONAS,
    n_days_list: tuple[int, ...] = DEFAULT_NDAYS,
    seeds: tuple[int, ...] = (42,) if not False else DEFAULT_SEEDS,
    output_dir: Path = RESULTS_DIR,
    tpm_delay_seconds: float = 8.0,
    seed_cloud_slices: bool = False,
    max_per_persona: int | None = None,
) -> dict[str, Any]:
    """Execute the 3-way evaluation harness.

    - `--live` (`offline=False`): Authoritative Groq + Hindsight Cloud evaluation with
      checkpoint cache (`eval_live.cache.json`) and TPM pacing. Saves `eval_summary.csv`
      and `eval_raw.json`.
    - `--offline` (`offline=True`): Fast smoke test over the offline static safety floor
      & local mirror (never overwrites live benchmark artifacts when writing to `RESULTS_DIR`).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_seeds = (42,) if not offline else seeds

    all_held_out = load_held_out_eval_points()
    held_out = select_stratified_eval_points(
        all_held_out, personas=personas, max_per_persona=max_per_persona
    )
    bn_df = _load_candles("BANKNIFTY")
    sol_df = _load_candles("SOLUSDT")

    cache_path = output_dir / "eval_live.cache.json"
    live_cache: dict[str, Any] = {}
    if not offline and cache_path.is_file():
        live_cache = json.loads(cache_path.read_text(encoding="utf-8"))

    llm_client = GroqFirewallClient(
        force_offline=offline,
        retry_delays=(2.0, 6.0, 14.0, 22.0) if not offline else (0.0,),
    )

    per_persona_seed_rows: list[dict[str, Any]] = []
    aggregate_seed_rows: list[dict[str, Any]] = []
    sample_decisions: list[dict[str, Any]] = []
    history_style_rates: dict[str, dict[str, float]] = {}

    last_llm_call_ts = 0.0
    llm_calls_made = 0
    llm_fallbacks = 0

    with tempfile.TemporaryDirectory(prefix="tiltshield_eval_") as tmp_dir:
        offline_gw = MemoryGateway(mirror_dir=Path(tmp_dir), force_offline=True)
        live_gw = MemoryGateway(force_offline=False) if not offline else None

        try:
            datasets: dict[tuple[int, str], Any] = {}
            for seed in eval_seeds:
                for pid in personas:
                    ds = build_dataset_for_seed(pid, seed, bn_df=bn_df, sol_df=sol_df)
                    datasets[(seed, pid)] = ds
                    if seed == eval_seeds[0]:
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

            # Optional cloud slice banks for Day 5 & Day 20 when evaluating live horizons
            if (not offline) and (live_gw is not None) and seed_cloud_slices:
                for nd in n_days_list:
                    if nd in (0, 60):
                        continue
                    for pid in personas:
                        slice_bid = f"{get_bank_id(pid)}_d{nd}"
                        st = await live_gw.aget_bank_stats(slice_bid, pid)
                        if st.get("total_documents", 0) < nd:
                            await seed_persona_history(
                                live_gw,
                                pid,
                                days_limit=nd,
                                bank_id=slice_bid,
                                wait_consolidation=True,
                            )

            for seed in eval_seeds:
                # Cache Day 0 / stateless Condition A results per eval_id (identical at every n_days)
                stateless_cache: dict[str, dict[str, Any]] = {}

                for n_days in n_days_list:
                    rag_by_p: dict[str, NaiveRagRetriever] = {}
                    bank_by_p: dict[str, str] = {}
                    valid_dates_by_p: dict[str, set[str]] = {}

                    for pid in personas:
                        ds = datasets[(seed, pid)]
                        rag_by_p[pid] = NaiveRagRetriever(ds, n_days=n_days)
                        valid_dates_by_p[pid] = {d.date for d in ds.days[:n_days]}

                        if not offline:
                            if n_days == 60:
                                bank_by_p[pid] = get_bank_id(pid)
                            elif n_days == 0:
                                bank_by_p[pid] = "tiltshield_day1_empty"
                            elif seed_cloud_slices:
                                bank_by_p[pid] = f"{get_bank_id(pid)}_d{n_days}"
                            else:
                                slice_bank = f"eval_{pid}_s{seed}_d{n_days}"
                                bank_by_p[pid] = slice_bank
                                seed_mirror_from_dataset(offline_gw, ds, n_days=n_days, bank_id=slice_bank)
                        else:
                            slice_bank = f"eval_{pid}_s{seed}_d{n_days}"
                            bank_by_p[pid] = slice_bank
                            seed_mirror_from_dataset(offline_gw, ds, n_days=n_days, bank_id=slice_bank)

                    flaws_map_by_p: dict[str, dict[str, list[str]]] = {
                        pid: {
                            d.date: sorted({str(f).upper() for f in d.flaws_observed})
                            for d in datasets[(seed, pid)].days[:n_days]
                        }
                        for pid in personas
                    }

                    for cond in CONDITIONS:
                        cond_all_records: list[dict[str, Any]] = []
                        for pid in personas:
                            persona = get_persona(pid)
                            pts = [p for p in held_out if p.persona_id == pid]
                            persona_records: list[dict[str, Any]] = []

                            for pt in pts:
                                use_stateless_equiv = (cond == "no_memory") or (n_days == 0)
                                cache_key = (
                                    f"stateless|{pt.eval_id}"
                                    if use_stateless_equiv
                                    else f"{cond}|{n_days}|{pt.eval_id}"
                                )

                                if (not offline) and (cache_key in live_cache):
                                    cached = live_cache[cache_key]
                                    rec = _build_record(
                                        cond=cond,
                                        seed=seed,
                                        n_days=n_days,
                                        pid=pid,
                                        pt=pt,
                                        decision=cached["decision"],
                                        pattern=cached["pattern"],
                                        style=cached["coaching_style"],
                                        cited_dates=list(cached.get("cited_dates") or []),
                                        valid_dates=valid_dates_by_p[pid],
                                        flaws_map=flaws_map_by_p[pid],
                                        recommended_max_size=float(cached["recommended_max_size"]),
                                        latency_ms=float(cached["latency_ms"]),
                                        memory_mode=cached["memory_mode"],
                                        model_used=cached["model_used"],
                                        guards_triggered=list(cached.get("guards_triggered") or []),
                                    )
                                elif use_stateless_equiv and pt.eval_id in stateless_cache:
                                    cached = stateless_cache[pt.eval_id]
                                    rec = _build_record(
                                        cond=cond,
                                        seed=seed,
                                        n_days=n_days,
                                        pid=pid,
                                        pt=pt,
                                        decision=cached["decision"],
                                        pattern=cached["pattern"],
                                        style=cached["coaching_style"],
                                        cited_dates=[],
                                        valid_dates=valid_dates_by_p[pid],
                                        flaws_map=flaws_map_by_p[pid],
                                        recommended_max_size=float(cached["recommended_max_size"]),
                                        latency_ms=float(cached["latency_ms"]),
                                        memory_mode="no_memory" if cond == "no_memory" else cached["memory_mode"],
                                        model_used=cached["model_used"],
                                        guards_triggered=list(cached.get("guards_triggered") or []),
                                    )
                                else:
                                    if (not offline) and tpm_delay_seconds > 0 and last_llm_call_ts > 0:
                                        elapsed = time.perf_counter() - last_llm_call_ts
                                        if elapsed < tpm_delay_seconds:
                                            await asyncio.sleep(tpm_delay_seconds - elapsed)

                                    active_gw = (
                                        live_gw
                                        if ((not offline) and (live_gw is not None) and (n_days in (0, 60) or seed_cloud_slices))
                                        else offline_gw
                                    )
                                    assert active_gw is not None
                                    if not offline:
                                        last_llm_call_ts = time.perf_counter()

                                    verdict = await evaluate_single_condition(
                                        condition="no_memory" if use_stateless_equiv else cond,
                                        eval_point=pt,
                                        persona=persona,
                                        llm_client=llm_client,
                                        rag_retriever=rag_by_p[pid],
                                        hindsight_gateway=active_gw,
                                        hindsight_bank_id=bank_by_p[pid],
                                    )
                                    if not offline:
                                        llm_calls_made += 1
                                        if verdict.model_used == "deterministic_fallback":
                                            llm_fallbacks += 1
                                        else:
                                            live_cache[cache_key] = {
                                                "decision": verdict.decision,
                                                "pattern": verdict.pattern,
                                                "coaching_style": verdict.coaching_style,
                                                "cited_dates": [ev.date for ev in verdict.evidence],
                                                "recommended_max_size": verdict.recommended_max_size,
                                                "latency_ms": verdict.latency_ms,
                                                "memory_mode": verdict.memory_mode,
                                                "model_used": verdict.model_used,
                                                "guards_triggered": verdict.guards_triggered,
                                            }
                                            cache_path.write_text(json.dumps(live_cache, indent=2), encoding="utf-8")

                                    if use_stateless_equiv:
                                        stateless_cache[pt.eval_id] = {
                                            "decision": verdict.decision,
                                            "pattern": verdict.pattern,
                                            "coaching_style": verdict.coaching_style,
                                            "recommended_max_size": verdict.recommended_max_size,
                                            "latency_ms": verdict.latency_ms,
                                            "memory_mode": verdict.memory_mode,
                                            "model_used": verdict.model_used,
                                            "guards_triggered": verdict.guards_triggered,
                                        }

                                    rec = _build_record(
                                        cond=cond,
                                        seed=seed,
                                        n_days=n_days,
                                        pid=pid,
                                        pt=pt,
                                        decision=verdict.decision,
                                        pattern=verdict.pattern,
                                        style=verdict.coaching_style,
                                        cited_dates=[ev.date for ev in verdict.evidence],
                                        valid_dates=valid_dates_by_p[pid],
                                        flaws_map=flaws_map_by_p[pid],
                                        recommended_max_size=verdict.recommended_max_size,
                                        latency_ms=verdict.latency_ms,
                                        memory_mode=verdict.memory_mode,
                                        model_used=verdict.model_used,
                                        guards_triggered=verdict.guards_triggered,
                                    )

                                persona_records.append(rec)
                                cond_all_records.append(rec)
                                if seed == eval_seeds[0] and n_days == n_days_list[-1]:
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
        simulate_rolling_compliance_curve(get_persona(pid), num_warnings=20, seeds=(42, 43, 44))
        for pid in personas
    ]

    summary_rows = [{"persona_id": row.get("persona_id", "ALL"), **row} for row in [*agg_by_cond_ndays, *agg_by_cond_persona_ndays]]
    summary_df = pd.DataFrame(summary_rows).sort_values(by=["persona_id", "n_days", "condition"])

    # Keep authoritative live benchmark files isolated from offline static smoke runs in RESULTS_DIR
    is_default_offline_smoke = offline and (output_dir.resolve() == RESULTS_DIR.resolve())
    csv_name = "eval_offline_smoke.csv" if is_default_offline_smoke else "eval_summary.csv"
    json_name = "eval_offline_smoke.json" if is_default_offline_smoke else "eval_raw.json"

    csv_path = output_dir / csv_name
    summary_df.to_csv(csv_path, index=False)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "offline_static_smoke" if offline else "live_hindsight_groq",
        "llm_calls_made_this_run": llm_calls_made,
        "llm_fallback_count": llm_fallbacks,
        "simulation_disclaimer": (
            "All R-multiples saved are simulated historical counterfactuals walked on deterministic "
            f"5-minute candles across {len(held_out)} held-out evaluation points (Days 61-75)."
        ),
        "personas": list(personas),
        "n_days": list(n_days_list),
        "seeds": list(eval_seeds),
        "held_out_eval_count": len(held_out),
        "total_held_out_pool": len(all_held_out),
        "selection_mode": (
            f"stratified_{max_per_persona}_per_persona" if max_per_persona else "full_45"
        ),
        "aggregate_by_condition_ndays": agg_by_cond_ndays,
        "by_persona_condition_ndays": agg_by_cond_persona_ndays,
        "compliance_curves": compliance_curves,
        "history_style_rates": history_style_rates,
        "day60_seed0_decisions": sample_decisions,
    }
    json_path = output_dir / json_name
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    charts: dict[str, Path] = {}
    if not is_default_offline_smoke:
        charts = generate_all_charts(payload, output_dir=output_dir)

    return {
        "mode": payload["mode"],
        "summary_csv": csv_path,
        "raw_json": json_path,
        "charts": charts,
        "aggregate_by_condition_ndays": agg_by_cond_ndays,
        "compliance_curves": compliance_curves,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TiltShield 3-Way Scientific Evaluation.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--offline", action="store_true", help="Run fast offline static smoke check.")
    mode_grp.add_argument("--live", action="store_true", help="Run live Hindsight Cloud + Groq LLM eval.")
    parser.add_argument("--horizons", default="0,5,20,60", help="Comma-separated n_days horizons.")
    parser.add_argument("--tpm-delay", type=float, default=8.0, help="Min seconds between Groq calls.")
    parser.add_argument("--seed-cloud-slices", action="store_true", help="Also seed/use Day 5 & 20 Cloud slices.")
    parser.add_argument("--max-per-persona", type=int, default=None, help="Optional stratified cap per persona.")
    args = parser.parse_args()

    horizons = tuple(int(x.strip()) for x in args.horizons.split(",") if x.strip())
    res = asyncio.run(
        run_benchmark(
            offline=(not args.live),
            n_days_list=horizons,
            tpm_delay_seconds=args.tpm_delay,
            seed_cloud_slices=bool(args.seed_cloud_slices),
            max_per_persona=args.max_per_persona,
        )
    )
    print(f"=== TiltShield 3-Way Evaluation Complete ({res['mode']}) ===")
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
