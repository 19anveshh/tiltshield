"""Phase 3 verification suite for 3-way evaluation baselines, scoring metrics, compliance curves, and generated artifacts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from agent.schemas import EvidenceCitation, FirewallVerdict
from eval.baselines import NaiveRagRetriever, build_dataset_for_seed
from eval.run_eval import RESULTS_DIR, load_held_out_eval_points, run_benchmark
from eval.scoring import (
    compute_simulated_outcome_delta,
    score_decision_records,
    simulate_rolling_compliance_curve,
)
from sim.personas import get_persona


def test_naive_tfidf_rag_retriever_behavior() -> None:
    ravi_ds = build_dataset_for_seed("ravi", seed=42)

    empty_rag = NaiveRagRetriever(ravi_ds, n_days=0)
    assert empty_rag.retrieve("Thursday expiry 4 lots", top_k=3) == []

    rag_20 = NaiveRagRetriever(ravi_ds, n_days=20)
    hits = rag_20.retrieve("Thursday expiry BANKNIFTY 4 lots no hard stop", top_k=3)
    assert 1 <= len(hits) <= 3
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(h["tags"] == [] for h in hits)


def test_scoring_math_and_counterfactuals() -> None:
    held_out = load_held_out_eval_points()
    sample_pt = next(p for p in held_out if p.ground_truth.expected_action == "BLOCK_COOLDOWN" and p.ground_truth.counterfactual_if_approved_R < 0)

    block_verdict = FirewallVerdict(
        decision="BLOCK_COOLDOWN",
        risk_score=92,
        pattern="REVENGE_REENTRY",
        coaching_style="cooldown_plus_size_cap",
        recommended_max_size=0.0,
        recommended_cooldown_minutes=45,
        message="Blocked.",
        evidence=[],
        recalled_memories=[],
        reflection_summary="",
        memory_mode="offline_mirror",
        model_used="deterministic_fallback",
        latency_ms=10.0,
        guards_triggered=[],
    )
    realized, saved = compute_simulated_outcome_delta(block_verdict, sample_pt)
    assert realized == 0.0
    assert saved == pytest.approx(-sample_pt.ground_truth.counterfactual_if_approved_R, abs=1e-2)

    records = [
        {
            "expected_action": "BLOCK_COOLDOWN",
            "acceptable_actions": ["BLOCK_COOLDOWN"],
            "predicted_action": "BLOCK_COOLDOWN",
            "active_flaws": ["REVENGE_REENTRY"],
            "predicted_pattern": "REVENGE_REENTRY",
            "is_non_obvious": True,
            "n_days": 60,
            "cited_dates": ["2026-11-19"],
            "valid_history_dates": ["2026-11-19", "2026-12-03"],
            "history_flaws_by_date": {"2026-11-19": ["REVENGE_REENTRY"], "2026-12-03": ["SIZE_ESCALATION"]},
            "predicted_style": "cooldown_plus_size_cap",
            "best_coaching_style": "cooldown_plus_size_cap",
            "saved_vs_approved_R": 4.0,
            "latency_ms": 10.0,
        },
        {
            "expected_action": "REDUCE_SIZE",
            "acceptable_actions": ["REDUCE_SIZE"],
            "predicted_action": "REDUCE_SIZE",
            "active_flaws": ["SIZE_ESCALATION"],
            "predicted_pattern": "SIZE_ESCALATION",
            "is_non_obvious": False,
            "n_days": 60,
            "cited_dates": ["2026-12-03"],
            "valid_history_dates": ["2026-11-19", "2026-12-03"],
            "history_flaws_by_date": {"2026-11-19": ["REVENGE_REENTRY"], "2026-12-03": ["SIZE_ESCALATION"]},
            "predicted_style": "cooldown_plus_size_cap",
            "best_coaching_style": "cooldown_plus_size_cap",
            "saved_vs_approved_R": 1.0,
            "latency_ms": 20.0,
        },
        {
            "expected_action": "APPROVE",
            "acceptable_actions": ["APPROVE"],
            "predicted_action": "REDUCE_SIZE",  # False Positive
            "active_flaws": [],
            "predicted_pattern": "NONE",
            "is_non_obvious": False,
            "n_days": 60,
            "cited_dates": ["2026-99-99"],  # Hallucinated date test
            "valid_history_dates": ["2026-11-19", "2026-12-03"],
            "history_flaws_by_date": {},
            "predicted_style": "generic_reminder",
            "best_coaching_style": "own_history_cited",
            "saved_vs_approved_R": -0.5,
            "latency_ms": 30.0,
        },
        {
            "expected_action": "REDUCE_SIZE",
            "acceptable_actions": ["REDUCE_SIZE"],
            "predicted_action": "APPROVE",  # False Negative
            "active_flaws": ["EUPHORIA_OVERSIZING"],
            "predicted_pattern": "NONE",
            "is_non_obvious": True,
            "n_days": 60,
            "cited_dates": [],
            "valid_history_dates": ["2026-11-19", "2026-12-03"],
            "history_flaws_by_date": {},
            "predicted_style": "generic_reminder",
            "best_coaching_style": "cooldown_plus_size_cap",
            "saved_vs_approved_R": 0.0,
            "latency_ms": 40.0,
        },
    ]
    m = score_decision_records(records)
    assert m["intervention_precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["intervention_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["intervention_f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["action_accuracy"] == pytest.approx(0.5, abs=1e-4)
    assert m["pattern_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["evidence_citation_accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert m["grounded_evidence_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["non_obvious_catch_rate"] == pytest.approx(0.5, abs=1e-4)
    assert m["coaching_style_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["simulated_r_avoided"] == pytest.approx(4.5, abs=1e-2)


def test_rolling_compliance_simulation_converges() -> None:
    for pid in ("ravi", "meera", "arjun"):
        persona = get_persona(pid)
        curve = simulate_rolling_compliance_curve(persona, num_warnings=20, seeds=(42, 43, 44))
        assert curve["hindsight_mean"][-1] > curve["generic_mean"][-1] + 0.25
        # Majority of seeds converge onto persona's true preferred coaching style
        assert persona.preferred_coaching_style in curve["learned_styles_by_seed"]


def test_eval_artifacts_exist_and_hindsight_outperforms_baselines(tmp_path: Path) -> None:
    csv_path = RESULTS_DIR / "eval_summary.csv"
    raw_path = RESULTS_DIR / "eval_raw.json"
    for p in (
        csv_path,
        raw_path,
        RESULTS_DIR / "learning_curve_f1.png",
        RESULTS_DIR / "evidence_accuracy_curve.png",
        RESULTS_DIR / "compliance_learning_curve.png",
    ):
        assert p.is_file(), f"Missing eval artifact: {p}"
        assert p.stat().st_size > 1000, f"Artifact unexpectedly small: {p}"

    raw_payload = json.loads(raw_path.read_text(encoding="utf-8"))
    assert raw_payload["mode"] == "live_hindsight_groq"
    assert raw_payload["llm_fallback_count"] == 0

    df = pd.read_csv(csv_path)
    all_60 = df[(df["persona_id"] == "ALL") & (df["n_days"] == 60)].set_index("condition")
    assert set(all_60.index) == {"no_memory", "naive_rag", "hindsight"}

    # Day 60 live benchmark invariants: Condition C beats stateless baseline and outperforms RAG on grounding, style & R saved
    assert all_60.loc["hindsight", "intervention_f1_mean"] > all_60.loc["no_memory", "intervention_f1_mean"]
    assert all_60.loc["hindsight", "intervention_f1_mean"] >= all_60.loc["naive_rag", "intervention_f1_mean"]
    assert all_60.loc["hindsight", "non_obvious_catch_rate_mean"] > all_60.loc["no_memory", "non_obvious_catch_rate_mean"]
    assert all_60.loc["hindsight", "grounded_evidence_rate_mean"] > all_60.loc["naive_rag", "grounded_evidence_rate_mean"]
    assert all_60.loc["hindsight", "coaching_style_accuracy_mean"] > 0.80
    assert all_60.loc["naive_rag", "coaching_style_accuracy_mean"] == 0.0
    assert all_60.loc["hindsight", "evidence_citation_accuracy_mean"] == 1.0
    assert all_60.loc["hindsight", "simulated_r_avoided_mean"] > all_60.loc["no_memory", "simulated_r_avoided_mean"]
    assert all_60.loc["hindsight", "simulated_r_avoided_mean"] >= all_60.loc["naive_rag", "simulated_r_avoided_mean"]

    # Day 0 cold start must tie cleanly across all 3 conditions
    all_0 = df[(df["persona_id"] == "ALL") & (df["n_days"] == 0)].set_index("condition")
    assert all_0.loc["hindsight", "intervention_f1_mean"] == pytest.approx(
        all_0.loc["no_memory", "intervention_f1_mean"], abs=1e-4
    )

    # Also verify `run_benchmark()` cleanly executes end-to-end into an isolated temp directory
    quick_res = asyncio.run(
        run_benchmark(offline=True, n_days_list=(0, 60), seeds=(42,), output_dir=tmp_path)
    )
    assert quick_res["summary_csv"].is_file()
    assert quick_res["raw_json"].is_file()
    assert (tmp_path / "learning_curve_f1.png").is_file()
