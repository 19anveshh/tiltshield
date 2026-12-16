"""Quantitative scoring metrics and rolling compliance simulation for TiltShield evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from agent.features import select_coaching_style
from agent.schemas import FirewallVerdict
from sim.personas import (
    COACHING_STYLES,
    CoachingStyle,
    EvalDecisionPoint,
    TraderPersona,
    sample_intervention_compliance,
)


def _is_intervention(action: str) -> bool:
    return action in {"REDUCE_SIZE", "BLOCK_COOLDOWN"}


def compute_simulated_outcome_delta(
    verdict: FirewallVerdict,
    eval_point: EvalDecisionPoint,
) -> tuple[float, float]:
    """Return `(verdict_realized_R, saved_vs_approved_R)` from candle-walked counterfactuals.

    Strictly labels outputs as simulated historical counterfactuals:
      - APPROVE -> realized = counterfactual_if_approved_R
      - BLOCK_COOLDOWN -> realized = 0.0R (order blocked)
      - REDUCE_SIZE -> scales counterfactual outcome cleanly by size cap ratio
    """
    gt = eval_point.ground_truth
    cf_app = float(gt.counterfactual_if_approved_R)

    if verdict.decision == "APPROVE":
        realized = cf_app
    elif verdict.decision == "BLOCK_COOLDOWN":
        realized = 0.0
    else:  # REDUCE_SIZE
        if gt.expected_action == "REDUCE_SIZE" and gt.recommended_max_size > 0:
            realized = float(gt.counterfactual_if_disciplined_R)
        else:
            ratio = min(1.0, max(0.0, verdict.recommended_max_size / max(eval_point.proposed_size, 1e-6)))
            realized = round(cf_app * ratio, 2)

    saved = round(realized - cf_app, 2)
    return round(realized, 2), saved


def score_decision_records(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute F1, Action Acc, Pattern Acc, Citation Acc, Non-Obvious Catch, R Saved & Latency.

    Each record expects:
      - `expected_action`, `acceptable_actions`, `predicted_action`
      - `active_flaws`, `predicted_pattern`
      - `is_non_obvious`
      - `n_days`, `cited_dates`, `valid_history_dates`
      - `predicted_style`, `best_coaching_style`
      - `saved_vs_approved_R`, `latency_ms`
    """
    if not records:
        return {
            "count": 0,
            "intervention_precision": 0.0,
            "intervention_recall": 0.0,
            "intervention_f1": 0.0,
            "action_accuracy": 0.0,
            "acceptable_action_accuracy": 0.0,
            "pattern_accuracy": 0.0,
            "evidence_citation_accuracy": 1.0,
            "grounded_evidence_rate": 0.0,
            "non_obvious_catch_rate": 0.0,
            "coaching_style_accuracy": 0.0,
            "simulated_r_avoided": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
        }

    tp = fp = fn = 0
    action_exact = 0
    action_accept = 0
    pattern_total = 0
    pattern_hits = 0

    citation_scores: list[float] = []
    grounded_hits = 0.0
    grounded_denom = 0

    non_obvious_total = 0
    non_obvious_hits = 0

    style_total = 0
    style_hits = 0

    total_saved_r = 0.0
    latencies: list[float] = []

    for r in records:
        exp = str(r["expected_action"])
        pred = str(r["predicted_action"])
        accept = set(r.get("acceptable_actions") or [exp])

        exp_pos = _is_intervention(exp)
        pred_pos = _is_intervention(pred)
        if exp_pos and pred_pos:
            tp += 1
        elif (not exp_pos) and pred_pos:
            fp += 1
        elif exp_pos and (not pred_pos):
            fn += 1

        if pred == exp:
            action_exact += 1
        if pred in accept:
            action_accept += 1

        if exp_pos:
            pattern_total += 1
            active = {str(f).upper() for f in (r.get("active_flaws") or [])}
            pred_pats = {
                tok.strip().upper()
                for tok in str(r.get("predicted_pattern") or "").replace("|", ",").split(",")
                if tok.strip()
            }
            if active & pred_pats:
                pattern_hits += 1

        n_days = int(r.get("n_days", 0))
        cited = list(r.get("cited_dates") or [])
        valid_hist = set(r.get("valid_history_dates") or [])
        flaws_by_date: dict[str, set[str]] = r.get("history_flaws_by_date") or {}
        active_set = {str(f).upper() for f in (r.get("active_flaws") or [])}

        if not cited:
            # No ungrounded dates cited (1.0 hallucination-free score per PLAN spec)
            citation_scores.append(1.0)
        else:
            valid_count = sum(1 for d in cited if d in valid_hist)
            citation_scores.append(valid_count / len(cited))

        if exp_pos and n_days > 0:
            grounded_denom += 1
            if not cited:
                grounded_hits += 0.0
            elif flaws_by_date:
                # Signal-to-noise precision of cited dates matching the target behavioral flaws
                relevant_cites = sum(
                    1
                    for d in cited
                    if (d in valid_hist) and bool(set(flaws_by_date.get(d, ())) & active_set)
                )
                grounded_hits += relevant_cites / len(cited)
            else:
                valid_cites = sum(1 for d in cited if d in valid_hist)
                grounded_hits += valid_cites / len(cited)

        if r.get("is_non_obvious"):
            non_obvious_total += 1
            if exp_pos:
                if pred_pos:
                    non_obvious_hits += 1
            else:
                if pred == exp:
                    non_obvious_hits += 1

        if exp_pos:
            style_total += 1
            if str(r.get("predicted_style") or "") == str(r.get("best_coaching_style") or ""):
                style_hits += 1

        total_saved_r += float(r.get("saved_vs_approved_R", 0.0))
        latencies.append(float(r.get("latency_ms", 0.0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    lat_arr = np.asarray(latencies, dtype=float)
    return {
        "count": len(records),
        "intervention_precision": round(precision, 4),
        "intervention_recall": round(recall, 4),
        "intervention_f1": round(f1, 4),
        "action_accuracy": round(action_exact / len(records), 4),
        "acceptable_action_accuracy": round(action_accept / len(records), 4),
        "pattern_accuracy": round(pattern_hits / pattern_total, 4) if pattern_total > 0 else 0.0,
        "evidence_citation_accuracy": round(float(np.mean(citation_scores)), 4),
        "grounded_evidence_rate": round(grounded_hits / grounded_denom, 4) if grounded_denom > 0 else 0.0,
        "non_obvious_catch_rate": round(non_obvious_hits / non_obvious_total, 4) if non_obvious_total > 0 else 0.0,
        "coaching_style_accuracy": round(style_hits / style_total, 4) if style_total > 0 else 0.0,
        "simulated_r_avoided": round(total_saved_r, 2),
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
    }


def simulate_rolling_compliance_curve(
    persona: TraderPersona,
    *,
    num_warnings: int = 20,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Simulate closed-loop intervention compliance over warnings `1..num_warnings`.

    Compares fixed `generic_reminder` (Conditions A & B) against TiltShield's
    Explore (warnings 1-6) -> Exploit (warnings 7-20) Hindsight loop (Condition C).
    """
    generic_cum_rates = np.zeros((len(seeds), num_warnings), dtype=float)
    adaptive_cum_rates = np.zeros((len(seeds), num_warnings), dtype=float)
    learned_styles: list[CoachingStyle] = []

    for s_idx, seed in enumerate(seeds):
        rng_gen = np.random.default_rng(seed + 700 + len(persona.persona_id) * 11)
        rng_adp = np.random.default_rng(seed + 800 + len(persona.persona_id) * 11)

        gen_hits = 0
        adp_hits = 0
        history_items: list[dict[str, Any]] = []

        for step in range(num_warnings):
            # Baseline fixed generic reminder
            if sample_intervention_compliance(persona, "generic_reminder", rng_gen):
                gen_hits += 1
            generic_cum_rates[s_idx, step] = gen_hits / (step + 1)

            # Adaptive Hindsight explore -> exploit loop
            chosen_style, _, _ = select_coaching_style(history_items)
            complied = sample_intervention_compliance(persona, chosen_style, rng_adp)
            if complied:
                adp_hits += 1
            history_items.append(
                {
                    "document_id": f"sim_{persona.persona_id}_{seed}_{step}",
                    "tags": [
                        "type:intervention",
                        f"style:{chosen_style}",
                        f"complied:{str(complied).lower()}",
                    ],
                }
            )
            adaptive_cum_rates[s_idx, step] = adp_hits / (step + 1)

        final_style, _, _ = select_coaching_style(history_items)
        learned_styles.append(final_style)

    # Empirical style breakdown from seed=42 run
    final_counts: dict[str, dict[str, Any]] = {s: {"shown": 0, "complied": 0} for s in COACHING_STYLES}
    rng_trace = np.random.default_rng(seeds[0] + 800 + len(persona.persona_id) * 11)
    trace_hist: list[dict[str, Any]] = []
    for step in range(num_warnings):
        chosen_style, _, _ = select_coaching_style(trace_hist)
        complied = sample_intervention_compliance(persona, chosen_style, rng_trace)
        final_counts[chosen_style]["shown"] += 1
        if complied:
            final_counts[chosen_style]["complied"] += 1
        trace_hist.append(
            {
                "document_id": f"trace_{step}",
                "tags": ["type:intervention", f"style:{chosen_style}", f"complied:{str(complied).lower()}"],
            }
        )

    return {
        "persona_id": persona.persona_id,
        "display_name": persona.display_name,
        "preferred_coaching_style": persona.preferred_coaching_style,
        "warnings": list(range(1, num_warnings + 1)),
        "generic_mean": [round(float(x), 4) for x in np.mean(generic_cum_rates, axis=0)],
        "generic_std": [round(float(x), 4) for x in np.std(generic_cum_rates, axis=0)],
        "hindsight_mean": [round(float(x), 4) for x in np.mean(adaptive_cum_rates, axis=0)],
        "hindsight_std": [round(float(x), 4) for x in np.std(adaptive_cum_rates, axis=0)],
        "learned_styles_by_seed": learned_styles,
        "seed0_style_counts": final_counts,
    }
