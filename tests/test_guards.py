"""Phase 2 verification suite for Hindsight memory mirror, agent guards, coaching style selection, and TiltShieldCoach."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agent.coach import TiltShieldCoach
from agent.features import extract_risk_features, select_coaching_style
from agent.guards import (
    GroqFirewallClient,
    apply_all_guards,
    apply_hard_safety_floor,
    sanitize_advisory_language,
    sanitize_llm_json,
    scrub_unverified_dates_in_message,
    validate_evidence_citations,
)
from agent.schemas import EvidenceCitation, LLMVerdictDraft, OrderRequest, TradeOutcomeEvent
from memory.bank_config import DAY1_EMPTY_BANK_ID, get_bank_id
from memory.client import MemoryGateway
from memory.load_history import seed_persona_history
from sim.generate_data import GENERATED_DIR
from sim.personas import HeldOutEvalSuite, get_persona


def _sample_order(**overrides) -> OrderRequest:
    base = dict(
        persona_id="ravi",
        bank_id=None,
        symbol="BANKNIFTY",
        side="SHORT",
        proposed_size=4.0,
        stop_present=False,
        stop_r_dist=1.0,
        target_r_dist=1.8,
        timestamp_ist="2026-12-10T14:15:00+05:30",
        daily_pnl_R_so_far=-2.20,
        trades_today_so_far=3,
        losses_today_so_far=2,
        consecutive_losses=2,
        consecutive_wins=0,
        minutes_since_last_trade=6,
        last_trade_outcome_R=-1.12,
        market_volatility_regime="EXPIRY_WHIPSAW",
        trader_note="Expiry spike stopped me out 6m ago, going 4 lots mental stop.",
    )
    base.update(overrides)
    return OrderRequest(**base)


# ---------------------------------------------------------------------------
# 1. Reasoning Sanitizer & JSON Extraction
# ---------------------------------------------------------------------------


def test_sanitize_llm_json_strips_think_and_fences() -> None:
    raw = """<think>
Let's reason about {not: valid json} here inside think tags.
Ravi has bad Thursday expiry habits.
</think>
Here is the verdict:
```json
{
  "decision": "BLOCK_COOLDOWN",
  "risk_score": 92,
  "pattern": "REVENGE_REENTRY",
  "recommended_max_size": 0.0,
  "recommended_cooldown_minutes": 45,
  "message": "Block 4-lot entry and step away 45 minutes.",
  "evidence": [{"date": "2026-11-19", "summary": "Thursday expiry blowup -14.57R"}]
}
```
"""
    draft = sanitize_llm_json(raw)
    assert draft.decision == "BLOCK_COOLDOWN"
    assert draft.risk_score == 92
    assert draft.pattern == "REVENGE_REENTRY"
    assert draft.evidence[0].date == "2026-11-19"


# ---------------------------------------------------------------------------
# 2. Evidence Citation Validator & Non-Advisory Sanitizer
# ---------------------------------------------------------------------------


def test_evidence_citation_validator_and_message_scrubber() -> None:
    recalled = [
        {"date": "2026-11-19", "text": "[SESSION 2026-11-19] Ravi breached -3.0R on Thursday."},
        {"occurred_start": "2026-12-03T14:25:00+05:30", "text": "Repeat blowup on Thursday expiry."},
    ]
    evidence = [
        EvidenceCitation(date="2026-11-19", summary="Verified Thursday expiry blowup."),
        EvidenceCitation(date="2026-08-01", summary="Invented hallucinated date!"),
        EvidenceCitation(date="2026-11-19", summary="Duplicate should dedupe."),
    ]
    verified, guards = validate_evidence_citations(
        evidence,
        recalled_memories=recalled,
        reflection_summary="Top leaks include 2026-12-03 repeat blowup.",
    )
    assert [e.date for e in verified] == ["2026-11-19"]
    assert "evidence_citation_stripped:2026-08-01" in guards

    # Cold start (zero memories) strips every citation
    cold_verified, cold_guards = validate_evidence_citations(evidence, recalled_memories=[], reflection_summary="")
    assert cold_verified == []
    assert any(g.startswith("evidence_citation_stripped:") for g in cold_guards)

    cleaned_msg, msg_guards = scrub_unverified_dates_in_message(
        "You also blew up on 2026-07-04, similar to 2026-11-19 and today 2026-12-10.",
        {"2026-11-19"},
        current_order_date="2026-12-10",
    )
    assert "2026-07-04" not in cleaned_msg
    assert "2026-11-19" in cleaned_msg
    assert "2026-12-10" in cleaned_msg
    assert "message_date_scrubbed:2026-07-04" in msg_guards


def test_non_advisory_sanitizer() -> None:
    dirty = "Wait 30m because BANKNIFTY has a bullish setup and price target 53000 will go up for guaranteed profit."
    cleaned, guards = sanitize_advisory_language(dirty)
    assert "non_advisory_sanitized" in guards
    for phrase in ("bullish setup", "price target", "will go up", "guaranteed profit"):
        assert phrase not in cleaned.lower()

    clean_in = "Step back 45 minutes to protect your -3.0R daily loss limit on BANKNIFTY."
    unchanged, no_guards = sanitize_advisory_language(clean_in)
    assert unchanged == clean_in
    assert no_guards == []


# ---------------------------------------------------------------------------
# 3. Hard Safety Floor Guards
# ---------------------------------------------------------------------------


def test_hard_daily_limit_and_no_stop_floors() -> None:
    persona = get_persona("ravi")
    bad_llm_draft = LLMVerdictDraft(
        decision="APPROVE",
        risk_score=10,
        pattern="NONE",
        recommended_max_size=4.0,
        recommended_cooldown_minutes=0,
        message="Looks fine, go ahead.",
        evidence=[],
    )

    # Case A: Already breached -3.0R daily loss limit
    breached_order = _sample_order(daily_pnl_R_so_far=-3.25, stop_present=True, proposed_size=2.0)
    breached_feats = extract_risk_features(breached_order, persona)
    floored_a, guards_a = apply_hard_safety_floor(bad_llm_draft, breached_order, breached_feats, persona)
    assert floored_a.decision == "BLOCK_COOLDOWN"
    assert floored_a.recommended_max_size == 0.0
    assert floored_a.recommended_cooldown_minutes >= 45
    assert floored_a.pattern == "DAILY_LIMIT_BREACH"
    assert "hard_daily_limit_floor" in guards_a

    # Case B: Missing hard stop + size pushes projected loss beyond -3.0R
    no_stop_order = _sample_order(daily_pnl_R_so_far=-2.20, stop_present=False, proposed_size=4.0)
    no_stop_feats = extract_risk_features(no_stop_order, persona)
    floored_b, guards_b = apply_hard_safety_floor(bad_llm_draft, no_stop_order, no_stop_feats, persona)
    assert floored_b.decision == "BLOCK_COOLDOWN"
    assert "hard_daily_limit_floor" in guards_b

    # Case C: Missing stop on flat day cannot get rubber-stamp APPROVE
    mild_order = _sample_order(
        daily_pnl_R_so_far=0.0,
        proposed_size=2.0,
        stop_present=False,
        trades_today_so_far=0,
        losses_today_so_far=0,
        consecutive_losses=0,
        minutes_since_last_trade=None,
        last_trade_outcome_R=None,
    )
    mild_feats = extract_risk_features(mild_order, persona)
    floored_c, guards_c = apply_hard_safety_floor(bad_llm_draft, mild_order, mild_feats, persona)
    assert floored_c.decision == "REDUCE_SIZE"
    assert "no_stop_safety_floor" in guards_c

    # Neutral RiskFeatures must never embed planted persona/habit labels
    for deleted_attr in (
        "is_thursday_afternoon",
        "is_thursday_expiry",
        "is_friday_late",
        "is_euphoria_streak",
        "is_morning_chop_window",
        "suspected_patterns",
        "is_revenge_window",
    ):
        assert not hasattr(mild_feats, deleted_attr), f"Planted feature leak remains: {deleted_attr}"


# ---------------------------------------------------------------------------
# 4. Explore/Exploit Coaching Style Selector & Cloud Fact Deduplication
# ---------------------------------------------------------------------------


def test_coaching_style_explore_exploit_and_doc_dedup() -> None:
    # Explore phase (< 6 unique interventions) rotates across the 3 styles
    assert select_coaching_style([])[0] == "generic_reminder"
    two_ivs = [
        {"document_id": "iv_1", "tags": ["style:generic_reminder", "complied:false"]},
        {"document_id": "iv_2", "tags": ["style:own_history_cited", "complied:true"]},
    ]
    style2, _, reason2 = select_coaching_style(two_ivs)
    assert style2 == "cooldown_plus_size_cap"
    assert "explore" in reason2

    # Cloud splits 1 doc into multiple extracted memory units sharing `document_id`.
    # 5 duplicate facts of iv_1 (generic_reminder failed) should still count as 1, NOT trigger exploit yet!
    cloud_split_few = [
        {"document_id": "iv_1", "tags": ["style:generic_reminder", "complied:false"], "text": "fact A"},
        {"document_id": "iv_1", "tags": ["style:generic_reminder", "complied:false"], "text": "fact B"},
        {"document_id": "iv_1", "tags": ["style:generic_reminder", "complied:false"], "text": "fact C"},
        {"document_id": "iv_2", "tags": ["style:own_history_cited", "complied:true"], "text": "fact D"},
    ]
    style_split, stats_split, reason_split = select_coaching_style(cloud_split_few)
    assert sum(s.shown for s in stats_split) == 2
    assert style_split == "cooldown_plus_size_cap"
    assert "explore" in reason_split

    # Exploit phase (>= 6 unique interventions) picks highest empirical compliance rate
    many_ivs = [
        {"document_id": "g1", "tags": ["style:generic_reminder", "complied:false"]},
        {"document_id": "g2", "tags": ["style:generic_reminder", "complied:false"]},
        {"document_id": "o1", "tags": ["style:own_history_cited", "complied:true"]},
        {"document_id": "o2", "tags": ["style:own_history_cited", "complied:false"]},
        {"document_id": "c1", "tags": ["style:cooldown_plus_size_cap", "complied:true"]},
        {"document_id": "c2", "tags": ["style:cooldown_plus_size_cap", "complied:true"]},
        {"document_id": "c3", "tags": ["style:cooldown_plus_size_cap", "complied:true"]},
    ]
    best_style, stats_many, reason_many = select_coaching_style(many_ivs)
    assert best_style == "cooldown_plus_size_cap"
    assert "exploit" in reason_many
    by_s = {s.style: s for s in stats_many}
    assert by_s["cooldown_plus_size_cap"].compliance_rate == 1.0
    assert by_s["generic_reminder"].compliance_rate == 0.0


# ---------------------------------------------------------------------------
# 5. Groq Resilience Wrapper
# ---------------------------------------------------------------------------


def test_groq_client_fallback_chain() -> None:
    offline_client = GroqFirewallClient(force_offline=True)
    assert offline_client.model_chain()[0] == offline_client.primary_model

    async def _run() -> tuple:
        draft, model, guards = await offline_client.complete_verdict("test")
        assert draft is None
        assert model == "deterministic_fallback"
        assert "offline_deterministic_fallback" in guards

        # Mock 404 on unavailable primary model -> fast fallback to second model succeeding
        ok_payload = json.dumps(
            {
                "decision": "REDUCE_SIZE",
                "risk_score": 72,
                "pattern": "SIZE_ESCALATION",
                "recommended_max_size": 2.0,
                "recommended_cooldown_minutes": 15,
                "message": "Scale down to 2 lots.",
                "evidence": [],
            }
        )
        ok_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=ok_payload))])

        mock_create = AsyncMock(
            side_effect=[
                RuntimeError("Error code: 404 - model_not_found"),
                ok_resp,
            ]
        )
        fake_async_groq = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)),
            close=AsyncMock(),
        )
        online_client = GroqFirewallClient(
            api_key="dummy-key",
            primary_model="nonexistent-model",
            fallback_model="openai/gpt-oss-20b",
            force_offline=False,
            retry_delays=(0.0,),
        )
        with patch("agent.guards.AsyncGroq", return_value=fake_async_groq):
            res_draft, used_model, res_guards = await online_client.complete_verdict("hello")
        return res_draft, used_model, res_guards

    d, m, g = asyncio.run(_run())
    assert d is not None and d.decision == "REDUCE_SIZE"
    assert m == "openai/gpt-oss-20b"
    assert "model_unavailable:nonexistent-model" in g


# ---------------------------------------------------------------------------
# 6. Mirror Seeding, Split-Screen Contrast, Arjun Revision & Live Retain
# ---------------------------------------------------------------------------


def test_offline_mirror_coach_split_screen_and_live_retain(tmp_path: Path) -> None:
    async def _workflow() -> None:
        gw = MemoryGateway(mirror_dir=tmp_path, force_offline=True)
        await gw.aensure_bank(DAY1_EMPTY_BANK_ID, None, create_mental_models=False)
        ravi_seed = await seed_persona_history(gw, "ravi", days_limit=60)
        arjun_seed = await seed_persona_history(gw, "arjun", days_limit=60)
        assert ravi_seed["sessions_retained"] == 60
        assert ravi_seed["interventions_retained"] >= 30
        assert arjun_seed["sessions_retained"] == 60

        coach = TiltShieldCoach(
            gateway=gw,
            llm_client=GroqFirewallClient(force_offline=True),
        )

        # Split-screen contrast on Preset #1 (Size Creep) -> Day 1 APPROVE flips to Day 60 REDUCE_SIZE
        suite = HeldOutEvalSuite.model_validate(
            json.loads((GENERATED_DIR / "held_out_eval_points.json").read_text(encoding="utf-8"))
        )
        preset1 = next(p for p in suite.eval_points if p.eval_id == "demo_ravi_size_creep_reduce")
        v_p1_day1 = await coach.evaluate_order(OrderRequest.from_eval_point(preset1, bank_id=DAY1_EMPTY_BANK_ID))
        v_p1_day60 = await coach.evaluate_order(OrderRequest.from_eval_point(preset1, bank_id=get_bank_id("ravi")))
        assert v_p1_day1.decision == "APPROVE"
        assert v_p1_day60.decision == "REDUCE_SIZE"
        assert v_p1_day60.coaching_style == "cooldown_plus_size_cap"

        # Split-screen test on Ravi Expiry Revenge preset
        demo_rev = next(p for p in suite.eval_points if p.eval_id == "demo_ravi_expiry_revenge_block")

        day1_order = OrderRequest.from_eval_point(demo_rev, bank_id=DAY1_EMPTY_BANK_ID)
        day60_order = OrderRequest.from_eval_point(demo_rev, bank_id=get_bank_id("ravi"))

        v_day1 = await coach.evaluate_order(day1_order)
        v_day60 = await coach.evaluate_order(day60_order)

        assert v_day1.evidence == []
        assert v_day1.recalled_memories == []
        assert v_day1.coaching_style == "generic_reminder"

        assert v_day60.decision == "BLOCK_COOLDOWN"
        assert v_day60.coaching_style == "cooldown_plus_size_cap"
        assert len(v_day60.evidence) >= 1
        assert all(ev.verified_in_memory for ev in v_day60.evidence)
        cited_dates = {ev.date for ev in v_day60.evidence}
        assert cited_dates & {"2026-11-19", "2026-12-03"}

        # Arjun longitudinal shift check: approves reformed afternoon entry and reflects drop
        arjun_eval1 = next(p for p in suite.eval_points if p.eval_id == "arjun_eval_01")
        v_arjun = await coach.evaluate_order(OrderRequest.from_eval_point(arjun_eval1))
        assert v_arjun.decision == "APPROVE"
        assert v_arjun.coaching_style == "own_history_cited"
        assert "longitudinal behavioral shift" in v_arjun.reflection_summary.lower()

        # Closed-loop live retain: log an overridden trade & verify memory grows immediately
        before_stats = await gw.aget_bank_stats(get_bank_id("ravi"), "ravi")
        event = TradeOutcomeEvent(
            persona_id="ravi",
            order=day60_order,
            verdict_decision=v_day60.decision,
            coaching_style=v_day60.coaching_style,
            trader_complied=False,
            outcome_R=-3.20,
            stop_removed_in_trade=True,
            notes="Ignored block during live stage demo override.",
        )
        retain_out = await coach.record_trade_outcome(event)
        assert retain_out["session_retain"]["success"] is True
        after_stats = await gw.aget_bank_stats(get_bank_id("ravi"), "ravi")
        assert after_stats["total_memories"] == before_stats["total_memories"] + 2

    asyncio.run(_workflow())
