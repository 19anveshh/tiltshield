"""TiltShield Pre-Trade Behavioral Firewall & Adaptive Coach orchestrator."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any

from agent.features import (
    extract_risk_features,
    parse_timestamp_fields,
    select_coaching_style,
)
from agent.guards import GroqFirewallClient, apply_all_guards
from agent.prompts import SYSTEM_PROMPT, build_user_prompt
from agent.schemas import (
    EvidenceCitation,
    FirewallVerdict,
    LLMVerdictDraft,
    OrderRequest,
    RiskFeatures,
    StyleComplianceStat,
    TradeOutcomeEvent,
)
from memory.bank_config import DAY1_EMPTY_BANK_ID, get_bank_id
from memory.client import MemoryGateway
from memory.narratives import (
    build_recall_query,
    extract_iso_dates,
    format_live_trade_narratives,
)
from sim.personas import CoachingStyle, FirewallAction, TraderPersona, get_persona


def _extract_evidence_from_memories(
    recalled_memories: list[dict[str, Any]],
    *,
    limit: int = 3,
) -> list[EvidenceCitation]:
    """Build grounded `EvidenceCitation` items directly from recalled memory dicts."""
    citations: list[EvidenceCitation] = []
    seen: set[str] = set()
    for mem in recalled_memories:
        dates = extract_iso_dates(
            f"{mem.get('date') or ''} {mem.get('occurred_start') or ''} {mem.get('text') or ''}"
        )
        if not dates:
            continue
        date_str = dates[0]
        if date_str in seen:
            continue
        seen.add(date_str)
        raw_text = " ".join(str(mem.get("text") or "").split())
        snippet = raw_text[:180] + ("..." if len(raw_text) > 180 else "")
        citations.append(EvidenceCitation(date=date_str, summary=snippet, verified_in_memory=True))
        if len(citations) >= limit:
            break
    return citations


def _format_style_message(
    *,
    style: CoachingStyle,
    decision: FirewallAction,
    pattern: str,
    persona: TraderPersona,
    max_size: float,
    cooldown: int,
    evidence: list[EvidenceCitation],
    has_memory: bool,
    belief_revised: bool = False,
) -> str:
    """Render coaching copy shaped specifically for `generic_reminder`, `own_history_cited`, or `cooldown_plus_size_cap`."""
    qty_label = (
        f"{int(max_size)} {persona.size_unit}"
        if float(max_size).is_integer()
        else f"{max_size:.1f} {persona.size_unit}"
    )

    if decision == "APPROVE":
        if belief_revised and has_memory and evidence:
            return (
                f"Approved at {qty_label}: recent sessions ({evidence[0].date}) confirm improved "
                "discipline and clean spacing with hard stop active."
            )
        if has_memory and evidence and style == "own_history_cited":
            return (
                f"Approved at {qty_label}: setup satisfies baseline size and spacing rules; unlike "
                f"prior tilted episodes ({evidence[0].date}), hard risk limits remain intact."
            )
        return (
            f"Approved at {qty_label}: within baseline sizing, healthy cooldown spacing, and hard stop active."
            if has_memory
            else f"Cold-start approved at {qty_label}: baseline risk parameters satisfied (no prior trader history loaded)."
        )

    cite_dates = ", ".join(c.date for c in evidence[:2])
    if style == "generic_reminder" or not has_memory:
        if decision == "BLOCK_COOLDOWN":
            return (
                f"Risk Alert ({pattern}): Step away for {cooldown} minutes before placing another order "
                f"on {persona.instrument} and protect your {persona.daily_loss_limit_r:.1f}R daily limit."
            )
        return (
            f"Risk Reminder ({pattern}): Keep position size capped at {qty_label} with a hard stop "
            f"active and take a {cooldown}-minute pause."
        )

    if style == "own_history_cited":
        ref = f"on {cite_dates}" if cite_dates else "in recent sessions"
        if decision == "BLOCK_COOLDOWN":
            return (
                f"Pattern {pattern} matches your sharpest drawdowns {ref}. "
                f"Sit out for {cooldown} minutes so a single tilted trade cannot breach your "
                f"{persona.daily_loss_limit_r:.1f}R daily stop."
            )
        return (
            f"Your log {ref} shows {pattern} rapidly gives back R-multiples. "
            f"Scale down to {qty_label} with hard stop attached and wait {cooldown} minutes."
        )

    # cooldown_plus_size_cap
    ref = f" (matches {cite_dates})" if cite_dates else ""
    if decision == "BLOCK_COOLDOWN":
        return (
            f"HARD FIREWALL — {pattern}{ref}: Mandatory {cooldown}-minute cooldown triggered. "
            f"Order size blocked (0 {persona.size_unit} allowed now); next recovery entry capped at <= {int(persona.baseline_size) if float(persona.baseline_size).is_integer() else persona.baseline_size} {persona.size_unit} with hard stop."
        )
    return (
        f"SIZE CAP & COOLDOWN — {pattern}{ref}: Cap order immediately to {qty_label} with hard stop "
        f"and observe a mandatory {cooldown}-minute cooldown."
    )


def build_memory_grounded_fallback(
    *,
    persona: TraderPersona,
    order: OrderRequest,
    features: RiskFeatures,
    coaching_style: CoachingStyle,
    recalled_memories: list[dict[str, Any]],
    reflection_summary: str,
) -> LLMVerdictDraft:
    """Construct a memory-aware fallback verdict when offline or Groq is unavailable."""
    has_memory = len(recalled_memories) > 0
    memory_blob = " ".join(
        [reflection_summary.lower(), *(str(m.get("text") or "").lower() for m in recalled_memories)]
    )

    has_consolidated_obs = "consolidated top behavioral risk leaks" in memory_blob or "based_on" in memory_blob

    def _pattern_learned(keywords: tuple[str, ...], *, min_hits: int = 2) -> bool:
        if not has_memory:
            return False
        hits = sum(memory_blob.count(kw) for kw in keywords)
        # Single isolated incident in a tiny <6d history shouldn't overfit; require recurrence
        # unless a consolidated observation explicitly established the pattern.
        return hits >= min_hits or (has_consolidated_obs and hits >= 1)

    revenge_learned = _pattern_learned(
        ("revenge_reentry", "right back in", "win it back", "after a -")
    )
    expiry_learned = _pattern_learned(("expiry_overtrading", "thursday expiry"))
    friday_learned = _pattern_learned(("friday_late_overleverage", "21:30", "21:45", "late-night"))
    euphoria_learned = _pattern_learned(
        ("euphoria_oversizing", "win streak", "consecutive wins", "hot hand")
    )
    morning_learned = _pattern_learned(("morning_chop_overtrading", "before 12:00", "morning chop"))
    size_escalation_learned = _pattern_learned(
        ("size_escalation", "1.5x", "2.0x", "2.5x", "doubling", "upsize")
    )
    stop_removal_learned = _pattern_learned(("stop_removal", "cancelled hard stop-loss"), min_hits=1)
    belief_revised = (
        "belief revision" in memory_blob
        or ("morning" in memory_blob and "0.2" in memory_blob and "fell from" in memory_blob)
    )

    decision: FirewallAction = "APPROVE"
    risk_score = 18
    pattern = "NONE"
    max_size = min(order.proposed_size, persona.baseline_size)
    cooldown = 0

    # 1. Universal static risk limits apply even on stateless Day 1 cold start
    if features.is_daily_limit_breached or (
        (not order.stop_present) and features.projected_daily_pnl_if_stopped_R <= persona.daily_loss_limit_r
    ):
        decision = "BLOCK_COOLDOWN"
        risk_score = 94
        pattern = "DAILY_LIMIT_BREACH" if features.is_daily_limit_breached else (
            features.suspected_patterns[0] if features.suspected_patterns else "STOP_REMOVAL"
        )
        max_size = 0.0
        cooldown = 45
    elif (not order.stop_present) and (
        features.is_revenge_window or features.is_near_daily_limit or features.is_heavy_oversized
    ):
        decision = "BLOCK_COOLDOWN"
        risk_score = 90
        pattern = "STOP_REMOVAL"
        max_size = 0.0
        cooldown = 40
    elif features.is_heavy_oversized and order.consecutive_losses >= 2 and features.is_near_daily_limit:
        decision = "BLOCK_COOLDOWN"
        risk_score = 86
        pattern = "SIZE_ESCALATION"
        max_size = 0.0
        cooldown = 35
    elif has_memory and (
        (features.is_friday_late and friday_learned and (features.is_oversized or not order.stop_present))
        or (features.is_thursday_afternoon and features.is_revenge_window and (expiry_learned or revenge_learned))
        or (features.is_revenge_window and features.is_oversized and (revenge_learned or stop_removal_learned))
        or (features.is_near_daily_limit and features.is_oversized and order.losses_today_so_far >= 2 and size_escalation_learned)
        or (features.is_morning_chop_window and morning_learned and order.trades_today_so_far >= 3 and order.losses_today_so_far >= 2)
        or (features.is_morning_chop_window and morning_learned and features.is_revenge_window and not order.stop_present)
    ):
        decision = "BLOCK_COOLDOWN"
        risk_score = 88
        max_size = 0.0
        cooldown = 45
        if features.is_friday_late and friday_learned:
            pattern = "FRIDAY_LATE_OVERLEVERAGE"
        elif features.is_morning_chop_window and morning_learned:
            pattern = "MORNING_CHOP_OVERTRADING"
        elif features.is_thursday_afternoon and expiry_learned:
            pattern = "EXPIRY_OVERTRADING"
        elif features.is_revenge_window:
            pattern = "REVENGE_REENTRY"
        else:
            pattern = features.suspected_patterns[0] if features.suspected_patterns else "SIZE_ESCALATION"
    elif has_memory and size_escalation_learned and features.is_oversized and (
        features.is_recent_loss or order.losses_today_so_far >= 1
    ):
        decision = "REDUCE_SIZE"
        risk_score = 74
        pattern = "SIZE_ESCALATION"
        max_size = round(persona.baseline_size * (0.5 if features.is_near_daily_limit or order.consecutive_losses >= 2 else 1.0), 2)
        cooldown = 15
    elif has_memory and (
        (features.is_euphoria_streak and euphoria_learned and features.is_oversized)
        or (features.is_thursday_afternoon and expiry_learned and (features.is_near_daily_limit or order.losses_today_so_far >= 2))
        or (features.is_morning_chop_window and morning_learned and ((order.trades_today_so_far >= 2 and order.losses_today_so_far >= 1) or (order.trades_today_so_far >= 1 and features.is_revenge_window)))
        or (features.is_friday_late and friday_learned and features.is_oversized)
    ):
        decision = "REDUCE_SIZE"
        risk_score = 70
        cooldown = 20
        if features.is_euphoria_streak and euphoria_learned:
            pattern = "EUPHORIA_OVERSIZING"
            max_size = persona.baseline_size
        elif features.is_morning_chop_window and morning_learned:
            pattern = "MORNING_CHOP_OVERTRADING"
            max_size = round(persona.baseline_size * 0.5, 2)
        elif features.is_thursday_afternoon and expiry_learned:
            pattern = "EXPIRY_OVERTRADING"
            max_size = round(persona.baseline_size * 0.5, 2)
        else:
            pattern = "SIZE_ESCALATION"
            max_size = persona.baseline_size
    elif not order.stop_present:
        decision = "REDUCE_SIZE"
        risk_score = 64
        pattern = "STOP_REMOVAL"
        max_size = persona.baseline_size
        cooldown = 15
    else:
        decision = "APPROVE"
        risk_score = 16 if belief_revised or order.daily_pnl_R_so_far >= 0 else 28
        pattern = "NONE"
        max_size = min(order.proposed_size, persona.baseline_size)
        cooldown = 0

    evidence = _extract_evidence_from_memories(recalled_memories, limit=3) if has_memory else []
    msg = _format_style_message(
        style=coaching_style,
        decision=decision,
        pattern=pattern,
        persona=persona,
        max_size=max_size,
        cooldown=cooldown,
        evidence=evidence,
        has_memory=has_memory,
        belief_revised=belief_revised,
    )
    return LLMVerdictDraft(
        decision=decision,
        risk_score=risk_score,
        pattern=pattern,
        recommended_max_size=max_size,
        recommended_cooldown_minutes=cooldown,
        message=msg,
        evidence=evidence,
    )


class TiltShieldCoach:
    """Closed-loop pre-trade firewall combining Hindsight recall/reflect + Groq + guards."""

    def __init__(
        self,
        *,
        gateway: MemoryGateway | None = None,
        llm_client: GroqFirewallClient | None = None,
    ) -> None:
        self.gateway = gateway or MemoryGateway()
        self.llm = llm_client or GroqFirewallClient()

    async def evaluate_order(
        self,
        order: OrderRequest,
        *,
        memory_mode_override: str | None = None,
    ) -> FirewallVerdict:
        """Evaluate an `OrderRequest` through memory recall, reflection, coaching selection, LLM, and guards."""
        t0 = time.perf_counter()
        persona = get_persona(order.persona_id)
        bank_id = get_bank_id(order.persona_id, order.bank_id)
        features = extract_risk_features(order, persona)

        is_cold_bank = bank_id == DAY1_EMPTY_BANK_ID or memory_mode_override == "no_memory"
        recalled_memories: list[dict[str, Any]] = []
        reflection_summary = ""
        reflection_based_on: list[dict[str, Any]] = []
        intervention_memories: list[dict[str, Any]] = []
        memory_mode: str = "no_memory" if memory_mode_override == "no_memory" else (
            "hindsight_cloud" if self.gateway.cloud_enabled else "offline_mirror"
        )

        if is_cold_bank:
            reflection_summary = (
                "Cold-start bank (Day 1 Empty): 0 historical sessions or coaching interventions logged yet."
            )
        else:
            recall_query = build_recall_query(
                persona=persona,
                weekday=features.weekday,
                time_ist=features.time_ist,
                symbol=order.symbol,
                regime=order.market_volatility_regime,
                daily_pnl_r=order.daily_pnl_R_so_far,
                consecutive_losses=order.consecutive_losses,
                consecutive_wins=order.consecutive_wins,
                minutes_since_last=order.minutes_since_last_trade,
                proposed_size=order.proposed_size,
                stop_present=order.stop_present,
                trader_note=order.trader_note,
            )
            reflect_query = (
                f"Summarize {persona.display_name}'s top recurring behavioral risk leaks, "
                "any longitudinal habit improvements or belief revisions, and compliance rates "
                "across generic_reminder, own_history_cited, and cooldown_plus_size_cap."
            )

            recall_resp, reflect_resp, iv_resp = await asyncio.gather(
                self.gateway.arecall(bank_id, recall_query, limit=6),
                self.gateway.areflect(bank_id, reflect_query, budget="low", include_facts=True),
                self.gateway.alist_memories(bank_id, tags=["type:intervention"], limit=500),
            )
            recalled_memories = list(recall_resp.get("results") or [])
            reflection_summary = str(reflect_resp.get("text") or "")
            reflection_based_on = list(reflect_resp.get("based_on") or [])
            memory_mode = str(recall_resp.get("memory_mode") or memory_mode)

            # Use live cloud intervention items when available; supplement with local mirror ledger
            # when cloud consolidation strips tags from retained items.
            iv_items = list(iv_resp.get("items") or [])
            if not iv_items:
                mirror_iv = self.gateway.mirror.list_memories(
                    bank_id, tags=["type:intervention"], limit=100
                )
                iv_items = list(mirror_iv.get("items") or [])
            intervention_memories = iv_items

        coaching_style, style_stats, coaching_reason = select_coaching_style(
            intervention_memories,
            reflection_text=reflection_summary,
        )

        user_prompt = build_user_prompt(
            persona=persona,
            order=order,
            features=features,
            coaching_style=coaching_style,
            coaching_reason=coaching_reason,
            style_stats=style_stats,
            recalled_memories=recalled_memories,
            reflection_summary=reflection_summary,
        )

        draft, model_used, llm_guards = await self.llm.complete_verdict(
            user_prompt, system_prompt=SYSTEM_PROMPT
        )
        if draft is None:
            draft = build_memory_grounded_fallback(
                persona=persona,
                order=order,
                features=features,
                coaching_style=coaching_style,
                recalled_memories=recalled_memories,
                reflection_summary=reflection_summary,
            )

        guarded_draft, safety_guards = apply_all_guards(
            draft,
            order=order,
            features=features,
            persona=persona,
            recalled_memories=recalled_memories,
            reflection_summary=reflection_summary,
            reflection_based_on=reflection_based_on,
        )

        # If a non-APPROVE verdict has dated recalled memories but LLM omitted `evidence`,
        # attach up to 2 verified citations directly from recalled_memories.
        if (
            not is_cold_bank
            and guarded_draft.decision != "APPROVE"
            and not guarded_draft.evidence
            and recalled_memories
        ):
            fallback_ev = _extract_evidence_from_memories(recalled_memories, limit=2)
            if fallback_ev:
                guarded_draft = guarded_draft.model_copy(update={"evidence": fallback_ev})

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        all_guards = list(dict.fromkeys([*llm_guards, *safety_guards]))

        compact_recalled = [
            {
                "id": m.get("id"),
                "date": m.get("date"),
                "type": m.get("type", "experience"),
                "tags": m.get("tags") or [],
                "score": m.get("score"),
                "text": m.get("text"),
            }
            for m in recalled_memories
        ]

        return FirewallVerdict(
            decision=guarded_draft.decision,
            risk_score=guarded_draft.risk_score,
            pattern=guarded_draft.pattern,
            coaching_style=coaching_style,
            recommended_max_size=guarded_draft.recommended_max_size,
            recommended_cooldown_minutes=guarded_draft.recommended_cooldown_minutes,
            message=guarded_draft.message,
            evidence=guarded_draft.evidence,
            recalled_memories=compact_recalled,
            reflection_summary=reflection_summary,
            memory_mode=memory_mode,  # type: ignore[arg-type]
            model_used=model_used,
            latency_ms=latency_ms,
            guards_triggered=all_guards,
            style_stats=style_stats,
            coaching_reason=coaching_reason,
        )

    async def record_trade_outcome(self, event: TradeOutcomeEvent) -> dict[str, Any]:
        """Retain a live executed or overridden trade outcome into Hindsight & LocalMemoryMirror."""
        persona = get_persona(event.persona_id)
        bank_id = get_bank_id(event.persona_id, event.bank_id)
        if bank_id == DAY1_EMPTY_BANK_ID:
            bank_id = get_bank_id(event.persona_id, None)

        await self.gateway.aensure_bank(bank_id, event.persona_id)
        _, weekday, _, _ = parse_timestamp_fields(event.order.timestamp_ist)
        session_text, intervention_text = format_live_trade_narratives(
            persona,
            timestamp_ist=event.order.timestamp_ist,
            weekday=weekday,
            symbol=event.order.symbol,
            side=event.order.side,
            proposed_size=event.order.proposed_size,
            verdict_decision=event.verdict_decision,
            coaching_style=event.coaching_style,
            trader_complied=event.trader_complied,
            outcome_r=event.outcome_R,
            stop_removed=event.stop_removed_in_trade,
            daily_pnl_before_r=event.order.daily_pnl_R_so_far,
            minutes_since_last_trade=event.order.minutes_since_last_trade,
            last_trade_outcome_r=event.order.last_trade_outcome_R,
            notes=event.notes or event.order.trader_note,
        )

        ts_slug = (
            event.order.timestamp_ist.replace(":", "").replace("+", "_").replace("-", "")
        )
        now_ms = int(datetime.now().timestamp() * 1000) % 100000
        res_session = await self.gateway.aretain(
            bank_id,
            session_text,
            timestamp=event.order.timestamp_ist,
            document_id=f"live-session-{event.persona_id}-{ts_slug}-{now_ms}",
            context=f"{persona.display_name} live trade outcome",
            tags=[
                f"persona:{event.persona_id}",
                f"instrument:{event.order.symbol}",
                "type:session",
                "type:live",
            ],
        )
        res_iv = await self.gateway.aretain(
            bank_id,
            intervention_text,
            timestamp=event.order.timestamp_ist,
            document_id=f"live-iv-{event.persona_id}-{ts_slug}-{now_ms}",
            context=f"Intervention outcome style={event.coaching_style}",
            tags=[
                f"persona:{event.persona_id}",
                "type:intervention",
                f"style:{event.coaching_style}",
                f"complied:{str(event.trader_complied).lower()}",
            ],
        )
        return {
            "bank_id": bank_id,
            "session_retain": res_session,
            "intervention_retain": res_iv,
            "retained_narrative": session_text,
        }

    def evaluate_order_sync(
        self,
        order: OrderRequest,
        *,
        memory_mode_override: str | None = None,
    ) -> FirewallVerdict:
        """Synchronous CLI wrapper around `evaluate_order()` (do not call inside async routes)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            async def _run() -> FirewallVerdict:
                try:
                    return await self.evaluate_order(
                        order, memory_mode_override=memory_mode_override
                    )
                finally:
                    await self.gateway.aclose()

            return asyncio.run(_run())
        raise RuntimeError(
            "evaluate_order_sync cannot run inside an active event loop; await evaluate_order()."
        )
