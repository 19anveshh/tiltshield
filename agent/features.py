"""Deterministic pre-trade risk feature extraction and explore/exploit style selection."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from agent.schemas import OrderRequest, RiskFeatures, StyleComplianceStat
from sim.personas import COACHING_STYLES, CoachingStyle, TraderPersona, get_persona

_STYLE_OBS_RE = re.compile(
    r"(generic_reminder|own_history_cited|cooldown_plus_size_cap):\s*(\d+)\s*/\s*(\d+)"
)


def parse_timestamp_fields(timestamp_ist: str) -> tuple[str, str, str, int]:
    """Return `(date_str, weekday_name, hhmm, hour_ist)` from an ISO timestamp."""
    raw = (timestamp_ist or "").strip()
    dt = datetime.fromisoformat(raw)
    return dt.date().isoformat(), dt.strftime("%A"), dt.strftime("%H:%M"), dt.hour


def extract_risk_features(
    order: OrderRequest,
    persona: TraderPersona | None = None,
) -> RiskFeatures:
    """Compute zero-leakage deterministic behavioral risk indicators for an `OrderRequest`."""
    p = persona or get_persona(order.persona_id)
    date_str, weekday, time_ist, hour_ist = parse_timestamp_fields(order.timestamp_ist)

    size_mult = round(order.proposed_size / p.baseline_size, 2)
    is_oversized = size_mult > 1.2
    is_heavy_oversized = size_mult >= 2.0

    # Stop removal lets losing trades bleed roughly 2.2x-3.0x unit R risk
    potential_r_loss = round(
        size_mult * order.stop_r_dist * (2.2 if not order.stop_present else 1.0), 2
    )
    projected_daily = round(order.daily_pnl_R_so_far - potential_r_loss, 2)

    is_daily_limit_breached = order.daily_pnl_R_so_far <= p.daily_loss_limit_r
    is_near_daily_limit = order.daily_pnl_R_so_far <= -2.0
    is_recent_loss = order.last_trade_outcome_R is not None and order.last_trade_outcome_R <= -0.5
    is_revenge_window = (
        order.minutes_since_last_trade is not None
        and order.minutes_since_last_trade <= 15
        and is_recent_loss
    )
    is_thursday_expiry = weekday == "Thursday" and order.symbol == "BANKNIFTY"
    is_thursday_afternoon = is_thursday_expiry and hour_ist >= 13
    is_friday_late = weekday == "Friday" and order.symbol == "SOLUSDT" and hour_ist >= 21
    is_euphoria_streak = order.consecutive_wins >= 3
    is_morning_chop_window = order.symbol == "BANKNIFTY" and ("09:15" <= time_ist <= "11:15")

    patterns: list[str] = []
    if is_daily_limit_breached:
        patterns.append("DAILY_LIMIT_BREACH")
    if is_revenge_window:
        patterns.append("REVENGE_REENTRY")
    if is_oversized and (is_recent_loss or order.losses_today_so_far > 0 or is_heavy_oversized):
        patterns.append("SIZE_ESCALATION")
    if not order.stop_present:
        patterns.append("STOP_REMOVAL")
    if is_thursday_afternoon and (order.losses_today_so_far > 0 or is_oversized or order.trades_today_so_far >= 2):
        patterns.append("EXPIRY_OVERTRADING")
    if is_friday_late and (is_oversized or not order.stop_present or order.daily_pnl_R_so_far < 0):
        patterns.append("FRIDAY_LATE_OVERLEVERAGE")
    if is_euphoria_streak and is_oversized:
        patterns.append("EUPHORIA_OVERSIZING")
    if is_morning_chop_window and (order.trades_today_so_far >= 2 or (order.trades_today_so_far >= 1 and is_recent_loss)):
        patterns.append("MORNING_CHOP_OVERTRADING")

    return RiskFeatures(
        persona_id=p.persona_id,
        symbol=order.symbol,
        date=date_str,
        weekday=weekday,
        time_ist=time_ist,
        hour_ist=hour_ist,
        baseline_size=p.baseline_size,
        proposed_size=order.proposed_size,
        size_multiplier=size_mult,
        is_oversized=is_oversized,
        is_heavy_oversized=is_heavy_oversized,
        stop_present=order.stop_present,
        estimated_trade_risk_R=potential_r_loss,
        projected_daily_pnl_if_stopped_R=projected_daily,
        is_daily_limit_breached=is_daily_limit_breached,
        is_near_daily_limit=is_near_daily_limit,
        is_revenge_window=is_revenge_window,
        is_recent_loss=is_recent_loss,
        is_thursday_expiry=is_thursday_expiry,
        is_thursday_afternoon=is_thursday_afternoon,
        is_friday_late=is_friday_late,
        is_euphoria_streak=is_euphoria_streak,
        is_morning_chop_window=is_morning_chop_window,
        suspected_patterns=patterns,
    )


def _detect_style_and_outcome(mem: dict[str, Any]) -> tuple[CoachingStyle | None, bool | None]:
    tags_lower = {str(t).lower() for t in (mem.get("tags") or [])}
    text = str(mem.get("text") or "")

    found_style: CoachingStyle | None = None
    for style in COACHING_STYLES:
        if f"style:{style}" in tags_lower or f"style={style}" in text or style in text:
            found_style = style
            break
    if found_style is None:
        return None, None

    complied: bool | None = None
    if "complied:true" in tags_lower or "COMPLIED" in text or "complied with" in text.lower():
        complied = True
    elif "complied:false" in tags_lower or "IGNORED" in text or "ignored" in text.lower():
        complied = False
    return found_style, complied


def select_coaching_style(
    intervention_memories: list[dict[str, Any]],
    *,
    reflection_text: str = "",
) -> tuple[CoachingStyle, list[StyleComplianceStat], str]:
    """Explore/exploit selector choosing the coaching style with highest compliance.

    Rule:
      - If `< 6` total interventions exist: rotate evenly across `COACHING_STYLES` (explore).
      - Once `>= 6` interventions exist: pick highest empirical compliance rate (exploit).
    """
    counts: dict[CoachingStyle, dict[str, int]] = {
        s: {"shown": 0, "complied": 0} for s in COACHING_STYLES
    }

    # Hindsight Cloud splits one intervention document into multiple extracted world facts
    # sharing the same `document_id`, plus consolidated `observation` summaries (`document_id=None`).
    # Prefer raw document-backed items when present and deduplicate 1:1 by `document_id`.
    raw_doc_items = [m for m in intervention_memories if m.get("document_id")]
    candidate_items = raw_doc_items if raw_doc_items else [
        m
        for m in intervention_memories
        if m.get("fact_type") != "observation" and m.get("type") != "observation"
    ]

    dedup_events: dict[str, tuple[CoachingStyle, bool]] = {}
    for idx, mem in enumerate(candidate_items):
        style, complied = _detect_style_and_outcome(mem)
        if style is None or complied is None:
            continue
        doc_key = str(mem.get("document_id") or "")
        if not doc_key:
            occurred = str(mem.get("occurred_start") or mem.get("date") or idx)[:16]
            doc_key = f"{occurred}:{style}"
        dedup_events[doc_key] = (style, complied)

    for style, complied in dedup_events.values():
        counts[style]["shown"] += 1
        if complied:
            counts[style]["complied"] += 1

    total_interventions = sum(v["shown"] for v in counts.values())

    # If list_memories returned only observations or summarized strings, check reflection hint
    if total_interventions == 0 and reflection_text:
        for style_str, comp_str, shown_str in _STYLE_OBS_RE.findall(reflection_text):
            if style_str in counts:
                counts[style_str]["complied"] = int(comp_str)  # type: ignore[index]
                counts[style_str]["shown"] = int(shown_str)  # type: ignore[index]
        total_interventions = sum(v["shown"] for v in counts.values())

    stats: list[StyleComplianceStat] = []
    for style in COACHING_STYLES:
        shown = counts[style]["shown"]
        comp = counts[style]["complied"]
        rate = round(comp / shown, 3) if shown > 0 else 0.0
        stats.append(
            StyleComplianceStat(style=style, shown=shown, complied=comp, compliance_rate=rate)
        )

    if total_interventions < 6:
        explore_style = COACHING_STYLES[total_interventions % len(COACHING_STYLES)]
        return (
            explore_style,
            stats,
            f"explore ({total_interventions}/6 interventions logged; testing {explore_style})",
        )

    preference_order = {
        "own_history_cited": 3,
        "cooldown_plus_size_cap": 2,
        "generic_reminder": 1,
    }
    eligible = [s for s in stats if s.shown > 0]
    best = max(
        eligible,
        key=lambda s: (s.compliance_rate, s.shown, preference_order.get(s.style, 0)),
    )
    return (
        best.style,
        stats,
        f"exploit ({best.complied}/{best.shown} = {best.compliance_rate:.0%} compliance on {best.style})",
    )
