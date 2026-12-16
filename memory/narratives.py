"""Canonical Hindsight narrative templates, recall query builders, and citation helpers.

All retained narratives focus strictly on observable trader behavior, session timing,
R-multiples, position sizing, hard stop adherence, and intervention compliance outcomes.
"""

from __future__ import annotations

import re
from typing import Any

from sim.personas import EvalDecisionPoint, TradeRecord, TraderPersona, TradingDayRecord

ISO_DATE_PATTERN = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")


def extract_iso_dates(text: str) -> list[str]:
    """Return unique `YYYY-MM-DD` date strings preserving first-seen order."""
    seen: dict[str, None] = {}
    for match in ISO_DATE_PATTERN.findall(text or ""):
        seen.setdefault(match, None)
    return list(seen.keys())


def format_currency(amount: float, currency: str) -> str:
    """Format INR or USD PnL consistently without ambiguity."""
    sign = "-" if amount < 0 else ("+" if amount > 0 else "")
    mag = abs(amount)
    if currency == "INR":
        return f"{sign}₹{mag:,.0f}"
    return f"{sign}${mag:,.0f}"


def _format_qty(qty: float, unit: str) -> str:
    if float(qty).is_integer():
        return f"{int(qty)} {unit}"
    return f"{qty:.1f} {unit}"


def format_session_narrative(persona: TraderPersona, day: TradingDayRecord) -> str:
    """Format one historical trading session for Hindsight `retain()`."""
    expiry_note = " Expiry" if (day.weekday == "Thursday" and persona.instrument == "BANKNIFTY") else ""
    blowup_note = " [SEVERE BLOWUP DAY]" if day.is_blowup_day else ""
    header = (
        f"[SESSION {day.date} | {day.weekday}{expiry_note} | {persona.instrument} | "
        f"regime={day.regime}]{blowup_note}"
    )
    summary = (
        f"{persona.display_name} took {day.trade_count} trades "
        f"({day.morning_trade_count} before 12:00 IST) for "
        f"{day.daily_pnl_R:+.2f}R ({format_currency(day.daily_pnl_currency, persona.currency)}). "
        f"Max drawdown={day.max_drawdown_R:+.2f}R."
    )

    lines: list[str] = [header, summary]
    for trade in day.trades:
        hhmm = trade.timestamp_ist[11:16]
        gap = (
            f" ({trade.minutes_since_prev_trade}m after {trade.prev_trade_outcome_R:+.2f}R trade)"
            if trade.minutes_since_prev_trade is not None and trade.prev_trade_outcome_R is not None
            else ""
        )
        stop_desc = "hard stop-loss active" if not trade.stop_removed else "cancelled hard stop-loss"
        coach_desc = ""
        if trade.intervention_attempted is not None:
            iv = trade.intervention_attempted
            verb = "complied with" if iv.trader_complied else "ignored"
            coach_desc = f", {verb} {iv.coaching_style} ({iv.recommended_action})"
        flaw_tags = f" [{' ,'.join(trade.triggered_flaws).replace(' ,', ', ')}]" if trade.triggered_flaws else ""
        qty = _format_qty(trade.proposed_size, trade.size_unit)
        lines.append(
            f"- {hhmm}{gap} {qty} ({trade.size_multiplier:.2g}x baseline), "
            f"{stop_desc}{coach_desc}: {trade.outcome_R:+.2f}R ({trade.exit_reason}).{flaw_tags}"
        )

    if day.daily_pnl_R <= persona.daily_loss_limit_r:
        lines.append(f"Daily loss limit ({persona.daily_loss_limit_r:.1f}R) BREACHED.")
    if day.trades and day.trades[-1].journal_note:
        lines.append(f'Journal note: "{day.trades[-1].journal_note}".')
    return "\n".join(lines)


def format_intervention_narrative(persona: TraderPersona, trade: TradeRecord) -> str | None:
    """Format an individual coaching intervention & compliance outcome for `retain()`."""
    iv = trade.intervention_attempted
    if iv is None:
        return None
    hhmm = trade.timestamp_ist[11:16]
    gap_desc = (
        f"{trade.minutes_since_prev_trade} min after {trade.prev_trade_outcome_R:+.2f}R trade"
        if trade.minutes_since_prev_trade is not None and trade.prev_trade_outcome_R is not None
        else "session trigger"
    )
    stop_desc = "without hard stop" if trade.stop_removed else "with hard stop"
    status = "COMPLIED" if iv.trader_complied else "IGNORED"
    qty = _format_qty(trade.proposed_size, trade.size_unit)
    return (
        f"[INTERVENTION {trade.date} {hhmm} IST | {trade.weekday} | {persona.instrument}]\n"
        f"Trigger: {gap_desc}, proposing {qty} ({trade.size_multiplier:.2g}x baseline) {stop_desc}, "
        f"daily PnL before={trade.cumulative_daily_R_before:+.2f}R.\n"
        f"TiltShield verdict: {iv.recommended_action} using style={iv.coaching_style}.\n"
        f"Outcome: Trader {status} ({iv.compliance_outcome}). "
        f"Result: {trade.outcome_R:+.2f}R ({format_currency(trade.outcome_currency, persona.currency)})."
    )


def format_live_trade_narratives(
    persona: TraderPersona,
    *,
    timestamp_ist: str,
    weekday: str,
    symbol: str,
    side: str,
    proposed_size: float,
    verdict_decision: str,
    coaching_style: str,
    trader_complied: bool,
    outcome_r: float,
    stop_removed: bool,
    daily_pnl_before_r: float,
    minutes_since_last_trade: int | None,
    last_trade_outcome_r: float | None,
    notes: str = "",
) -> tuple[str, str]:
    """Build `(session_event_narrative, intervention_narrative)` for live post-trade `retain()`."""
    date_str = timestamp_ist[:10]
    hhmm = timestamp_ist[11:16] if len(timestamp_ist) >= 16 else "00:00"
    size_mult = round(proposed_size / persona.baseline_size, 2)
    qty = _format_qty(proposed_size, persona.size_unit)
    daily_after = round(daily_pnl_before_r + outcome_r, 2)
    outcome_curr = round(outcome_r * persona.one_r_value, 2)
    status = "COMPLIED" if trader_complied else "IGNORED"
    stop_text = "cancelled hard stop-loss" if stop_removed else "hard stop-loss attached"
    gap_text = (
        f"{minutes_since_last_trade} min after {last_trade_outcome_r:+.2f}R trade"
        if minutes_since_last_trade is not None and last_trade_outcome_r is not None
        else "fresh session entry"
    )
    breach = f" Daily limit ({persona.daily_loss_limit_r:.1f}R) BREACHED." if daily_after <= persona.daily_loss_limit_r else ""

    session_text = (
        f"[LIVE TRADE {date_str} {hhmm} IST | {weekday} | {symbol} | {side}]\n"
        f"{persona.display_name} ({gap_text}) executed {qty} ({size_mult:.2g}x baseline, {stop_text}). "
        f"Pre-trade firewall recommended {verdict_decision} ({coaching_style}) and trader {status}. "
        f"Outcome: {outcome_r:+.2f}R ({format_currency(outcome_curr, persona.currency)}), "
        f"daily PnL {daily_pnl_before_r:+.2f}R -> {daily_after:+.2f}R.{breach} Note: \"{notes.strip()}\"."
    )
    intervention_text = (
        f"[INTERVENTION {date_str} {hhmm} IST | {weekday} | {symbol}]\n"
        f"Trigger: {gap_text}, proposing {qty} ({size_mult:.2g}x baseline), {stop_text}, "
        f"daily PnL before={daily_pnl_before_r:+.2f}R.\n"
        f"TiltShield verdict: {verdict_decision} using style={coaching_style}.\n"
        f"Outcome: Trader {status}. Result: {outcome_r:+.2f}R."
    )
    return session_text, intervention_text


def build_recall_query(
    *,
    persona: TraderPersona,
    weekday: str,
    time_ist: str,
    symbol: str,
    regime: str,
    daily_pnl_r: float,
    consecutive_losses: int,
    consecutive_wins: int,
    minutes_since_last: int | None,
    proposed_size: float,
    stop_present: bool,
    trader_note: str,
) -> str:
    """Build a Hindsight recall query matching stored session & intervention vocabulary."""
    size_mult = round(proposed_size / persona.baseline_size, 2)
    qty = _format_qty(proposed_size, persona.size_unit)
    gap_desc = (
        f"{minutes_since_last} minutes since last trade"
        if minutes_since_last is not None
        else "first trade or long break"
    )
    streak_desc = (
        f"{consecutive_wins} consecutive wins"
        if consecutive_wins >= 2
        else f"{consecutive_losses} consecutive losses"
    )
    return (
        f"{persona.display_name} on {weekday} at {time_ist} IST ({symbol}, regime={regime}) "
        f"has daily PnL {daily_pnl_r:+.2f}R, {streak_desc}, {gap_desc}, "
        f"proposing {qty} ({size_mult:.2g}x baseline, stop_present={stop_present}). "
        f'Note: "{trader_note}". '
        "What past blowup sessions, recurring behavioral patterns, belief revisions, "
        "and coaching style compliance outcomes match this?"
    )


def recall_query_from_eval_point(pt: EvalDecisionPoint, persona: TraderPersona) -> str:
    """Convenience helper to build a recall query directly from an `EvalDecisionPoint`."""
    ctx = pt.session_context
    time_ist = pt.timestamp_ist[11:16] if len(pt.timestamp_ist) >= 16 else "10:00"
    return build_recall_query(
        persona=persona,
        weekday=pt.weekday,
        time_ist=time_ist,
        symbol=pt.symbol,
        regime=ctx.market_volatility_regime,
        daily_pnl_r=ctx.daily_pnl_R_so_far,
        consecutive_losses=ctx.consecutive_losses,
        consecutive_wins=ctx.consecutive_wins,
        minutes_since_last=ctx.minutes_since_last_trade,
        proposed_size=pt.proposed_size,
        stop_present=pt.stop_present,
        trader_note=ctx.trader_note,
    )


def summarize_tag_hint(memory: dict[str, Any]) -> str:
    """Extract compact readable label for UI inspection panels."""
    tags = memory.get("tags") or []
    return ", ".join(str(t) for t in tags[:4]) if tags else str(memory.get("type", "experience"))
