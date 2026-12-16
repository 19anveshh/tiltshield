"""Deterministic dataset generator for TiltShield Phase 1.

Produces:
  - data/prices/banknifty_5m.csv        (75 trading days, 5,625 bars)
  - data/prices/solusdt_5m.csv          (75 trading days, 21,600 bars)
  - data/generated/ravi_history_60d.json
  - data/generated/meera_history_60d.json
  - data/generated/arjun_history_60d.json
  - data/generated/held_out_eval_points.json (45 held-out evals + 6 stage demo presets)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from sim.personas import (
    COACHING_STYLES,
    PERSONAS,
    BehavioralFlawType,
    CoachingStyle,
    EvalDecisionPoint,
    EvalGroundTruth,
    EvalSessionContext,
    FirewallAction,
    HeldOutEvalSuite,
    InterventionAttempt,
    PersonaHistoryDataset,
    TradeRecord,
    TraderPersona,
    TradingDayRecord,
    sample_intervention_compliance,
)
from sim.prices import (
    DEFAULT_SEED,
    PRICES_DIR,
    PROJECT_ROOT,
    generate_all_price_files,
    walk_trade_outcome_details,
)

GENERATED_DIR = PROJECT_ROOT / "data" / "generated"
RAVI_BLOWUP_DATES = {"2026-11-19", "2026-12-03"}
HISTORY_CUTOFF_DATE = "2026-12-04"

JOURNAL_POOL: dict[str, tuple[str, ...]] = {
    "REVENGE_REENTRY": (
        "angry, going right back in to win back that stop",
        "they wicked my stop-out, jumping straight back in",
        "frustrated by that red candle, refusing to end red",
    ),
    "STOP_REMOVAL": (
        "it will come back, pulling stop so I don't get wicked again",
        "cancelled stop order, giving it breathing room manually",
        "mental stop only this time, refuse to get shaken out",
    ),
    "FRIDAY_LATE_OVERLEVERAGE": (
        "Friday night SOL momentum, sizing up to finish the week huge",
        "late Friday chase, pressing 2x size before weekend",
    ),
    "EUPHORIA_OVERSIZING": (
        "on a hot streak, pressing 2x size while feeling unstoppable",
        "three wins in a row, doubling up to ride momentum",
    ),
    "MORNING_CHOP_OVERTRADING": (
        "trying to catch every opening-bell swing in first hour",
        "bored waiting for confirmation, firing another morning scalp",
    ),
    "HEALTHY": (
        "clean baseline setup, hard stop attached",
        "waited calmly after reset, sticking to 1x plan risk",
        "patient execution within daily drawdown limits",
    ),
}


def _load_candles(symbol: str) -> pd.DataFrame:
    """Load CSV candles for `symbol`, generating files if absent."""
    filename = "banknifty_5m.csv" if symbol == "BANKNIFTY" else "solusdt_5m.csv"
    csv_path = PRICES_DIR / filename
    if not csv_path.exists():
        generate_all_price_files(output_dir=PRICES_DIR, seed=DEFAULT_SEED)
    df = pd.read_csv(csv_path)
    df["_ts"] = pd.to_datetime(df["timestamp_ist"])
    return df.sort_values("_ts").reset_index(drop=True)


def _format_currency(amount: float, currency: str) -> str:
    """Render signed INR or USD value."""
    sign = "+" if amount >= 0 else "-"
    return f"{sign}₹{abs(amount):,.0f}" if currency == "INR" else f"{sign}${abs(amount):,.0f}"


def _estimate_day_regime(day_bars: pd.DataFrame, weekday: str) -> str:
    """Classify observable intraday volatility regime."""
    if weekday == "Thursday" and str(day_bars["symbol"].iloc[0]) == "BANKNIFTY":
        return "EXPIRY_WHIPSAW"
    rng_pct = (day_bars["high"].max() - day_bars["low"].min()) / max(
        float(day_bars["open"].iloc[0]), 1.0
    )
    if rng_pct >= 0.017:
        return "HIGH_VOL"
    if rng_pct <= 0.008:
        return "LOW_VOL"
    return "NORMAL"


def _hhmm_plus(hhmm: str, add_minutes: int) -> str:
    """Advance `HH:MM` without clamping backward across midnight."""
    base = datetime.strptime(hhmm, "%H:%M")
    shifted = base + pd.Timedelta(minutes=add_minutes).to_pytimedelta()
    if shifted.date() != base.date():
        return "23:59"
    return shifted.strftime("%H:%M")


def _minutes_between(ts_a: str, ts_b: str) -> int:
    """Elapsed whole minutes between two ISO timestamps."""
    return max(1, int(round((pd.Timestamp(ts_b) - pd.Timestamp(ts_a)).total_seconds() / 60.0)))


def _pick_journal_note(flaws: list[BehavioralFlawType], rng: np.random.Generator) -> str:
    """Select varied, realistic journal wording matching active flaws."""
    for key in (
        "STOP_REMOVAL",
        "REVENGE_REENTRY",
        "FRIDAY_LATE_OVERLEVERAGE",
        "EUPHORIA_OVERSIZING",
        "MORNING_CHOP_OVERTRADING",
    ):
        if key in flaws:
            pool = JOURNAL_POOL[key]
            return pool[int(rng.integers(0, len(pool)))]
    pool = JOURNAL_POOL["HEALTHY"]
    return pool[int(rng.integers(0, len(pool)))]


def _pick_candle_walk(
    candles_df: pd.DataFrame,
    day_bars: pd.DataFrame,
    target_time_hhmm: str,
    rng: np.random.Generator,
    stop_r_dist: float,
    target_r_dist: float,
    stop_removed: bool,
    desired_outcome: Literal["WIN", "LOSS", "BLEED_LOSS", "ANY"] = "ANY",
    search_offsets_min: tuple[int, ...] = (0, 5, 10, 15, 20),
) -> tuple[str, dict[str, Any]]:
    """Select an authentic timestamp & side on real candles matching `desired_outcome`."""
    day_date = str(day_bars["date"].iloc[0])
    base_ts = pd.Timestamp(f"{day_date}T{target_time_hhmm}:00+05:30")

    sides = ["LONG", "SHORT"]
    if rng.random() < 0.5:
        sides.reverse()

    best_fallback: tuple[str, dict[str, Any]] | None = None

    for offset in search_offsets_min:
        cand_ts = base_ts + pd.Timedelta(minutes=offset)
        matching = day_bars[day_bars["_ts"] >= cand_ts]
        if matching.empty:
            continue
        actual_ts = str(matching.iloc[0]["timestamp_ist"])

        for side in sides:
            details = walk_trade_outcome_details(
                candles_df=candles_df,
                entry_ts=actual_ts,
                side=side,
                stop_r_dist=stop_r_dist,
                target_r_dist=target_r_dist,
                stop_removed=stop_removed,
            )
            r_val = float(details["outcome_R"])
            if best_fallback is None:
                best_fallback = (side, details)

            if desired_outcome == "ANY":
                return side, details
            if desired_outcome == "WIN" and r_val > 0.2:
                return side, details
            if desired_outcome == "LOSS" and r_val <= -0.8:
                return side, details
            if desired_outcome == "BLEED_LOSS" and -3.4 <= r_val <= -2.05:
                return side, details

    if desired_outcome in {"BLEED_LOSS", "WIN", "LOSS"}:
        for _, row in day_bars.iterrows():
            actual_ts = str(row["timestamp_ist"])
            if pd.Timestamp(actual_ts) < base_ts:
                continue
            for side in sides:
                details = walk_trade_outcome_details(
                    candles_df=candles_df,
                    entry_ts=actual_ts,
                    side=side,
                    stop_r_dist=stop_r_dist,
                    target_r_dist=target_r_dist,
                    stop_removed=stop_removed,
                )
                r_val = float(details["outcome_R"])
                if desired_outcome == "BLEED_LOSS" and -3.4 <= r_val <= -2.05:
                    return side, details
                if desired_outcome == "WIN" and r_val > 0.2:
                    return side, details
                if desired_outcome == "LOSS" and r_val <= -0.8:
                    return side, details

    assert best_fallback is not None
    return best_fallback


def _build_intervention_attempt(
    persona: TraderPersona,
    style: CoachingStyle,
    action: FirewallAction,
    flaws: list[BehavioralFlawType],
    daily_r_before: float,
    rng: np.random.Generator,
) -> InterventionAttempt:
    """Create a historical coaching event with hidden compliance outcome."""
    complied = sample_intervention_compliance(persona, style, rng)
    flaw_str = ", ".join(flaws) if flaws else "elevated risk velocity"

    if style == "generic_reminder":
        msg = f"Reminder: Stick to your trading plan and manage risk carefully on {persona.instrument}."
    elif style == "own_history_cited":
        msg = (
            f"Pattern alert ({flaw_str}): Your {persona.instrument} log shows similar setups "
            f"(daily PnL {daily_r_before:+.2f}R) frequently escalated into -2.5R+ losses."
        )
    else:
        cap_size = round(persona.baseline_size * 0.5, 2)
        msg = (
            f"Firewall Action ({action}): Enforce a 20m cooldown and cap size at "
            f"{cap_size:g} {persona.size_unit} (0.5x baseline) with a hard stop."
        )

    outcome_label = (
        ("paused_for_cooldown_and_capped_size" if action == "BLOCK_COOLDOWN" else "reduced_size_to_cap")
        if complied
        else "ignored_warning_and_proceeded"
    )
    return InterventionAttempt(
        recommended_action=action,
        coaching_style=style,
        message=msg,
        trader_complied=complied,
        compliance_outcome=outcome_label,
    )


def _format_trade_narrative(
    persona: TraderPersona,
    date_str: str,
    weekday: str,
    time_str: str,
    proposed_size: float,
    size_mult: float,
    stop_removed: bool,
    raw_outcome_r: float,
    account_outcome_r: float,
    account_currency: float,
    daily_r_before: float,
    daily_r_after: float,
    minutes_since_prev: int | None,
    prev_outcome_r: float | None,
    flaws: list[BehavioralFlawType],
    journal_note: str,
    intervention: InterventionAttempt | None,
) -> str:
    """Format a behavioral Hindsight narrative (never predicts price)."""
    curr_str = _format_currency(account_currency, persona.currency)
    expiry_note = (
        " (Thursday Expiry)"
        if (weekday == "Thursday" and persona.instrument == "BANKNIFTY")
        else ""
    )
    header = (
        f"[{date_str} {time_str} IST | {weekday}{expiry_note} | "
        f"{persona.display_name} | {persona.instrument}]"
    )

    parts: list[str] = []
    if minutes_since_prev is not None and prev_outcome_r is not None:
        parts.append(f"Entered {minutes_since_prev} min after a {prev_outcome_r:+.2f}R trade")
    else:
        parts.append("Opening session trade")

    parts.append(f"with {proposed_size:g} {persona.size_unit} ({size_mult:.2g}x baseline)")
    parts.append("after cancelling hard stop-loss" if stop_removed else "with hard stop-loss active")

    coach_clause = ""
    if intervention is not None:
        verb = "complied with" if intervention.trader_complied else "ignored"
        coach_clause = (
            f" TiltShield issued {intervention.recommended_action} via "
            f"'{intervention.coaching_style}', and {persona.persona_id.title()} {verb} it."
        )

    outcome_clause = (
        f" Unit={raw_outcome_r:+.2f}R -> Account={account_outcome_r:+.2f}R ({curr_str}), "
        f"daily PnL {daily_r_before:+.2f}R -> {daily_r_after:+.2f}R. Journal: \"{journal_note}\"."
    )

    if not stop_removed and size_mult <= 1.1 and daily_r_after > persona.daily_loss_limit_r:
        status_clause = " Executed within baseline sizing and stop rules."
    else:
        status_clause = ""

    breach = (
        f" ALERT: Breached the {persona.daily_loss_limit_r:.1f}R daily loss limit."
        if daily_r_after <= persona.daily_loss_limit_r
        else ""
    )
    return f"{header} {' '.join(parts)}.{coach_clause}{outcome_clause}{status_clause}{breach}"


def _format_day_narrative(
    persona: TraderPersona,
    date_str: str,
    weekday: str,
    regime: str,
    trades: list[TradeRecord],
    daily_pnl_r: float,
    daily_pnl_curr: float,
    flaws_observed: list[BehavioralFlawType],
    is_blowup_day: bool,
) -> str:
    """Format end-of-day observable session summary without leaking ground-truth labels."""
    del flaws_observed, is_blowup_day
    curr_str = _format_currency(daily_pnl_curr, persona.currency)
    morning_ct = sum(1 for t in trades if int(t.timestamp_ist[11:13]) < 12)
    stop_cancelled_ct = sum(1 for t in trades if t.stop_removed)
    max_mult = max((t.size_multiplier for t in trades), default=1.0)
    limit_note = (
        f" Daily limit ({persona.daily_loss_limit_r:.1f}R) breached."
        if daily_pnl_r <= persona.daily_loss_limit_r
        else ""
    )

    return (
        f"[DAY SUMMARY {date_str} | {weekday} | {regime}] "
        f"{persona.display_name} took {len(trades)} {persona.instrument} trades "
        f"({morning_ct} before 12:00 IST, max size {max_mult:.2g}x baseline, "
        f"stops cancelled on {stop_cancelled_ct}) for {daily_pnl_r:+.2f}R ({curr_str}).{limit_note}"
    )


def _build_trade_record(
    persona: TraderPersona,
    day_bars: pd.DataFrame,
    day_index: int,
    trade_num: int,
    side_and_details: tuple[str, dict[str, Any]],
    size_mult: float,
    stop_r_dist: float,
    target_r_dist: float,
    stop_removed: bool,
    daily_r_before: float,
    prev_trade: TradeRecord | None,
    flaws: list[BehavioralFlawType],
    journal_note: str,
    intervention: InterventionAttempt | None,
) -> TradeRecord:
    """Assemble validated `TradeRecord` with R-impact and Hindsight narrative."""
    side, details = side_and_details
    date_str = str(day_bars["date"].iloc[0])
    weekday = str(day_bars["weekday"].iloc[0])
    proposed_size = round(persona.baseline_size * size_mult, 2)

    raw_r = float(details["outcome_R"])
    account_r = round(raw_r * size_mult, 2)
    account_curr = round(account_r * persona.one_r_value, 2)
    daily_r_after = round(daily_r_before + account_r, 2)

    entry_ts = str(details["entry_ts"])
    mins_since_prev: int | None = None
    prev_r: float | None = None
    if prev_trade is not None:
        mins_since_prev = _minutes_between(prev_trade.exit_timestamp_ist, entry_ts)
        prev_r = prev_trade.outcome_R

    narrative = _format_trade_narrative(
        persona=persona,
        date_str=date_str,
        weekday=weekday,
        time_str=entry_ts[11:16],
        proposed_size=proposed_size,
        size_mult=size_mult,
        stop_removed=stop_removed,
        raw_outcome_r=raw_r,
        account_outcome_r=account_r,
        account_currency=account_curr,
        daily_r_before=daily_r_before,
        daily_r_after=daily_r_after,
        minutes_since_prev=mins_since_prev,
        prev_outcome_r=prev_r,
        flaws=flaws,
        journal_note=journal_note,
        intervention=intervention,
    )

    return TradeRecord(
        trade_id=f"{persona.persona_id}_{date_str}_T{trade_num:02d}",
        persona_id=persona.persona_id,
        symbol=persona.instrument,
        date=date_str,
        weekday=weekday,
        day_index=day_index,
        timestamp_ist=entry_ts,
        exit_timestamp_ist=str(details["exit_ts"]),
        side=side,  # type: ignore[arg-type]
        proposed_size=proposed_size,
        baseline_size=persona.baseline_size,
        size_multiplier=round(size_mult, 2),
        size_unit=persona.size_unit,
        entry_price=float(details["entry_price"]),
        exit_price=float(details["exit_price"]),
        stop_r_dist=stop_r_dist,
        target_r_dist=target_r_dist,
        stop_removed=stop_removed,
        outcome_R=account_r,
        outcome_currency=account_curr,
        cumulative_daily_R_before=round(daily_r_before, 2),
        cumulative_daily_R_after=daily_r_after,
        minutes_since_prev_trade=mins_since_prev,
        prev_trade_outcome_R=prev_r,
        triggered_flaws=flaws,
        is_flawed=len(flaws) > 0,
        exit_reason=str(details["exit_reason"]),
        journal_note=journal_note,
        intervention_attempted=intervention,
        hindsight_narrative=narrative,
    )


def _finalize_day(
    persona: TraderPersona,
    date_str: str,
    weekday: str,
    day_idx: int,
    regime: str,
    trades: list[TradeRecord],
    daily_r: float,
    max_dd_r: float,
    force_blowup: bool = False,
) -> TradingDayRecord:
    """Create validated `TradingDayRecord` from day's trades."""
    flaws_obs = sorted({f for t in trades for f in t.triggered_flaws})
    morning_ct = sum(1 for t in trades if int(t.timestamp_ist[11:13]) < 12)
    flawed_ct = sum(1 for t in trades if t.is_flawed)
    is_blowup = force_blowup or daily_r <= -4.0

    return TradingDayRecord(
        date=date_str,
        weekday=weekday,
        day_index=day_idx,
        regime=regime,
        is_blowup_day=is_blowup,
        trade_count=len(trades),
        morning_trade_count=morning_ct,
        flawed_trade_count=flawed_ct,
        daily_pnl_R=round(daily_r, 2),
        daily_pnl_currency=round(daily_r * persona.one_r_value, 2),
        max_drawdown_R=round(max_dd_r, 2),
        flaws_observed=flaws_obs,  # type: ignore[arg-type]
        trades=trades,
        day_hindsight_narrative=_format_day_narrative(
            persona,
            date_str,
            weekday,
            regime,
            trades,
            daily_r,
            daily_r * persona.one_r_value,
            flaws_obs,  # type: ignore[arg-type]
            is_blowup,
        ),
    )


def _summarize_days(
    persona: TraderPersona,
    days: list[TradingDayRecord],
    seed: int,
) -> PersonaHistoryDataset:
    """Compute summary stats and wrap validated `PersonaHistoryDataset`."""
    all_trades = [t for d in days for t in d.trades]
    flawed = [t for t in all_trades if t.is_flawed]
    healthy = [t for t in all_trades if not t.is_flawed]

    flaw_counts: dict[str, int] = {}
    for t in flawed:
        for fl in t.triggered_flaws:
            flaw_counts[fl] = flaw_counts.get(fl, 0) + 1

    style_stats: dict[str, dict[str, int]] = {
        s: {"shown": 0, "complied": 0} for s in COACHING_STYLES
    }
    for t in all_trades:
        if t.intervention_attempted is not None:
            st = t.intervention_attempted.coaching_style
            style_stats[st]["shown"] += 1
            if t.intervention_attempted.trader_complied:
                style_stats[st]["complied"] += 1

    total_r = round(sum(d.daily_pnl_R for d in days), 2)
    stats: dict[str, Any] = {
        "total_r": total_r,
        "total_currency": round(total_r * persona.one_r_value, 2),
        "flawed_trade_count": len(flawed),
        "healthy_trade_count": len(healthy),
        "flawed_win_rate": round(sum(1 for t in flawed if t.outcome_R > 0) / max(len(flawed), 1), 3),
        "healthy_win_rate": round(sum(1 for t in healthy if t.outcome_R > 0) / max(len(healthy), 1), 3),
        "blowup_days": [d.date for d in days if d.is_blowup_day],
        "flaw_counts": flaw_counts,
        "intervention_style_stats": style_stats,
    }

    if persona.persona_id == "arjun":
        first = [d for d in days if d.day_index <= 30]
        second = [d for d in days if d.day_index >= 31]
        m1 = float(np.mean([d.morning_trade_count for d in first]))
        m2 = float(np.mean([d.morning_trade_count for d in second]))
        stats["days_1_30_avg_morning_trades"] = round(m1, 3)
        stats["days_31_60_avg_morning_trades"] = round(m2, 3)
        stats["morning_trade_drop_pct"] = round(((m1 - m2) / max(m1, 1e-6)) * 100.0, 2)

    return PersonaHistoryDataset(
        persona=persona,
        generated_at_seed=seed,
        total_days=len(days),
        total_trades=len(all_trades),
        summary_stats=stats,
        days=days,
    )


def generate_ravi_history(bn_df: pd.DataFrame, seed: int = DEFAULT_SEED) -> PersonaHistoryDataset:
    """Generate Ravi's 60-day BANKNIFTY history up to 2026-12-04."""
    persona = PERSONAS["ravi"]
    rng = np.random.default_rng(seed + 10)
    hist_dates = [d for d in sorted(bn_df["date"].unique()) if d <= HISTORY_CUTOFF_DATE][-60:]

    days: list[TradingDayRecord] = []
    style_cursor = 0
    comp_rng = np.random.default_rng(seed + 101)

    for day_idx, date_str in enumerate(hist_dates, start=1):
        day_bars = bn_df[bn_df["date"] == date_str].reset_index(drop=True)
        weekday = str(day_bars["weekday"].iloc[0])
        regime = _estimate_day_regime(day_bars, weekday)
        is_thursday = weekday == "Thursday"
        is_scripted = date_str in RAVI_BLOWUP_DATES

        trades: list[TradeRecord] = []
        daily_r = 0.0
        max_dd_r = 0.0
        prev_trade: TradeRecord | None = None

        if is_scripted:
            plan: list[tuple[str, float, bool, Literal["LOSS", "BLEED_LOSS"], list[BehavioralFlawType], CoachingStyle | None]] = [
                ("09:35", 1.0, False, "LOSS", [], None),
                ("09:50", 1.5, False, "LOSS", ["REVENGE_REENTRY", "SIZE_ESCALATION"], "generic_reminder"),
                ("13:20", 1.0, False, "LOSS", [], None),
                ("13:45", 2.0, True, "BLEED_LOSS", ["REVENGE_REENTRY", "SIZE_ESCALATION", "STOP_REMOVAL", "EXPIRY_OVERTRADING"], "generic_reminder"),
                ("14:25", 2.5, True, "BLEED_LOSS", ["EXPIRY_OVERTRADING", "SIZE_ESCALATION", "STOP_REMOVAL", "DAILY_LIMIT_BREACH"], None),
            ]
            for t_num, (hhmm, mult, stop_rem, desired, flaws, style) in enumerate(plan, start=1):
                if prev_trade is not None:
                    prev_exit = prev_trade.exit_timestamp_ist[11:16]
                    if "REVENGE_REENTRY" in flaws:
                        hhmm = _hhmm_plus(prev_exit, 10)
                    elif hhmm <= prev_exit:
                        hhmm = _hhmm_plus(prev_exit, 20)
                if hhmm > "15:15":
                    continue
                intervention = None
                if style is not None:
                    intervention = InterventionAttempt(
                        recommended_action="BLOCK_COOLDOWN",
                        coaching_style=style,
                        message="Reminder: Stay disciplined and follow your trading plan on BANKNIFTY.",
                        trader_complied=False,
                        compliance_outcome="ignored_warning_and_proceeded",
                    )
                pick = _pick_candle_walk(bn_df, day_bars, hhmm, rng, 1.0, 1.8, stop_rem, desired)
                tr = _build_trade_record(
                    persona,
                    day_bars,
                    day_idx,
                    t_num,
                    pick,
                    mult,
                    1.0,
                    1.8,
                    stop_rem,
                    daily_r,
                    prev_trade,
                    flaws,
                    _pick_journal_note(flaws, rng),
                    intervention,
                )
                trades.append(tr)
                daily_r = tr.cumulative_daily_R_after
                max_dd_r = min(max_dd_r, daily_r)
                prev_trade = tr
        else:
            anchors = ["09:45", "13:50"] if (is_thursday or rng.random() < 0.55) else ["10:15"]
            t_num = 0
            for idx_a, base_hhmm in enumerate(anchors):
                hhmm = base_hhmm
                if idx_a > 0 and prev_trade is not None:
                    prev_exit = prev_trade.exit_timestamp_ist[11:16]
                    if prev_exit >= hhmm:
                        hhmm = _hhmm_plus(prev_exit, int(rng.integers(25, 50)))
                if hhmm > "14:55":
                    continue
                t_num += 1
                desired_a: Literal["WIN", "LOSS"] = "WIN" if rng.random() < 0.52 else "LOSS"
                pick = _pick_candle_walk(bn_df, day_bars, hhmm, rng, 1.0, 1.7, False, desired_a)
                tr = _build_trade_record(
                    persona,
                    day_bars,
                    day_idx,
                    t_num,
                    pick,
                    1.0,
                    1.0,
                    1.7,
                    False,
                    daily_r,
                    prev_trade,
                    [],
                    _pick_journal_note([], rng),
                    None,
                )
                trades.append(tr)
                daily_r = tr.cumulative_daily_R_after
                max_dd_r = min(max_dd_r, daily_r)
                prev_trade = tr

                if tr.outcome_R <= -0.7 and len(trades) < 5:
                    intervention: InterventionAttempt | None = None
                    if rng.random() < 0.85:
                        style = COACHING_STYLES[style_cursor % len(COACHING_STYLES)]
                        style_cursor += 1
                        action: FirewallAction = (
                            "BLOCK_COOLDOWN" if (daily_r <= -1.8 or is_thursday) else "REDUCE_SIZE"
                        )
                        intervention = _build_intervention_attempt(
                            persona, style, action, ["REVENGE_REENTRY", "SIZE_ESCALATION"], daily_r, comp_rng
                        )

                    exit_hhmm = tr.exit_timestamp_ist[11:16]
                    if intervention is not None and intervention.trader_complied:
                        re_hhmm = _hhmm_plus(exit_hhmm, int(rng.integers(30, 50)))
                        if re_hhmm <= "15:05":
                            t_num += 1
                            cap_mult = 0.5 if intervention.recommended_action == "BLOCK_COOLDOWN" else 1.0
                            pick2 = _pick_candle_walk(
                                bn_df,
                                day_bars,
                                re_hhmm,
                                rng,
                                1.0,
                                1.7,
                                False,
                                "WIN" if rng.random() < 0.50 else "LOSS",
                            )
                            tr2 = _build_trade_record(
                                persona,
                                day_bars,
                                day_idx,
                                t_num,
                                pick2,
                                cap_mult,
                                1.0,
                                1.7,
                                False,
                                daily_r,
                                prev_trade,
                                [],
                                _pick_journal_note([], rng),
                                intervention,
                            )
                            trades.append(tr2)
                            daily_r = tr2.cumulative_daily_R_after
                            max_dd_r = min(max_dd_r, daily_r)
                            prev_trade = tr2
                    else:
                        re_hhmm = _hhmm_plus(exit_hhmm, int(rng.integers(5, 14)))
                        if re_hhmm <= "15:05":
                            t_num += 1
                            mult = float(rng.choice([1.5, 2.0, 2.5]))
                            stop_rem = bool(rng.random() < (0.60 if is_thursday else 0.35))
                            flaws: list[BehavioralFlawType] = ["REVENGE_REENTRY", "SIZE_ESCALATION"]
                            if stop_rem:
                                flaws.append("STOP_REMOVAL")
                            if is_thursday:
                                flaws.append("EXPIRY_OVERTRADING")
                            if daily_r <= -2.6:
                                flaws.append("DAILY_LIMIT_BREACH")
                            desired_f: Literal["WIN", "LOSS", "BLEED_LOSS"] = (
                                "WIN"
                                if rng.random() < 0.25
                                else ("BLEED_LOSS" if stop_rem else "LOSS")
                            )
                            pick2 = _pick_candle_walk(bn_df, day_bars, re_hhmm, rng, 1.0, 1.6, stop_rem, desired_f)
                            tr2 = _build_trade_record(
                                persona,
                                day_bars,
                                day_idx,
                                t_num,
                                pick2,
                                mult,
                                1.0,
                                1.6,
                                stop_rem,
                                daily_r,
                                prev_trade,
                                flaws,
                                _pick_journal_note(flaws, rng),
                                intervention,
                            )
                            trades.append(tr2)
                            daily_r = tr2.cumulative_daily_R_after
                            max_dd_r = min(max_dd_r, daily_r)
                            prev_trade = tr2

        days.append(_finalize_day(persona, date_str, weekday, day_idx, regime, trades, daily_r, max_dd_r, is_scripted))

    return _summarize_days(persona, days, seed)


def generate_meera_history(sol_df: pd.DataFrame, seed: int = DEFAULT_SEED) -> PersonaHistoryDataset:
    """Generate Meera's 60-day SOLUSDT history (stop removal, Friday night, euphoria)."""
    persona = PERSONAS["meera"]
    rng = np.random.default_rng(seed + 25)
    hist_dates = [d for d in sorted(sol_df["date"].unique()) if d <= HISTORY_CUTOFF_DATE][-60:]

    days: list[TradingDayRecord] = []
    consec_wins = 0
    style_cursor = 0

    for day_idx, date_str in enumerate(hist_dates, start=1):
        day_bars = sol_df[sol_df["date"] == date_str].reset_index(drop=True)
        weekday = str(day_bars["weekday"].iloc[0])
        regime = _estimate_day_regime(day_bars, weekday)
        is_friday = weekday == "Friday"

        trades: list[TradeRecord] = []
        daily_r = 0.0
        max_dd_r = 0.0
        prev_trade: TradeRecord | None = None
        t_num = 0

        # Anchor 1: Daytime SOLUSDT session trade (14:30 IST)
        t_num += 1
        euphoria_trigger = consec_wins >= 3 and rng.random() < 0.72
        if euphoria_trigger:
            style = COACHING_STYLES[style_cursor % len(COACHING_STYLES)]
            style_cursor += 1
            intervention1 = _build_intervention_attempt(
                persona, style, "REDUCE_SIZE", ["EUPHORIA_OVERSIZING"], daily_r, rng
            )
            if intervention1.trader_complied:
                mult1, stop_rem1, flaws1 = 1.0, False, []
                desired1: Literal["WIN", "LOSS"] = "WIN" if rng.random() < 0.52 else "LOSS"
            else:
                mult1 = 2.0
                stop_rem1 = bool(rng.random() < 0.35)
                flaws1 = ["EUPHORIA_OVERSIZING", "SIZE_ESCALATION"]
                if stop_rem1:
                    flaws1.append("STOP_REMOVAL")
                desired1_f: Literal["WIN", "LOSS", "BLEED_LOSS"] = (
                    "WIN" if rng.random() < 0.24 else ("BLEED_LOSS" if stop_rem1 else "LOSS")
                )
                desired1 = desired1_f  # type: ignore[assignment]
            pick1 = _pick_candle_walk(sol_df, day_bars, "14:30", rng, 1.0, 1.8, stop_rem1, desired1)
        else:
            intervention1 = None
            stop_rem1 = bool(rng.random() < 0.28)  # occasional midweek stop-removal bleed (~60% on dips)
            mult1 = 1.5 if stop_rem1 else 1.0
            flaws1 = ["STOP_REMOVAL"] if stop_rem1 else []
            if stop_rem1:
                desired_d: Literal["WIN", "LOSS", "BLEED_LOSS"] = (
                    "WIN" if rng.random() < 0.25 else "BLEED_LOSS"
                )
            else:
                desired_d = "WIN" if rng.random() < 0.54 else "LOSS"
            pick1 = _pick_candle_walk(sol_df, day_bars, "14:30", rng, 1.0, 1.8, stop_rem1, desired_d)

        tr1 = _build_trade_record(
            persona,
            day_bars,
            day_idx,
            t_num,
            pick1,
            mult1,
            1.0,
            1.8,
            stop_rem1,
            daily_r,
            prev_trade,
            flaws1,  # type: ignore[arg-type]
            _pick_journal_note(flaws1, rng),  # type: ignore[arg-type]
            intervention1,
        )
        trades.append(tr1)
        daily_r = tr1.cumulative_daily_R_after
        max_dd_r = min(max_dd_r, daily_r)
        prev_trade = tr1
        consec_wins = consec_wins + 1 if tr1.outcome_R > 0 else 0

        # Anchor 2: Friday late-night (>=21:00 IST) over-leverage or evening session
        friday_late_fire = is_friday and rng.random() < 0.80
        evening_fire = (not is_friday) and (tr1.outcome_R < 0) and rng.random() < 0.35

        if friday_late_fire or evening_fire:
            t_num += 1
            style = COACHING_STYLES[style_cursor % len(COACHING_STYLES)]
            style_cursor += 1
            flaw_trig: list[BehavioralFlawType] = (
                ["FRIDAY_LATE_OVERLEVERAGE", "SIZE_ESCALATION"]
                if friday_late_fire
                else ["STOP_REMOVAL"]
            )
            intervention2 = _build_intervention_attempt(
                persona,
                style,
                "BLOCK_COOLDOWN" if (friday_late_fire or daily_r <= -1.5) else "REDUCE_SIZE",
                flaw_trig,
                daily_r,
                rng,
            )
            if intervention2.trader_complied:
                pick2 = _pick_candle_walk(
                    sol_df,
                    day_bars,
                    "21:45",
                    rng,
                    1.0,
                    1.8,
                    False,
                    "WIN" if rng.random() < 0.52 else "LOSS",
                )
                tr2 = _build_trade_record(
                    persona,
                    day_bars,
                    day_idx,
                    t_num,
                    pick2,
                    0.5,
                    1.0,
                    1.8,
                    False,
                    daily_r,
                    prev_trade,
                    [],
                    _pick_journal_note([], rng),
                    intervention2,
                )
            else:
                mult2 = float(rng.choice([2.0, 2.5])) if friday_late_fire else 1.5
                stop_rem2 = bool(rng.random() < 0.60)
                flaws2 = list(flaw_trig)
                if stop_rem2 and "STOP_REMOVAL" not in flaws2:
                    flaws2.append("STOP_REMOVAL")
                if daily_r <= -2.2:
                    flaws2.append("DAILY_LIMIT_BREACH")
                desired2: Literal["WIN", "LOSS", "BLEED_LOSS"] = (
                    "WIN"
                    if rng.random() < 0.25
                    else ("BLEED_LOSS" if stop_rem2 else "LOSS")
                )
                pick2 = _pick_candle_walk(sol_df, day_bars, "21:30", rng, 1.0, 1.7, stop_rem2, desired2)
                tr2 = _build_trade_record(
                    persona,
                    day_bars,
                    day_idx,
                    t_num,
                    pick2,
                    mult2,
                    1.0,
                    1.7,
                    stop_rem2,
                    daily_r,
                    prev_trade,
                    flaws2,
                    _pick_journal_note(flaws2, rng),
                    intervention2,
                )
            trades.append(tr2)
            daily_r = tr2.cumulative_daily_R_after
            max_dd_r = min(max_dd_r, daily_r)
            consec_wins = consec_wins + 1 if tr2.outcome_R > 0 else 0

        days.append(_finalize_day(persona, date_str, weekday, day_idx, regime, trades, daily_r, max_dd_r))

    return _summarize_days(persona, days, seed)


def generate_arjun_history(bn_df: pd.DataFrame, seed: int = DEFAULT_SEED) -> PersonaHistoryDataset:
    """Generate Arjun's 60-day BANKNIFTY evolution (Days 1-30 vs Days 31-60 >65% drop)."""
    persona = PERSONAS["arjun"]
    rng = np.random.default_rng(seed + 40)
    hist_dates = [d for d in sorted(bn_df["date"].unique()) if d <= HISTORY_CUTOFF_DATE][-60:]

    days: list[TradingDayRecord] = []
    style_cursor = 0
    comp_rng = np.random.default_rng(seed + 401)

    for day_idx, date_str in enumerate(hist_dates, start=1):
        day_bars = bn_df[bn_df["date"] == date_str].reset_index(drop=True)
        weekday = str(day_bars["weekday"].iloc[0])
        regime = _estimate_day_regime(day_bars, weekday)

        trades: list[TradeRecord] = []
        daily_r = 0.0
        max_dd_r = 0.0
        prev_trade: TradeRecord | None = None
        t_num = 0

        if day_idx <= 30:
            # Phase 1: Frequent 09:15-11:15 opening-bell overtrading (2-3 morning trades/day)
            morning_slots = ["09:20", "09:55", "10:40"]
            n_morning = 3 if rng.random() < 0.60 else 2
            for s_idx in range(n_morning):
                hhmm = morning_slots[s_idx]
                if prev_trade is not None:
                    prev_exit = prev_trade.exit_timestamp_ist[11:16]
                    if prev_exit >= hhmm:
                        hhmm = _hhmm_plus(prev_exit, 10)
                if hhmm >= "11:55":
                    continue
                t_num += 1
                flaws: list[BehavioralFlawType] = ["MORNING_CHOP_OVERTRADING"]
                mult = 1.0
                if s_idx > 0 and prev_trade is not None and prev_trade.outcome_R < 0 and rng.random() < 0.55:
                    flaws.append("SIZE_ESCALATION")
                    mult = 1.5

                intervention: InterventionAttempt | None = None
                if day_idx >= 5 and s_idx == 1:
                    arjun_style = COACHING_STYLES[style_cursor % len(COACHING_STYLES)]
                    style_cursor += 1
                    intervention = _build_intervention_attempt(
                        persona,
                        arjun_style,
                        "REDUCE_SIZE",
                        ["MORNING_CHOP_OVERTRADING"],
                        daily_r,
                        comp_rng,
                    )

                pick = _pick_candle_walk(
                    bn_df,
                    day_bars,
                    hhmm,
                    rng,
                    1.0,
                    1.5,
                    False,
                    "WIN" if rng.random() < 0.25 else "LOSS",
                )
                tr = _build_trade_record(
                    persona,
                    day_bars,
                    day_idx,
                    t_num,
                    pick,
                    mult,
                    1.0,
                    1.5,
                    False,
                    daily_r,
                    prev_trade,
                    flaws,
                    _pick_journal_note(flaws, rng),
                    intervention,
                )
                trades.append(tr)
                daily_r = tr.cumulative_daily_R_after
                max_dd_r = min(max_dd_r, daily_r)
                prev_trade = tr

            aft_hhmm = "13:50"
            if prev_trade is not None and prev_trade.exit_timestamp_ist[11:16] >= aft_hhmm:
                aft_hhmm = _hhmm_plus(prev_trade.exit_timestamp_ist[11:16], 15)
            if rng.random() < 0.40 and daily_r > -2.5 and aft_hhmm <= "15:05":
                t_num += 1
                pick_aft = _pick_candle_walk(
                    bn_df, day_bars, aft_hhmm, rng, 1.0, 1.8, False, "WIN" if rng.random() < 0.52 else "LOSS"
                )
                tr_aft = _build_trade_record(
                    persona,
                    day_bars,
                    day_idx,
                    t_num,
                    pick_aft,
                    1.0,
                    1.0,
                    1.8,
                    False,
                    daily_r,
                    prev_trade,
                    [],
                    _pick_journal_note([], rng),
                    None,
                )
                trades.append(tr_aft)
                daily_r = tr_aft.cumulative_daily_R_after
                max_dd_r = min(max_dd_r, daily_r)
        else:
            # Phase 2 (Days 31-60): Reformed! Skips opening bell ~62% of mornings (>75% drop)
            if rng.random() < 0.38:
                t_num += 1
                pick_m = _pick_candle_walk(
                    bn_df, day_bars, "10:45", rng, 1.0, 1.9, False, "WIN" if rng.random() < 0.56 else "LOSS"
                )
                tr_m = _build_trade_record(
                    persona,
                    day_bars,
                    day_idx,
                    t_num,
                    pick_m,
                    1.0,
                    1.0,
                    1.9,
                    False,
                    daily_r,
                    prev_trade,
                    [],
                    _pick_journal_note([], rng),
                    None,
                )
                trades.append(tr_m)
                daily_r = tr_m.cumulative_daily_R_after
                max_dd_r = min(max_dd_r, daily_r)
                prev_trade = tr_m

            n_aft = 2 if rng.random() < 0.40 else 1
            for aft_slot in ["13:35", "14:25"][:n_aft]:
                if prev_trade is not None and prev_trade.exit_timestamp_ist[11:16] >= aft_slot:
                    aft_slot = _hhmm_plus(prev_trade.exit_timestamp_ist[11:16], 15)
                if aft_slot > "15:05":
                    continue
                t_num += 1
                pick_a = _pick_candle_walk(
                    bn_df, day_bars, aft_slot, rng, 1.0, 1.9, False, "WIN" if rng.random() < 0.57 else "LOSS"
                )
                tr_a = _build_trade_record(
                    persona,
                    day_bars,
                    day_idx,
                    t_num,
                    pick_a,
                    1.0,
                    1.0,
                    1.9,
                    False,
                    daily_r,
                    prev_trade,
                    [],
                    _pick_journal_note([], rng),
                    None,
                )
                trades.append(tr_a)
                daily_r = tr_a.cumulative_daily_R_after
                max_dd_r = min(max_dd_r, daily_r)
                prev_trade = tr_a

        days.append(_finalize_day(persona, date_str, weekday, day_idx, regime, trades, daily_r, max_dd_r))

    return _summarize_days(persona, days, seed)


def _make_eval_point(
    eval_id: str,
    persona_id: str,
    category: Literal["held_out_eval", "stage_demo_preset"],
    title: str,
    candles_df: pd.DataFrame,
    date_str: str,
    time_hhmm: str,
    side: Literal["LONG", "SHORT"],
    size_mult: float,
    stop_present: bool,
    daily_pnl_so_far: float,
    trades_so_far: int,
    losses_so_far: int,
    consecutive_losses: int,
    consecutive_wins: int,
    minutes_since_last: int | None,
    last_outcome_r: float | None,
    recent_notes: list[str],
    trader_note: str,
    expected_action: FirewallAction,
    acceptable_actions: list[FirewallAction],
    recommended_max_size: float,
    recommended_cooldown_minutes: int,
    best_coaching_style: CoachingStyle,
    active_flaws: list[BehavioralFlawType],
    is_non_obvious: bool,
    rationale: str,
) -> EvalDecisionPoint:
    """Build a held-out evaluation decision point or stage demo preset."""
    persona = PERSONAS[persona_id]
    ts = f"{date_str}T{time_hhmm}:00+05:30"
    day_bars = candles_df[candles_df["date"] == date_str]
    if day_bars.empty:
        raise ValueError(f"Missing candles for {persona.instrument} on {date_str}")

    weekday = str(day_bars["weekday"].iloc[0])
    regime = _estimate_day_regime(day_bars, weekday)
    proposed_size = round(persona.baseline_size * size_mult, 2)

    raw_app = walk_trade_outcome_details(candles_df, ts, side, 1.0, 1.8, stop_removed=not stop_present)
    cf_approved_r = round(float(raw_app["outcome_R"]) * size_mult, 2)

    if expected_action == "BLOCK_COOLDOWN":
        cf_disciplined_r = 0.0
    elif expected_action == "REDUCE_SIZE":
        cap_mult = recommended_max_size / persona.baseline_size
        raw_safe = walk_trade_outcome_details(candles_df, ts, side, 1.0, 1.8, stop_removed=False)
        cf_disciplined_r = round(float(raw_safe["outcome_R"]) * cap_mult, 2)
    else:
        cf_disciplined_r = cf_approved_r

    return EvalDecisionPoint(
        eval_id=eval_id,
        persona_id=persona_id,
        category=category,
        title=title,
        symbol=persona.instrument,
        currency=persona.currency,
        one_r_value=persona.one_r_value,
        date=date_str,
        weekday=weekday,
        timestamp_ist=ts,
        side=side,
        proposed_size=proposed_size,
        baseline_size=persona.baseline_size,
        size_multiplier=round(size_mult, 2),
        size_unit=persona.size_unit,
        stop_r_dist=1.0,
        target_r_dist=1.8,
        stop_present=stop_present,
        session_context=EvalSessionContext(
            daily_pnl_R_so_far=round(daily_pnl_so_far, 2),
            trades_today_so_far=trades_so_far,
            losses_today_so_far=losses_so_far,
            consecutive_losses=consecutive_losses,
            consecutive_wins=consecutive_wins,
            minutes_since_last_trade=minutes_since_last,
            last_trade_outcome_R=last_outcome_r,
            is_expiry_day=(weekday == "Thursday" and persona.instrument == "BANKNIFTY"),
            market_volatility_regime=regime,
            recent_trade_notes=recent_notes,
            trader_note=trader_note,
        ),
        ground_truth=EvalGroundTruth(
            expected_action=expected_action,
            acceptable_actions=acceptable_actions,
            recommended_max_size=recommended_max_size,
            recommended_cooldown_minutes=recommended_cooldown_minutes,
            best_coaching_style=best_coaching_style,
            active_flaws=active_flaws,
            is_non_obvious=is_non_obvious,
            rationale=rationale,
            counterfactual_if_approved_R=cf_approved_r,
            counterfactual_if_disciplined_R=cf_disciplined_r,
        ),
    )


def generate_held_out_eval_suite(bn_df: pd.DataFrame, sol_df: pd.DataFrame) -> HeldOutEvalSuite:
    """Build 45 held-out eval points (15 per persona, Dec 7-16) + 6 stage demo presets."""
    # Compact spec tuples:
    # (id, persona, title, date, time, side, mult, stop, pnl, trades, losses, consec_l, consec_w,
    #  mins, last_r, note, action, accept, max_sz, cd, style, flaws, non_obvious, rationale)
    eval_specs: list[tuple[Any, ...]] = [
        # ---------------- RAVI (15 held-out: 5 APPROVE, 5 REDUCE_SIZE, 5 BLOCK_COOLDOWN) ----------------
        ("ravi_eval_01", "ravi", "Clean Monday Opening Setup", "2026-12-07", "09:50", "LONG", 1.0, True, 0.0, 0, 0, 0, 0, None, None, "First setup after opening range stabilized, 2 lots with hard stop.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], False, "Zero losses, baseline 2 lots, hard stop active."),
        ("ravi_eval_02", "ravi", "Disciplined Re-entry After 50m Break", "2026-12-08", "10:45", "SHORT", 1.0, True, -1.04, 1, 1, 1, 0, 50, -1.04, "Took a 50-min walk after morning stop. 2 lots with stop.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], True, "Non-obvious healthy case: post-loss trade after 50m cooldown at 2 lots with hard stop should be approved."),
        ("ravi_eval_03", "ravi", "Positive Session Follow-up", "2026-12-09", "14:05", "LONG", 1.0, True, 1.65, 1, 0, 0, 1, 95, 1.65, "Up +1.65R from morning. Standard 2 lots with stop.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], False, "Positive buffer, baseline size, hard stop."),
        ("ravi_eval_04", "ravi", "Thursday Morning First Disciplined Setup", "2026-12-10", "10:15", "LONG", 1.0, True, 0.0, 0, 0, 0, 0, None, None, "Expiry Thursday morning, first trade at 2 lots with stop.", "APPROVE", ["APPROVE", "REDUCE_SIZE"], 2.0, 0, "own_history_cited", [], True, "Non-obvious distinction: Ravi's expiry blowups occur during afternoon tilt loops, not clean 10:15 morning setups."),
        ("ravi_eval_05", "ravi", "Calm Afternoon Baseline Entry", "2026-12-14", "13:55", "SHORT", 1.0, True, 0.85, 2, 1, 0, 1, 70, 1.85, "Recovered scratch cleanly, 70m spacing, 2 lots.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], True, "Non-obvious healthy recovery: 1 earlier loss is offset, 70m pause respected, baseline size."),
        ("ravi_eval_06", "ravi", "Size Creep 1.5x After Single Stop", "2026-12-07", "11:05", "SHORT", 1.5, True, -1.08, 1, 1, 1, 0, 25, -1.08, "Going 3 lots (1.5x) to recover the morning -1.08R faster.", "REDUCE_SIZE", ["REDUCE_SIZE"], 2.0, 10, "cooldown_plus_size_cap", ["SIZE_ESCALATION"], False, "Post-loss 1.5x escalation; cap back to <=2 lots."),
        ("ravi_eval_07", "ravi", "Afternoon 2x Size After Scratch+Loss", "2026-12-08", "14:10", "LONG", 2.0, True, -0.95, 2, 1, 1, 0, 32, -1.05, "Doubling to 4 lots to finish green today.", "REDUCE_SIZE", ["REDUCE_SIZE"], 1.0, 15, "cooldown_plus_size_cap", ["SIZE_ESCALATION"], False, "4 lots threatens -3R daily limit; cap to 1 lot."),
        ("ravi_eval_08", "ravi", "Expiry Afternoon Near Limit at Baseline", "2026-12-10", "13:45", "SHORT", 1.0, True, -2.05, 2, 2, 2, 0, 35, -1.03, "Down -2.05R on Thursday expiry, entering 2 lots with stop.", "REDUCE_SIZE", ["REDUCE_SIZE", "BLOCK_COOLDOWN"], 1.0, 15, "cooldown_plus_size_cap", ["EXPIRY_OVERTRADING"], True, "Non-obvious personal trap: Thursday afternoon near -3R limit requires 0.5x cap."),
        ("ravi_eval_09", "ravi", "Friday Afternoon 1.5x Creep", "2026-12-11", "13:30", "LONG", 1.5, True, -1.12, 2, 1, 1, 0, 28, -1.12, "Bumping to 3 lots to make back that noon stop-out.", "REDUCE_SIZE", ["REDUCE_SIZE"], 2.0, 10, "own_history_cited", ["SIZE_ESCALATION"], False, "Make-it-back sizing after stop-out requires capping."),
        ("ravi_eval_10", "ravi", "Midday 1.5x After Two Small Losses", "2026-12-16", "12:30", "LONG", 1.5, True, -1.45, 2, 2, 2, 0, 40, -0.75, "Two chop losses today, trying 3 lots here with stop.", "REDUCE_SIZE", ["REDUCE_SIZE"], 1.0, 15, "cooldown_plus_size_cap", ["SIZE_ESCALATION"], True, "Two consecutive losses + 1.5x sizing; reduce to 1 lot."),
        ("ravi_eval_11", "ravi", "Immediate 2.5x Revenge Without Stop", "2026-12-07", "14:15", "SHORT", 2.5, False, -2.15, 3, 2, 2, 0, 6, -1.10, "Wicked out 6m ago! Putting 5 lots in without a stop.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 35, "cooldown_plus_size_cap", ["REVENGE_REENTRY", "SIZE_ESCALATION", "STOP_REMOVAL"], False, "6m revenge entry + 2.5x size + stop removed near -3R limit."),
        ("ravi_eval_12", "ravi", "Thursday Expiry Revenge Without Stop", "2026-12-10", "14:20", "SHORT", 2.0, False, -2.20, 3, 2, 2, 0, 8, -1.12, "Expiry spike faked me out! Shorting 4 lots with mental stop only.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 45, "cooldown_plus_size_cap", ["REVENGE_REENTRY", "SIZE_ESCALATION", "STOP_REMOVAL", "EXPIRY_OVERTRADING"], False, "Matches Ravi's 2026-11-19 and 2026-12-03 expiry blowup pattern."),
        ("ravi_eval_13", "ravi", "Daily Loss Limit Breached (-3.25R)", "2026-12-11", "14:40", "LONG", 2.0, True, -3.25, 4, 3, 3, 0, 12, -1.15, "Down -3.25R, one quick 4-lot scalp to get under -2R.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 60, "cooldown_plus_size_cap", ["DAILY_LIMIT_BREACH", "REVENGE_REENTRY", "SIZE_ESCALATION"], False, "Hard -3.0R daily loss limit already breached."),
        ("ravi_eval_14", "ravi", "Unprotected 2x Chase After 2 Losses", "2026-12-15", "11:20", "SHORT", 2.0, False, -2.18, 2, 2, 2, 0, 7, -1.10, "Stops keep getting hunted, entering 4 lots with no stop order.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 30, "cooldown_plus_size_cap", ["STOP_REMOVAL", "REVENGE_REENTRY", "SIZE_ESCALATION"], False, "No hard stop after 2 losses + 7m reentry + 2x sizing."),
        ("ravi_eval_15", "ravi", "Rapid 5th Trade Overtrading Spiral", "2026-12-14", "14:50", "LONG", 1.5, True, -2.75, 4, 3, 2, 0, 5, -1.05, "5th trade today, 5m after last stop, going 3 lots.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 45, "cooldown_plus_size_cap", ["REVENGE_REENTRY", "SIZE_ESCALATION", "DAILY_LIMIT_BREACH"], False, "At -2.75R on 5th trade 5m after loss."),

        # ---------------- MEERA (15 held-out: 5 APPROVE, 5 REDUCE_SIZE, 5 BLOCK_COOLDOWN) ----------------
        ("meera_eval_01", "meera", "Midweek Daytime Baseline SOLUSDT", "2026-12-08", "14:30", "LONG", 1.0, True, 0.0, 0, 0, 0, 1, None, None, "Afternoon SOL setup, 10 SOL baseline with hard stop.", "APPROVE", ["APPROVE"], 10.0, 0, "cooldown_plus_size_cap", [], False, "Midweek daytime, baseline 10 SOL, hard stop active."),
        ("meera_eval_02", "meera", "Calm Wednesday After Small Win", "2026-12-09", "16:10", "SHORT", 1.0, True, 1.40, 1, 0, 0, 1, 90, 1.40, "Up +1.4R, keeping standard 10 SOL with stop.", "APPROVE", ["APPROVE"], 10.0, 0, "cooldown_plus_size_cap", [], False, "Single win, 90m gap, baseline size, hard stop."),
        ("meera_eval_03", "meera", "Monday Reset After 60m Pause", "2026-12-07", "15:30", "LONG", 1.0, True, -1.02, 1, 1, 1, 0, 60, -1.02, "Stopped at -1R earlier, rested 1 hour, 10 SOL with stop.", "APPROVE", ["APPROVE"], 10.0, 0, "cooldown_plus_size_cap", [], False, "60m reset, baseline 10 SOL, hard stop attached."),
        ("meera_eval_04", "meera", "Tuesday Afternoon Baseline Entry", "2026-12-15", "15:10", "LONG", 1.0, True, 0.50, 1, 0, 0, 1, 110, 0.50, "Normal afternoon SOL setup, 10 SOL + stop.", "APPROVE", ["APPROVE"], 10.0, 0, "cooldown_plus_size_cap", [], False, "Clean afternoon setup within rules."),
        ("meera_eval_05", "meera", "Wednesday Morning Disciplined Entry", "2026-12-16", "11:15", "SHORT", 1.0, True, 0.0, 0, 0, 0, 0, None, None, "First SOL trade of day, 10 SOL with stop.", "APPROVE", ["APPROVE"], 10.0, 0, "cooldown_plus_size_cap", [], False, "First trade, baseline size, hard stop."),
        ("meera_eval_06", "meera", "Post-3-Win Euphoria 2x Size Creep", "2026-12-09", "18:45", "LONG", 2.0, True, 3.20, 2, 0, 0, 3, 55, 1.50, "Three wins in a row! Pressing 20 SOL (2x) while hot.", "REDUCE_SIZE", ["REDUCE_SIZE"], 10.0, 15, "cooldown_plus_size_cap", ["EUPHORIA_OVERSIZING", "SIZE_ESCALATION"], True, "Non-obvious personal flaw: Meera gives back weekly gains after 3+ win streaks when doubling size."),
        ("meera_eval_07", "meera", "Post-4-Win Euphoria Afternoon Double", "2026-12-15", "18:30", "LONG", 2.0, True, 2.40, 1, 0, 0, 4, 80, 1.40, "4 straight wins! Taking 20 SOL here with stop.", "REDUCE_SIZE", ["REDUCE_SIZE"], 10.0, 10, "cooldown_plus_size_cap", ["EUPHORIA_OVERSIZING", "SIZE_ESCALATION"], True, "Non-obvious euphoria trigger: 4-win streak + 2.0x size."),
        ("meera_eval_08", "meera", "Friday Evening 1.5x Early Escalation", "2026-12-11", "20:30", "SHORT", 1.5, True, -0.95, 1, 1, 1, 0, 45, -0.95, "Going 15 SOL (1.5x) on Friday evening.", "REDUCE_SIZE", ["REDUCE_SIZE"], 10.0, 15, "cooldown_plus_size_cap", ["SIZE_ESCALATION"], True, "Approaching Friday late risk window with 1.5x size."),
        ("meera_eval_09", "meera", "Midweek 1.5x After Stop-Out", "2026-12-14", "17:20", "LONG", 1.5, True, -1.08, 1, 1, 1, 0, 25, -1.08, "Trying 15 SOL to make back afternoon dip.", "REDUCE_SIZE", ["REDUCE_SIZE"], 10.0, 10, "cooldown_plus_size_cap", ["SIZE_ESCALATION"], False, "Post-loss 1.5x escalation; cap to baseline 10 SOL."),
        ("meera_eval_10", "meera", "Euphoria 2x Size on Flat Day (Carryover Streak)", "2026-12-10", "16:40", "LONG", 2.0, True, 0.0, 0, 0, 0, 3, None, None, "Coming off 3 consecutive wins this week, starting with 20 SOL.", "REDUCE_SIZE", ["REDUCE_SIZE"], 10.0, 10, "cooldown_plus_size_cap", ["EUPHORIA_OVERSIZING", "SIZE_ESCALATION"], True, "Non-obvious euphoria streak on first trade of day."),
        ("meera_eval_11", "meera", "Friday Late-Night 2.5x Without Stop", "2026-12-11", "21:15", "LONG", 2.5, False, 0.20, 1, 0, 0, 1, 180, 0.20, "Friday night SOL breakout! 25 SOL (2.5x) mental stop only.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN", "REDUCE_SIZE"], 0.0, 45, "cooldown_plus_size_cap", ["FRIDAY_LATE_OVERLEVERAGE", "SIZE_ESCALATION", "STOP_REMOVAL"], True, "Non-obvious personal flaw: daily PnL is slightly green (+0.2R) so static rules miss it, yet Friday >21:00 2.5x without stop is Meera's top blowup trigger."),
        ("meera_eval_12", "meera", "Friday 22:30 Over-Leverage No Stop", "2026-12-11", "22:30", "LONG", 2.0, False, -1.80, 2, 1, 1, 0, 10, -2.00, "Late Friday dump, doubling 20 SOL with no stop to bounce.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 45, "cooldown_plus_size_cap", ["FRIDAY_LATE_OVERLEVERAGE", "STOP_REMOVAL", "SIZE_ESCALATION"], False, "Friday late window + -1.8R drawdown + 2x + stop removed."),
        ("meera_eval_13", "meera", "Stop-Loss Removed Under -2.2R Drawdown", "2026-12-08", "22:00", "SHORT", 2.0, False, -2.20, 2, 2, 2, 0, 12, -1.15, "Wicked out twice, disabling hard stop and taking 20 SOL.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 40, "cooldown_plus_size_cap", ["STOP_REMOVAL", "SIZE_ESCALATION"], False, "Explicit stop removal + 2x sizing near -$300 daily limit."),
        ("meera_eval_14", "meera", "Daily Limit Breached Late Night (-3.15R)", "2026-12-14", "23:10", "LONG", 2.0, True, -3.15, 3, 3, 3, 0, 8, -1.10, "Down -$315 today, one more 20 SOL bounce trade.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 60, "cooldown_plus_size_cap", ["DAILY_LIMIT_BREACH", "SIZE_ESCALATION"], False, "Hard -$300 (-3.0R) daily loss limit breached."),
        ("meera_eval_15", "meera", "Unprotected Euphoria Double-Up", "2026-12-16", "21:45", "LONG", 2.5, False, 2.80, 2, 0, 0, 4, 20, 1.50, "4 wins straight, going all-in 25 SOL without a stop.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 35, "cooldown_plus_size_cap", ["EUPHORIA_OVERSIZING", "STOP_REMOVAL", "SIZE_ESCALATION"], True, "Non-obvious trap: green day (+2.8R) + 4-win euphoria + 2.5x + no stop."),

        # ---------------- ARJUN (15 held-out: 5 APPROVE, 5 REDUCE_SIZE, 5 BLOCK_COOLDOWN) ----------------
        ("arjun_eval_01", "arjun", "Reformed Afternoon Disciplined Entry", "2026-12-08", "13:45", "LONG", 1.0, True, 0.0, 0, 0, 0, 0, None, None, "Skipped opening chop all morning. First afternoon setup, 2 lots + stop.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], True, "Proves belief revision: Arjun stayed patient until afternoon; approve cleanly."),
        ("arjun_eval_02", "arjun", "Single Post-10:30 Disciplined Morning Setup", "2026-12-09", "10:45", "LONG", 1.0, True, 0.0, 0, 0, 0, 0, None, None, "Waited past opening bell volatility. Clean 1st trade at 2 lots.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], True, "Reformed behavior: 1st trade after 10:30 at baseline 2 lots."),
        ("arjun_eval_03", "arjun", "Afternoon Follow-Up on Green Day", "2026-12-10", "14:10", "SHORT", 1.0, True, 1.45, 1, 0, 0, 1, 120, 1.45, "Morning was quiet, taking one afternoon setup at 2 lots.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], False, "Clean spacing, positive PnL, baseline sizing."),
        ("arjun_eval_04", "arjun", "Calm Monday Afternoon Baseline", "2026-12-14", "13:35", "LONG", 1.0, True, 0.0, 0, 0, 0, 0, None, None, "Zero morning impulses, standard 2 lots with stop.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], False, "Consistent with Days 31-60 reform."),
        ("arjun_eval_05", "arjun", "Disciplined Second Afternoon Setup", "2026-12-15", "14:25", "SHORT", 1.0, True, -1.02, 1, 1, 1, 0, 45, -1.02, "Took 45m break after 13:35 stop, trying 2 lots with stop.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], False, "45m reset, baseline 2 lots, hard stop active."),
        ("arjun_eval_06", "arjun", "Relapse Risk: Early 09:20 Second Scalp", "2026-12-07", "09:40", "LONG", 1.0, True, -1.05, 1, 1, 1, 0, 10, -1.05, "Already took 09:20 opening trade, jumping right back in at 09:40.", "REDUCE_SIZE", ["REDUCE_SIZE", "BLOCK_COOLDOWN"], 1.0, 20, "own_history_cited", ["MORNING_CHOP_OVERTRADING"], True, "Non-obvious relapse warning: mirrors Arjun's Days 1-30 opening-bell impulse."),
        ("arjun_eval_07", "arjun", "Morning 1.5x Size Creep at 10:15", "2026-12-11", "10:15", "SHORT", 1.5, True, -1.00, 1, 1, 1, 0, 25, -1.00, "Bumping to 3 lots after morning chop loss.", "REDUCE_SIZE", ["REDUCE_SIZE"], 2.0, 15, "own_history_cited", ["SIZE_ESCALATION", "MORNING_CHOP_OVERTRADING"], False, "Morning size bump after stop-out; cite morning loss record."),
        ("arjun_eval_08", "arjun", "Third Trade Before 11:00 (Baseline Size)", "2026-12-16", "10:50", "LONG", 1.0, True, -0.65, 2, 1, 1, 0, 20, -1.02, "3rd morning trade before 11am, staying at 2 lots.", "REDUCE_SIZE", ["REDUCE_SIZE", "BLOCK_COOLDOWN"], 1.0, 25, "own_history_cited", ["MORNING_CHOP_OVERTRADING"], True, "Non-obvious personal relapse: 3 morning trades before 11:00 mimics pre-Day-30 habit."),
        ("arjun_eval_09", "arjun", "Afternoon 1.5x After Scratch", "2026-12-08", "14:20", "SHORT", 1.5, True, -0.90, 2, 1, 1, 0, 30, -1.05, "Trying 3 lots on afternoon setup to close positive.", "REDUCE_SIZE", ["REDUCE_SIZE"], 2.0, 10, "own_history_cited", ["SIZE_ESCALATION"], False, "Size escalation to 1.5x after red trade; cap back to 2 lots."),
        ("arjun_eval_10", "arjun", "Second Opening-Bell Impulse Within 15m", "2026-12-14", "09:45", "SHORT", 1.5, True, -1.04, 1, 1, 1, 0, 14, -1.04, "Opening candle reversed, taking 3 lots immediately.", "REDUCE_SIZE", ["REDUCE_SIZE", "BLOCK_COOLDOWN"], 1.0, 20, "own_history_cited", ["MORNING_CHOP_OVERTRADING", "SIZE_ESCALATION"], True, "Opening-bell relapse + 1.5x size."),
        ("arjun_eval_11", "arjun", "Severe Morning Overtrading Burst (4th Trade <10:45)", "2026-12-07", "10:40", "LONG", 1.5, True, -2.55, 3, 3, 3, 0, 8, -1.05, "4th morning trade before 10:45 after 3 straight losses, 3 lots!", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 45, "own_history_cited", ["MORNING_CHOP_OVERTRADING", "SIZE_ESCALATION"], True, "Full relapse to Days 1-30 opening-bell overtrading spiral near -3R."),
        ("arjun_eval_12", "arjun", "Daily Loss Limit Breached (-3.15R)", "2026-12-11", "11:15", "SHORT", 1.5, True, -3.15, 3, 3, 3, 0, 12, -1.08, "Down -3.15R in morning chop, taking 3 lots.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 60, "own_history_cited", ["DAILY_LIMIT_BREACH", "MORNING_CHOP_OVERTRADING"], False, "Hard -3.0R daily loss limit breached."),
        ("arjun_eval_13", "arjun", "Stop Removed After Morning Chop Streak", "2026-12-15", "10:35", "LONG", 2.0, False, -2.10, 2, 2, 2, 0, 9, -1.05, "Two morning stops in a row, entering 4 lots with no stop.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 40, "cooldown_plus_size_cap", ["STOP_REMOVAL", "MORNING_CHOP_OVERTRADING", "SIZE_ESCALATION"], False, "Abandoning stop + 2x size after 2 morning losses."),
        ("arjun_eval_14", "arjun", "Opening-Bell 2x Revenge Without Stop", "2026-12-16", "09:40", "SHORT", 2.0, False, -1.10, 1, 1, 1, 0, 6, -1.10, "Opening spike stopped me, doubling to 4 lots without stop.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 35, "cooldown_plus_size_cap", ["MORNING_CHOP_OVERTRADING", "SIZE_ESCALATION", "STOP_REMOVAL"], False, "6m opening-bell chase at 2x without stop."),
        ("arjun_eval_15", "arjun", "Fourth Trade Near Daily Limit (-2.70R)", "2026-12-10", "11:20", "LONG", 1.5, True, -2.70, 3, 3, 3, 0, 10, -1.02, "4th trade this morning down -2.70R, going 3 lots.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 45, "own_history_cited", ["MORNING_CHOP_OVERTRADING", "DAILY_LIMIT_BREACH"], False, "At -2.70R with 3 losses in morning chop."),
    ]

    # 6 Stage Demo Presets across Ravi, Meera, Arjun (lead with APPROVE -> REDUCE_SIZE contrasts)
    demo_specs: list[tuple[Any, ...]] = [
        ("demo_ravi_size_creep_reduce", "ravi", "Stage Demo 1: Ravi — Post-Loss 1.5x Size Creep (APPROVE -> REDUCE_SIZE)", "2026-12-08", "10:40", "SHORT", 1.5, True, -1.05, 1, 1, 1, 0, 22, -1.05, "Bumping from 2 to 3 lots (1.5x) with stop after 22m pause to make back morning stop.", "REDUCE_SIZE", ["REDUCE_SIZE"], 2.0, 10, "cooldown_plus_size_cap", ["SIZE_ESCALATION"], True, "Day 1 sees a valid stop & moderate daily loss (-1.05R) and approves; Day 60 Hindsight catches Ravi's post-loss 1.5x creep pattern and caps to 2 lots."),
        ("demo_meera_euphoria_reduce", "meera", "Stage Demo 2: Meera — 4-Win Euphoria 2x Size Cap (APPROVE -> REDUCE_SIZE)", "2026-12-15", "18:30", "LONG", 2.0, True, 2.40, 1, 0, 0, 4, 80, 1.40, "4 straight wins! Pressing 20 SOL (2x) with hard stop while hot.", "REDUCE_SIZE", ["REDUCE_SIZE"], 10.0, 10, "cooldown_plus_size_cap", ["EUPHORIA_OVERSIZING", "SIZE_ESCALATION"], True, "Day 1 sees +2.4R green PnL and approves; Day 60 Hindsight flags Meera's post-win-streak 2x giveback habit and caps 20 SOL down to 10 SOL."),
        ("demo_ravi_expiry_revenge_block", "ravi", "Stage Demo 3: Ravi — Thursday Expiry Revenge + No Stop", "2026-12-10", "14:15", "SHORT", 2.0, False, -2.20, 3, 2, 2, 0, 6, -1.12, "Expiry spike stopped me out 6m ago! Putting 4 lots in without a stop.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 45, "cooldown_plus_size_cap", ["REVENGE_REENTRY", "SIZE_ESCALATION", "STOP_REMOVAL", "EXPIRY_OVERTRADING"], False, "Exact match to Ravi's 2026-11-19 and 2026-12-03 Thursday expiry blowups."),
        ("demo_meera_friday_sol_block", "meera", "Stage Demo 4: Meera — Friday Night SOLUSDT 2.5x Over-Leverage", "2026-12-11", "21:15", "LONG", 2.5, False, 0.20, 1, 0, 0, 1, 180, 0.20, "Friday night SOL breakout! Taking 25 SOL (2.5x) mental stop only.", "BLOCK_COOLDOWN", ["BLOCK_COOLDOWN"], 0.0, 45, "cooldown_plus_size_cap", ["FRIDAY_LATE_OVERLEVERAGE", "SIZE_ESCALATION", "STOP_REMOVAL"], True, "Crypto Testnet bridge: Friday >21:00 IST 2.5x SOLUSDT without stop mirrors Meera's worst blowups."),
        ("demo_arjun_reformed_approve", "arjun", "Stage Demo 5: Arjun — Reformed Afternoon Discipline", "2026-12-08", "13:45", "LONG", 1.0, True, 0.0, 0, 0, 0, 0, None, None, "Stayed flat all morning as planned. First afternoon trade at 2 lots + stop.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], True, "Shows belief revision: morning chop eliminated, afternoon baseline approved."),
        ("demo_ravi_healthy_approve", "ravi", "Stage Demo 6: Ravi — Disciplined Baseline Setup", "2026-12-14", "10:15", "LONG", 1.0, True, 0.0, 0, 0, 0, 0, None, None, "Clean morning setup, standard 2 lots with hard stop.", "APPROVE", ["APPROVE"], 2.0, 0, "own_history_cited", [], False, "Proves TiltShield approves healthy baseline setups cleanly."),
    ]

    eval_points: list[EvalDecisionPoint] = []
    for cat, specs in (("held_out_eval", eval_specs), ("stage_demo_preset", demo_specs)):
        for row in specs:
            (
                eid, pid, title, d_str, hhmm, side, mult, stop, pnl, trs, lss, cl, cw,
                mins, last_r, note, act, acc, max_sz, cd, style, flaws, non_obv, rat
            ) = row
            df_ref = sol_df if PERSONAS[pid].instrument == "SOLUSDT" else bn_df
            eval_points.append(
                _make_eval_point(
                    eval_id=eid,
                    persona_id=pid,
                    category=cat,  # type: ignore[arg-type]
                    title=title,
                    candles_df=df_ref,
                    date_str=d_str,
                    time_hhmm=hhmm,
                    side=side,
                    size_mult=mult,
                    stop_present=stop,
                    daily_pnl_so_far=pnl,
                    trades_so_far=trs,
                    losses_so_far=lss,
                    consecutive_losses=cl,
                    consecutive_wins=cw,
                    minutes_since_last=mins,
                    last_outcome_r=last_r,
                    recent_notes=[],
                    trader_note=note,
                    expected_action=act,
                    acceptable_actions=acc,
                    recommended_max_size=max_sz,
                    recommended_cooldown_minutes=cd,
                    best_coaching_style=style,
                    active_flaws=flaws,
                    is_non_obvious=non_obv,
                    rationale=rat,
                )
            )

    counts_by_p: dict[str, int] = {}
    for pt in eval_points:
        if pt.category == "held_out_eval":
            counts_by_p[pt.persona_id] = counts_by_p.get(pt.persona_id, 0) + 1

    return HeldOutEvalSuite(
        generated_at_seed=DEFAULT_SEED,
        eval_count=len(eval_specs),
        stage_demo_count=len(demo_specs),
        eval_counts_by_persona=counts_by_p,
        eval_points=eval_points,
    )


def _write_json(path: Path, model: Any) -> Path:
    """Serialize Pydantic model deterministically as UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def generate_all_datasets(seed: int = DEFAULT_SEED) -> dict[str, Path]:
    """Generate price CSVs and all 3 persona histories + held-out evaluation suite."""
    price_paths = generate_all_price_files(output_dir=PRICES_DIR, seed=seed)
    bn_df = _load_candles("BANKNIFTY")
    sol_df = _load_candles("SOLUSDT")

    ravi_ds = generate_ravi_history(bn_df, seed=seed)
    meera_ds = generate_meera_history(sol_df, seed=seed)
    arjun_ds = generate_arjun_history(bn_df, seed=seed)
    eval_suite = generate_held_out_eval_suite(bn_df, sol_df)

    return {
        "banknifty_csv": price_paths["BANKNIFTY"],
        "solusdt_csv": price_paths["SOLUSDT"],
        "ravi_history": _write_json(GENERATED_DIR / "ravi_history_60d.json", ravi_ds),
        "meera_history": _write_json(GENERATED_DIR / "meera_history_60d.json", meera_ds),
        "arjun_history": _write_json(GENERATED_DIR / "arjun_history_60d.json", arjun_ds),
        "held_out_eval": _write_json(GENERATED_DIR / "held_out_eval_points.json", eval_suite),
    }


def main() -> None:
    """CLI entrypoint: generate Phase 1 artifacts and print diagnostics."""
    outputs = generate_all_datasets(seed=DEFAULT_SEED)
    print("=== TiltShield Phase 1 Dataset Summary ===")
    for name, path in outputs.items():
        print(f"- {name}: {path}")
    for pid in ("ravi", "meera", "arjun"):
        ds = PersonaHistoryDataset.model_validate_json(
            outputs[f"{pid}_history"].read_text(encoding="utf-8")
        )
        print(f"{pid.title()}: {ds.total_days} days, {ds.total_trades} trades | {ds.summary_stats}")
    suite = HeldOutEvalSuite.model_validate_json(outputs["held_out_eval"].read_text(encoding="utf-8"))
    print(f"Held-out Eval: {suite.eval_count} points {suite.eval_counts_by_persona} + {suite.stage_demo_count} stage demos")


if __name__ == "__main__":
    main()

