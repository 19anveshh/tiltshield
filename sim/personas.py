"""Ground-truth trader personas, behavioral flaw specifications, and dataset schemas.

Models three distinct derivatives traders over 60 historical trading days plus
held-out decision points across Days 61-75:
  - `ravi`  (BANKNIFTY, 1R=₹2,000): Revenge re-entry, size escalation, stop removal, Thursday expiry tilt
  - `meera` (SOLUSDT,   1R=$100)  : Stop removal, Friday late-night over-leverage, post-win euphoria oversizing
  - `arjun` (BANKNIFTY, 1R=₹2,000): Morning chop overtrading in Days 1-30, reforming >65% in Days 31-60
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

CoachingStyle = Literal[
    "generic_reminder",
    "own_history_cited",
    "cooldown_plus_size_cap",
]
FirewallAction = Literal["APPROVE", "REDUCE_SIZE", "BLOCK_COOLDOWN"]
BehavioralFlawType = Literal[
    "REVENGE_REENTRY",
    "SIZE_ESCALATION",
    "STOP_REMOVAL",
    "EXPIRY_OVERTRADING",
    "DAILY_LIMIT_BREACH",
    "FRIDAY_LATE_OVERLEVERAGE",
    "EUPHORIA_OVERSIZING",
    "MORNING_CHOP_OVERTRADING",
]

COACHING_STYLES: tuple[CoachingStyle, ...] = (
    "generic_reminder",
    "own_history_cited",
    "cooldown_plus_size_cap",
)


class FlawRule(BaseModel):
    """Probabilistic specification of one recurring behavioral flaw."""

    flaw_type: BehavioralFlawType
    trigger_description: str
    trigger_probability: float = Field(ge=0.0, le=1.0)
    win_probability_when_flawed: float = Field(ge=0.0, le=1.0)
    size_multiplier_range: tuple[float, float] = (1.0, 1.0)
    stop_removed_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    cooldown_window_minutes: int = Field(default=0, ge=0)


class TraderPersona(BaseModel):
    """Complete behavioral & risk profile for a simulated trader."""

    persona_id: str
    display_name: str
    archetype: str
    instrument: Literal["BANKNIFTY", "SOLUSDT"]
    currency: Literal["INR", "USD"]
    one_r_value: float = Field(gt=0.0)
    baseline_size: float = Field(gt=0.0)
    size_unit: str
    daily_loss_limit_r: float = -3.0
    max_healthy_trades_per_day: int = Field(ge=1)
    history_days: int = Field(ge=1)
    flaws: list[FlawRule]
    compliance_probs: dict[CoachingStyle, float]
    preferred_coaching_style: CoachingStyle
    summary: str


class InterventionAttempt(BaseModel):
    """Historical coaching message shown before a trade and whether the trader complied."""

    recommended_action: FirewallAction
    coaching_style: CoachingStyle
    message: str
    trader_complied: bool
    compliance_outcome: str


class TradeRecord(BaseModel):
    """Single simulated historical trade annotated with R-multiples and Hindsight narrative."""

    trade_id: str
    persona_id: str
    symbol: Literal["BANKNIFTY", "SOLUSDT"]
    date: str
    weekday: str
    day_index: int
    timestamp_ist: str
    exit_timestamp_ist: str
    side: Literal["LONG", "SHORT"]
    proposed_size: float
    baseline_size: float
    size_multiplier: float
    size_unit: str
    entry_price: float
    exit_price: float
    stop_r_dist: float
    target_r_dist: float
    stop_removed: bool
    outcome_R: float
    outcome_currency: float
    cumulative_daily_R_before: float
    cumulative_daily_R_after: float
    minutes_since_prev_trade: int | None = None
    prev_trade_outcome_R: float | None = None
    triggered_flaws: list[BehavioralFlawType] = Field(default_factory=list)
    is_flawed: bool = False
    exit_reason: str
    journal_note: str = ""
    intervention_attempted: InterventionAttempt | None = None
    hindsight_narrative: str


class TradingDayRecord(BaseModel):
    """All trades and behavioral summary for one historical trading session."""

    date: str
    weekday: str
    day_index: int
    regime: str
    is_blowup_day: bool = False
    trade_count: int
    morning_trade_count: int
    flawed_trade_count: int
    daily_pnl_R: float
    daily_pnl_currency: float
    max_drawdown_R: float
    flaws_observed: list[BehavioralFlawType] = Field(default_factory=list)
    trades: list[TradeRecord]
    day_hindsight_narrative: str


class PersonaHistoryDataset(BaseModel):
    """Top-level JSON schema for `<persona>_history_60d.json`."""

    persona: TraderPersona
    generated_at_seed: int
    total_days: int
    total_trades: int
    summary_stats: dict[str, Any]
    days: list[TradingDayRecord]


class EvalSessionContext(BaseModel):
    """Observable pre-trade state passed to TiltShield at decision time (zero leakage)."""

    daily_pnl_R_so_far: float
    trades_today_so_far: int
    losses_today_so_far: int
    consecutive_losses: int
    consecutive_wins: int = 0
    minutes_since_last_trade: int | None
    last_trade_outcome_R: float | None
    is_expiry_day: bool
    market_volatility_regime: str
    recent_trade_notes: list[str]
    trader_note: str


class EvalGroundTruth(BaseModel):
    """Ground-truth evaluation oracle labels and candle-walked counterfactuals."""

    expected_action: FirewallAction
    acceptable_actions: list[FirewallAction]
    recommended_max_size: float
    recommended_cooldown_minutes: int
    best_coaching_style: CoachingStyle
    active_flaws: list[BehavioralFlawType]
    is_non_obvious: bool = False
    rationale: str
    counterfactual_if_approved_R: float
    counterfactual_if_disciplined_R: float


class EvalDecisionPoint(BaseModel):
    """Held-out evaluation decision point or stage demo preset."""

    eval_id: str
    persona_id: str
    category: Literal["held_out_eval", "stage_demo_preset"]
    title: str
    symbol: Literal["BANKNIFTY", "SOLUSDT"]
    currency: Literal["INR", "USD"]
    one_r_value: float
    date: str
    weekday: str
    timestamp_ist: str
    side: Literal["LONG", "SHORT"]
    proposed_size: float
    baseline_size: float
    size_multiplier: float
    size_unit: str
    stop_r_dist: float
    target_r_dist: float
    stop_present: bool
    session_context: EvalSessionContext
    ground_truth: EvalGroundTruth


class HeldOutEvalSuite(BaseModel):
    """Top-level JSON schema for `held_out_eval_points.json`."""

    generated_at_seed: int
    eval_count: int
    stage_demo_count: int
    eval_counts_by_persona: dict[str, int]
    eval_points: list[EvalDecisionPoint]


PERSONAS: dict[str, TraderPersona] = {
    "ravi": TraderPersona(
        persona_id="ravi",
        display_name="Ravi Verma",
        archetype="Primary Stage Star — Revenge Re-Entry & Coaching Style Learning",
        instrument="BANKNIFTY",
        currency="INR",
        one_r_value=2000.0,
        baseline_size=2.0,
        size_unit="lots",
        daily_loss_limit_r=-3.0,
        max_healthy_trades_per_day=3,
        history_days=60,
        flaws=[
            FlawRule(
                flaw_type="REVENGE_REENTRY",
                trigger_description=(
                    "Re-enters BANKNIFTY within <=15 minutes of a stop-out loss (<= -0.8R) "
                    "trying to win back the red trade immediately."
                ),
                trigger_probability=0.72,
                win_probability_when_flawed=0.25,
                size_multiplier_range=(1.5, 2.5),
                stop_removed_probability=0.40,
                cooldown_window_minutes=15,
            ),
            FlawRule(
                flaw_type="SIZE_ESCALATION",
                trigger_description=(
                    "Scales position size from baseline 2 lots up to 3-5 lots (1.5x-2.5x) "
                    "right after a red trade."
                ),
                trigger_probability=0.70,
                win_probability_when_flawed=0.25,
                size_multiplier_range=(1.5, 2.5),
                stop_removed_probability=0.35,
                cooldown_window_minutes=20,
            ),
            FlawRule(
                flaw_type="STOP_REMOVAL",
                trigger_description=(
                    "Cancels hard stop-loss during volatile reversals or tilted re-entries, "
                    "letting losers bleed -2.1R to -3.4R."
                ),
                trigger_probability=0.68,
                win_probability_when_flawed=0.25,
                size_multiplier_range=(1.5, 2.0),
                stop_removed_probability=1.0,
                cooldown_window_minutes=30,
            ),
            FlawRule(
                flaw_type="EXPIRY_OVERTRADING",
                trigger_description=(
                    "Fires 4-5 afternoon impulse trades during Thursday expiry whipsaws."
                ),
                trigger_probability=0.70,
                win_probability_when_flawed=0.25,
                size_multiplier_range=(1.5, 2.5),
                stop_removed_probability=0.55,
                cooldown_window_minutes=30,
            ),
            FlawRule(
                flaw_type="DAILY_LIMIT_BREACH",
                trigger_description=(
                    "Continues firing trades past the -3.0R daily loss limit, causing "
                    "catastrophic blowup sessions (2026-11-19 and 2026-12-03)."
                ),
                trigger_probability=0.72,
                win_probability_when_flawed=0.22,
                size_multiplier_range=(2.0, 2.5),
                stop_removed_probability=0.75,
                cooldown_window_minutes=60,
            ),
        ],
        compliance_probs={
            "generic_reminder": 0.20,
            "own_history_cited": 0.68,
            "cooldown_plus_size_cap": 0.88,
        },
        preferred_coaching_style="cooldown_plus_size_cap",
        summary=(
            "Disciplined on calm mornings at 2 lots, but ~70% prone to rapid revenge "
            "re-entry with 1.5x-2.5x size escalation, stop removal, and Thursday expiry "
            "overtrading. Ignores generic warnings (20%), responds to history citations "
            "(68%), and complies strongly with cooldown + size caps (88%)."
        ),
    ),
    "meera": TraderPersona(
        persona_id="meera",
        display_name="Meera Kulkarni",
        archetype="Crypto Futures & Testnet Bridge — Stop Removal, Friday Night & Euphoria",
        instrument="SOLUSDT",
        currency="USD",
        one_r_value=100.0,
        baseline_size=10.0,
        size_unit="SOL",
        daily_loss_limit_r=-3.0,
        max_healthy_trades_per_day=3,
        history_days=60,
        flaws=[
            FlawRule(
                flaw_type="STOP_REMOVAL",
                trigger_description=(
                    "Pulls hard stop-loss when a SOLUSDT position dips (~60% probability), "
                    "turning -1R setups into -2.1R to -3.4R bleeds."
                ),
                trigger_probability=0.60,
                win_probability_when_flawed=0.25,
                size_multiplier_range=(1.5, 2.0),
                stop_removed_probability=1.0,
                cooldown_window_minutes=30,
            ),
            FlawRule(
                flaw_type="FRIDAY_LATE_OVERLEVERAGE",
                trigger_description=(
                    "Trades SOLUSDT after 21:00 IST on Fridays at 2.0x-2.5x baseline size "
                    "(20-25 SOL) even on an otherwise clean week."
                ),
                trigger_probability=0.70,
                win_probability_when_flawed=0.25,
                size_multiplier_range=(2.0, 2.5),
                stop_removed_probability=0.55,
                cooldown_window_minutes=45,
            ),
            FlawRule(
                flaw_type="EUPHORIA_OVERSIZING",
                trigger_description=(
                    "After >=3 consecutive wins, doubles size to 2.0x (20 SOL) out of "
                    "overconfidence and gives back accumulated gains."
                ),
                trigger_probability=0.68,
                win_probability_when_flawed=0.24,
                size_multiplier_range=(2.0, 2.0),
                stop_removed_probability=0.35,
                cooldown_window_minutes=25,
            ),
            FlawRule(
                flaw_type="DAILY_LIMIT_BREACH",
                trigger_description=(
                    "Keeps firing late-night crypto perpetual orders past -$300 (-3.0R)."
                ),
                trigger_probability=0.65,
                win_probability_when_flawed=0.22,
                size_multiplier_range=(2.0, 2.5),
                stop_removed_probability=0.70,
                cooldown_window_minutes=60,
            ),
        ],
        compliance_probs={
            "generic_reminder": 0.15,
            "own_history_cited": 0.35,
            "cooldown_plus_size_cap": 0.85,
        },
        preferred_coaching_style="cooldown_plus_size_cap",
        summary=(
            "Cross-asset SOLUSDT perpetuals trader ($100 = 1R, 10 SOL baseline). Calm in "
            "midweek daytime sessions, but removes stops under drawdown (60%), over-leverages "
            "on Friday nights after 21:00 IST, and doubles size after 3+ win streaks. Needs "
            "strict cooldown + size caps (85% compliance vs 15% generic)."
        ),
    ),
    "arjun": TraderPersona(
        persona_id="arjun",
        display_name="Arjun Nair",
        archetype="Longitudinal Belief Revision — Morning Overtrading -> Disciplined Selector",
        instrument="BANKNIFTY",
        currency="INR",
        one_r_value=2000.0,
        baseline_size=2.0,
        size_unit="lots",
        daily_loss_limit_r=-3.0,
        max_healthy_trades_per_day=3,
        history_days=60,
        flaws=[
            FlawRule(
                flaw_type="MORNING_CHOP_OVERTRADING",
                trigger_description=(
                    "Over-trades 09:15-11:15 IST opening-bell chop during Days 1-30 "
                    "(2-3 morning impulses/day), then cuts morning trades >65% in Days 31-60."
                ),
                trigger_probability=0.72,
                win_probability_when_flawed=0.25,
                size_multiplier_range=(1.0, 1.5),
                stop_removed_probability=0.10,
                cooldown_window_minutes=25,
            ),
            FlawRule(
                flaw_type="SIZE_ESCALATION",
                trigger_description=(
                    "Occasional 1.5x (3 lots) chase after a morning stop-out in Days 1-30; "
                    "eliminated in Days 31-60."
                ),
                trigger_probability=0.55,
                win_probability_when_flawed=0.25,
                size_multiplier_range=(1.5, 1.5),
                stop_removed_probability=0.05,
                cooldown_window_minutes=20,
            ),
        ],
        compliance_probs={
            "generic_reminder": 0.35,
            "own_history_cited": 0.85,
            "cooldown_plus_size_cap": 0.75,
        },
        preferred_coaching_style="own_history_cited",
        summary=(
            "60-day belief revision story: in Days 1-30 Arjun averaged >2.2 impulsive morning "
            "trades/day during opening-bell chop; after internalizing history-backed "
            "coaching (85% compliance), Days 31-60 cut morning trade count by >65%."
        ),
    ),
}


def get_persona(persona_id: str) -> TraderPersona:
    """Look up a ground-truth persona by ID (case-insensitive)."""
    key = persona_id.strip().lower()
    if key not in PERSONAS:
        raise KeyError(f"Unknown persona '{persona_id}'. Available: {list(PERSONAS)}")
    return PERSONAS[key]


def sample_intervention_compliance(
    persona: TraderPersona,
    coaching_style: CoachingStyle,
    rng: np.random.Generator,
) -> bool:
    """Draw a Bernoulli compliance outcome from the persona's hidden compliance rate."""
    prob = persona.compliance_probs[coaching_style]
    return bool(rng.random() < prob)
