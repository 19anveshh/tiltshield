"""Pydantic v2 contracts for TiltShield pre-trade risk requests, features, and verdicts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sim.personas import CoachingStyle, EvalDecisionPoint, FirewallAction


class OrderRequest(BaseModel):
    """Pre-trade order ticket submitted to the TiltShield behavioral firewall."""

    persona_id: Literal["ravi", "meera", "arjun"]
    bank_id: str | None = None
    symbol: Literal["BANKNIFTY", "SOLUSDT"]
    side: Literal["LONG", "SHORT"]
    proposed_size: float = Field(gt=0.0)
    stop_present: bool
    stop_r_dist: float = Field(default=1.0, gt=0.0)
    target_r_dist: float = Field(default=1.8, gt=0.0)
    timestamp_ist: str
    daily_pnl_R_so_far: float
    trades_today_so_far: int = Field(ge=0)
    losses_today_so_far: int = Field(ge=0)
    consecutive_losses: int = Field(ge=0)
    consecutive_wins: int = Field(default=0, ge=0)
    minutes_since_last_trade: int | None = None
    last_trade_outcome_R: float | None = None
    market_volatility_regime: str = "NORMAL"
    trader_note: str = ""

    @classmethod
    def from_eval_point(
        cls,
        pt: EvalDecisionPoint,
        *,
        bank_id: str | None = None,
    ) -> OrderRequest:
        """Construct an `OrderRequest` from an evaluation decision point (zero leakage)."""
        ctx = pt.session_context
        return cls(
            persona_id=pt.persona_id,  # type: ignore[arg-type]
            bank_id=bank_id,
            symbol=pt.symbol,
            side=pt.side,
            proposed_size=pt.proposed_size,
            stop_present=pt.stop_present,
            stop_r_dist=pt.stop_r_dist,
            target_r_dist=pt.target_r_dist,
            timestamp_ist=pt.timestamp_ist,
            daily_pnl_R_so_far=ctx.daily_pnl_R_so_far,
            trades_today_so_far=ctx.trades_today_so_far,
            losses_today_so_far=ctx.losses_today_so_far,
            consecutive_losses=ctx.consecutive_losses,
            consecutive_wins=ctx.consecutive_wins,
            minutes_since_last_trade=ctx.minutes_since_last_trade,
            last_trade_outcome_R=ctx.last_trade_outcome_R,
            market_volatility_regime=ctx.market_volatility_regime,
            trader_note=ctx.trader_note,
        )


class EvidenceCitation(BaseModel):
    """Single historical incident date cited to justify a behavioral coaching verdict."""

    date: str
    summary: str
    verified_in_memory: bool = True


class StyleComplianceStat(BaseModel):
    """Empirical compliance breakdown for one coaching style in the active bank."""

    style: CoachingStyle
    shown: int = 0
    complied: int = 0
    compliance_rate: float = 0.0


class RiskFeatures(BaseModel):
    """Neutral deterministic pre-trade session, sizing, and R-risk telemetry (zero planted habits)."""

    persona_id: str
    symbol: str
    date: str
    weekday: str
    time_ist: str
    hour_ist: int
    session_window: Literal["morning", "midday", "afternoon", "evening_night"]
    baseline_size: float
    proposed_size: float
    size_multiplier: float
    is_oversized: bool
    is_heavy_oversized: bool
    stop_present: bool
    estimated_trade_risk_R: float
    projected_daily_pnl_if_stopped_R: float
    is_daily_limit_breached: bool
    is_near_daily_limit: bool
    minutes_since_last_trade: int | None = None
    last_trade_outcome_R: float | None = None
    consecutive_losses: int = 0
    consecutive_wins: int = 0
    trades_today_so_far: int = 0
    losses_today_so_far: int = 0


class LLMVerdictDraft(BaseModel):
    """Subset of verdict fields authored by the LLM before guards & enrichment."""

    decision: FirewallAction
    risk_score: int = Field(ge=0, le=100)
    pattern: str
    recommended_max_size: float = Field(ge=0.0)
    recommended_cooldown_minutes: int = Field(ge=0)
    message: str
    evidence: list[EvidenceCitation] = Field(default_factory=list)


class FirewallVerdict(BaseModel):
    """Authoritative pre-trade behavioral firewall output returned to callers & UI."""

    decision: FirewallAction
    risk_score: int = Field(ge=0, le=100)
    pattern: str
    coaching_style: CoachingStyle
    recommended_max_size: float = Field(ge=0.0)
    recommended_cooldown_minutes: int = Field(ge=0)
    message: str
    evidence: list[EvidenceCitation] = Field(default_factory=list)
    recalled_memories: list[dict[str, Any]] = Field(default_factory=list)
    reflection_summary: str
    memory_mode: Literal["hindsight_cloud", "offline_mirror", "no_memory", "naive_rag"]
    model_used: str
    latency_ms: float = Field(ge=0.0)
    guards_triggered: list[str] = Field(default_factory=list)
    style_stats: list[StyleComplianceStat] = Field(default_factory=list)
    coaching_reason: str = ""


class TradeOutcomeEvent(BaseModel):
    """Realized or overridden trade outcome retained live into Hindsight after decision."""

    persona_id: Literal["ravi", "meera", "arjun"]
    bank_id: str | None = None
    order: OrderRequest
    verdict_decision: FirewallAction
    coaching_style: CoachingStyle
    trader_complied: bool
    outcome_R: float
    stop_removed_in_trade: bool = False
    notes: str = ""
