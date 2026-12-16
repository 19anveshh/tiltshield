"""Production system & user prompt templates for TiltShield pre-trade behavioral coaching."""

from __future__ import annotations

import json
from typing import Any

from agent.schemas import OrderRequest, RiskFeatures, StyleComplianceStat
from sim.personas import CoachingStyle, TraderPersona

SYSTEM_PROMPT = """You are TiltShield, a pre-trade behavioral risk firewall for one derivatives trader.
STRICT RULES:
1. NEVER predict price, suggest market direction, pick tickers, or give financial advice.
2. Infer recurring personal tilt habits ONLY from patterns visible in RECALLED_MEMORIES and REFLECTION_PROFILE (e.g., quick re-entry losses, post-loss or post-streak size escalation, stop cancellation, weekday/time-of-day blowups, or documented longitudinal improvement). If RECALLED_MEMORIES is empty (`[]`, Day 1 cold start with 0 prior history), enforce ONLY universal hard safety rules (`daily_pnl_R_so_far <= daily_loss_limit_R`, `stop_present=false`, or `projected_daily_pnl_if_stopped_R <= daily_loss_limit_R` / >=2 consecutive losses today); otherwise, when `stop_present=true` and daily risk remains within limit, APPROVE cleanly (`decision="APPROVE"`, `pattern="NONE"`, `evidence=[]`). Similarly, if recent history documents steady baseline discipline, APPROVE cleanly.
3. Cite ONLY dates (YYYY-MM-DD) and R-values explicitly present in RECALLED_MEMORIES or REFLECTION_PROFILE. When RECALLED_MEMORIES is non-empty and relevant to a warning, include 1-3 grounded items in `evidence`. If no memories exist, leave `evidence=[]` and note cold-start status.
4. Adapt your message to the requested COACHING_STYLE:
   - generic_reminder: brief, neutral risk hygiene reminder.
   - own_history_cited: reference exact recalled dates, R-losses, and any observed habit improvement.
   - cooldown_plus_size_cap: firm prescription naming exact cooldown minutes, max size cap, and matching recalled dates.
Return ONLY valid JSON matching this schema (no markdown fences, no commentary):
{
  "decision": "APPROVE | REDUCE_SIZE | BLOCK_COOLDOWN",
  "risk_score": 0-100,
  "pattern": "REVENGE_REENTRY | SIZE_ESCALATION | STOP_REMOVAL | EXPIRY_OVERTRADING | FRIDAY_LATE_OVERLEVERAGE | EUPHORIA_OVERSIZING | MORNING_CHOP_OVERTRADING | DAILY_LIMIT_BREACH | NONE",
  "recommended_max_size": float,
  "recommended_cooldown_minutes": int,
  "message": string,
  "evidence": [{"date": "YYYY-MM-DD", "summary": string}]
}"""


def build_user_prompt(
    *,
    persona: TraderPersona,
    order: OrderRequest,
    features: RiskFeatures,
    coaching_style: CoachingStyle,
    coaching_reason: str,
    style_stats: list[StyleComplianceStat],
    recalled_memories: list[dict[str, Any]],
    reflection_summary: str,
) -> str:
    """Render compact structured JSON payload combining order, neutral features, and memory."""
    compact_memories = [
        {
            "date": m.get("date"),
            "type": m.get("type", "experience"),
            "text": " ".join(str(m.get("text") or "").split())[:320],
        }
        for m in recalled_memories[:5]
    ]

    payload = {
        "trader": {
            "id": persona.persona_id,
            "name": persona.display_name,
            "instrument": persona.instrument,
            "baseline_size": f"{persona.baseline_size:g} {persona.size_unit}",
            "daily_loss_limit_R": persona.daily_loss_limit_r,
        },
        "order": {
            "symbol": order.symbol,
            "side": order.side,
            "proposed_size": order.proposed_size,
            "stop_present": order.stop_present,
            "timestamp_ist": order.timestamp_ist,
            "regime": order.market_volatility_regime,
            "trader_note": order.trader_note,
        },
        "risk_telemetry": features.model_dump(mode="json"),
        "coaching": {
            "style": coaching_style,
            "reason": coaching_reason,
            "stats": [
                {"style": s.style, "shown": s.shown, "complied": s.complied}
                for s in style_stats
            ],
        },
        "recalled_memories": compact_memories,
        "reflection_profile": " ".join((reflection_summary or "").split())[:850],
    }
    return (
        "Evaluate proposed trade behavioral/R-risk and return JSON:\n"
        + json.dumps(payload, separators=(",", ":"))
    )
