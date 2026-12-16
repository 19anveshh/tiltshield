"""Production system & user prompt templates for TiltShield pre-trade behavioral coaching."""

from __future__ import annotations

import json
from typing import Any

from agent.schemas import OrderRequest, RiskFeatures, StyleComplianceStat
from sim.personas import CoachingStyle, TraderPersona

SYSTEM_PROMPT = """You are TiltShield, a pre-trade behavioral risk firewall for one derivatives trader.
STRICT RULES:
1. NEVER predict price, suggest market direction, pick tickers, or give financial advice.
2. Evaluate behavioral risk and R-multiple capital protection ONLY.
3. Cite ONLY dates (YYYY-MM-DD) and R-values explicitly present in RECALLED_MEMORIES or REFLECTION_PROFILE. When RECALLED_MEMORIES is non-empty and relevant to the warning, always include 1-3 grounded items in `evidence` (do NOT leave `evidence=[]`). If cold start with no memories, leave `evidence=[]`.
4. Adapt your message to the requested COACHING_STYLE:
   - generic_reminder: brief, neutral risk hygiene reminder.
   - own_history_cited: directly reference the trader's exact recalled dates, R-losses, and improving progress (if any).
   - cooldown_plus_size_cap: firm, concrete structural prescription naming exact cooldown minutes, max lot/SOL cap, and matching past incident dates from RECALLED_MEMORIES.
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
    """Render structured user payload combining order, deterministic features, and memory."""
    compact_memories = [
        {
            "date": m.get("date"),
            "type": m.get("type", "experience"),
            "tags": (m.get("tags") or [])[:5],
            "text": str(m.get("text") or "")[:450],
        }
        for m in recalled_memories[:6]
    ]

    payload = {
        "trader_profile": {
            "persona_id": persona.persona_id,
            "display_name": persona.display_name,
            "instrument": persona.instrument,
            "baseline_size": f"{persona.baseline_size} {persona.size_unit}",
            "one_r_value": persona.one_r_value,
            "currency": persona.currency,
            "daily_loss_limit_R": persona.daily_loss_limit_r,
        },
        "order_request": order.model_dump(mode="json"),
        "deterministic_risk_features": features.model_dump(mode="json"),
        "requested_coaching_style": {
            "style": coaching_style,
            "selection_reason": coaching_reason,
            "empirical_style_stats": [s.model_dump(mode="json") for s in style_stats],
        },
        "recalled_memories": compact_memories,
        "reflection_profile": reflection_summary[:1200],
    }
    return (
        "Evaluate the proposed trade strictly for behavioral & R-multiple risk and return JSON:\n"
        + json.dumps(payload, indent=2)
    )
