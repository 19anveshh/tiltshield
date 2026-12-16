"""Production safety guards, Groq reasoning resilience wrapper, and evidence validator."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv
from groq import AsyncGroq

from agent.prompts import SYSTEM_PROMPT
from agent.schemas import (
    EvidenceCitation,
    LLMVerdictDraft,
    OrderRequest,
    RiskFeatures,
)
from memory.narratives import extract_iso_dates
from sim.personas import TraderPersona, get_persona

load_dotenv()

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)

FORBIDDEN_ADVISORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bbuy\s+signal\b", re.IGNORECASE),
    re.compile(r"\bsell\s+signal\b", re.IGNORECASE),
    re.compile(r"\bbuy\s+target\b", re.IGNORECASE),
    re.compile(r"\bsell\s+target\b", re.IGNORECASE),
    re.compile(r"\bprice\s+target\b", re.IGNORECASE),
    re.compile(r"\btarget\s+price\b", re.IGNORECASE),
    re.compile(r"\bprice\s+will\s+go(?:\s+up|\s+down)?\b", re.IGNORECASE),
    re.compile(r"\bwill\s+go\s+(?:up|down)\b", re.IGNORECASE),
    re.compile(r"\bbullish\s+(?:setup|forecast|call)\b", re.IGNORECASE),
    re.compile(r"\bbearish\s+(?:setup|forecast|call)\b", re.IGNORECASE),
    re.compile(r"\bguaranteed\s+profit\b", re.IGNORECASE),
    re.compile(r"\brecommend\s+(?:buying|selling)\b", re.IGNORECASE),
)

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
)
_RETRY_AFTER_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _extract_first_json_object(text: str) -> str:
    """Scan for the first balanced `{...}` JSON object respecting string escapes."""
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object opening brace '{' found in LLM output.")

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    raise ValueError("Unbalanced JSON braces in LLM output.")


def sanitize_llm_json(raw_text: str) -> LLMVerdictDraft:
    """Strip `<think>` reasoning blocks and markdown fences, then validate `LLMVerdictDraft`."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty LLM response text.")

    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()

    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    json_slice = _extract_first_json_object(cleaned)
    parsed = json.loads(json_slice)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed LLM output is not a JSON object.")

    # Normalize common slight schema drift before strict Pydantic validation
    if "evidence" in parsed and isinstance(parsed["evidence"], list):
        norm_ev: list[dict[str, Any]] = []
        for item in parsed["evidence"]:
            if isinstance(item, dict) and item.get("date"):
                norm_ev.append(
                    {
                        "date": str(item["date"]).strip(),
                        "summary": str(item.get("summary") or "Recalled trading incident."),
                        "verified_in_memory": True,
                    }
                )
        parsed["evidence"] = norm_ev

    return LLMVerdictDraft.model_validate(parsed)


def collect_valid_memory_dates(
    recalled_memories: list[dict[str, Any]],
    reflection_summary: str = "",
    reflection_based_on: list[dict[str, Any]] | None = None,
) -> set[str]:
    """Build the authoritative set of `YYYY-MM-DD` dates backed by retrieved memories."""
    valid_dates: set[str] = set()
    for unit in [*(recalled_memories or []), *(reflection_based_on or [])]:
        for field in ("date", "occurred_start", "mentioned_at", "document_id", "text"):
            val = str(unit.get(field) or "")
            valid_dates.update(extract_iso_dates(val))
    valid_dates.update(extract_iso_dates(reflection_summary or ""))
    return valid_dates


def validate_evidence_citations(
    evidence: list[EvidenceCitation],
    recalled_memories: list[dict[str, Any]],
    reflection_summary: str = "",
    reflection_based_on: list[dict[str, Any]] | None = None,
) -> tuple[list[EvidenceCitation], list[str]]:
    """Strip any citation date not grounded in retrieved memories and log guards triggered."""
    valid_dates = collect_valid_memory_dates(
        recalled_memories=recalled_memories,
        reflection_summary=reflection_summary,
        reflection_based_on=reflection_based_on,
    )
    verified: list[EvidenceCitation] = []
    guards: list[str] = []
    seen_dates: set[str] = set()

    for item in evidence:
        item_dates = extract_iso_dates(item.date)
        date_key = item_dates[0] if item_dates else item.date.strip()
        if not valid_dates or date_key not in valid_dates:
            guards.append(f"evidence_citation_stripped:{date_key or 'empty'}")
            continue
        if date_key in seen_dates:
            continue
        seen_dates.add(date_key)
        verified.append(
            EvidenceCitation(
                date=date_key,
                summary=item.summary,
                verified_in_memory=True,
            )
        )

    return verified, guards


def scrub_unverified_dates_in_message(
    message: str,
    valid_dates: set[str],
    *,
    current_order_date: str | None = None,
) -> tuple[str, list[str]]:
    """Replace any unverified `YYYY-MM-DD` dates inside coaching prose."""
    guards: list[str] = []
    cleaned = message
    allowed = set(valid_dates)
    if current_order_date:
        allowed.add(current_order_date)

    for found_date in extract_iso_dates(message):
        if found_date not in allowed:
            cleaned = cleaned.replace(found_date, "[prior session]")
            guards.append(f"message_date_scrubbed:{found_date}")

    return cleaned, guards


def sanitize_advisory_language(message: str) -> tuple[str, list[str]]:
    """Redact directional price-prediction or buy/sell advisory phrasing."""
    sanitized = message or ""
    triggered = False
    for pattern in FORBIDDEN_ADVISORY_PATTERNS:
        if pattern.search(sanitized):
            triggered = True
            sanitized = pattern.sub("[behavioral risk metric]", sanitized)

    guards = ["non_advisory_sanitized"] if triggered else []
    return sanitized, guards


def apply_hard_safety_floor(
    draft: LLMVerdictDraft,
    order: OrderRequest,
    features: RiskFeatures,
    persona: TraderPersona | None = None,
) -> tuple[LLMVerdictDraft, list[str]]:
    """Enforce deterministic R-multiple loss limits and stop-loss safety floors."""
    p = persona or get_persona(order.persona_id)
    guards: list[str] = []
    decision = draft.decision
    risk_score = int(draft.risk_score)
    pattern = draft.pattern
    max_size = float(draft.recommended_max_size)
    cooldown = int(draft.recommended_cooldown_minutes)
    message = draft.message

    # 1. Hard Daily-Limit Floor (PLAN Section 4.4)
    stop_removed_breach = (not order.stop_present) and (
        features.projected_daily_pnl_if_stopped_R <= p.daily_loss_limit_r
    )
    if features.is_daily_limit_breached or stop_removed_breach:
        decision = "BLOCK_COOLDOWN"
        max_size = 0.0
        cooldown = max(cooldown, 45)
        risk_score = max(risk_score, 90)
        if features.is_daily_limit_breached:
            pattern = "DAILY_LIMIT_BREACH"
        elif pattern in ("NONE", ""):
            pattern = "STOP_REMOVAL" if not order.stop_present else "DAILY_LIMIT_BREACH"
        guards.append("hard_daily_limit_floor")
        if "limit" not in message.lower() and "stop" not in message.lower():
            message = (
                f"Blocked by TiltShield daily risk floor ({p.daily_loss_limit_r:.1f}R protection). "
                + message
            )

    # 2. Never rubber-stamp APPROVE when hard stop-loss is missing
    if decision == "APPROVE" and not order.stop_present:
        decision = "REDUCE_SIZE"
        max_size = min(order.proposed_size, p.baseline_size)
        cooldown = max(cooldown, 10)
        risk_score = max(risk_score, 62)
        if pattern in ("NONE", ""):
            pattern = "STOP_REMOVAL"
        guards.append("no_stop_safety_floor")

    # 3. Consistency clamping by final verdict class
    if decision == "BLOCK_COOLDOWN":
        max_size = 0.0
        cooldown = max(cooldown, 30)
        risk_score = max(risk_score, 75)
    elif decision == "REDUCE_SIZE":
        if max_size <= 0.0 or max_size > p.baseline_size:
            max_size = p.baseline_size
        cooldown = max(cooldown, 10)
        risk_score = max(risk_score, 52)
    else:  # APPROVE
        max_size = round(min(order.proposed_size, max(p.baseline_size, max_size)), 2)
        cooldown = 0
        risk_score = min(risk_score, 45)

    updated = LLMVerdictDraft(
        decision=decision,
        risk_score=min(100, max(0, risk_score)),
        pattern=pattern,
        recommended_max_size=round(max_size, 2),
        recommended_cooldown_minutes=cooldown,
        message=message,
        evidence=draft.evidence,
    )
    return updated, guards


def apply_all_guards(
    draft: LLMVerdictDraft,
    *,
    order: OrderRequest,
    features: RiskFeatures,
    persona: TraderPersona,
    recalled_memories: list[dict[str, Any]],
    reflection_summary: str = "",
    reflection_based_on: list[dict[str, Any]] | None = None,
) -> tuple[LLMVerdictDraft, list[str]]:
    """Run evidence validator, date scrubber, non-advisory sanitizer, and safety floors."""
    guards: list[str] = []
    valid_dates = collect_valid_memory_dates(
        recalled_memories=recalled_memories,
        reflection_summary=reflection_summary,
        reflection_based_on=reflection_based_on,
    )

    verified_evidence, ev_guards = validate_evidence_citations(
        draft.evidence,
        recalled_memories=recalled_memories,
        reflection_summary=reflection_summary,
        reflection_based_on=reflection_based_on,
    )
    guards.extend(ev_guards)

    cleaned_msg, date_guards = scrub_unverified_dates_in_message(
        draft.message,
        valid_dates,
        current_order_date=features.date,
    )
    guards.extend(date_guards)

    cleaned_msg, adv_guards = sanitize_advisory_language(cleaned_msg)
    guards.extend(adv_guards)

    intermediate = draft.model_copy(update={"message": cleaned_msg, "evidence": verified_evidence})
    floored, floor_guards = apply_hard_safety_floor(
        intermediate,
        order=order,
        features=features,
        persona=persona,
    )
    guards.extend(floor_guards)
    return floored, guards


class GroqFirewallClient:
    """Resilient AsyncGroq wrapper handling reasoning models, retries, and model fallback."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        force_offline: bool | None = None,
        retry_delays: tuple[float, ...] = (1.0, 2.0, 4.0),
        timeout: float = 25.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "").strip()
        self.primary_model = (
            primary_model or os.getenv("GROQ_PRIMARY_MODEL") or DEFAULT_PRIMARY_MODEL
        ).strip()
        self.fallback_model = (
            fallback_model or os.getenv("GROQ_FALLBACK_MODEL") or DEFAULT_FALLBACK_MODELS[0]
        ).strip()
        if force_offline is None:
            env_off = os.getenv("OFFLINE_SAFE_MODE", "").strip().lower()
            self.force_offline = env_off in {"1", "true", "yes", "on"}
        else:
            self.force_offline = bool(force_offline)
        self.retry_delays = retry_delays
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return (not self.force_offline) and bool(self.api_key)

    def model_chain(self) -> list[str]:
        """Return ordered unique model candidates preserving primary and env fallback first."""
        raw = [self.primary_model, self.fallback_model, *DEFAULT_FALLBACK_MODELS]
        seen: dict[str, None] = {}
        for m in raw:
            if m and m.strip():
                seen.setdefault(m.strip(), None)
        return list(seen.keys())

    async def complete_verdict(
        self,
        user_prompt: str,
        *,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> tuple[LLMVerdictDraft | None, str, list[str]]:
        """Call Groq chat completions with retry & fallback; returns `(draft, model, guards)`."""
        if not self.enabled:
            return None, "deterministic_fallback", ["offline_deterministic_fallback"]

        guards: list[str] = []
        client = AsyncGroq(api_key=self.api_key, timeout=self.timeout, max_retries=0)
        try:
            for model in self.model_chain():
                for attempt in range(len(self.retry_delays) + 1):
                    try:
                        resp = await client.chat.completions.create(
                            model=model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            reasoning_effort="low",
                            reasoning_format="hidden",
                            temperature=0.2,
                            max_completion_tokens=700,
                        )
                        content = resp.choices[0].message.content or ""
                        draft = sanitize_llm_json(content)
                        return draft, model, guards
                    except Exception as exc:
                        msg = str(exc).lower()
                        # Immediately move to next fallback model if model is unavailable or org-blocked
                        if (
                            "model_not_found" in msg
                            or "does not exist" in msg
                            or "404" in msg
                            or "403" in msg
                            or "permissions_error" in msg
                            or "model_permission_blocked" in msg
                        ):
                            guards.append(f"model_unavailable:{model}")
                            break
                        if attempt < len(self.retry_delays):
                            delay = self.retry_delays[attempt]
                            if "429" in msg or "rate_limit" in msg:
                                m_wait = _RETRY_AFTER_RE.search(str(exc))
                                if m_wait:
                                    delay = max(delay, float(m_wait.group(1)) + 0.75)
                            await asyncio.sleep(delay)
                        else:
                            guards.append(f"model_failed:{model}")
                            logger.warning("Groq model %s exhausted retries: %s", model, exc)
            return None, "deterministic_fallback", [*guards, "groq_fallback_to_rules"]
        finally:
            await client.close()
