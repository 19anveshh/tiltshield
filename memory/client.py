"""Dual-mode Hindsight Cloud gateway with seamless deterministic LocalMemoryMirror fallback.

Supports:
  1. Async FastAPI / agent operations (`aretain`, `arecall`, `areflect`, `alist_memories`, etc.)
  2. Sync CLI helpers (`retain`, `recall`, `reflect`, etc.)
  3. Automatic write-through to `data/memory_mirror/<bank_id>.json` and seamless fallback
     whenever `OFFLINE_SAFE_MODE=true` or Hindsight Cloud is unreachable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from hindsight_client import Hindsight

from memory.bank_config import (
    DAY1_EMPTY_BANK_ID,
    DIRECTIVE_SPECS,
    MENTAL_MODEL_SPECS,
    ensure_bank_configured,
    resolve_bank_display_name,
)
from memory.narratives import extract_iso_dates
from sim.personas import COACHING_STYLES

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIRROR_DIR = PROJECT_ROOT / "data" / "memory_mirror"
DEFAULT_HINDSIGHT_URL = "https://api.hindsight.vectorize.io"

_TOKEN_RE = re.compile(r"[a-z0-9_:-]+")
_MORNING_COUNT_RE = re.compile(r"\((\d+)\s+before\s+12:00\s+IST\)")
_PNL_R_RE = re.compile(r"for\s+([+-]?\d+(?:\.\d+)?)R\b")
_GAP_TRADE_RE = re.compile(r"\((\d+)m after ([+-]?\d+(?:\.\d+)?)R trade\).*?:\s*([+-]?\d+(?:\.\d+)?)R")
_MULT_OUTCOME_RE = re.compile(r"\((\d+(?:\.\d+)?)x baseline\),.*?:\s*([+-]?\d+(?:\.\d+)?)R")
_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "has",
        "have",
        "from",
        "into",
        "what",
        "past",
        "today",
        "baseline",
        "trader",
        "note",
        "trade",
        "trades",
        "ist",
        "match",
        "style",
        "coaching",
    }
)


def _is_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in {"1", "true", "yes", "on"}


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall((text or "").lower())
        if len(tok) >= 3 and tok not in _STOP_WORDS
    }


IST_TZ = timezone(timedelta(hours=5, minutes=30))


def _extract_primary_date(entry: dict[str, Any]) -> str | None:
    if entry.get("date"):
        dates = extract_iso_dates(str(entry["date"]))
        if dates:
            return dates[0]
    for key in ("occurred_start", "timestamp", "mentioned_at"):
        raw = str(entry.get(key) or "").strip()
        if not raw:
            continue
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.astimezone(IST_TZ)
            return dt.date().isoformat()
        except ValueError:
            dates = extract_iso_dates(raw)
            if dates:
                return dates[0]
    for key in ("document_id", "text"):
        dates = extract_iso_dates(str(entry.get(key) or ""))
        if dates:
            return dates[0]
    return None


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return {k: v for k, v in vars(obj).items() if not k.startswith("_")}


class LocalMemoryMirror:
    """Persistent file-backed Hindsight mirror implementing lexical + temporal + tag recall."""

    def __init__(self, mirror_dir: Path = MIRROR_DIR) -> None:
        self.mirror_dir = Path(mirror_dir)
        self.mirror_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}

    def _bank_path(self, bank_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", bank_id)
        return self.mirror_dir / f"{safe}.json"

    def _default_bank_payload(self, bank_id: str, persona_id: str | None = None) -> dict[str, Any]:
        return {
            "bank_id": bank_id,
            "display_name": resolve_bank_display_name(bank_id, persona_id),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "directives": [
                {
                    "name": d["name"],
                    "priority": d["priority"],
                    "content": d["content"],
                    "is_active": True,
                    "tags": list(d["tags"]),
                }
                for d in DIRECTIVE_SPECS
            ],
            "mental_models": [
                {
                    "id": m["id"],
                    "name": m["name"],
                    "source_query": m["source_query"],
                    "content": "",
                    "tags": list(m.get("tags") or []),
                }
                for m in MENTAL_MODEL_SPECS
            ],
            "memories": [],
        }

    def _load_bank(self, bank_id: str, persona_id: str | None = None) -> dict[str, Any]:
        if bank_id in self._cache:
            return self._cache[bank_id]
        path = self._bank_path(bank_id)
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            data = self._default_bank_payload(bank_id, persona_id)
        self._cache[bank_id] = data
        return data

    def _save_bank(self, bank_id: str, data: dict[str, Any]) -> None:
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._cache[bank_id] = data
        path = self._bank_path(bank_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def ensure_bank(self, bank_id: str, persona_id: str | None = None) -> dict[str, Any]:
        """Create mirror bank file if missing and return summary."""
        data = self._load_bank(bank_id, persona_id)
        if not self._bank_path(bank_id).is_file():
            self._save_bank(bank_id, data)
        return {
            "bank_id": bank_id,
            "name": data["display_name"],
            "memory_mode": "offline_mirror",
        }

    def clear_bank(self, bank_id: str, persona_id: str | None = None) -> None:
        """Reset mirror memories for a bank (keeps directives & mental model shells)."""
        data = self._default_bank_payload(bank_id, persona_id)
        self._save_bank(bank_id, data)

    def retain(
        self,
        bank_id: str,
        content: str,
        *,
        timestamp: str | None = None,
        document_id: str | None = None,
        tags: list[str] | None = None,
        context: str | None = None,
        metadata: dict[str, str] | None = None,
        fact_type: str = "experience",
    ) -> dict[str, Any]:
        """Idempotently store a memory unit in the local JSON mirror."""
        data = self._load_bank(bank_id)
        if bank_id == DAY1_EMPTY_BANK_ID:
            raise ValueError("Cannot retain historical memories into tiltshield_day1_empty baseline bank.")

        clean_tags = list(dict.fromkeys(str(t) for t in (tags or [])))
        ts_val = str(timestamp) if timestamp else datetime.now(timezone.utc).isoformat()
        unit_id = document_id or f"mem_{len(data['memories']) + 1:05d}"

        record = {
            "id": unit_id,
            "document_id": document_id,
            "text": content,
            "type": fact_type,
            "context": context or "",
            "occurred_start": ts_val,
            "mentioned_at": ts_val,
            "date": _extract_primary_date({"occurred_start": ts_val, "document_id": document_id, "text": content}),
            "tags": clean_tags,
            "metadata": dict(metadata or {}),
            "consolidation_state": "done",
        }

        memories: list[dict[str, Any]] = data["memories"]
        replaced = False
        if document_id:
            for idx, existing in enumerate(memories):
                if existing.get("document_id") == document_id:
                    memories[idx] = record
                    replaced = True
                    break
        if not replaced:
            memories.append(record)

        memories.sort(key=lambda m: str(m.get("occurred_start") or ""))
        self._save_bank(bank_id, data)
        return {"success": True, "unit_id": unit_id, "memory_mode": "offline_mirror"}

    def _score_memory(
        self,
        mem: dict[str, Any],
        query: str,
        query_tokens: set[str],
        requested_tags: set[str] | None = None,
    ) -> float:
        text = str(mem.get("text") or "")
        text_lower = text.lower()
        mem_tokens = _tokenize(text)
        mem_tags = {str(t).lower() for t in (mem.get("tags") or [])}

        if requested_tags and not (mem_tags & requested_tags):
            return -1.0

        overlap = len(query_tokens & mem_tokens)
        score = overlap * 1.4

        q_lower = query.lower()
        for day_name in ("monday", "tuesday", "wednesday", "thursday", "friday"):
            if day_name in q_lower and day_name in text_lower:
                score += 2.2

        # Pure temporal & observable execution parity (no label tags)
        if ("21:" in q_lower or "22:" in q_lower or "23:" in q_lower) and any(
            hr in text_lower for hr in ("- 21:", "- 22:", "- 23:", " 21:", " 22:")
        ):
            score += 2.2

        if ("09:" in q_lower or "10:" in q_lower or "11:" in q_lower) and any(
            hr in text_lower for hr in ("- 09:", "- 10:", "- 11:")
        ):
            score += 1.6

        if "stop_present=false" in q_lower and ("cancelled hard stop-loss" in text_lower or "without hard stop" in text_lower):
            score += 2.8

        if ("minutes since" in q_lower) and "m after -" in text_lower:
            score += 2.0

        if any(m in q_lower for m in ("1.5x", "2x", "2.5x")) and any(
            m in text_lower for m in ("1.5x baseline", "2x baseline", "2.5x baseline")
        ):
            score += 1.8

        if "type:intervention" in mem_tags:
            score += 0.7

        if "breached" in text_lower:
            score += 1.5

        date_str = str(mem.get("date") or "")
        if date_str >= "2026-11-15":
            score += 0.35

        return round(score, 4)

    def recall(
        self,
        bank_id: str,
        query: str,
        *,
        limit: int = 8,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Recall ranked matching memory units from the local mirror."""
        data = self._load_bank(bank_id)
        memories: list[dict[str, Any]] = data.get("memories", [])
        if not memories:
            return {"results": [], "memory_mode": "offline_mirror", "total_bank_memories": 0}

        q_tokens = _tokenize(query)
        req_tags = {t.lower() for t in tags} if tags else None

        scored: list[tuple[float, dict[str, Any]]] = []
        for mem in memories:
            s = self._score_memory(mem, query, q_tokens, req_tags)
            if s > 0.0:
                scored.append((s, mem))

        scored.sort(key=lambda item: (item[0], str(item[1].get("occurred_start") or "")), reverse=True)
        results: list[dict[str, Any]] = []
        for s, mem in scored[:limit]:
            entry = dict(mem)
            entry["score"] = s
            results.append(entry)

        return {
            "results": results,
            "memory_mode": "offline_mirror",
            "total_bank_memories": len(memories),
        }

    def list_memories(
        self,
        bank_id: str,
        *,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List stored memory units matching optional tags or type."""
        data = self._load_bank(bank_id)
        items: list[dict[str, Any]] = list(data.get("memories", []))
        if memory_type:
            items = [m for m in items if m.get("type") == memory_type]
        if tags:
            req = {t.lower() for t in tags}
            items = [m for m in items if {str(t).lower() for t in (m.get("tags") or [])} & req]
        total = len(items)
        return {
            "items": items[offset : offset + limit],
            "total": total,
            "limit": limit,
            "offset": offset,
            "memory_mode": "offline_mirror",
        }

    def synthesize_observations(self, bank_id: str) -> list[dict[str, Any]]:
        """Derive label-free behavioral observations directly from retained raw session/intervention telemetry."""
        data = self._load_bank(bank_id)
        memories: list[dict[str, Any]] = data.get("memories", [])
        if not memories:
            return []

        sessions = [m for m in memories if "type:session" in (m.get("tags") or []) or "[SESSION " in str(m.get("text") or "") or "[LIVE TRADE " in str(m.get("text") or "")]
        interventions = [m for m in memories if "type:intervention" in (m.get("tags") or []) or "[INTERVENTION " in str(m.get("text") or "")]

        quick_post_loss_count = 0
        quick_post_loss_sum = 0.0
        oversized_count = 0
        oversized_sum = 0.0
        cancelled_stop_count = 0
        friday_late_count = 0
        breach_dates: list[str] = []
        morning_counts: list[int] = []

        for s in sessions:
            text = str(s.get("text") or "")
            date_str = str(s.get("date") or "")
            for gap_s, prev_r_s, out_r_s in _GAP_TRADE_RE.findall(text):
                if int(gap_s) <= 15 and float(prev_r_s) <= -0.5:
                    quick_post_loss_count += 1
                    quick_post_loss_sum += float(out_r_s)
            for mult_s, out_r_s in _MULT_OUTCOME_RE.findall(text):
                if float(mult_s) >= 1.5:
                    oversized_count += 1
                    oversized_sum += float(out_r_s)
            cancelled_stop_count += text.count("cancelled hard stop-loss")
            if "friday" in text.lower() and ("- 21:" in text or "- 22:" in text or "- 23:" in text):
                friday_late_count += 1

            m_pnl = _PNL_R_RE.search(text)
            if "BREACHED" in text or (m_pnl and float(m_pnl.group(1)) <= -3.0):
                if date_str:
                    breach_dates.append(date_str)
            m_morn = _MORNING_COUNT_RE.search(text)
            if m_morn:
                morning_counts.append(int(m_morn.group(1)))

        observations: list[dict[str, Any]] = []
        stats_parts: list[str] = []
        if quick_post_loss_count:
            stats_parts.append(
                f"re-entries <=15m post-loss occurred {quick_post_loss_count}x (net {quick_post_loss_sum:+.2f}R)"
            )
        if oversized_count:
            stats_parts.append(
                f"oversized >=1.5x entries occurred {oversized_count}x (net {oversized_sum:+.2f}R)"
            )
        if cancelled_stop_count:
            stats_parts.append(f"hard stop cancellations={cancelled_stop_count}x")
        if friday_late_count:
            stats_parts.append(f"Friday >=21:00 IST sessions={friday_late_count}")
        if stats_parts:
            observations.append(
                {
                    "id": "obs_behavioral_telemetry",
                    "type": "observation",
                    "text": f"Observed risk patterns across {len(sessions)} sessions: " + "; ".join(stats_parts) + ".",
                }
            )
        if breach_dates:
            dates_str = ", ".join(sorted(dict.fromkeys(breach_dates))[:6])
            observations.append(
                {
                    "id": "obs_breach_dates",
                    "type": "observation",
                    "text": f"Sessions crossing -3.0R daily loss threshold: {dates_str}.",
                }
            )
        if len(morning_counts) >= 12:
            mid = len(morning_counts) // 2
            early_avg = sum(morning_counts[:mid]) / max(1, len(morning_counts[:mid]))
            late_avg = sum(morning_counts[mid:]) / max(1, len(morning_counts[mid:]))
            if early_avg > 1.2 and late_avg < early_avg * 0.55:
                drop_pct = ((early_avg - late_avg) / early_avg) * 100.0
                observations.append(
                    {
                        "id": "obs_belief_revision",
                        "type": "observation",
                        "text": (
                            f"Longitudinal behavioral shift: morning trades fell from {early_avg:.2f}/day "
                            f"in earlier sessions to {late_avg:.2f}/day in recent sessions (-{drop_pct:.1f}%)."
                        ),
                    }
                )

        if interventions:
            style_summary: list[str] = []
            for style in COACHING_STYLES:
                shown = 0
                complied = 0
                for iv in interventions:
                    txt = str(iv.get("text") or "")
                    tags_lower = [str(t).lower() for t in (iv.get("tags") or [])]
                    if f"style:{style}" in tags_lower or f"style={style}" in txt:
                        shown += 1
                        if "complied:true" in tags_lower or "Trader COMPLIED" in txt:
                            complied += 1
                if shown > 0:
                    style_summary.append(f"{style}: {complied}/{shown} ({complied/shown:.0%})")
            if style_summary:
                observations.append(
                    {
                        "id": "obs_coaching_compliance",
                        "type": "observation",
                        "text": "Empirical coaching compliance: " + "; ".join(style_summary) + ".",
                    }
                )

        return observations

    def reflect(self, bank_id: str, query: str) -> dict[str, Any]:
        """Return synthesized reflection and supporting memory units from the local mirror."""
        data = self._load_bank(bank_id)
        memories = data.get("memories", [])
        if not memories:
            return {
                "text": (
                    "Cold-start bank with 0 retained trading sessions or interventions. "
                    "No personal behavioral patterns or coaching style history exist yet."
                ),
                "based_on": [],
                "observations": [],
                "memory_mode": "offline_mirror",
            }

        observations = self.synthesize_observations(bank_id)
        recalled = self.recall(bank_id, query, limit=6)["results"]
        obs_text = " ".join(o["text"] for o in observations)
        if not obs_text:
            obs_text = f"{len(memories)} historical units stored; recent entries cited for context."

        # Persist updated synthesized summary on mirror mental models
        for mm in data.get("mental_models", []):
            if mm.get("id") == "top_behavioral_leaks":
                mm["content"] = obs_text
            elif mm.get("id") == "effective_coaching_style":
                coaching_obs = [o["text"] for o in observations if o["id"] == "obs_coaching_compliance"]
                mm["content"] = coaching_obs[0] if coaching_obs else obs_text

        return {
            "text": obs_text,
            "based_on": recalled,
            "observations": observations,
            "memory_mode": "offline_mirror",
        }

    def get_bank_stats(self, bank_id: str, persona_id: str | None = None) -> dict[str, Any]:
        """Return memory counts, directives, observations, and mental models for UI inspection."""
        data = self._load_bank(bank_id, persona_id)
        observations = self.synthesize_observations(bank_id)
        memories = data.get("memories", [])
        sessions = [m for m in memories if "type:session" in (m.get("tags") or [])]
        interventions = [m for m in memories if "type:intervention" in (m.get("tags") or [])]
        return {
            "bank_id": bank_id,
            "display_name": data.get("display_name") or resolve_bank_display_name(bank_id, persona_id),
            "memory_mode": "offline_mirror",
            "total_memories": len(memories),
            "session_count": len(sessions),
            "intervention_count": len(interventions),
            "pending_consolidation": 0,
            "directives": data.get("directives", []),
            "mental_models": data.get("mental_models", []),
            "observations": observations,
        }


class MemoryGateway:
    """Unified async + sync gateway over Hindsight Cloud and LocalMemoryMirror."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        mirror_dir: Path = MIRROR_DIR,
        force_offline: bool | None = None,
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("HINDSIGHT_API_KEY", "").strip()
        self.base_url = (base_url or os.getenv("HINDSIGHT_URL") or DEFAULT_HINDSIGHT_URL).strip()
        if force_offline is None:
            self.force_offline = _is_truthy(os.getenv("OFFLINE_SAFE_MODE"))
        else:
            self.force_offline = bool(force_offline)
        self.timeout = timeout
        self.mirror = LocalMemoryMirror(mirror_dir=mirror_dir)
        self._loop_clients: dict[int, Hindsight] = {}

    @property
    def cloud_enabled(self) -> bool:
        return (not self.force_offline) and bool(self.api_key)

    def _get_client(self) -> Hindsight:
        loop_id = id(asyncio.get_running_loop())
        client = self._loop_clients.get(loop_id)
        if client is None:
            client = Hindsight(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)
            self._loop_clients[loop_id] = client
        return client

    async def aclose(self) -> None:
        """Close any Hindsight HTTP clients opened on the current event loop."""
        try:
            loop_id = id(asyncio.get_running_loop())
            client = self._loop_clients.pop(loop_id, None)
            if client is not None:
                await client.aclose()
        except RuntimeError:
            pass

    async def adelete_bank(self, bank_id: str) -> dict[str, Any]:
        """Delete a bank from Hindsight Cloud (if enabled) and wipe its local mirror."""
        path = self.mirror._bank_path(bank_id)
        if path.is_file():
            path.unlink()
        self.mirror._cache.pop(bank_id, None)
        if not self.cloud_enabled:
            return {"bank_id": bank_id, "deleted": True, "memory_mode": "offline_mirror"}
        try:
            hs = self._get_client()
            await hs.adelete_bank(bank_id=bank_id)
            return {"bank_id": bank_id, "deleted": True, "memory_mode": "hindsight_cloud"}
        except Exception as exc:
            msg = str(exc).lower()
            if "404" in msg or "not found" in msg:
                return {"bank_id": bank_id, "deleted": False, "reason": "not_found", "memory_mode": "hindsight_cloud"}
            logger.warning("Hindsight adelete_bank warning (%s): %s", bank_id, exc)
            return {"bank_id": bank_id, "deleted": False, "error": str(exc), "memory_mode": "hindsight_cloud"}

    async def aensure_bank(
        self,
        bank_id: str,
        persona_id: str | None = None,
        *,
        create_mental_models: bool = True,
    ) -> dict[str, Any]:
        """Configure a bank on both Hindsight Cloud (when enabled) and LocalMemoryMirror."""
        mirror_info = self.mirror.ensure_bank(bank_id, persona_id)
        if not self.cloud_enabled:
            return mirror_info
        try:
            hs = self._get_client()
            info = await ensure_bank_configured(
                hs,
                bank_id=bank_id,
                persona_id=persona_id,
                create_mental_models=create_mental_models,
            )
            info["memory_mode"] = "hindsight_cloud"
            return info
        except Exception as exc:
            logger.warning("Hindsight ensure_bank fallback (%s): %s", bank_id, exc)
            mirror_info["cloud_error"] = str(exc)
            return mirror_info

    async def aretain(
        self,
        bank_id: str,
        content: str,
        *,
        timestamp: str | None = None,
        document_id: str | None = None,
        tags: list[str] | None = None,
        context: str | None = None,
        metadata: dict[str, str] | None = None,
        retain_async: bool = False,
    ) -> dict[str, Any]:
        """Retain one narrative into LocalMemoryMirror and Hindsight Cloud (when enabled)."""
        mirror_res = self.mirror.retain(
            bank_id,
            content,
            timestamp=timestamp,
            document_id=document_id,
            tags=tags,
            context=context,
            metadata=metadata,
        )
        if not self.cloud_enabled:
            return mirror_res
        try:
            hs = self._get_client()
            resp = await hs.aretain(
                bank_id=bank_id,
                content=content,
                timestamp=timestamp,
                context=context,
                document_id=document_id,
                metadata=metadata,
                tags=tags,
                retain_async=retain_async,
            )
            return {
                "success": bool(getattr(resp, "success", True)),
                "bank_id": bank_id,
                "document_id": document_id,
                "items_count": getattr(resp, "items_count", 1),
                "operation_id": getattr(resp, "operation_id", None),
                "memory_mode": "hindsight_cloud",
            }
        except Exception as exc:
            logger.warning("Hindsight aretain fallback (%s): %s", bank_id, exc)
            mirror_res["cloud_error"] = str(exc)
            return mirror_res

    async def aretain_batch(
        self,
        bank_id: str,
        items: list[dict[str, Any]],
        *,
        document_id: str | None = None,
        document_tags: list[str] | None = None,
        retain_async: bool = False,
    ) -> dict[str, Any]:
        """Batch-retain memory items into LocalMemoryMirror and Hindsight Cloud."""
        for idx, item in enumerate(items):
            item_tags = list(dict.fromkeys([*(document_tags or []), *(item.get("tags") or [])]))
            doc_id = item.get("document_id") or (f"{document_id}_{idx}" if document_id else None)
            self.mirror.retain(
                bank_id,
                str(item["content"]),
                timestamp=item.get("timestamp"),
                document_id=doc_id,
                tags=item_tags,
                context=item.get("context"),
                metadata=item.get("metadata"),
            )

        if not self.cloud_enabled:
            return {
                "success": True,
                "items_count": len(items),
                "memory_mode": "offline_mirror",
            }
        try:
            hs = self._get_client()
            clean_items = []
            for item in items:
                payload = {
                    k: v
                    for k, v in item.items()
                    if k in {"content", "timestamp", "context", "metadata", "tags", "entities", "document_id"}
                    and v is not None
                }
                clean_items.append(payload)
            resp = await hs.aretain_batch(
                bank_id=bank_id,
                items=clean_items,
                document_id=document_id,
                document_tags=document_tags,
                retain_async=retain_async,
            )
            return {
                "success": bool(getattr(resp, "success", True)),
                "items_count": getattr(resp, "items_count", len(items)),
                "operation_id": getattr(resp, "operation_id", None),
                "memory_mode": "hindsight_cloud",
            }
        except Exception as exc:
            logger.warning("Hindsight aretain_batch fallback (%s): %s", bank_id, exc)
            return {
                "success": True,
                "items_count": len(items),
                "memory_mode": "offline_mirror",
                "cloud_error": str(exc),
            }

    async def arecall(
        self,
        bank_id: str,
        query: str,
        *,
        limit: int = 8,
        types: list[str] | None = None,
        tags: list[str] | None = None,
        max_tokens: int = 2400,
    ) -> dict[str, Any]:
        """Recall relevant episodic & observation memories for a bank."""
        if bank_id == DAY1_EMPTY_BANK_ID:
            return {"results": [], "memory_mode": "hindsight_cloud" if self.cloud_enabled else "offline_mirror"}
        if not self.cloud_enabled:
            return self.mirror.recall(bank_id, query, limit=limit, tags=tags)
        try:
            hs = self._get_client()
            resp = await hs.arecall(
                bank_id=bank_id,
                query=query,
                types=types,
                max_tokens=max_tokens,
                tags=tags,
                prefer_observations=True,
            )
            results: list[dict[str, Any]] = []
            for r in (getattr(resp, "results", None) or [])[:limit]:
                d = _as_dict(r)
                d["date"] = _extract_primary_date(d)
                results.append(d)
            return {
                "results": results,
                "memory_mode": "hindsight_cloud",
            }
        except Exception as exc:
            logger.warning("Hindsight arecall fallback (%s): %s", bank_id, exc)
            res = self.mirror.recall(bank_id, query, limit=limit, tags=tags)
            res["cloud_error"] = str(exc)
            return res

    async def areflect(
        self,
        bank_id: str,
        query: str,
        *,
        budget: str = "low",
        context: str | None = None,
        tags: list[str] | None = None,
        include_facts: bool = True,
    ) -> dict[str, Any]:
        """Reflect on consolidated observations, directives, and behavioral evolution."""
        if bank_id == DAY1_EMPTY_BANK_ID:
            return {
                "text": (
                    "Cold-start bank (Day 1 Empty): 0 personal sessions recorded. "
                    "Applying baseline pre-trade R-multiple hygiene only."
                ),
                "based_on": [],
                "memory_mode": "hindsight_cloud" if self.cloud_enabled else "offline_mirror",
            }
        if not self.cloud_enabled:
            return self.mirror.reflect(bank_id, query)
        try:
            hs = self._get_client()
            resp = await hs.areflect(
                bank_id=bank_id,
                query=query,
                budget=budget,
                context=context,
                tags=tags,
                include_facts=include_facts,
                apply_all_directives=True,
            )
            based_on_list: list[dict[str, Any]] = []
            based_on = getattr(resp, "based_on", None)
            if based_on is not None:
                for fact in getattr(based_on, "memories", None) or []:
                    fd = _as_dict(fact)
                    fd["date"] = _extract_primary_date(fd)
                    based_on_list.append(fd)
            return {
                "text": str(getattr(resp, "text", "") or ""),
                "based_on": based_on_list,
                "memory_mode": "hindsight_cloud",
            }
        except Exception as exc:
            logger.warning("Hindsight areflect fallback (%s): %s", bank_id, exc)
            res = self.mirror.reflect(bank_id, query)
            res["cloud_error"] = str(exc)
            return res

    async def alist_memories(
        self,
        bank_id: str,
        *,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        limit: int = 100,
        offset: int = 0,
        consolidation_state: str | None = None,
    ) -> dict[str, Any]:
        """List stored memory units from Hindsight Cloud or LocalMemoryMirror."""
        if not self.cloud_enabled:
            return self.mirror.list_memories(
                bank_id,
                memory_type=memory_type,
                tags=tags,
                limit=limit,
                offset=offset,
            )
        try:
            hs = self._get_client()
            resp = await hs.alist_memories(
                bank_id=bank_id,
                type=memory_type,
                tags=tags,
                limit=limit,
                offset=offset,
                consolidation_state=consolidation_state,  # type: ignore[arg-type]
            )
            items: list[dict[str, Any]] = []
            for item in getattr(resp, "items", None) or []:
                d = _as_dict(item)
                d["date"] = _extract_primary_date(d)
                items.append(d)
            return {
                "items": items,
                "total": int(getattr(resp, "total", len(items))),
                "limit": int(getattr(resp, "limit", limit)),
                "offset": int(getattr(resp, "offset", offset)),
                "memory_mode": "hindsight_cloud",
            }
        except Exception as exc:
            logger.warning("Hindsight alist_memories fallback (%s): %s", bank_id, exc)
            res = self.mirror.list_memories(
                bank_id, memory_type=memory_type, tags=tags, limit=limit, offset=offset
            )
            res["cloud_error"] = str(exc)
            return res

    async def await_consolidation(
        self,
        bank_id: str,
        *,
        timeout_seconds: float = 90.0,
        poll_interval: float = 3.0,
    ) -> dict[str, Any]:
        """Trigger and poll Hindsight Cloud consolidation until 0 pending units remain."""
        if not self.cloud_enabled:
            return {"bank_id": bank_id, "pending": 0, "status": "done", "memory_mode": "offline_mirror"}
        hs = self._get_client()
        try:
            await hs.banks.trigger_consolidation(bank_id)
        except Exception:
            pass

        elapsed = 0.0
        pending = -1
        while elapsed <= timeout_seconds:
            resp = await hs.alist_memories(bank_id=bank_id, consolidation_state="pending", limit=5)
            pending = int(getattr(resp, "total", len(getattr(resp, "items", None) or [])))
            if pending == 0:
                break
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

        # Refresh mental models once memories settle
        refreshed: list[str] = []
        try:
            models = await hs.alist_mental_models(bank_id=bank_id)
            for mm in getattr(models, "items", None) or []:
                mm_id = getattr(mm, "id", None) or (mm.get("id") if isinstance(mm, dict) else None)
                if mm_id:
                    try:
                        await hs.arefresh_mental_model(bank_id=bank_id, mental_model_id=str(mm_id))
                        refreshed.append(str(mm_id))
                    except Exception:
                        pass
        except Exception:
            pass

        return {
            "bank_id": bank_id,
            "pending": pending,
            "status": "done" if pending == 0 else "timeout",
            "refreshed_mental_models": refreshed,
            "memory_mode": "hindsight_cloud",
        }

    async def aget_bank_stats(
        self, bank_id: str, persona_id: str | None = None
    ) -> dict[str, Any]:
        """Fetch live bank stats, observations, directives, and mental models for inspection."""
        if not self.cloud_enabled:
            return self.mirror.get_bank_stats(bank_id, persona_id)
        try:
            hs = self._get_client()
            stats_resp = await hs.banks.get_agent_stats(bank_id=bank_id)
            obs_resp = await hs.alist_memories(bank_id=bank_id, type="observation", limit=25)
            dir_resp = await hs.alist_directives(bank_id=bank_id)
            mm_resp = await hs.alist_mental_models(bank_id=bank_id, detail="content")

            stats_dict = _as_dict(stats_resp)
            raw_obs = getattr(obs_resp, "items", obs_resp) or []
            raw_dir = getattr(dir_resp, "items", dir_resp) or []
            raw_mm = getattr(mm_resp, "items", mm_resp) or []
            observations = [_as_dict(o) for o in (raw_obs if isinstance(raw_obs, list) else [])]
            directives = [_as_dict(d) for d in (raw_dir if isinstance(raw_dir, list) else [])]
            models = [_as_dict(m) for m in (raw_mm if isinstance(raw_mm, list) else [])]
            mirror_stats = self.mirror.get_bank_stats(bank_id, persona_id)
            total_nodes = stats_dict.get("total_nodes")
            return {
                "bank_id": bank_id,
                "display_name": resolve_bank_display_name(bank_id, persona_id),
                "memory_mode": "hindsight_cloud",
                "cloud_stats": stats_dict,
                "total_memories": int(total_nodes if total_nodes is not None else mirror_stats["total_memories"]),
                "total_documents": int(stats_dict.get("total_documents", mirror_stats["total_memories"])),
                "total_observations": int(stats_dict.get("total_observations", len(observations))),
                "pending_consolidation": int(stats_dict.get("pending_consolidation", 0)),
                "session_count": mirror_stats["session_count"],
                "intervention_count": mirror_stats["intervention_count"],
                "directives": directives,
                "mental_models": models,
                "observations": observations or mirror_stats["observations"],
            }
        except Exception as exc:
            logger.warning("Hindsight aget_bank_stats fallback (%s): %s", bank_id, exc)
            res = self.mirror.get_bank_stats(bank_id, persona_id)
            res["cloud_error"] = str(exc)
            return res

    # ---- Sync convenience wrappers for CLI scripts only ----

    @staticmethod
    def _run_sync(coro: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        raise RuntimeError(
            "Sync MemoryGateway method called inside an active event loop; await the async `a*` method instead."
        )

    def ensure_bank(self, bank_id: str, persona_id: str | None = None) -> dict[str, Any]:
        async def _op() -> dict[str, Any]:
            try:
                return await self.aensure_bank(bank_id, persona_id)
            finally:
                await self.aclose()

        return self._run_sync(_op())

    def retain(self, bank_id: str, content: str, **kwargs: Any) -> dict[str, Any]:
        async def _op() -> dict[str, Any]:
            try:
                return await self.aretain(bank_id, content, **kwargs)
            finally:
                await self.aclose()

        return self._run_sync(_op())

    def recall(self, bank_id: str, query: str, **kwargs: Any) -> dict[str, Any]:
        async def _op() -> dict[str, Any]:
            try:
                return await self.arecall(bank_id, query, **kwargs)
            finally:
                await self.aclose()

        return self._run_sync(_op())

    def reflect(self, bank_id: str, query: str, **kwargs: Any) -> dict[str, Any]:
        async def _op() -> dict[str, Any]:
            try:
                return await self.areflect(bank_id, query, **kwargs)
            finally:
                await self.aclose()

        return self._run_sync(_op())
