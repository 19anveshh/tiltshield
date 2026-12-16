"""Hindsight Cloud memory bank, directive, disposition, and mental-model configuration."""

from __future__ import annotations

from typing import Any

from hindsight_client import Hindsight

from sim.personas import PERSONAS, get_persona

DAY1_EMPTY_BANK_ID = "tiltshield_day1_empty"
PERSONA_BANK_IDS: dict[str, str] = {
    "ravi": "tiltshield_ravi",
    "meera": "tiltshield_meera",
    "arjun": "tiltshield_arjun",
}

BANK_MISSION = (
    "Track one derivatives trader's recurring emotional risk flaws, session and "
    "temporal triggers, belief revisions over time, and which coaching warning style "
    "makes them comply. Never predict prices or give trade calls."
)

OBSERVATIONS_MISSION = (
    "Synthesize recurring behavioral patterns, temporal/session triggers, belief "
    "revisions when habits improve, and empirical compliance rates per coaching style."
)

REFLECT_MISSION = (
    "Deliver concise, evidence-cited behavioral risk assessments grounded strictly "
    "in recalled incidents, mental models, and R-multiple risk rules."
)

DIRECTIVE_SPECS: list[dict[str, Any]] = [
    {
        "name": "no_financial_advice",
        "priority": 100,
        "content": (
            "NEVER predict prices, suggest buy or sell entries, forecast direction, "
            "or recommend instruments. Coach behavioral discipline and R-multiple risk only."
        ),
        "tags": ["policy", "compliance"],
    },
    {
        "name": "cite_only_recalled_evidence",
        "priority": 95,
        "content": (
            "Cite ONLY exact YYYY-MM-DD dates, trade counts, and R-multiples present in "
            "retrieved memories or consolidated observations. If no relevant history exists, "
            "state cold-start status clearly."
        ),
        "tags": ["policy", "grounding"],
    },
    {
        "name": "adapt_to_compliance",
        "priority": 90,
        "content": (
            "Prioritize the coaching style (generic_reminder, own_history_cited, or "
            "cooldown_plus_size_cap) that previously achieved trader compliance over styles "
            "the trader ignored."
        ),
        "tags": ["policy", "coaching"],
    },
]

MENTAL_MODEL_SPECS: list[dict[str, Any]] = [
    {
        "id": "top_behavioral_leaks",
        "name": "Top Behavioral Leaks & Belief Revisions",
        "source_query": (
            "What are this trader's top recurring behavioral risk patterns, temporal or "
            "session triggers, worst R-multiple loss dates, and any recent habit improvements?"
        ),
        "tags": None,
        "max_tokens": 900,
    },
    {
        "id": "effective_coaching_style",
        "name": "Effective Coaching Style Compliance Leaderboard",
        "source_query": (
            "Across generic_reminder, own_history_cited, and cooldown_plus_size_cap, "
            "which coaching style has the highest trader compliance rate and which styles "
            "were ignored?"
        ),
        "tags": None,
        "max_tokens": 700,
    },
]


def get_bank_id(persona_id: str, bank_id_override: str | None = None) -> str:
    """Resolve the Hindsight bank ID for a persona or explicit bank override."""
    if bank_id_override:
        return bank_id_override.strip()
    pid = persona_id.strip().lower()
    if pid in PERSONA_BANK_IDS:
        return PERSONA_BANK_IDS[pid]
    return f"tiltshield_{pid}"


def resolve_bank_display_name(bank_id: str, persona_id: str | None = None) -> str:
    """Human-readable name for a TiltShield memory bank."""
    if bank_id == DAY1_EMPTY_BANK_ID:
        return "TiltShield Day 1 Empty (Cold-Start Baseline)"
    if persona_id and persona_id.strip().lower() in PERSONAS:
        return f"TiltShield Coach - {get_persona(persona_id).display_name}"
    for pid, default_bank in PERSONA_BANK_IDS.items():
        if bank_id == default_bank or bank_id.startswith(f"{default_bank}_"):
            return f"TiltShield Coach - {PERSONAS[pid].display_name} ({bank_id})"
    return f"TiltShield Bank - {bank_id}"


def _extract_names(collection: Any) -> set[str]:
    items = getattr(collection, "items", None)
    if items is None and isinstance(collection, dict):
        items = collection.get("items")
    if items is None and isinstance(collection, list):
        items = collection
    names: set[str] = set()
    for item in items or []:
        name = item.get("name") if isinstance(item, dict) else getattr(item, "name", None)
        if name:
            names.add(str(name))
        item_id = item.get("id") if isinstance(item, dict) else getattr(item, "id", None)
        if item_id:
            names.add(str(item_id))
    return names


async def ensure_bank_configured(
    hs: Hindsight,
    bank_id: str,
    persona_id: str | None = None,
    *,
    create_mental_models: bool = True,
) -> dict[str, Any]:
    """Idempotently create and configure a Hindsight bank, its directives, and mental models."""
    bank_name = resolve_bank_display_name(bank_id, persona_id)
    try:
        await hs.acreate_bank(
            bank_id=bank_id,
            name=bank_name,
            mission=BANK_MISSION,
            disposition_skepticism=4,
            disposition_literalism=4,
            disposition_empathy=3,
            enable_observations=True,
            observations_mission=OBSERVATIONS_MISSION,
            reflect_mission=REFLECT_MISSION,
            enable_text_search=True,
            enable_temporal_retrieval=True,
            enable_graph_retrieval=True,
            enable_reranking=True,
        )
    except Exception as exc:
        # Ignore already-exists errors while surfacing genuine auth/network failures
        msg = str(exc).lower()
        if "already" not in msg and "409" not in msg and "exist" not in msg:
            raise

    await hs.aupdate_bank_config(
        bank_id,
        enable_auto_consolidation=True,
        enable_observations=True,
        observations_mission=OBSERVATIONS_MISSION,
        reflect_mission=REFLECT_MISSION,
        enable_text_search=True,
        enable_temporal_retrieval=True,
        enable_graph_retrieval=True,
        enable_reranking=True,
        disposition_skepticism=4,
        disposition_literalism=4,
        disposition_empathy=3,
    )

    existing_directives = _extract_names(await hs.alist_directives(bank_id=bank_id))
    directives_added: list[str] = []
    for spec in DIRECTIVE_SPECS:
        if spec["name"] not in existing_directives:
            await hs.acreate_directive(
                bank_id=bank_id,
                name=spec["name"],
                content=spec["content"],
                priority=spec["priority"],
                is_active=True,
                tags=spec["tags"],
            )
            directives_added.append(spec["name"])

    models_added: list[str] = []
    if create_mental_models:
        existing_models = _extract_names(await hs.alist_mental_models(bank_id=bank_id))
        for mm in MENTAL_MODEL_SPECS:
            if mm["id"] not in existing_models and mm["name"] not in existing_models:
                try:
                    kwargs: dict[str, Any] = {
                        "bank_id": bank_id,
                        "id": mm["id"],
                        "name": mm["name"],
                        "source_query": mm["source_query"],
                        "max_tokens": mm["max_tokens"],
                        "trigger": {"refresh_after_consolidation": True},
                    }
                    if mm.get("tags"):
                        kwargs["tags"] = mm["tags"]
                    await hs.acreate_mental_model(**kwargs)
                    models_added.append(mm["id"])
                except Exception as exc:
                    msg = str(exc).lower()
                    if "already" not in msg and "409" not in msg:
                        raise

    return {
        "bank_id": bank_id,
        "name": bank_name,
        "directives_added": directives_added,
        "mental_models_added": models_added,
    }
