"""CLI and async loader for seeding persona trading histories into Hindsight Cloud & mirror.

Examples:
  python -m memory.load_history --smoke-test
  python -m memory.load_history --persona ravi --days 60 --wait-consolidation
  python -m memory.load_history --all --offline
  python -m memory.load_history --all --wait-consolidation
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from memory.bank_config import DAY1_EMPTY_BANK_ID, get_bank_id
from memory.client import MemoryGateway
from memory.narratives import format_intervention_narrative, format_session_narrative
from sim.generate_data import GENERATED_DIR
from sim.personas import PERSONAS, PersonaHistoryDataset

SMOKE_BANK_ID = "tiltshield_smoke_test"


def load_persona_history_json(persona_id: str, generated_dir: Path = GENERATED_DIR) -> PersonaHistoryDataset:
    """Load `<persona_id>_history_60d.json` validated via Pydantic."""
    path = Path(generated_dir) / f"{persona_id.strip().lower()}_history_60d.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python -m sim.generate_data` first."
        )
    return PersonaHistoryDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))


async def seed_persona_history(
    gateway: MemoryGateway,
    persona_id: str,
    *,
    days_limit: int = 60,
    bank_id: str | None = None,
    wait_consolidation: bool = False,
    include_interventions: bool = True,
    generated_dir: Path = GENERATED_DIR,
    concurrency: int = 5,
) -> dict[str, Any]:
    """Seed `days_limit` historical trading days and interventions into a memory bank."""
    pid = persona_id.strip().lower()
    target_bank = bank_id or (DAY1_EMPTY_BANK_ID if days_limit == 0 and bank_id is None else get_bank_id(pid))
    # Never write history into DAY1_EMPTY_BANK_ID when days_limit > 0
    if target_bank == DAY1_EMPTY_BANK_ID and days_limit > 0:
        raise ValueError("Refusing to seed historical trades into tiltshield_day1_empty.")

    bank_info = await gateway.aensure_bank(
        target_bank,
        pid,
        create_mental_models=(target_bank != DAY1_EMPTY_BANK_ID),
    )

    if days_limit <= 0:
        return {
            "persona_id": pid,
            "bank_id": target_bank,
            "days_seeded": 0,
            "sessions_retained": 0,
            "interventions_retained": 0,
            "memory_mode": bank_info.get("memory_mode", "offline_mirror"),
        }

    dataset = load_persona_history_json(pid, generated_dir=generated_dir)
    persona = dataset.persona
    selected_days = dataset.days[:days_limit]

    # Fast local-only seeding skips async HTTP task overhead
    sessions_retained = 0
    interventions_retained = 0
    last_mode = bank_info.get("memory_mode", "offline_mirror")
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _retain_task(
        content: str,
        timestamp: str,
        document_id: str,
        context: str,
        tags: list[str],
    ) -> str:
        async with sem:
            res = await gateway.aretain(
                target_bank,
                content,
                timestamp=timestamp,
                document_id=document_id,
                context=context,
                tags=tags,
                retain_async=False,
            )
            return str(res.get("memory_mode") or "offline_mirror")

    tasks: list[tuple[str, Any]] = []
    for day in selected_days:
        session_doc_id = f"session-{pid}-{day.date}"
        session_ts = f"{day.date}T15:35:00+05:30" if persona.instrument == "BANKNIFTY" else f"{day.date}T23:55:00+05:30"
        tags = [
            f"persona:{pid}",
            f"instrument:{persona.instrument}",
            "type:session",
            *[f"flaw:{flaw.lower()}" for flaw in day.flaws_observed],
        ]
        if day.is_blowup_day:
            tags.append("blowup_day")

        tasks.append(
            (
                "session",
                _retain_task(
                    format_session_narrative(persona, day),
                    session_ts,
                    session_doc_id,
                    f"{persona.display_name} session {day.date} ({day.weekday})",
                    tags,
                ),
            )
        )

        if include_interventions:
            for trade in day.trades:
                iv_text = format_intervention_narrative(persona, trade)
                if iv_text is None or trade.intervention_attempted is None:
                    continue
                iv = trade.intervention_attempted
                iv_tags = [
                    f"persona:{pid}",
                    f"instrument:{persona.instrument}",
                    "type:intervention",
                    f"style:{iv.coaching_style}",
                    f"complied:{str(iv.trader_complied).lower()}",
                ]
                tasks.append(
                    (
                        "intervention",
                        _retain_task(
                            iv_text,
                            trade.timestamp_ist,
                            f"intervention-{trade.trade_id}",
                            f"TiltShield intervention ({iv.coaching_style})",
                            iv_tags,
                        ),
                    )
                )

    results = await asyncio.gather(*(coro for _, coro in tasks))
    for (kind, _), mode in zip(tasks, results):
        last_mode = mode
        if kind == "session":
            sessions_retained += 1
        else:
            interventions_retained += 1

    consolidation_info: dict[str, Any] | None = None
    if wait_consolidation:
        consolidation_info = await gateway.await_consolidation(target_bank)

    return {
        "persona_id": pid,
        "bank_id": target_bank,
        "days_seeded": len(selected_days),
        "sessions_retained": sessions_retained,
        "interventions_retained": interventions_retained,
        "memory_mode": last_mode,
        "consolidation": consolidation_info,
    }


async def run_smoke_test(gateway: MemoryGateway) -> dict[str, Any]:
    """Verify end-to-end `ensure_bank -> retain -> recall -> reflect` workflow."""
    bank_info = await gateway.aensure_bank(SMOKE_BANK_ID, "ravi")
    smoke_text = (
        "[SESSION 2026-11-19 | Thursday Expiry | BANKNIFTY | regime=EXPIRY_WHIPSAW] [SEVERE BLOWUP DAY]\n"
        "Ravi Verma took 5 trades for -14.57R (-₹29,140). "
        "Revenge re-entered 10m after -1.12R loss at 2.0x size (4 lots) after cancelling hard stop-loss."
    )
    ret = await gateway.aretain(
        SMOKE_BANK_ID,
        smoke_text,
        timestamp="2026-11-19T15:35:00+05:30",
        document_id="smoke-2026-11-19",
        tags=["persona:ravi", "type:session", "flaw:revenge_reentry"],
    )
    rec = await gateway.arecall(
        SMOKE_BANK_ID,
        "Thursday expiry BANKNIFTY 10m after stop loss at 2.0x size without stop",
        limit=5,
    )
    ref = await gateway.areflect(
        SMOKE_BANK_ID,
        "What recurring behavioral risk and date appears in this bank?",
        budget="low",
    )
    return {
        "bank_id": SMOKE_BANK_ID,
        "bank_mode": bank_info.get("memory_mode"),
        "retain_mode": ret.get("memory_mode"),
        "recall_mode": rec.get("memory_mode"),
        "recall_count": len(rec.get("results") or []),
        "reflect_mode": ref.get("memory_mode"),
        "reflect_preview": str(ref.get("text") or "")[:240],
    }


async def _async_main(args: argparse.Namespace) -> dict[str, Any]:
    gateway = MemoryGateway(force_offline=bool(args.offline))
    try:
        if args.smoke_test:
            res = await run_smoke_test(gateway)
            print("=== TiltShield Memory Smoke Test ===")
            print(json.dumps(res, indent=2))
            return res

        outputs: list[dict[str, Any]] = []
        if args.all:
            outputs.append(await gateway.aensure_bank(DAY1_EMPTY_BANK_ID, None, create_mental_models=False))
            for pid in PERSONAS:
                outputs.append(
                    await seed_persona_history(
                        gateway,
                        pid,
                        days_limit=args.days,
                        wait_consolidation=args.wait_consolidation,
                    )
                )
        else:
            outputs.append(
                await seed_persona_history(
                    gateway,
                    args.persona,
                    days_limit=args.days,
                    bank_id=args.bank_id,
                    wait_consolidation=args.wait_consolidation,
                )
            )
        print("=== TiltShield History Seeding Complete ===")
        print(json.dumps(outputs, indent=2))
        return {"runs": outputs}
    finally:
        await gateway.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed TiltShield histories into Hindsight & LocalMemoryMirror.")
    parser.add_argument("--persona", choices=sorted(PERSONAS.keys()), default="ravi")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--bank-id", default=None)
    parser.add_argument("--all", action="store_true", help="Configure empty bank + seed ravi, meera, arjun.")
    parser.add_argument("--wait-consolidation", action="store_true", help="Poll cloud consolidation to 0 pending.")
    parser.add_argument("--offline", action="store_true", help="Populate local mirror only without network calls.")
    parser.add_argument("--smoke-test", action="store_true", help="Verify retain -> recall -> reflect end-to-end.")
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
