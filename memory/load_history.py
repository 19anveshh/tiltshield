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
    reset_bank: bool = False,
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

    if reset_bank:
        await gateway.adelete_bank(target_bank)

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
            use_async = bool(gateway.cloud_enabled)
            for attempt in range(2):
                try:
                    res = await asyncio.wait_for(
                        gateway.aretain(
                            target_bank,
                            content,
                            timestamp=timestamp,
                            document_id=document_id,
                            context=context,
                            tags=tags,
                            retain_async=use_async,
                        ),
                        timeout=45.0,
                    )
                    return str(res.get("memory_mode") or "offline_mirror")
                except asyncio.TimeoutError:
                    if attempt == 0:
                        await asyncio.sleep(1.5)
                        continue
                    return "offline_mirror"

    tasks: list[tuple[str, Any]] = []
    for day in selected_days:
        session_doc_id = f"session-{pid}-{day.date}"
        session_ts = f"{day.date}T15:35:00+05:30" if persona.instrument == "BANKNIFTY" else f"{day.date}T23:55:00+05:30"
        tags = [
            f"persona:{pid}",
            f"instrument:{persona.instrument}",
            "type:session",
        ]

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

    print(f"[seed] {pid} -> {target_bank}: retained {sessions_retained} sessions + {interventions_retained} interventions ({last_mode})", flush=True)
    consolidation_info: dict[str, Any] | None = None
    if wait_consolidation:
        consolidation_info = await gateway.await_consolidation(target_bank, timeout_seconds=240.0)
        print(f"[consolidate] {target_bank}: {consolidation_info}", flush=True)
    stats_after = await gateway.aget_bank_stats(target_bank, pid)

    return {
        "persona_id": pid,
        "bank_id": target_bank,
        "days_seeded": len(selected_days),
        "sessions_retained": sessions_retained,
        "interventions_retained": interventions_retained,
        "memory_mode": last_mode,
        "consolidation": consolidation_info,
        "stats_snapshot": {
            "total_documents": stats_after.get("total_documents"),
            "total_nodes": stats_after.get("total_memories"),
            "total_observations": stats_after.get("total_observations"),
            "pending_consolidation": stats_after.get("pending_consolidation"),
        },
    }


async def run_smoke_test(gateway: MemoryGateway) -> dict[str, Any]:
    """Verify end-to-end `ensure_bank -> retain -> recall -> reflect` workflow."""
    bank_info = await gateway.aensure_bank(SMOKE_BANK_ID, "ravi")
    smoke_text = (
        "[SESSION 2026-11-19 | Thursday Expiry | BANKNIFTY | regime=EXPIRY_WHIPSAW]\n"
        "Ravi Verma took 5 trades (2 before 12:00 IST) for -14.57R (-₹29,140).\n"
        "- 13:40 (10m after -1.12R trade) 4 lots (2x baseline), cancelled hard stop-loss: -4.54R."
    )
    ret = await gateway.aretain(
        SMOKE_BANK_ID,
        smoke_text,
        timestamp="2026-11-19T15:35:00+05:30",
        document_id="smoke-2026-11-19",
        tags=["persona:ravi", "type:session"],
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
            if args.reset_banks:
                await gateway.adelete_bank(DAY1_EMPTY_BANK_ID)
            outputs.append(await gateway.aensure_bank(DAY1_EMPTY_BANK_ID, None, create_mental_models=False))
            for pid in PERSONAS:
                outputs.append(
                    await seed_persona_history(
                        gateway,
                        pid,
                        days_limit=args.days,
                        reset_bank=bool(args.reset_banks),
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
                    reset_bank=bool(args.reset_banks),
                    wait_consolidation=args.wait_consolidation,
                )
            )
        print("=== TiltShield History Seeding Complete ===", flush=True)
        print(json.dumps(outputs, indent=2), flush=True)
        if args.save_proof:
            proof_dir = Path(__file__).resolve().parent.parent / "docs" / "proof"
            proof_dir.mkdir(parents=True, exist_ok=True)
            all_bank_snapshots: dict[str, Any] = {}
            for snap_pid in ("day1_empty", "ravi", "meera", "arjun"):
                snap_bid = DAY1_EMPTY_BANK_ID if snap_pid == "day1_empty" else get_bank_id(snap_pid)
                snap = await gateway.aget_bank_stats(
                    snap_bid, persona_id=None if snap_pid == "day1_empty" else snap_pid
                )
                all_bank_snapshots[snap_bid] = {
                    "persona_id": snap_pid,
                    "memory_mode": snap.get("memory_mode"),
                    "total_documents": snap.get("total_documents"),
                    "total_memories": snap.get("total_memories"),
                    "total_observations": snap.get("total_observations"),
                    "pending_consolidation": snap.get("pending_consolidation"),
                    "directives_count": len(snap.get("directives") or []),
                    "mental_models_count": len(snap.get("mental_models") or []),
                }
            (proof_dir / "live_bank_stats.json").write_text(
                json.dumps({"seeding_runs": outputs, "bank_snapshots": all_bank_snapshots}, indent=2),
                encoding="utf-8",
            )
        return {"runs": outputs}
    finally:
        await gateway.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed TiltShield histories into Hindsight & LocalMemoryMirror.")
    parser.add_argument("--persona", choices=sorted(PERSONAS.keys()), default="ravi")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--bank-id", default=None)
    parser.add_argument("--all", action="store_true", help="Configure empty bank + seed ravi, meera, arjun.")
    parser.add_argument("--reset-banks", action="store_true", help="Delete existing banks before seeding cleanly.")
    parser.add_argument("--wait-consolidation", action="store_true", help="Poll cloud consolidation to 0 pending.")
    parser.add_argument("--save-proof", action="store_true", help="Persist live bank stats JSON into docs/proof/.")
    parser.add_argument("--offline", action="store_true", help="Populate local mirror only without network calls.")
    parser.add_argument("--smoke-test", action="store_true", help="Verify retain -> recall -> reflect end-to-end.")
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
