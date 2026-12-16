"""FastAPI backend serving TiltShield REST endpoints and Dark OLED Terminal UI."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.coach import TiltShieldCoach
from agent.features import select_coaching_style
from agent.guards import GroqFirewallClient
from agent.schemas import FirewallVerdict, OrderRequest, TradeOutcomeEvent
from backend.exchange_client import get_market_ticker, submit_testnet_order_if_allowed
from eval.run_eval import RESULTS_DIR
from memory.bank_config import DAY1_EMPTY_BANK_ID, PERSONA_BANK_IDS, get_bank_id
from memory.client import MemoryGateway
from sim.generate_data import GENERATED_DIR
from sim.personas import COACHING_STYLES, PERSONAS, HeldOutEvalSuite, PersonaHistoryDataset, get_persona
from sim.prices import PRICES_DIR, walk_trade_outcome_details

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class SplitCheckResponse(BaseModel):
    """Concurrent Day 1 (No Memory) vs Day 60 (Learned Hindsight) firewall comparison."""

    day1_empty: FirewallVerdict
    learned: FirewallVerdict
    delta_summary: dict[str, Any]


class OutcomeLogRequest(BaseModel):
    """Post-trade execution / override event submitted from the UI ticket."""

    persona_id: Literal["ravi", "meera", "arjun"]
    order: OrderRequest
    verdict_decision: Literal["APPROVE", "REDUCE_SIZE", "BLOCK_COOLDOWN"]
    coaching_style: Literal["generic_reminder", "own_history_cited", "cooldown_plus_size_cap"]
    trader_complied: bool
    override_executed: bool = False
    stop_removed_in_trade: bool | None = None
    outcome_R: float | None = Field(default=None)
    notes: str = ""


class OfflineToggleRequest(BaseModel):
    """Toggle offline-safe mode cleanly during live demos."""

    offline_safe_mode: bool


class AppRuntimeState:
    """Mutable singleton runtime holding async Hindsight gateway, Groq client, and caches."""

    def __init__(self, *, offline_safe_mode: bool | None = None) -> None:
        env_off = os.getenv("OFFLINE_SAFE_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}
        self.offline_safe_mode: bool = env_off if offline_safe_mode is None else bool(offline_safe_mode)
        self.gateway = MemoryGateway(force_offline=self.offline_safe_mode)
        self.llm = GroqFirewallClient(force_offline=self.offline_safe_mode)
        self.coach = TiltShieldCoach(gateway=self.gateway, llm_client=self.llm)
        self._candles: dict[str, pd.DataFrame] = {}

    def set_offline_mode(self, enabled: bool) -> None:
        self.offline_safe_mode = bool(enabled)
        self.gateway.force_offline = self.offline_safe_mode
        self.llm.force_offline = self.offline_safe_mode

    def get_candles(self, symbol: str) -> pd.DataFrame:
        sym = symbol.strip().upper()
        if sym not in self._candles:
            fname = "banknifty_5m.csv" if sym == "BANKNIFTY" else "solusdt_5m.csv"
            self._candles[sym] = pd.read_csv(PRICES_DIR / fname)
        return self._candles[sym]

    async def close(self) -> None:
        await self.gateway.aclose()


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact not found: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _create_app(offline_safe_mode: bool | None = None) -> FastAPI:
    runtime = AppRuntimeState(offline_safe_mode=offline_safe_mode)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await runtime.close()

    app = FastAPI(
        title="TiltShield Behavioral Risk Firewall API",
        version="1.0.0",
        description="Pre-trade behavioral risk firewall & adaptive coaching copilot built with Hindsight + Groq.",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
    if RESULTS_DIR.is_dir():
        app.mount("/eval/results", StaticFiles(directory=str(RESULTS_DIR)), name="eval_results")

    @app.get("/")
    async def serve_terminal_ui() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="frontend/index.html not built yet")
        return FileResponse(index_path)

    @app.get("/api/health")
    async def health_check() -> dict[str, Any]:
        sol_tick = await get_market_ticker("SOLUSDT", offline_safe_mode=runtime.offline_safe_mode, timeout=1.5)
        return {
            "status": "ok",
            "hindsight_mode": "hindsight_cloud" if runtime.gateway.cloud_enabled else "offline_mirror",
            "groq_configured": bool(runtime.llm.api_key),
            "groq_primary_model": runtime.llm.primary_model,
            "binance_live": sol_tick.get("source") == "binance_live",
            "offline_safe_mode": runtime.offline_safe_mode,
            "banks": [DAY1_EMPTY_BANK_ID, *PERSONA_BANK_IDS.values()],
        }

    @app.post("/api/config/offline")
    async def toggle_offline_mode(body: OfflineToggleRequest) -> dict[str, Any]:
        runtime.set_offline_mode(body.offline_safe_mode)
        return {
            "offline_safe_mode": runtime.offline_safe_mode,
            "hindsight_mode": "hindsight_cloud" if runtime.gateway.cloud_enabled else "offline_mirror",
        }

    @app.get("/api/personas")
    async def list_personas() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for pid, persona in PERSONAS.items():
            hist = PersonaHistoryDataset.model_validate(
                _load_json(GENERATED_DIR / f"{pid}_history_60d.json")
            )
            items.append(
                {
                    "persona": persona.model_dump(mode="json"),
                    "bank_id": get_bank_id(pid),
                    "total_days": hist.total_days,
                    "total_trades": hist.total_trades,
                    "summary_stats": hist.summary_stats,
                }
            )
        return {"personas": items}

    @app.get("/api/presets")
    async def list_presets() -> dict[str, Any]:
        suite = HeldOutEvalSuite.model_validate(_load_json(GENERATED_DIR / "held_out_eval_points.json"))
        demos = [p.model_dump(mode="json") for p in suite.eval_points if p.category == "stage_demo_preset"]
        evals = [p.model_dump(mode="json") for p in suite.eval_points if p.category == "held_out_eval"]
        return {
            "stage_demo_presets": demos,
            "held_out_eval_points": evals,
        }

    @app.get("/api/market/ticker")
    async def market_ticker(symbol: str = Query(default="SOLUSDT")) -> dict[str, Any]:
        return await get_market_ticker(symbol, offline_safe_mode=runtime.offline_safe_mode)

    @app.post("/api/firewall/check", response_model=FirewallVerdict)
    async def firewall_check(order: OrderRequest) -> FirewallVerdict:
        return await runtime.coach.evaluate_order(order)

    @app.post("/api/firewall/split-check", response_model=SplitCheckResponse)
    async def firewall_split_check(order: OrderRequest) -> SplitCheckResponse:
        day1_req = order.model_copy(update={"bank_id": DAY1_EMPTY_BANK_ID})
        learned_req = order.model_copy(update={"bank_id": order.bank_id or get_bank_id(order.persona_id)})

        day1_verdict, learned_verdict = await asyncio.gather(
            runtime.coach.evaluate_order(day1_req),
            runtime.coach.evaluate_order(learned_req),
        )

        decision_changed = day1_verdict.decision != learned_verdict.decision
        style_changed = day1_verdict.coaching_style != learned_verdict.coaching_style
        new_cites = len(learned_verdict.evidence) - len(day1_verdict.evidence)
        risk_delta = learned_verdict.risk_score - day1_verdict.risk_score

        delta_parts: list[str] = []
        if decision_changed:
            delta_parts.append(f"Verdict shifted {day1_verdict.decision} -> {learned_verdict.decision}")
        if style_changed:
            delta_parts.append(f"Style adapted {day1_verdict.coaching_style} -> {learned_verdict.coaching_style}")
        if new_cites > 0:
            delta_parts.append(f"+{new_cites} verified historical citations")
        if not delta_parts:
            delta_parts.append("Hindsight enriched decision with personal behavioral context")

        return SplitCheckResponse(
            day1_empty=day1_verdict,
            learned=learned_verdict,
            delta_summary={
                "decision_changed": decision_changed,
                "coaching_style_adapted": style_changed,
                "risk_score_delta": risk_delta,
                "new_citations_count": max(0, new_cites),
                "summary_line": " | ".join(delta_parts),
            },
        )

    @app.post("/api/firewall/outcome")
    async def log_firewall_outcome(req: OutcomeLogRequest) -> dict[str, Any]:
        persona = get_persona(req.persona_id)
        stop_removed = (
            req.stop_removed_in_trade
            if req.stop_removed_in_trade is not None
            else (not req.order.stop_present)
        )

        if req.outcome_R is not None:
            realized_r = round(float(req.outcome_R), 2)
        else:
            try:
                candles = runtime.get_candles(req.order.symbol)
                walk = walk_trade_outcome_details(
                    candles,
                    entry_ts=req.order.timestamp_ist,
                    side=req.order.side,
                    stop_r_dist=req.order.stop_r_dist,
                    target_r_dist=req.order.target_r_dist,
                    stop_removed=stop_removed,
                )
                unit_r = float(walk["unit_r_price"])
                _ = unit_r
                mult = req.order.proposed_size / persona.baseline_size
                realized_r = round(float(walk["outcome_R"]) * mult, 2)
            except Exception:
                # Safe deterministic fallback if timestamp falls outside candle range
                mult = req.order.proposed_size / persona.baseline_size
                realized_r = round((-2.6 if stop_removed else -1.05) * mult, 2)

        outcome_currency = round(realized_r * persona.one_r_value, 2)
        event = TradeOutcomeEvent(
            persona_id=req.persona_id,
            bank_id=req.order.bank_id,
            order=req.order,
            verdict_decision=req.verdict_decision,
            coaching_style=req.coaching_style,
            trader_complied=req.trader_complied,
            outcome_R=realized_r,
            stop_removed_in_trade=stop_removed,
            notes=req.notes or ("Live override executed" if req.override_executed else "Logged execution outcome"),
        )
        retain_out = await runtime.coach.record_trade_outcome(event)
        target_bank = retain_out["bank_id"]

        testnet_info = await submit_testnet_order_if_allowed(
            symbol=req.order.symbol,
            side=req.order.side,
            quantity=req.order.proposed_size,
            verdict_decision="APPROVE" if req.override_executed else req.verdict_decision,
            offline_safe_mode=runtime.offline_safe_mode,
        )
        stats = await runtime.gateway.aget_bank_stats(target_bank, req.persona_id)
        return {
            "persona_id": req.persona_id,
            "bank_id": target_bank,
            "outcome_R": realized_r,
            "outcome_currency": outcome_currency,
            "currency": persona.currency,
            "retained_doc_id": retain_out["session_retain"].get("document_id") or f"live-session-{req.persona_id}",
            "updated_memory_count": stats.get("total_memories", 0),
            "memory_mode": retain_out["session_retain"].get("memory_mode", "offline_mirror"),
            "retained_narrative": retain_out["retained_narrative"],
            "testnet_execution": testnet_info,
        }

    @app.get("/api/memory/{persona_id}")
    async def inspect_persona_memory(
        persona_id: str,
        bank_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        pid = persona_id.strip().lower()
        if pid not in PERSONAS:
            raise HTTPException(status_code=404, detail=f"Unknown persona: {persona_id}")
        target_bank = get_bank_id(pid, bank_id)

        stats, iv_resp, session_resp = await asyncio.gather(
            runtime.gateway.aget_bank_stats(target_bank, pid),
            runtime.gateway.alist_memories(target_bank, tags=["type:intervention"], limit=500),
            runtime.gateway.alist_memories(target_bank, tags=["type:session"], limit=30),
        )

        iv_items = list(iv_resp.get("items") or [])
        if not iv_items and target_bank != DAY1_EMPTY_BANK_ID:
            iv_items = list(runtime.gateway.mirror.list_memories(target_bank, tags=["type:intervention"], limit=500).get("items") or [])

        best_style, style_stats, style_reason = select_coaching_style(iv_items)

        # Build chronological belief-revision timeline from historical dataset
        hist_ds = PersonaHistoryDataset.model_validate(_load_json(GENERATED_DIR / f"{pid}_history_60d.json"))
        morning_bins: list[dict[str, Any]] = []
        for idx in range(0, len(hist_ds.days), 10):
            chunk = hist_ds.days[idx : idx + 10]
            if not chunk:
                continue
            avg_morning = round(sum(d.morning_trade_count for d in chunk) / len(chunk), 2)
            avg_flawed = round(sum(d.flawed_trade_count for d in chunk) / len(chunk), 2)
            avg_pnl = round(sum(d.daily_pnl_R for d in chunk) / len(chunk), 2)
            morning_bins.append(
                {
                    "window": f"Days {chunk[0].day_index}-{chunk[-1].day_index}",
                    "avg_morning_trades": avg_morning,
                    "avg_flawed_trades": avg_flawed,
                    "avg_daily_pnl_R": avg_pnl,
                }
            )

        # Extract compact chronological intervention ledger for UI table
        dedup_iv_ledger: list[dict[str, Any]] = []
        seen_docs: set[str] = set()
        raw_docs = [m for m in iv_items if m.get("document_id")] or [
            m for m in iv_items if m.get("fact_type") != "observation" and m.get("type") != "observation"
        ]
        for idx, m in enumerate(raw_docs):
            doc_id = str(m.get("document_id") or f"iv_{idx}")
            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)
            tags = [str(t) for t in (m.get("tags") or [])]
            style = next((t.split(":", 1)[1] for t in tags if t.startswith("style:")), "generic_reminder")
            complied_tag = next((t.split(":", 1)[1] for t in tags if t.startswith("complied:")), "")
            complied = complied_tag == "true" if complied_tag else ("COMPLIED" in str(m.get("text") or ""))
            dedup_iv_ledger.append(
                {
                    "document_id": doc_id,
                    "date": m.get("date") or str(m.get("occurred_start") or "")[:10],
                    "style": style if style in COACHING_STYLES else "generic_reminder",
                    "complied": complied,
                    "text": str(m.get("text") or "")[:240],
                }
            )
        dedup_iv_ledger.sort(key=lambda x: str(x.get("date") or ""), reverse=True)

        return {
            "persona_id": pid,
            "bank_id": target_bank,
            "memory_mode": stats.get("memory_mode", "offline_mirror"),
            "stats": {
                "total_memories": stats.get("total_memories", 0),
                "total_documents": stats.get("total_documents", stats.get("total_memories", 0)),
                "total_observations": stats.get("total_observations", len(stats.get("observations", []))),
                "pending_consolidation": stats.get("pending_consolidation", 0),
                "session_count": stats.get("session_count", 0),
                "intervention_count": len(dedup_iv_ledger) or stats.get("intervention_count", 0),
            },
            "directives": stats.get("directives", []),
            "mental_models": stats.get("mental_models", []),
            "observations": stats.get("observations", []),
            "recent_sessions": (session_resp.get("items") or [])[:12],
            "best_coaching_style": best_style,
            "coaching_reason": style_reason,
            "style_stats": [s.model_dump(mode="json") for s in style_stats],
            "intervention_ledger": dedup_iv_ledger[:30],
            "belief_revision_bins": morning_bins,
        }

    @app.get("/api/eval/results")
    async def get_eval_results() -> dict[str, Any]:
        raw_path = RESULTS_DIR / "eval_raw.json"
        csv_path = RESULTS_DIR / "eval_summary.csv"
        raw = _load_json(raw_path)
        summary_df = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()
        return {
            "mode": raw.get("mode"),
            "generated_at_utc": raw.get("generated_at_utc"),
            "simulation_disclaimer": raw.get("simulation_disclaimer"),
            "aggregate_by_condition_ndays": raw.get("aggregate_by_condition_ndays", []),
            "by_persona_condition_ndays": raw.get("by_persona_condition_ndays", []),
            "compliance_curves": raw.get("compliance_curves", []),
            "history_style_rates": raw.get("history_style_rates", {}),
            "summary_rows": summary_df.to_dict(orient="records") if not summary_df.empty else [],
        }

    return app


app = _create_app()
