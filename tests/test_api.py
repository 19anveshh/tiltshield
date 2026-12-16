"""Phase 4 FastAPI integration tests covering all REST endpoints, split-screen, retain, and UI serving."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import _create_app
from memory.bank_config import DAY1_EMPTY_BANK_ID
from memory.client import MemoryGateway
from memory.load_history import seed_persona_history


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    """Create an isolated offline TestClient backed by a seeded temporary mirror."""
    app = _create_app(offline_safe_mode=True)
    gw = MemoryGateway(mirror_dir=tmp_path, force_offline=True)

    async def _seed() -> None:
        await gw.aensure_bank(DAY1_EMPTY_BANK_ID, None, create_mental_models=False)
        await seed_persona_history(gw, "ravi", days_limit=60)
        await seed_persona_history(gw, "meera", days_limit=60)
        await seed_persona_history(gw, "arjun", days_limit=60)

    asyncio.run(_seed())
    app.state.runtime.gateway = gw
    app.state.runtime.coach.gateway = gw

    with TestClient(app) as client:
        yield client


def test_ui_and_static_assets_served(api_client: TestClient) -> None:
    r_index = api_client.get("/")
    assert r_index.status_code == 200
    assert "TiltShield" in r_index.text
    assert "Split-Screen Firewall" in r_index.text

    r_css = api_client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "--bg-void: #080b10" in r_css.text

    r_js = api_client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "/api/firewall/split-check" in r_js.text


def test_health_personas_presets_and_ticker(api_client: TestClient) -> None:
    h = api_client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["offline_safe_mode"] is True
    assert h["hindsight_mode"] == "offline_mirror"
    assert "tiltshield_ravi" in h["banks"]

    personas = api_client.get("/api/personas").json()["personas"]
    assert {p["persona"]["persona_id"] for p in personas} == {"ravi", "meera", "arjun"}

    presets = api_client.get("/api/presets").json()
    assert len(presets["stage_demo_presets"]) == 6
    assert len(presets["held_out_eval_points"]) == 45

    tick_bn = api_client.get("/api/market/ticker?symbol=BANKNIFTY").json()
    assert tick_bn["symbol"] == "BANKNIFTY"
    assert tick_bn["source"] == "local_candles"
    assert tick_bn["price"] > 20000

    tick_sol = api_client.get("/api/market/ticker?symbol=SOLUSDT").json()
    assert tick_sol["symbol"] == "SOLUSDT"
    assert tick_sol["source"] == "local_candles"
    assert tick_sol["price"] > 50

    toggle = api_client.post("/api/config/offline", json={"offline_safe_mode": True}).json()
    assert toggle["offline_safe_mode"] is True


def test_split_check_and_live_outcome_retain(api_client: TestClient) -> None:
    presets = api_client.get("/api/presets").json()["stage_demo_presets"]
    demo_ravi = next(p for p in presets if p["eval_id"] == "demo_ravi_expiry_revenge_block")
    ctx = demo_ravi["session_context"]

    order_payload = {
        "persona_id": demo_ravi["persona_id"],
        "symbol": demo_ravi["symbol"],
        "side": demo_ravi["side"],
        "proposed_size": demo_ravi["proposed_size"],
        "stop_present": demo_ravi["stop_present"],
        "stop_r_dist": demo_ravi["stop_r_dist"],
        "target_r_dist": demo_ravi["target_r_dist"],
        "timestamp_ist": demo_ravi["timestamp_ist"],
        "daily_pnl_R_so_far": ctx["daily_pnl_R_so_far"],
        "trades_today_so_far": ctx["trades_today_so_far"],
        "losses_today_so_far": ctx["losses_today_so_far"],
        "consecutive_losses": ctx["consecutive_losses"],
        "consecutive_wins": ctx["consecutive_wins"],
        "minutes_since_last_trade": ctx["minutes_since_last_trade"],
        "last_trade_outcome_R": ctx["last_trade_outcome_R"],
        "market_volatility_regime": ctx["market_volatility_regime"],
        "trader_note": ctx["trader_note"],
    }

    split_resp = api_client.post("/api/firewall/split-check", json=order_payload)
    assert split_resp.status_code == 200
    split_data = split_resp.json()

    day1 = split_data["day1_empty"]
    learned = split_data["learned"]
    assert day1["evidence"] == []
    assert day1["coaching_style"] == "generic_reminder"
    assert learned["decision"] == "BLOCK_COOLDOWN"
    assert learned["coaching_style"] == "cooldown_plus_size_cap"
    assert len(learned["evidence"]) >= 1
    assert split_data["delta_summary"]["coaching_style_adapted"] is True

    # Single firewall check works too
    check_resp = api_client.post("/api/firewall/check", json=order_payload)
    assert check_resp.status_code == 200
    assert check_resp.json()["decision"] == "BLOCK_COOLDOWN"

    # Log overridden trade outcome -> verifies live retain() increments bank memory count
    before_mem = api_client.get("/api/memory/ravi").json()["stats"]["total_memories"]
    out_resp = api_client.post(
        "/api/firewall/outcome",
        json={
            "persona_id": "ravi",
            "order": order_payload,
            "verdict_decision": learned["decision"],
            "coaching_style": learned["coaching_style"],
            "trader_complied": False,
            "override_executed": True,
            "stop_removed_in_trade": True,
            "outcome_R": -3.2,
            "notes": "API integration test override",
        },
    )
    assert out_resp.status_code == 200
    out_data = out_resp.json()
    assert out_data["outcome_R"] == -3.2
    assert out_data["updated_memory_count"] == before_mem + 2


def test_memory_inspector_and_eval_endpoints(api_client: TestClient) -> None:
    arjun = api_client.get("/api/memory/arjun").json()
    assert arjun["persona_id"] == "arjun"
    assert arjun["best_coaching_style"] == "own_history_cited"
    assert len(arjun["directives"]) == 3
    assert len(arjun["belief_revision_bins"]) == 6
    assert arjun["belief_revision_bins"][0]["avg_morning_trades"] > arjun["belief_revision_bins"][-1]["avg_morning_trades"]
    assert len(arjun["intervention_ledger"]) >= 10

    assert api_client.get("/api/memory/unknown_user").status_code == 404

    ev = api_client.get("/api/eval/results").json()
    assert len(ev["aggregate_by_condition_ndays"]) == 12
    assert len(ev["compliance_curves"]) == 3
