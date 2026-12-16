"""Binance Futures public mark-price & optional signed Testnet client with offline fallback."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
import pandas as pd

from sim.prices import PRICES_DIR

BINANCE_FAPI_BASE = "https://fapi.binance.com"
BINANCE_TESTNET_BASE = "https://testnet.binancefuture.com"
IST_TZ = timezone(timedelta(hours=5, minutes=30))

_LOCAL_CANDLE_CACHE: dict[str, dict[str, Any]] = {}


def _get_local_latest_tick(symbol: str) -> dict[str, Any]:
    """Read latest deterministic close price from local 5m CSVs (zero network)."""
    sym = symbol.strip().upper()
    if sym not in _LOCAL_CANDLE_CACHE:
        csv_name = "banknifty_5m.csv" if sym == "BANKNIFTY" else "solusdt_5m.csv"
        path = PRICES_DIR / csv_name
        df = pd.read_csv(path)
        last = df.iloc[-1]
        _LOCAL_CANDLE_CACHE[sym] = {
            "symbol": sym,
            "price": round(float(last["close"]), 3 if sym != "BANKNIFTY" else 2),
            "source": "local_candles",
            "timestamp_ist": str(last["timestamp_ist"]),
        }
    return dict(_LOCAL_CANDLE_CACHE[sym])


async def get_market_ticker(
    symbol: str,
    *,
    offline_safe_mode: bool = False,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Fetch live Binance Futures price for crypto symbols or return deterministic 5m fallback."""
    sym = symbol.strip().upper()
    is_crypto = sym.endswith("USDT")

    if offline_safe_mode or not is_crypto:
        return _get_local_latest_tick(sym)

    url = f"{BINANCE_FAPI_BASE}/fapi/v1/ticker/price"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url, params={"symbol": sym})
            resp.raise_for_status()
            data = resp.json()
            price = float(data["price"])
            ts_ist = datetime.now(IST_TZ).isoformat(timespec="seconds")
            return {
                "symbol": sym,
                "price": round(price, 3),
                "source": "binance_live",
                "timestamp_ist": ts_ist,
            }
    except Exception as exc:
        fallback = _get_local_latest_tick(sym)
        fallback["fallback_reason"] = str(exc)
        return fallback


def testnet_keys_configured() -> bool:
    """Return True when both Binance Futures Testnet API credentials are present."""
    k = os.getenv("BINANCE_TESTNET_KEY", "").strip()
    s = os.getenv("BINANCE_TESTNET_SECRET", "").strip()
    return bool(k and s)


async def submit_testnet_order_if_allowed(
    *,
    symbol: str,
    side: str,
    quantity: float,
    verdict_decision: str,
    offline_safe_mode: bool = False,
    timeout: float = 4.0,
) -> dict[str, Any]:
    """Submit a signed market order to Binance Futures Testnet only when keys exist & firewall allows."""
    sym = symbol.strip().upper()
    if verdict_decision == "BLOCK_COOLDOWN":
        return {"executed": False, "status": "blocked_by_tiltshield"}
    if offline_safe_mode or sym == "BANKNIFTY" or not testnet_keys_configured():
        return {"executed": False, "status": "simulated_local_only"}

    api_key = os.getenv("BINANCE_TESTNET_KEY", "").strip()
    api_secret = os.getenv("BINANCE_TESTNET_SECRET", "").strip()
    binance_side = "BUY" if side.strip().upper() == "LONG" else "SELL"

    params = {
        "symbol": sym,
        "side": binance_side,
        "type": "MARKET",
        "quantity": round(quantity, 2),
        "timestamp": int(time.time() * 1000),
        "recvWindow": 5000,
    }
    query_str = urlencode(params)
    signature = hmac.new(
        api_secret.encode("utf-8"), query_str.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    url = f"{BINANCE_TESTNET_BASE}/fapi/v1/order?{query_str}&signature={signature}"

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers={"X-MBX-APIKEY": api_key})
            resp.raise_for_status()
            return {"executed": True, "status": "testnet_filled", "order": resp.json()}
    except Exception as exc:
        return {"executed": False, "status": "testnet_error", "detail": str(exc)}
