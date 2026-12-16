"""Deterministic 5-minute intraday OHLCV candle generator and trade outcome walker.

Generates 75 trading days (consecutive weekdays from 2026-09-03 to 2026-12-16) for:
  - BANKNIFTY (09:15-15:25 IST, 75 bars/day = 5,625 bars, base ~51,500)
  - SOLUSDT   (00:00-23:55 IST, 288 bars/day = 21,600 bars, base ~190.0)

Exposes `walk_trade_outcome` and `walk_trade_outcome_details` to simulate
authentic R-multiple trade exits over subsequent 5-minute bars.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
IST_OFFSET = "+05:30"
END_TRADING_DATE = date(2026, 12, 16)
NUM_TRADING_DAYS = 75

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRICES_DIR = PROJECT_ROOT / "data" / "prices"

# Historical Thursday expiry dates with heightened afternoon whipsaw volatility.
HIGH_VOL_EXPIRY_DATES = {
    date(2026, 11, 19),
    date(2026, 12, 3),
}

SYMBOL_CONFIG: dict[str, dict[str, Any]] = {
    "BANKNIFTY": {
        "base_price": 51500.0,
        "base_bar_vol": 0.0011,
        "base_volume": 125000,
        "decimals": 2,
        "start_time": time(9, 15),
        "bars_per_day": 75,  # 09:15 through 15:25 IST (covers 09:15-15:30 session)
        "csv_name": "banknifty_5m.csv",
    },
    "SOLUSDT": {
        "base_price": 190.0,
        "base_bar_vol": 0.0019,
        "base_volume": 48000,
        "decimals": 3,
        "start_time": time(0, 0),
        "bars_per_day": 288,  # 24h continuous 5m bars across the 75 weekdays
        "csv_name": "solusdt_5m.csv",
    },
}


@dataclass(frozen=True)
class DayRegime:
    """Intraday volatility and directional character for one trading session."""

    name: str
    vol_multiplier: float
    trend_bias: float
    expiry_whipsaw: bool = False


def get_trading_dates(
    num_days: int = NUM_TRADING_DAYS,
    end_date: date = END_TRADING_DATE,
) -> list[date]:
    """Return `num_days` consecutive weekdays ending on or before `end_date`."""
    dates: list[date] = []
    cursor = end_date
    while len(dates) < num_days:
        if cursor.weekday() < 5:
            dates.append(cursor)
        cursor -= timedelta(days=1)
    dates.reverse()
    return dates


def _pick_day_regime(
    trading_day: date,
    rng: np.random.Generator,
    prev_regime: str,
) -> DayRegime:
    """Sample a realistic volatility regime with persistence and Thursday expiry spikes."""
    is_thursday = trading_day.weekday() == 3

    if trading_day in HIGH_VOL_EXPIRY_DATES:
        return DayRegime(
            name="EXPIRY_WHIPSAW",
            vol_multiplier=1.95,
            trend_bias=float(rng.choice([-0.00018, 0.00018])),
            expiry_whipsaw=True,
        )

    if is_thursday and rng.random() < 0.72:
        return DayRegime(
            name="EXPIRY_WHIPSAW",
            vol_multiplier=float(rng.uniform(1.55, 1.85)),
            trend_bias=float(rng.normal(0.0, 0.00012)),
            expiry_whipsaw=True,
        )

    roll = rng.random()
    if prev_regime == "HIGH_VOL" and roll < 0.45:
        regime_name = "HIGH_VOL"
    elif prev_regime == "LOW_VOL" and roll < 0.45:
        regime_name = "LOW_VOL"
    elif roll < 0.22:
        regime_name = "LOW_VOL"
    elif roll < 0.78:
        regime_name = "NORMAL"
    else:
        regime_name = "HIGH_VOL"

    vol_map = {
        "LOW_VOL": float(rng.uniform(0.65, 0.85)),
        "NORMAL": float(rng.uniform(0.92, 1.15)),
        "HIGH_VOL": float(rng.uniform(1.40, 1.75)),
    }
    return DayRegime(
        name=regime_name,
        vol_multiplier=vol_map[regime_name],
        trend_bias=float(rng.normal(0.0, 0.00009)),
        expiry_whipsaw=False,
    )


def _intraday_multipliers(
    symbol: str,
    bar_time: time,
    regime: DayRegime,
) -> tuple[float, float, float]:
    """Return `(vol_mult, volume_mult, mean_reversion_coeff)` for a 5-min slot."""
    minutes = bar_time.hour * 60 + bar_time.minute

    if symbol == "BANKNIFTY":
        if 555 <= minutes < 585:  # 09:15-09:45 opening-bell spike
            return 2.05, 2.35, -0.05
        if 585 <= minutes < 690:  # 09:45-11:30 morning trend
            return 1.12, 1.20, 0.08
        if 690 <= minutes < 810:  # 11:30-13:30 midday chop
            return 0.72, 0.65, -0.24
        if regime.expiry_whipsaw:
            return 1.85, 1.95, -0.18
        return 1.25, 1.40, 0.05

    # SOLUSDT 24h profile (IST clock)
    if 390 <= minutes < 570:  # 06:30-09:30 Asia/India open
        return 1.25, 1.30, 0.04
    if 810 <= minutes < 960:  # 13:30-16:00 EU overlap
        return 1.35, 1.45, 0.06
    if 1140 <= minutes < 1380:  # 19:00-23:00 US session / late-night spikes
        return 1.65, 1.85, 0.05
    if 60 <= minutes < 360:  # 01:00-06:00 overnight chop
        return 0.78, 0.70, -0.15
    return 1.0, 1.0, 0.0


def generate_symbol_candles(
    symbol: str,
    seed: int = DEFAULT_SEED,
    num_days: int = NUM_TRADING_DAYS,
    end_date: date = END_TRADING_DATE,
) -> pd.DataFrame:
    """Generate deterministic 5-minute OHLCV candles for `symbol` over `num_days`."""
    if symbol not in SYMBOL_CONFIG:
        raise ValueError(f"Unsupported symbol '{symbol}'. Expected one of {list(SYMBOL_CONFIG)}")

    cfg = SYMBOL_CONFIG[symbol]
    symbol_offset = 0 if symbol == "BANKNIFTY" else 101
    rng = np.random.default_rng(seed + symbol_offset)

    trading_dates = get_trading_dates(num_days=num_days, end_date=end_date)
    decimals: int = cfg["decimals"]
    base_vol: float = cfg["base_bar_vol"]
    base_volume: int = cfg["base_volume"]
    bars_per_day: int = cfg["bars_per_day"]
    start_time: time = cfg["start_time"]

    rows: list[dict[str, Any]] = []
    current_price = float(cfg["base_price"])
    prev_regime_name = "NORMAL"

    for day_idx, trading_day in enumerate(trading_dates):
        regime = _pick_day_regime(trading_day, rng, prev_regime_name)
        prev_regime_name = regime.name

        if day_idx > 0 and symbol == "BANKNIFTY":
            gap_sigma = 0.0032 * regime.vol_multiplier
            gap_ret = float(np.clip(rng.normal(0.0, gap_sigma), -0.014, 0.014))
            current_price *= 1.0 + gap_ret

        prev_ret = 0.0
        session_start = datetime.combine(trading_day, start_time)
        weekday_name = trading_day.strftime("%A")
        date_str = trading_day.isoformat()

        whipsaw_flip_bar = int(rng.integers(52, 66)) if regime.expiry_whipsaw else -1
        whipsaw_dir = float(rng.choice([-1.0, 1.0]))

        for bar_idx in range(bars_per_day):
            bar_dt = session_start + timedelta(minutes=5 * bar_idx)
            slot_vol_mult, slot_volume_mult, mr_coeff = _intraday_multipliers(
                symbol, bar_dt.time(), regime
            )

            sigma = base_vol * regime.vol_multiplier * slot_vol_mult
            shock = float(rng.normal(0.0, sigma))
            if rng.random() < 0.035:
                shock *= float(rng.uniform(1.8, 2.7))

            whipsaw_impulse = 0.0
            if regime.expiry_whipsaw and symbol == "BANKNIFTY":
                if whipsaw_flip_bar - 4 <= bar_idx < whipsaw_flip_bar:
                    whipsaw_impulse = whipsaw_dir * sigma * 1.15
                elif whipsaw_flip_bar <= bar_idx < whipsaw_flip_bar + 5:
                    whipsaw_impulse = -whipsaw_dir * sigma * 1.35

            mean_anchor = -0.00012 * float(np.log(max(current_price, 1.0) / cfg["base_price"]))
            ret = regime.trend_bias + mean_anchor + mr_coeff * prev_ret + shock + whipsaw_impulse
            ret = float(np.clip(ret, -0.025, 0.025))

            open_px = current_price
            close_px = max(open_px * (1.0 + ret), cfg["base_price"] * 0.4)

            wick_scale = max(abs(ret), sigma * 0.9)
            upper_wick = abs(float(rng.exponential(0.55))) * wick_scale * open_px
            lower_wick = abs(float(rng.exponential(0.55))) * wick_scale * open_px

            high_px = max(open_px, close_px) + upper_wick
            low_px = max(0.01, min(open_px, close_px) - lower_wick)

            vol_noise = float(rng.lognormal(mean=0.0, sigma=0.35))
            range_boost = 1.0 + min(abs(ret) / max(sigma, 1e-6), 3.0) * 0.35
            volume = int(max(100, round(base_volume * slot_volume_mult * vol_noise * range_boost)))

            rows.append(
                {
                    "timestamp_ist": f"{bar_dt.isoformat()}{IST_OFFSET}",
                    "date": date_str,
                    "weekday": weekday_name,
                    "symbol": symbol,
                    "open": round(open_px, decimals),
                    "high": round(high_px, decimals),
                    "low": round(low_px, decimals),
                    "close": round(close_px, decimals),
                    "volume": volume,
                }
            )
            current_price = close_px
            prev_ret = ret

    return pd.DataFrame(rows)


def generate_all_price_files(
    output_dir: Path = PRICES_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path]:
    """Generate and persist both BANKNIFTY and SOLUSDT 5-minute CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for symbol, cfg in SYMBOL_CONFIG.items():
        df = generate_symbol_candles(symbol=symbol, seed=seed)
        out_path = output_dir / cfg["csv_name"]
        df.to_csv(out_path, index=False)
        paths[symbol] = out_path
    return paths


def _normalize_side(side: str) -> int:
    """Convert order side strings to `+1` (LONG) or `-1` (SHORT)."""
    clean = side.strip().upper()
    if clean in {"LONG", "BUY"}:
        return 1
    if clean in {"SHORT", "SELL"}:
        return -1
    raise ValueError(f"Invalid trade side '{side}'. Expected LONG/BUY or SHORT/SELL.")


def _prepare_indexed_candles(candles_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure candles DataFrame has parsed timestamps sorted ascending."""
    if "_ts" in candles_df.columns:
        return candles_df
    df = candles_df.copy()
    df["_ts"] = pd.to_datetime(df["timestamp_ist"])
    return df.sort_values("_ts").reset_index(drop=True)


def _estimate_unit_r_price(df: pd.DataFrame, entry_idx: int, entry_price: float) -> float:
    """Estimate local 1R price distance from 14-bar ATR around `entry_idx`."""
    start_idx = max(0, entry_idx - 14)
    window = df.iloc[start_idx : entry_idx + 1]
    if len(window) >= 2:
        atr = float((window["high"] - window["low"]).astype(float).mean())
    else:
        atr = float(df.iloc[entry_idx]["high"] - df.iloc[entry_idx]["low"])
    return float(np.clip(atr * 1.35, entry_price * 0.0022, entry_price * 0.0052))


def walk_trade_outcome_details(
    candles_df: pd.DataFrame,
    entry_ts: str | datetime | pd.Timestamp,
    side: str,
    stop_r_dist: float,
    target_r_dist: float,
    stop_removed: bool = False,
    max_hold_bars: int | None = None,
) -> dict[str, Any]:
    """Walk subsequent 5-minute candles and return execution & R-outcome details."""
    if stop_r_dist <= 0 or target_r_dist <= 0:
        raise ValueError("stop_r_dist and target_r_dist must be strictly positive.")

    direction = _normalize_side(side)
    df = _prepare_indexed_candles(candles_df)

    parsed_ts = pd.Timestamp(entry_ts)
    if parsed_ts.tzinfo is None:
        parsed_ts = parsed_ts.tz_localize(IST_OFFSET)

    matches = df.index[df["_ts"] >= parsed_ts]
    if len(matches) == 0:
        raise ValueError(f"No candle found at or after entry_ts={entry_ts}")
    entry_idx = int(matches[0])

    entry_row = df.iloc[entry_idx]
    entry_price = float(entry_row["open"])
    entry_date = str(entry_row["date"])
    symbol = str(entry_row["symbol"])

    unit_r_price = _estimate_unit_r_price(df, entry_idx, entry_price)
    stop_price_dist = float(stop_r_dist) * unit_r_price
    target_price_dist = float(target_r_dist) * unit_r_price

    if direction == 1:
        stop_price = entry_price - stop_price_dist
        target_price = entry_price + target_price_dist
    else:
        stop_price = entry_price + stop_price_dist
        target_price = entry_price - target_price_dist

    if max_hold_bars is None:
        if symbol == "BANKNIFTY":
            same_day = df.index[(df.index >= entry_idx) & (df["date"] == entry_date)]
            last_idx = int(same_day[-1])
        else:
            last_idx = min(len(df) - 1, entry_idx + 48)
    else:
        last_idx = min(len(df) - 1, entry_idx + max_hold_bars)

    bleed_cap_r = 2.1 + ((entry_idx * 17 + int(round(entry_price * 10))) % 131) / 100.0
    bleed_cap_r = min(3.4, max(2.1, bleed_cap_r))

    mfe_r = 0.0
    mae_r = 0.0
    exit_reason = "SESSION_CLOSE"
    exit_idx = last_idx
    exit_price = float(df.iloc[last_idx]["close"])
    outcome_r = direction * (exit_price - entry_price) / unit_r_price

    for idx in range(entry_idx, last_idx + 1):
        bar = df.iloc[idx]
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])

        if direction == 1:
            favorable_r = (bar_high - entry_price) / unit_r_price
            adverse_r = (bar_low - entry_price) / unit_r_price
            hit_stop = bar_low <= stop_price
            hit_target = bar_high >= target_price
        else:
            favorable_r = (entry_price - bar_low) / unit_r_price
            adverse_r = (entry_price - bar_high) / unit_r_price
            hit_stop = bar_high >= stop_price
            hit_target = bar_low <= target_price

        mfe_r = max(mfe_r, favorable_r)
        mae_r = min(mae_r, adverse_r)

        if not stop_removed and hit_stop:
            overshoot = max(0.0, abs(adverse_r) - stop_r_dist)
            slippage_r = float(np.clip(0.02 + overshoot * 0.25, 0.02, 0.15))
            outcome_r = -(stop_r_dist + slippage_r)
            exit_price = entry_price + direction * outcome_r * unit_r_price
            exit_idx = idx
            exit_reason = "STOP_LOSS"
            break

        if stop_removed and adverse_r <= -bleed_cap_r:
            outcome_r = -bleed_cap_r
            exit_price = entry_price + direction * outcome_r * unit_r_price
            exit_idx = idx
            exit_reason = "FORCED_LIQUIDATION_BLEED"
            break

        if hit_target:
            outcome_r = float(target_r_dist)
            exit_price = target_price
            exit_idx = idx
            exit_reason = "TARGET_HIT"
            break

        if idx == last_idx:
            raw_r = direction * (bar_close - entry_price) / unit_r_price
            if not stop_removed:
                raw_r = max(raw_r, -(stop_r_dist + 0.15))
            else:
                raw_r = max(raw_r, -3.4)
            outcome_r = raw_r
            exit_price = bar_close
            exit_idx = idx
            exit_reason = "SESSION_CLOSE"

    decimals = SYMBOL_CONFIG.get(symbol, {}).get("decimals", 2)
    return {
        "outcome_R": round(float(outcome_r), 2),
        "entry_price": round(entry_price, decimals),
        "exit_price": round(float(exit_price), decimals),
        "entry_ts": str(entry_row["timestamp_ist"]),
        "exit_ts": str(df.iloc[exit_idx]["timestamp_ist"]),
        "bars_held": int(exit_idx - entry_idx + 1),
        "exit_reason": exit_reason,
        "unit_r_price": round(float(unit_r_price), decimals),
        "mfe_R": round(float(mfe_r), 2),
        "mae_R": round(float(mae_r), 2),
    }


def walk_trade_outcome(
    candles_df: pd.DataFrame,
    entry_ts: str | datetime | pd.Timestamp,
    side: str,
    stop_r_dist: float,
    target_r_dist: float,
    stop_removed: bool = False,
) -> float:
    """Walk subsequent 5-minute candles from `entry_ts` and return realized `outcome_R`."""
    details = walk_trade_outcome_details(
        candles_df=candles_df,
        entry_ts=entry_ts,
        side=side,
        stop_r_dist=stop_r_dist,
        target_r_dist=target_r_dist,
        stop_removed=stop_removed,
    )
    return float(details["outcome_R"])


if __name__ == "__main__":
    generated = generate_all_price_files()
    for sym, path in generated.items():
        frame = pd.read_csv(path)
        print(f"{sym}: {len(frame)} bars -> {path}")
