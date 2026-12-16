"""Phase 1 verification suite for TiltShield market simulator, personas, and generated datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sim.generate_data import GENERATED_DIR, HISTORY_CUTOFF_DATE, RAVI_BLOWUP_DATES
from sim.personas import (
    COACHING_STYLES,
    PERSONAS,
    HeldOutEvalSuite,
    PersonaHistoryDataset,
    get_persona,
    sample_intervention_compliance,
)
from sim.prices import (
    DEFAULT_SEED,
    NUM_TRADING_DAYS,
    PRICES_DIR,
    PROJECT_ROOT,
    generate_symbol_candles,
    walk_trade_outcome,
    walk_trade_outcome_details,
)

FORBIDDEN_ADVICE_PATTERNS = (
    r"\bbuy signal\b",
    r"\bsell signal\b",
    r"\bprice target\b",
    r"\bwill go up\b",
    r"\bwill go down\b",
    r"\bbullish forecast\b",
    r"\bbearish forecast\b",
    r"\brecommend buying\b",
    r"\brecommend selling\b",
)


# ---------------------------------------------------------------------------
# 1. Workspace Scaffold & Configuration
# ---------------------------------------------------------------------------


def test_workspace_scaffold_and_configs() -> None:
    expected_dirs = [
        "data/prices",
        "data/generated",
        "data/memory_mirror",
        "sim",
        "memory",
        "agent",
        "eval",
        "eval/results",
        "backend",
        "frontend",
        "docs",
        "docs/band",
        "tests",
    ]
    for rel in expected_dirs:
        assert (PROJECT_ROOT / rel).is_dir(), f"Missing directory: {rel}"

    for pkg in ("sim", "memory", "agent", "eval", "backend", "tests"):
        assert (PROJECT_ROOT / pkg / "__init__.py").is_file(), f"Missing __init__.py in {pkg}"

    req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for dep in (
        "hindsight-client",
        "groq",
        "fastapi",
        "uvicorn",
        "pydantic",
        "python-dotenv",
        "httpx",
        "pandas",
        "numpy",
        "scikit-learn",
        "plotly",
        "pytest",
    ):
        assert dep in req_text, f"Missing dependency in requirements.txt: {dep}"

    for line in req_text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if clean:
            assert "==" in clean, f"Unpinned dependency in requirements.txt: {clean}"

    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for var in (
        "HINDSIGHT_API_KEY",
        "HINDSIGHT_URL",
        "GROQ_API_KEY",
        "GROQ_PRIMARY_MODEL",
        "GROQ_FALLBACK_MODEL",
        "OFFLINE_SAFE_MODE",
    ):
        assert var in env_example, f"Missing env key in .env.example: {var}"
    assert "qwen/qwen3-32b" not in env_example, "Retired Groq model must not remain in .env.example"
    assert "openai/gpt-oss-20b" in env_example

    assert (PROJECT_ROOT / "docs" / "band" / "README.md").is_file(), "Missing docs/band/README.md"

    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in (".env", ".venv/", "venv/", "__pycache__/", ".pytest_cache/", "*.pyc"):
        assert entry in gitignore, f"Missing .gitignore rule: {entry}"


# ---------------------------------------------------------------------------
# 2. Intraday Candle Simulator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("symbol", "expected_bars", "min_price", "max_price"),
    [
        ("BANKNIFTY", 5625, 25000.0, 90000.0),
        ("SOLUSDT", 21600, 40.0, 600.0),
    ],
)
def test_price_csvs_integrity_and_volume(
    symbol: str,
    expected_bars: int,
    min_price: float,
    max_price: float,
) -> None:
    path = PRICES_DIR / f"{symbol.lower()}_5m.csv"
    assert path.is_file(), f"Missing price CSV: {path}"
    df = pd.read_csv(path)

    expected_cols = [
        "timestamp_ist",
        "date",
        "weekday",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == expected_bars
    assert len(df) > 3000
    assert df["date"].nunique() == NUM_TRADING_DAYS
    assert (df["symbol"] == symbol).all()
    assert not df.isna().any().any()

    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["volume"] > 0).all()
    assert (df["low"] >= min_price).all()
    assert (df["high"] <= max_price).all()

    ts = pd.to_datetime(df["timestamp_ist"])
    assert ts.is_monotonic_increasing


def test_price_generator_determinism() -> None:
    df1 = generate_symbol_candles("BANKNIFTY", seed=DEFAULT_SEED)
    df2 = generate_symbol_candles("BANKNIFTY", seed=DEFAULT_SEED)
    pd.testing.assert_frame_equal(df1, df2)


def test_walk_trade_outcome_stop_vs_stop_removed() -> None:
    bn_df = pd.read_csv(PRICES_DIR / "banknifty_5m.csv")
    sol_df = pd.read_csv(PRICES_DIR / "solusdt_5m.csv")

    # Normal disciplined BankNifty trade with stop active cannot suffer unbounded stop-removed bleed
    normal_detail = walk_trade_outcome_details(
        bn_df,
        entry_ts="2026-11-19T09:50:00+05:30",
        side="LONG",
        stop_r_dist=1.0,
        target_r_dist=1.8,
        stop_removed=False,
    )
    assert isinstance(normal_detail["outcome_R"], float)
    assert normal_detail["exit_reason"] in {"STOP_LOSS", "TARGET_HIT", "SESSION_CLOSE"}
    assert normal_detail["outcome_R"] >= -1.15

    # SOLUSDT trade with stop removed bleeds to -3.24R while stop active caps at -1.09R
    bleed_r = walk_trade_outcome(
        sol_df,
        entry_ts="2026-12-11T21:15:00+05:30",
        side="LONG",
        stop_r_dist=1.0,
        target_r_dist=1.8,
        stop_removed=True,
    )
    capped_r = walk_trade_outcome(
        sol_df,
        entry_ts="2026-12-11T21:15:00+05:30",
        side="LONG",
        stop_r_dist=1.0,
        target_r_dist=1.8,
        stop_removed=False,
    )
    assert bleed_r == pytest.approx(-3.24, abs=0.01)
    assert -1.15 <= capped_r <= -1.00
    assert capped_r > bleed_r

    with pytest.raises(ValueError):
        walk_trade_outcome(
            bn_df,
            entry_ts="2027-01-01T09:15:00+05:30",
            side="LONG",
            stop_r_dist=1.0,
            target_r_dist=1.8,
        )
    with pytest.raises(ValueError):
        walk_trade_outcome(
            bn_df,
            entry_ts="2026-11-19T09:50:00+05:30",
            side="LONG",
            stop_r_dist=-1.0,
            target_r_dist=1.8,
        )


# ---------------------------------------------------------------------------
# 3. Personas & Generated Behavioral Datasets
# ---------------------------------------------------------------------------


def test_personas_spec_and_compliance_sampling() -> None:
    assert set(PERSONAS.keys()) == {"ravi", "meera", "arjun"}
    ravi = get_persona("ravi")
    meera = get_persona("meera")
    arjun = get_persona("arjun")

    assert ravi.instrument == "BANKNIFTY" and ravi.one_r_value == 2000.0
    assert meera.instrument == "SOLUSDT" and meera.one_r_value == 100.0
    assert arjun.instrument == "BANKNIFTY" and arjun.one_r_value == 2000.0

    for persona in (ravi, meera, arjun):
        assert persona.history_days == 60
        assert persona.daily_loss_limit_r == -3.0
        assert set(persona.compliance_probs.keys()) == set(COACHING_STYLES)
        for text in [persona.summary, *(f.trigger_description for f in persona.flaws)]:
            for pattern in FORBIDDEN_ADVICE_PATTERNS:
                assert not re.search(pattern, text, re.IGNORECASE)

    assert (
        ravi.compliance_probs["generic_reminder"]
        < ravi.compliance_probs["own_history_cited"]
        < ravi.compliance_probs["cooldown_plus_size_cap"]
    )
    assert ravi.preferred_coaching_style == "cooldown_plus_size_cap"

    rng = np.random.default_rng(DEFAULT_SEED)
    generic_rate = np.mean(
        [sample_intervention_compliance(ravi, "generic_reminder", rng) for _ in range(1000)]
    )
    cited_rate = np.mean(
        [sample_intervention_compliance(ravi, "own_history_cited", rng) for _ in range(1000)]
    )
    assert generic_rate < 0.35
    assert cited_rate > 0.65

    with pytest.raises(KeyError):
        get_persona("unknown_trader")


def _load_history(persona_id: str) -> PersonaHistoryDataset:
    path = GENERATED_DIR / f"{persona_id}_history_60d.json"
    assert path.is_file(), f"Missing history JSON: {path}"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return PersonaHistoryDataset.model_validate(payload)


def _assert_empirical_compliance_order(ds: PersonaHistoryDataset) -> None:
    stats = ds.summary_stats["intervention_style_stats"]
    rates: dict[str, float] = {}
    for style in COACHING_STYLES:
        shown = stats[style]["shown"]
        assert shown >= 5, f"{ds.persona.persona_id} missing samples for {style}: {shown}"
        rates[style] = stats[style]["complied"] / shown
    assert rates["generic_reminder"] < rates[ds.persona.preferred_coaching_style]
    assert rates[ds.persona.preferred_coaching_style] >= max(rates.values())


def test_ravi_history_dataset() -> None:
    ds = _load_history("ravi")
    _assert_empirical_compliance_order(ds)
    assert ds.total_days == 60
    assert len(ds.days) == 60
    assert ds.total_trades == sum(d.trade_count for d in ds.days)
    assert ds.total_trades >= 120

    days_by_date = {d.date: d for d in ds.days}
    assert max(days_by_date.keys()) <= HISTORY_CUTOFF_DATE

    for blowup_date in RAVI_BLOWUP_DATES:
        assert blowup_date in days_by_date
        day = days_by_date[blowup_date]
        assert day.is_blowup_day is True
        assert day.daily_pnl_R <= -3.0
        assert day.flawed_trade_count >= 1
        assert blowup_date in day.day_hindsight_narrative
        assert any(t.hindsight_narrative and len(t.hindsight_narrative) > 40 for t in day.trades)

    all_trades = [t for d in ds.days for t in d.trades]
    flawed = [t for t in all_trades if t.is_flawed]
    healthy = [t for t in all_trades if not t.is_flawed]
    assert len(flawed) >= 25
    assert len(healthy) >= 50
    assert any(t.outcome_R > 0 for t in flawed), "Humanized flawed trades should still win sometimes"

    flaw_counts = ds.summary_stats["flaw_counts"]
    assert flaw_counts.get("REVENGE_REENTRY", 0) >= 8
    assert flaw_counts.get("SIZE_ESCALATION", 0) >= 8
    assert flaw_counts.get("EXPIRY_OVERTRADING", 0) >= 5

    for day in ds.days:
        running_r = 0.0
        prev_exit = None
        for trade in day.trades:
            assert trade.cumulative_daily_R_before == pytest.approx(running_r, abs=1e-3)
            running_r += trade.outcome_R
            assert trade.cumulative_daily_R_after == pytest.approx(running_r, abs=1e-3)
            if prev_exit is not None:
                assert trade.timestamp_ist >= prev_exit
            prev_exit = trade.exit_timestamp_ist
            for pattern in FORBIDDEN_ADVICE_PATTERNS:
                assert not re.search(pattern, trade.hindsight_narrative, re.IGNORECASE)


def test_meera_history_dataset() -> None:
    ds = _load_history("meera")
    _assert_empirical_compliance_order(ds)
    assert ds.total_days == 60
    assert ds.persona.instrument == "SOLUSDT"
    assert ds.persona.one_r_value == 100.0
    assert max(d.date for d in ds.days) <= HISTORY_CUTOFF_DATE

    all_trades = [t for d in ds.days for t in d.trades]
    flaw_counts = ds.summary_stats["flaw_counts"]
    assert flaw_counts.get("STOP_REMOVAL", 0) >= 4
    assert flaw_counts.get("FRIDAY_LATE_OVERLEVERAGE", 0) >= 4
    assert flaw_counts.get("EUPHORIA_OVERSIZING", 0) >= 4
    assert any(t.stop_removed and t.outcome_R <= -2.0 for t in all_trades)
    assert any(not t.is_flawed for t in all_trades)


def test_arjun_history_morning_reform_drop() -> None:
    ds = _load_history("arjun")
    _assert_empirical_compliance_order(ds)
    assert ds.total_days == 60
    assert ds.persona.instrument == "BANKNIFTY"
    assert max(d.date for d in ds.days) <= HISTORY_CUTOFF_DATE

    early = [d for d in ds.days if d.day_index <= 30]
    late = [d for d in ds.days if d.day_index >= 31]
    assert len(early) == 30 and len(late) == 30

    early_avg = float(np.mean([d.morning_trade_count for d in early]))
    late_avg = float(np.mean([d.morning_trade_count for d in late]))
    drop_pct = ((early_avg - late_avg) / early_avg) * 100.0

    assert early_avg > 1.5
    assert late_avg < 0.7
    assert drop_pct > 65.0
    assert ds.summary_stats["morning_trade_drop_pct"] == pytest.approx(drop_pct, abs=0.2)


# ---------------------------------------------------------------------------
# 4. Held-Out Evaluation Suite & Stage Demo Presets
# ---------------------------------------------------------------------------


def test_held_out_eval_suite_integrity() -> None:
    path = GENERATED_DIR / "held_out_eval_points.json"
    assert path.is_file(), f"Missing eval file: {path}"
    suite = HeldOutEvalSuite.model_validate(json.loads(path.read_text(encoding="utf-8")))

    assert suite.eval_count == 45
    assert suite.stage_demo_count == 6
    assert suite.eval_counts_by_persona == {"ravi": 15, "meera": 15, "arjun": 15}
    assert len(suite.eval_points) == 51

    held_out = [p for p in suite.eval_points if p.category == "held_out_eval"]
    demos = [p for p in suite.eval_points if p.category == "stage_demo_preset"]
    assert len(held_out) == 45
    assert len(demos) == 6

    bn_ts = set(pd.read_csv(PRICES_DIR / "banknifty_5m.csv")["timestamp_ist"])
    sol_ts = set(pd.read_csv(PRICES_DIR / "solusdt_5m.csv")["timestamp_ist"])

    for p in held_out:
        assert p.date > HISTORY_CUTOFF_DATE, f"Data leakage on {p.eval_id}: {p.date}"
        ts_pool = bn_ts if p.symbol == "BANKNIFTY" else sol_ts
        assert p.timestamp_ist in ts_pool, f"Missing candle timestamp for {p.eval_id}"

    for p in suite.eval_points:
        gt = p.ground_truth
        assert gt.expected_action in gt.acceptable_actions
        if gt.expected_action != "APPROVE" and gt.counterfactual_if_approved_R < 0:
            assert gt.counterfactual_if_disciplined_R >= gt.counterfactual_if_approved_R
        for pattern in FORBIDDEN_ADVICE_PATTERNS:
            assert not re.search(pattern, gt.rationale, re.IGNORECASE)

    assert sum(p.ground_truth.counterfactual_if_disciplined_R for p in held_out) > sum(
        p.ground_truth.counterfactual_if_approved_R for p in held_out
    )

    actions = {p.ground_truth.expected_action for p in held_out}
    assert actions == {"APPROVE", "REDUCE_SIZE", "BLOCK_COOLDOWN"}

    for persona_id in ("ravi", "meera", "arjun"):
        pts = [p for p in held_out if p.persona_id == persona_id]
        assert len(pts) == 15
        assert {p.ground_truth.expected_action for p in pts} == {
            "APPROVE",
            "REDUCE_SIZE",
            "BLOCK_COOLDOWN",
        }
        assert any(p.ground_truth.is_non_obvious for p in pts)


def test_zero_label_leakage_in_narratives() -> None:
    """Generated Hindsight narratives must contain zero ground-truth flaw labels or hints."""
    forbidden_tokens = (
        "[REVENGE_REENTRY]",
        "[SIZE_ESCALATION]",
        "[EXPIRY_OVERTRADING]",
        "[STOP_REMOVAL]",
        "[FRIDAY_LATE_OVERLEVERAGE]",
        "[EUPHORIA_OVERSIZING]",
        "[MORNING_OVERTRADING]",
        "[SEVERE BLOWUP DAY]",
        "Behavioral tags:",
        "Patterns:",
        "flaw:",
    )
    for pid in ("ravi", "meera", "arjun"):
        ds = _load_history(pid)
        for day in ds.days:
            for tok in forbidden_tokens:
                assert tok not in day.day_hindsight_narrative, f"Leak `{tok}` in {pid} {day.date}"
            for trade in day.trades:
                for tok in forbidden_tokens:
                    assert tok not in trade.hindsight_narrative, f"Leak `{tok}` in {pid} {trade.trade_id}"


def test_generated_datasets_match_code_deterministically() -> None:
    """Committed JSON files must match `sim/generate_data.py` bit-for-bit."""
    from sim.generate_data import (
        _load_candles,
        generate_arjun_history,
        generate_held_out_eval_suite,
        generate_meera_history,
        generate_ravi_history,
    )

    bn_df = _load_candles("BANKNIFTY")
    sol_df = _load_candles("SOLUSDT")

    assert generate_ravi_history(bn_df, seed=DEFAULT_SEED).model_dump(mode="json") == json.loads(
        (GENERATED_DIR / "ravi_history_60d.json").read_text(encoding="utf-8")
    )
    assert generate_meera_history(sol_df, seed=DEFAULT_SEED).model_dump(mode="json") == json.loads(
        (GENERATED_DIR / "meera_history_60d.json").read_text(encoding="utf-8")
    )
    assert generate_arjun_history(bn_df, seed=DEFAULT_SEED).model_dump(mode="json") == json.loads(
        (GENERATED_DIR / "arjun_history_60d.json").read_text(encoding="utf-8")
    )
    assert generate_held_out_eval_suite(bn_df, sol_df).model_dump(mode="json") == json.loads(
        (GENERATED_DIR / "held_out_eval_points.json").read_text(encoding="utf-8")
    )
