# TiltShield

**Pre-Trade Behavioral Risk Firewall & Adaptive Coaching Copilot Built with Hindsight Memory**

> Trading journals record the damage after the fact. **TiltShield** remembers how *you* tilt, interrupts you *before* a reckless derivatives order executes, cites verified dates and R-losses from your own history, and learns which warning style actually makes you stop.

> **Compliance & Simulation Notice:** TiltShield is strictly a **pre-trade behavioral risk firewall** (`APPROVE` | `REDUCE_SIZE` | `BLOCK_COOLDOWN`) and capital-protection coach. It **never** predicts prices, generates buy/sell signals, or recommends instruments. All risk and performance metrics use **R-multiples** (`1R` = planned baseline risk per trade; daily loss limit = `-3.0R`), and all benchmark R-savings are **simulated historical counterfactuals** generated deterministically (`seed=42`) on synthetic 5-minute intraday candles. SEBI FY26 F&O figures (e.g., 87.7% of individual F&O traders losing money) reflect persistent empirical loss patterns, not causal claims on simulated traders.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Dark OLED Terminal UI (frontend/)"] -->|"FastAPI REST"| Feat["Deterministic Risk Features"]
    Feat --> Coach["TiltShieldCoach (agent/coach.py)"]
    Coach -->|"1. arecall(query, tags)"| HS["Hindsight Cloud + LocalMemoryMirror"]
    Coach -->|"2. areflect(profile, directives)"| HS
    Coach -->|"3. alist_memories(type:intervention)"| HS
    HS -->|"Verified Dates + Observations + Compliance Ledger"| Style["Explore/Exploit Style Selector"]
    Style --> LLM["Groq LLM (openai/gpt-oss-120b + Fallback)"]
    LLM --> Guards["Safety Guards (JSON, Citation, Non-Advisory, -3.0R Floor)"]
    Guards --> Verdict["APPROVE / REDUCE_SIZE / BLOCK_COOLDOWN"]
    Verdict -->|"Post-Trade Execute / Override"| Learn["aretain(session + intervention)"]
    Learn --> HS
```

---

## Core Capabilities (Complete Architecture)

1. **Deterministic Market Simulator & 3 Trader Personas (`sim/`):**
   - Synthetic 5-minute intraday OHLCV candles (`seed=42`, `75` trading days): `data/prices/banknifty_5m.csv` (`5,625` bars) and `data/prices/solusdt_5m.csv` (`21,600` bars), plus candle-walked counterfactuals with normal stops (`-1.0R` to `-1.15R`) vs stop-removal bleeds (`-2.1R` to `-3.4R`).
   - Three grounded personas over 60 historical days (`<= 2026-12-04`) + `45` strictly held-out evaluation points (`Days 61–75`) + `6` stage demo presets:
     - **`ravi` (`BANKNIFTY`, `1R = ₹2,000`):** Revenge re-entry, post-loss size escalation, stop removal, and Thursday expiry overtrading (`2026-11-19` & `2026-12-03` blowups).
     - **`meera` (`SOLUSDT`, `1R = $100`):** Stop removal under drawdown, Friday late-night (`>= 21:00 IST`) over-leverage, and post-win euphoria oversizing.
     - **`arjun` (`BANKNIFTY`, `1R = ₹2,000`):** Longitudinal belief revision — `2.533` morning trades/day in Days 1–30 falling **89.47%** to `0.267`/day in Days 31–60.

2. **Label-Free Hindsight Memory & Offline Mirror (`memory/`):**
   - Configures isolated banks (`tiltshield_day1_empty`, `tiltshield_ravi`, `tiltshield_meera`, `tiltshield_arjun`) with bank missions, 3 hard directives (`no_financial_advice`, `cite_only_recalled_evidence`, `adapt_to_compliance`), and 2 auto-refreshing mental models (`top_behavioral_leaks`, `effective_coaching_style`) consolidated across `331` / `202` / `254` observations (`pending=0`, snapshot in [`docs/proof/live_bank_stats.json`](docs/proof/live_bank_stats.json)).
   - Retains purely observable session & intervention telemetry with zero planted flaw tags, and writes through to `data/memory_mirror/` for `OFFLINE_SAFE_MODE`.

3. **Pre-Trade Firewall Coach & Guards (`agent/`):**
   - Explore/Exploit coaching style selector across `generic_reminder`, `own_history_cited`, and `cooldown_plus_size_cap`, deduplicating cloud-split memory facts 1:1 by `document_id`.
   - Production guard stack (`agent/guards.py`): `<think>` & code-fence sanitizer, anti-hallucination `YYYY-MM-DD` date validator & message scrubber, non-advisory phrase sanitizer, Groq retry (`429 Retry-After`) + `403`/`404` fast-skip + static safety fallback, and hard `-3.0R` daily-limit / no-stop safety floors.

4. **3-Way Scientific Evaluation Harness (`eval/`):**
   - Side-by-side live Cloud + Groq comparison (`--live`) across `No Memory`, `Naive TF-IDF RAG (ngram_range=(1, 2))`, and `Hindsight Memory` at horizons `0 / 5 / 20 / 60` days, plus isolated `--offline` static smoke validation (`eval_offline_smoke.{csv,json}`).

5. **FastAPI Backend, Binance Client & Offline-Capable Terminal UI (`backend/`, `frontend/`):**
   - Async REST backend (`/api/health`, `/api/personas`, `/api/presets`, `/api/market/ticker`, `/api/firewall/check`, `/api/firewall/split-check`, `/api/firewall/outcome`, `/api/memory/{persona_id}`, `/api/eval/results`, `/api/config/offline`) + self-hosted `/static/vendor/{plotly-basic,gsap}.min.js` & `/eval/results/*.png` PNG fallbacks (zero external CDNs).
   - Five-view Dark OLED terminal UI (`#080B10`) featuring Split-Screen `Day 1 vs Day 60` verdicts (leading with `APPROVE -> REDUCE_SIZE` / escalation presets), interactive SVG Risk Dial, live post-trade `aretain()` loop, Hindsight Memory Inspector, Arjun longitudinal chart, Plotly charts, and Intervention Ledger.

---

## Live 3-Way Evaluation (`python -m eval.run_eval --live`)

Evaluated live with Groq **`openai/gpt-oss-120b`** (`llm_fallback_count = 0` across `63` unique live calls; full log in [`docs/proof/live_eval_run.log`](docs/proof/live_eval_run.log)) on a balanced **9-point stratified subset** (`3` per persona covering `APPROVE`, `REDUCE_SIZE`, `BLOCK_COOLDOWN` from the `45`-point held-out Days 61–75 pool; `Day 0` and `Day 60` query **Hindsight Cloud live** while intermediate `Day 5`/`Day 20` time-slice checkpoints query synchronized `LocalMemoryMirror` prefixes under live Groq inference):

| Horizon | Condition | Intervention F1 | Action Acc | Non-Obvious Catch | Grounded Evidence Rate | Citation Precision | Style Hit Rate | Simulated R Saved |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Day 0** | All Conditions (Cold Start) | `0.8000` | `0.6667` | `0.7143` | `0.0000` | `1.0000` | `0.0000` | `+10.97R` |
| **Day 5** | `no_memory` | `0.8000` | `0.6667` | `0.7143` | `0.0000` | `1.0000` | `0.0000` | `+10.97R` |
| **Day 5** | `naive_rag` | `1.0000` | `0.8889` | `1.0000` | `0.8333` | `1.0000` | `0.0000` | `+12.52R` |
| **Day 5** | **`hindsight`** | `0.9231` | `0.6667` | `0.8571` | `0.8333` | `1.0000` | **`0.3333`** | **`+13.42R`** |
| **Day 20** | `naive_rag` | `1.0000` | `0.7778` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `+13.04R` |
| **Day 20** | **`hindsight`** | **`1.0000`** | `0.7778` | **`1.0000`** | `0.8333` | `1.0000` | **`1.0000`** | `+13.04R` |
| **Day 60** | `no_memory` | `0.8000` | `0.6667` | `0.7143` | `0.0000` | `1.0000` | `0.0000` | `+10.97R` |
| **Day 60** | `naive_rag` | `0.9231` | `0.7778` | `0.8571` | `0.8333` | `1.0000` | `0.0000` | `+13.06R` |
| **Day 60** | **`hindsight`** | **`0.9231`** | `0.6667` | **`0.8571`** | **`1.0000`** | `1.0000` | **`1.0000`** | **`+13.31R`** |

![3-Way F1 Learning Curve](eval/results/learning_curve_f1.png)

![Evidence Grounding Across 0 to 60 Days](eval/results/evidence_accuracy_curve.png)

![Closed-Loop Coaching Compliance Learning](eval/results/compliance_learning_curve.png)

---

## Quickstart

```bash
# 1. Install pinned dependencies & configure environment
pip install -r requirements.txt
cp .env.example .env

# 2. Generate deterministic 5m candles + 3 persona histories + 45 held-out eval points
python -m sim.generate_data

# 3. Run 3-way LIVE Cloud + Groq evaluation (checkpointed) or offline smoke check
python -m eval.run_eval --live --horizons 0,5,20,60 --max-per-persona 3 --tpm-delay 10.0
python -m eval.run_eval --offline   # isolated eval_offline_smoke.{csv,json}

# 4. Run full automated verification suite (sim, guards, eval, FastAPI API)
pytest -v

# 5. Launch Dark OLED Terminal UI
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Optional: Cleanly reset, re-seed & save Cloud consolidation proof
python -m memory.load_history --all --reset-banks --wait-consolidation --save-proof
```

---

## Repository Structure

```text
tiltshield/
├── sim/                  # 5m OHLCV generator, persona specs, 60d + held-out data generator
├── memory/               # Hindsight Cloud async gateway, LocalMemoryMirror, bank config, narratives, CLI loader
├── agent/                # OrderRequest/Verdict schemas, risk features, prompts, safety guards, TiltShieldCoach
├── eval/                 # 3-way baselines (No Memory, Naive TF-IDF RAG, Hindsight), scoring, runner, dark OLED charts
├── data/
│   ├── prices/           # Deterministic BANKNIFTY & SOLUSDT 5m candles
│   ├── generated/        # 60d trader JSONs & held_out_eval_points.json
│   └── memory_mirror/    # Deterministic offline fallback mirror JSONs
├── tests/                # test_sim.py, test_guards.py, test_eval.py, test_api.py
├── backend/              # Binance exchange/testnet client & FastAPI backend
├── frontend/             # Dark OLED Terminal UI + interactive Plotly.js charts
├── docs/                 # how_hindsight_is_used.md, architecture.md, demo_script.md, band/, proof/
├── PLAN.md               # Master hackathon engineering specification
├── requirements.txt
└── .env.example
```

---

## Deep-Dive Documentation
- [How Hindsight Powers TiltShield](docs/how_hindsight_is_used.md)
- [System Architecture & Resilience Guards](docs/architecture.md)
- [60-Second Stage Demo Script & Judge Q&A](docs/demo_script.md)
- [Hindsight Cloud Consolidation & Live Eval Proof](docs/proof/live_bank_stats.json)
- [Band AI Desktop Capture Checklist](docs/band/README.md)
