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

2. **Hindsight Memory & Offline Mirror (`memory/`):**
   - Configures isolated banks (`tiltshield_day1_empty`, `tiltshield_ravi`, `tiltshield_meera`, `tiltshield_arjun`) with bank missions, 3 hard directives (`no_financial_advice`, `cite_only_recalled_evidence`, `adapt_to_compliance`), and 2 auto-refreshing mental models (`top_behavioral_leaks`, `effective_coaching_style`).
   - Idempotent `aretain(..., document_id=...)` with write-through persistence to `data/memory_mirror/` for zero-latency `OFFLINE_SAFE_MODE` parity.

3. **Pre-Trade Firewall Coach & Guards (`agent/`):**
   - Explore/Exploit coaching style selector across `generic_reminder`, `own_history_cited`, and `cooldown_plus_size_cap`, deduplicating cloud-split memory facts 1:1 by `document_id`.
   - Production guard stack (`agent/guards.py`): `<think>` & code-fence sanitizer, anti-hallucination `YYYY-MM-DD` date validator & message scrubber, non-advisory phrase sanitizer, Groq retry + fast non-retryable skip (`403`/`404`) + deterministic fallback, and hard `-3.0R` daily-limit / no-stop safety floors.

4. **3-Way Scientific Evaluation Harness (`eval/`):**
   - Fair side-by-side comparison across `No Memory`, `Naive TF-IDF RAG (ngram_range=(1, 2))`, and `Hindsight Memory` across `0 / 5 / 20 / 60` days and `3` seeds (`[42, 43, 44]`).

5. **FastAPI Backend, Binance Futures Client & Dark OLED Terminal UI (`backend/`, `frontend/`):**
   - Async REST backend (`/api/health`, `/api/personas`, `/api/presets`, `/api/market/ticker`, `/api/firewall/check`, `/api/firewall/split-check`, `/api/firewall/outcome`, `/api/memory/{persona_id}`, `/api/eval/results`, `/api/config/offline`).
   - Live Binance Futures public `SOLUSDT` ticker + optional HMAC-SHA256 Testnet order routing with automatic 5m candle fallback.
   - Five-view Dark OLED terminal UI (`#080B10`) featuring Split-Screen `Day 1 vs Day 60` verdicts, interactive SVG Risk Dial, live post-trade `aretain()` feedback loop, Hindsight Memory Inspector, Arjun Belief Revision chart, interactive Plotly.js Learning Curves, and Intervention Ledger.

---

## 3-Way Evaluation Benchmark (`python -m eval.run_eval --offline`)

Averaged across **Ravi, Meera, Arjun** (`45` held-out decision points × `3` seeds):

| Horizon | Condition | Intervention F1 | Action Acc | Non-Obvious Catch | Grounded Evidence Rate | Citation Precision | Style Hit Rate | Simulated R Saved |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Day 0** | All Conditions (Cold Start) | `0.5714` | `0.6000` | `0.4118` | `0.0000` | `1.0000` | `0.0000` | `+26.80R` |
| **Day 5** | `no_memory` | `0.5714` | `0.6000` | `0.4118` | `0.0000` | `1.0000` | `0.0000` | `+26.80R` |
| **Day 5** | `naive_rag` | `0.8677` | `0.8444` | `0.6471` | `0.5778` | `1.0000` | `0.0000` | `+26.82R` |
| **Day 5** | **`hindsight`** | **`0.9649`** | **`0.9555`** | **`0.8823`** | **`0.6037`** | `1.0000` | **`0.3000`** | **`+28.63R`** |
| **Day 20** | `naive_rag` | `0.8380` | `0.8148` | `0.6078` | `0.7333` | `1.0000` | `0.0000` | `+26.28R` |
| **Day 20** | **`hindsight`** | **`0.9825`** | **`0.9778`** | **`0.9412`** | **`0.8222`** | `1.0000` | **`0.5222`** | **`+29.72R`** |
| **Day 60** | `no_memory` | `0.5714` | `0.6000` | `0.4118` | `0.0000` | `1.0000` | `0.0000` | `+26.80R` |
| **Day 60** | `naive_rag` | `0.7918` | `0.7704` | `0.6078` | `0.7074` | `1.0000` | `0.0000` | `+28.09R` |
| **Day 60** | **`hindsight`** | **`0.9944`** | **`0.9926`** | **`0.9804`** | **`0.8741`** | `1.0000` | **`0.9000`** | **`+30.42R`** |

![3-Way F1 Learning Curve](eval/results/learning_curve_f1.png)

![Evidence Grounding Across 0 to 60 Days](eval/results/evidence_accuracy_curve.png)

![Closed-Loop Coaching Compliance Learning](eval/results/compliance_learning_curve.png)

---

## Quickstart

```bash
# 1. Install dependencies & configure environment
pip install -r requirements.txt
cp .env.example .env

# 2. Generate deterministic 5m candles + 3 persona histories + 45 held-out eval points
python -m sim.generate_data

# 3. Run 3-way offline benchmark & regenerate high-DPI PNG charts
python -m eval.run_eval --offline

# 4. Run full automated verification suite (sim, guards, eval, FastAPI API)
pytest -v

# 5. Launch Dark OLED Terminal UI
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Optional: Seed Hindsight Cloud banks with consolidation
python -m memory.load_history --all --wait-consolidation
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
├── docs/                 # how_hindsight_is_used.md, architecture.md, demo_script.md
├── PLAN.md               # Master hackathon engineering specification
├── requirements.txt
└── .env.example
```

---

## Deep-Dive Documentation
- [How Hindsight Powers TiltShield](docs/how_hindsight_is_used.md)
- [System Architecture & Resilience Guards](docs/architecture.md)
- [60-Second Stage Demo Script & Judge Q&A](docs/demo_script.md)
