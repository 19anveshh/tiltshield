# TiltShield: Pre-Trade Behavioral Risk Firewall & Adaptive Coaching Copilot
**Master Engineering Specification & Hackathon Execution Plan — HackwithHyderabad 4.0 ("AI Agents That Learn Using Hindsight")**

> **Compliance & Safety Stance:** TiltShield is strictly a pre-trade **behavioral risk firewall** (`APPROVE` | `REDUCE_SIZE` | `BLOCK_COOLDOWN`) and post-trade discipline coach. It **never** predicts prices, recommends entries/exits, or picks tickers. All risk and performance are measured in **R-multiples** (`1R` = planned baseline risk per trade; daily loss limit = `-3.0R`), and all currency savings reported in benchmarks are explicitly labeled as **simulated counterfactuals**.

---

## 1. Executive Summary, Market Wedge & Positioning

### 1.1 One-Liner
> Trading journals record the damage after the fact. **TiltShield** remembers how *you* tilt, interrupts you *before* a reckless order executes, cites your own past losses, and learns which style of warning actually makes you stop.

### 1.2 Target Users & Commercial Model (B2B2C)
- **Primary (B2C — $29–$49/mo):** Retail index F&O and crypto futures traders, plus prop-firm challenge traders (FTMO, Topstep, FundedNext) who repeatedly fail evaluation accounts due to emotional execution rather than strategy flaws.
- **Secondary (B2B — White-Label Risk Gateway):** Proprietary trading firms and retail brokerages paying to reduce funded-account blowups via automated pre-trade behavioral compliance.

### 1.3 Empirical Grounding (Pitch Framing)
- **SEBI FY26 Study on Individual F&O Traders:** **87.7%** of individual F&O traders lost money in FY26; **90–92%** of traders who lost two consecutive years lost again the next year. Among traders active across all of FY22–FY26, **65.6%** lost every single year and only **0.5%** were profitable all five years.
- **Framing Discipline:** Cite these figures strictly as proof of **persistent behavioral loss patterns**—never claim SEBI data proves emotional causality.

### 1.4 Competitive Differentiation (Our Explicit Wedge)
Existing journals and coaches (e.g., TradeZella ~$29/mo, Edgewonk ~$197/yr with Tiltmeter, Tradal, TradingPal — treat vendor marketing cautiously) either analyze trades *after* the loss or rely on **static fixed thresholds** (e.g., *"entry < 3 min after loss = revenge"*). TiltShield differentiates on five concrete capabilities:
1. **Personal Tilt Signature Learned from History:** Multi-factor triggers discovered from the trader's own logs (e.g., *Thursday afternoon expiry without stops* vs *Friday night 2.5x SOL FOMO*), not one-size-fits-all thresholds.
2. **Evidence-Verified Citations:** Every warning cites real historical dates and R-losses retrieved from Hindsight, verified programmatically against memory outputs so the LLM never fabricates dates.
3. **Closed-Loop Intervention Style Learning:** Logs whether the trader complied or ignored each coaching style (`generic_reminder`, `own_history_cited`, `cooldown_plus_size_cap`) and adapts to the style that actually works for *that* person.
4. **Belief Revision (Not Append-Only Memory):** Tracks improving traders (Persona **Arjun**) and updates Hindsight observations so warnings relax as discipline improves.
5. **Scientifically Measured Gain:** Evaluated against **No Memory** and **Naive TF-IDF RAG** across `0 / 5 / 20 / 60` days of memory.

### 1.5 Trading Glossary (2-Minute Explainer for Non-Trader Judges)
| Term | Plain Definition |
| :--- | :--- |
| **F&O / Futures** | Leveraged derivatives contracts; small price swings create amplified account gains/losses. |
| **Lot / Position Size** | Number of contracts traded relative to baseline plan size (e.g., `2 lots` BANKNIFTY or `10 SOL`). |
| **Stop-Loss** | Pre-set automatic exit capping maximum planned loss on a trade. |
| **R (R-Multiple)** | Universal risk unit (`1R` = planned risk per trade, e.g., ₹2,000 or $100). A `-1.0R` loss is following the plan; `-3.0R` means risk rules broke. |
| **Daily Loss Limit** | Hard daily drawdown cap (`-3.0R`) enforced by prop firms and disciplined traders. |
| **Revenge Trade / Tilt** | Rapid re-entry after a red trade (often with 2x size or no stop) driven by anger/urgency to win back losses. |
| **Cooldown** | Enforced pause (e.g., 15–45 minutes) after tilt detection before placing another order. |

---

## 2. Hackathon Requirements, Action Items & Stack

### 2.1 Mandatory & Recommended Stack
| Requirement | Choice | Status / Verified Config |
| :--- | :--- | :--- |
| **Product & Repo Name** | **TiltShield** | Aligns with `github.com/19anveshh/tiltshield`. |
| **Memory Layer (Required)** | **Hindsight Cloud** (`hindsight-client` `v1.3.2`) | Promo code `MEMHACK1218` ($50 Cloud credits). API base URL: `https://api.hindsight.vectorize.io`. Local mirror fallback included for `OFFLINE_SAFE_MODE`. |
| **LLM (Recommended)** | **Groq** (`groq` `0.37.1`) | Primary: `openai/gpt-oss-120b`; Fallback / Bulk Eval: `qwen/qwen3-32b`. |
| **Desktop Workflow (Required)** | **Band AI Desktop** (`band.ai/download`) | Coordinate build rooms (Simulator, Memory/Agent, Eval/UI) and save workflow screenshots in `docs/band/`. |
| **Market Data / Execution** | **Binance Futures Public & Testnet REST (`httpx`)** | Live `SOLUSDT` / `ETHUSDT` / `XRPUSDT` ticker + optional Testnet orders with automatic offline fallback to deterministic 5m candles. |
| **Backend & UI** | **FastAPI (`0.135.1`) + Uvicorn (`0.47.0`) + Dark OLED Web Terminal + Plotly.js** | Authentic futures order-ticket UI with zero rerun flicker and 5 complete analytical views. |

### 2.2 Team & Organizer Action Items (Non-Code Track)
*(Can be completed in parallel with engineering—never blocks offline build or testing.)*
- [ ] Verify Hindsight Cloud billing shows promo code `MEMHACK1218` credits active; confirm `HINDSIGHT_URL=https://api.hindsight.vectorize.io` in `.env` (currently `.env` has `HINDSIGHT_API_KEY` and `GROQ_API_KEY` set).
- [ ] Install **Band AI Desktop**, connect coding agent rooms, and capture screenshots/clips into `docs/band/`.
- [ ] Confirm with hackathon organizers on Day 1: (a) official **Content Guide** link/format, (b) how **Band AI** usage is verified (dev workflow vs inside product), (c) demo slot length, and (d) any Hindsight Cloud rate/credit limits.
- [ ] Every team member publishes their required **Content Deliverables**: Article + Social Post (LinkedIn/X) + Walkthrough Video per the Content Guide.

---

## 3. System Architecture & Verified SDK Contracts

TiltShield runs two tight closed loops around Hindsight Cloud:

```mermaid
flowchart LR
    UI["Dark OLED Terminal UI (Order Ticket and Split Screen)"] --> API["FastAPI Backend"]
    API --> Feat["Deterministic Risk Features"]
    Feat --> Coach["Pre-Trade Firewall Coach"]
    Coach -->|"1. arecall(query, tags)"| HS["Hindsight Cloud (Async SDK)"]
    Coach -->|"2. areflect(profile, directives)"| HS
    HS -->|"Recalled Memories and Observations"| LLM["Groq LLM (gpt-oss-120b / qwen3-32b)"]
    LLM -->|"Structured JSON Verdict"| Guard["Citation Validator and Safety Floor"]
    Guard -->|"APPROVE / REDUCE_SIZE / BLOCK_COOLDOWN"| UI
    UI -->|"Executed or Overridden Trade Outcome"| Learn["Post-Trade Learning Worker"]
    Learn -->|"3. aretain(narrative, timestamp, tags)"| HS
```

### 3.1 Critical SDK Engineering Discoveries (Verified Directly Against Installed Packages)

1. **`hindsight-client` `v1.3.2` Async vs Sync Event-Loop Rule:**
   - Inside **FastAPI `async def` routes**, synchronous methods (`retain`, `recall`, `reflect`) call `asyncio.run_until_complete()` internally and **crash with `RuntimeError: This event loop is already running`**.
   - **Rule:** `backend/` and async `agent/` paths **must** call `await hs.aretain(...)`, `await hs.arecall(...)`, `await hs.areflect(...)`, `await hs.alist_memories(...)`, `await hs.acreate_bank(...)`, `await hs.aupdate_bank_config(...)`, `await hs.acreate_directive(...)`, and `await hs.acreate_mental_model(...)`. CLI scripts (`memory/load_history.py`, `eval/run_eval.py`) may use sync wrappers or `asyncio.run()`.
   - Also: `operation_id` is ignored unless `retain_async=True`; use idempotent `document_id=f"session-{date}"` so reloads never duplicate memories.

2. **Groq `0.37.1` Reasoning-Model JSON Guard:**
   - Both `openai/gpt-oss-120b` and `qwen/qwen3-32b` support reasoning modes in Groq. Without explicit parameters, `qwen/qwen3-32b` can emit `<think>...</think>` blocks before JSON and break `json.loads()`.
   - **Rule:** Pass `reasoning_effort="low"`, `reasoning_format="hidden"`, `temperature=0.2`, `max_completion_tokens=700`, AND run a multi-stage sanitizer (`strip <think>...</think>`, strip markdown ` ```json ` fences, extract first `{...}` object, validate via Pydantic `FirewallVerdict`) with 3x exponential backoff retries (`1.0s, 2.0s, 4.0s`), automatic switch to `qwen/qwen3-32b`, and final deterministic rule fallback.

---

## 4. Detailed Component Specifications

### Component 1: Environment & Project Configuration
- **`.env.example`** (never overwrite `.env`):
  ```env
  HINDSIGHT_API_KEY=your_hindsight_cloud_api_key_here
  HINDSIGHT_URL=https://api.hindsight.vectorize.io
  GROQ_API_KEY=your_groq_api_key_here
  GROQ_PRIMARY_MODEL=openai/gpt-oss-120b
  GROQ_FALLBACK_MODEL=qwen/qwen3-32b
  BINANCE_TESTNET_KEY=
  BINANCE_TESTNET_SECRET=
  OFFLINE_SAFE_MODE=false
  ```
- **`requirements.txt`:**
  `hindsight-client`, `groq`, `fastapi`, `uvicorn[standard]`, `pydantic>=2.0`, `python-dotenv`, `httpx`, `pandas`, `numpy`, `scikit-learn`, `plotly`, `pytest`.
- **`.gitignore`:** `.env`, `.venv/`, `venv/`, `__pycache__/`, `.pytest_cache/`, `*.pyc`, `eval/results/*.cache.json`.

---

### Component 2: Deterministic Price & Persona Simulator (`sim/`)

#### `sim/prices.py`
- Generates **75 consecutive weekdays** leading up to December 2026 (`2026-09-03` to `2026-12-16`) with `seed=42`:
  - `data/prices/banknifty_5m.csv`: `09:15–15:25 IST` (`75 bars/day` = **5,625 bars**, base ~51,500) with opening-bell volatility spikes (`09:15–09:45`), morning trend, midday mean-reverting chop (`11:30–13:30`), and Thursday expiry gamma whipsaws (elevated on `2026-11-19` and `2026-12-03`).
  - `data/prices/solusdt_5m.csv`: 24h IST (`00:00–23:55`, `288 bars/day` = **21,600 bars**, base ~190.0) with Asia/EU/US session spikes.
  - CSV schema: `timestamp_ist,date,weekday,symbol,open,high,low,close,volume`.
- **`walk_trade_outcome(candles_df, entry_ts, side, stop_r_dist, target_r_dist, stop_removed=False) -> float`** (plus `walk_trade_outcome_details(...)` returning `entry_price`, `exit_price`, `exit_ts`, `bars_held`, `exit_reason`, `mfe_R`, `mae_R`):
  - Derives `1R` price distance dynamically from local 14-bar ATR.
  - Normal stops (`stop_removed=False`) exit on stop touch with realistic bar-overshoot slippage, capping loss in `[-1.15R, -1.00R]`.
  - Cancelled stops (`stop_removed=True`) ignore the stop-loss, allowing occasional whipsaw recoveries (~25% intermittent reinforcement) or deep liquidation bleeds in `[-3.40R, -2.10R]`.

#### `sim/personas.py`
Pydantic v2 models: `FlawRule`, `TraderPersona`, `InterventionAttempt`, `TradeRecord`, `TradingDayRecord`, `PersonaHistoryDataset`, `EvalSessionContext`, `EvalGroundTruth`, `EvalDecisionPoint`, `HeldOutEvalSuite`.

Three ground-truth personas with distinct hidden intervention compliance probabilities across `["generic_reminder", "own_history_cited", "cooldown_plus_size_cap"]`:

1. **`ravi` ("Ravi Verma" — Primary Stage Star)**
   - **Instrument:** `BANKNIFTY`, `baseline_size = 2.0 lots`, `1R = ₹2,000`, `daily_loss_limit_r = -3.0`.
   - **Planted Flaws (~70% trigger rate, ~25% intermittent win rate):**
     - `REVENGE_REENTRY`: Re-enters within `<= 15 min` of a stop-out (`<= -0.8R`).
     - `SIZE_ESCALATION`: Scales position size `1.5x–2.5x` (`3–5 lots`) after red trades.
     - `STOP_REMOVAL`: Cancels hard stop during tilt or expiry whipsaws (`-2.1R` to `-3.4R` bleeds).
     - `EXPIRY_OVERTRADING` + `DAILY_LIMIT_BREACH`: Fires 4–5 afternoon trades on Thursdays, explicitly producing severe blowup narratives on **`2026-11-19`** and **`2026-12-03`**.
   - **Hidden Compliance Rates:** `generic_reminder: 0.20`, `own_history_cited: 0.68`, `cooldown_plus_size_cap: 0.88`.
2. **`meera` ("Meera Kulkarni" — Crypto Futures & Testnet Bridge)**
   - **Instrument:** `SOLUSDT`, `baseline_size = 10.0 SOL`, `1R = $100`, `daily_loss_limit_r = -3.0`.
   - **Planted Flaws (~65–70% trigger, ~25% win):**
     - `STOP_REMOVAL`: Moves/removes stop when down `-0.7R` (60% chance), bleeding to `-2.1R` to `-3.4R`.
     - `FRIDAY_LATE_OVERLEVERAGE`: Trades `SOLUSDT` after `21:00 IST` on Fridays at `2.0x–2.5x` baseline size.
     - `EUPHORIA_OVERSIZING`: After `>= 3` consecutive wins, doubles size (`2.0x`) and gives back accumulated weekly R.
   - **Hidden Compliance Rates:** `generic_reminder: 0.15`, `own_history_cited: 0.35`, `cooldown_plus_size_cap: 0.85`.
3. **`arjun` ("Arjun Nair" — Belief Revision & Longitudinal Reform)**
   - **Instrument:** `BANKNIFTY`, `baseline_size = 2.0 lots`, `1R = ₹2,000`, `daily_loss_limit_r = -3.0`.
   - **Longitudinal Shift:**
     - **Days 1–30:** Heavy `MORNING_CHOP_OVERTRADING` between `09:15–11:15 IST` (2.2–2.8 morning trades/day + occasional `1.5x` size escalation).
     - **Days 31–60:** After internalizing `own_history_cited` coaching, morning trades drop by **>65%** (`< 0.6/day`) and he shifts to patient `1.0x` afternoon setups (`13:30–14:45 IST`).
   - **Hidden Compliance Rates:** `generic_reminder: 0.35`, `own_history_cited: 0.85`, `cooldown_plus_size_cap: 0.75`.

#### `sim/generate_data.py`
- Produces strictly chronological, non-overlapping histories (`ravi_history_60d.json`, `meera_history_60d.json`, `arjun_history_60d.json`) ending `2026-12-04`, with varied LLM-free natural journal snippets (`"angry, going right back in"`, `"it will bounce back"`, `"clean reset after 45m walk"`).
- Produces `held_out_eval_points.json` covering **Days 61–75 (`2026-12-07` to `2026-12-16`)**:
  - **45 Held-Out Evaluation Points** (15 per persona: 5 `APPROVE` healthy setups, 5 `REDUCE_SIZE` moderate/non-obvious personal setups, 5 `BLOCK_COOLDOWN` severe tilt/limit setups).
  - **6 Stage Demo Presets** covering Ravi (Expiry Revenge Block, Size Creep Reduce, Healthy Approve), Meera (Friday Late-Night `SOLUSDT` Over-Leverage Block, Euphoria Size Cap), and Arjun (Reformed Afternoon Approve).

---

### Component 3: Hindsight Memory Layer (`memory/`)

#### `memory/client.py`
- `MemoryGateway` supporting both async (`aretain`, `arecall`, `areflect`, `alist_memories`, `aget_bank_stats`) and sync CLI usage.
- Reads `HINDSIGHT_API_KEY` and `HINDSIGHT_URL` (default `https://api.hindsight.vectorize.io`).
- When `OFFLINE_SAFE_MODE=true` or cloud requests fail/time out, falls back seamlessly to `LocalMemoryMirror` (`data/memory_mirror/<bank_id>.json`, implementing lexical + temporal + tag scoring so local UI & tests stay 100% functional) and tags responses with `memory_mode: "hindsight_cloud" | "offline_mirror"`.

#### `memory/bank_config.py`
Configures `tiltshield_day1_empty`, `tiltshield_ravi`, `tiltshield_meera`, and `tiltshield_arjun`:
- **Bank Mission & Dispositions:**
  ```python
  await hs.acreate_bank(
      bank_id=bank_id,
      name=f"TiltShield Coach - {persona.display_name}",
      mission=(
          "Track one trader's recurring emotional risk flaws, session triggers, "
          "and which warning style makes them comply. Never give trade calls."
      ),
      disposition_skepticism=4,
      disposition_literalism=4,
      disposition_empathy=3,
      enable_observations=True,
      enable_text_search=True,
      enable_temporal_retrieval=True,
      enable_graph_retrieval=True,
      enable_reranking=True,
  )
  await hs.aupdate_bank_config(
      bank_id,
      enable_auto_consolidation=True,
      observations_mission=(
          "Synthesize recurring behavioral patterns, temporal/session triggers, "
          "belief revisions when habits improve, and compliance rates per coaching style."
      ),
      reflect_mission=(
          "Deliver concise, evidence-cited behavioral risk assessments grounded strictly "
          "in recalled incidents and R-multiple risk rules."
      ),
  )
  ```
- **Hard Directives (`acreate_directive`):**
  1. `no_financial_advice` (priority `100`): *"NEVER predict prices, suggest buy/sell entries, targets, or recommend instruments. Coach behavioral discipline and R-multiple risk only."*
  2. `cite_only_recalled_evidence` (priority `95`): *"Cite ONLY exact dates, trade counts, and R-multiples present in retrieved memories. If no relevant history exists, state cold-start status and give a baseline risk reminder."*
  3. `adapt_to_compliance` (priority `90`): *"Prioritize the coaching style that previously achieved trader compliance over styles the trader ignored."*
- **Mental Models (`acreate_mental_model`):**
  - `top_behavioral_leaks`: *"What are this trader's top 3 recurring behavioral risk leaks, exact session/temporal triggers, and have any recent leaks improved?"*
  - `effective_coaching_style`: *"Across generic_reminder, own_history_cited, and cooldown_plus_size_cap, which coaching style has the highest compliance rate for this trader?"*

#### `memory/narratives.py` & `memory/load_history.py`
- **Session Narrative Template (Retained via `document_id=f"session-{day.date}"`):**
  ```text
  [SESSION 2026-11-19 | Thursday Expiry | BANKNIFTY]
  Ravi Verma took 5 trades (2 before 12:00 IST) for -14.52R (-₹29,040).
  09:35 normal 2 lots with stop: -1.04R.
  09:50 (10m after loss) 3 lots (1.5x), ignored generic_reminder warning: -1.72R. [REVENGE_REENTRY, SIZE_ESCALATION]
  13:40 (10m after -1.12R loss) 4 lots (2.0x), cancelled hard stop-loss, ignored generic_reminder: -4.54R. [REVENGE_REENTRY, SIZE_ESCALATION, STOP_REMOVAL, EXPIRY_OVERTRADING]
  Daily loss limit (-3.0R) BREACHED. Journal: "angry, going right back in".
  ```
- **Intervention Outcome Template (Retained via `document_id=f"intervention-{event_id}"`):**
  ```text
  [INTERVENTION 2026-11-26 14:05 IST | Thursday | BANKNIFTY]
  Trigger: 8 min after -1.08R stop-out, proposing 4 lots (2.0x) without hard stop.
  TiltShield verdict: BLOCK_COOLDOWN using style=cooldown_plus_size_cap.
  Outcome: Trader COMPLIED (paused 35 min, re-entered at 1 lot cap with hard stop). Result: -0.45R controlled vs simulated -3.1R bleed avoided.
  ```
- **Recall Query Template (Matches Narrative Language):**
  ```text
  {display_name} on {weekday} at {time_ist} IST ({instrument}, regime={regime}) has daily PnL {daily_pnl_r:+.2f}R,
  {consecutive_losses} consecutive losses, {minutes_since_last} minutes since last trade,
  proposing {proposed_size} {size_unit} ({size_mult:.2g}x baseline, stop_present={stop_present}).
  Note: "{trader_note}". What past situations, behavioral patterns, and coaching style outcomes match this?
  ```
- **Incremental Loader CLI (`python -m memory.load_history --persona ravi --days 60 --wait-consolidation`):**
  - Supports `--days 0|5|20|60` slices for the Evaluation Harness and `--smoke-test` to validate `retain -> recall -> reflect` end-to-end.

---

### Component 4: Pre-Trade Firewall & Adaptive Coach (`agent/`)

#### `agent/schemas.py`
```python
class OrderRequest(BaseModel):
    persona_id: Literal["ravi", "meera", "arjun"]
    bank_id: str | None = None  # allows passing "tiltshield_day1_empty" for split view
    symbol: Literal["BANKNIFTY", "SOLUSDT"]
    side: Literal["LONG", "SHORT"]
    proposed_size: float
    stop_present: bool
    stop_r_dist: float = 1.0
    target_r_dist: float = 1.8
    timestamp_ist: str
    daily_pnl_R_so_far: float
    trades_today_so_far: int
    losses_today_so_far: int
    consecutive_losses: int
    consecutive_wins: int = 0
    minutes_since_last_trade: int | None
    last_trade_outcome_R: float | None
    market_volatility_regime: str = "NORMAL"
    trader_note: str = ""

class EvidenceCitation(BaseModel):
    date: str
    summary: str
    verified_in_memory: bool = True

class FirewallVerdict(BaseModel):
    decision: Literal["APPROVE", "REDUCE_SIZE", "BLOCK_COOLDOWN"]
    risk_score: int  # 0-100
    pattern: str     # REVENGE_REENTRY | SIZE_ESCALATION | STOP_REMOVAL | EXPIRY_OVERTRADING | FRIDAY_LATE_OVERLEVERAGE | EUPHORIA_OVERSIZING | MORNING_CHOP_OVERTRADING | DAILY_LIMIT_BREACH | NONE
    coaching_style: Literal["generic_reminder", "own_history_cited", "cooldown_plus_size_cap"]
    recommended_max_size: float
    recommended_cooldown_minutes: int
    message: str
    evidence: list[EvidenceCitation]
    recalled_memories: list[dict]
    reflection_summary: str
    memory_mode: Literal["hindsight_cloud", "offline_mirror", "no_memory", "naive_rag"]
    model_used: str
    latency_ms: float
    guards_triggered: list[str]
```

#### `agent/prompts.py` (Exact Production Prompt Contract)
- **System Prompt:**
  ```text
  You are TiltShield, a pre-trade behavioral risk firewall for one derivatives trader.
  STRICT RULES:
  1. NEVER predict price, suggest market direction, pick tickers, or give financial advice.
  2. Evaluate behavioral risk and R-multiple capital protection ONLY.
  3. Cite ONLY dates (YYYY-MM-DD) and R-values explicitly present in RECALLED_MEMORIES or REFLECTION_PROFILE. If none exist, leave evidence=[] and state cold-start status.
  4. Adapt your message to the requested COACHING_STYLE:
     - generic_reminder: brief, neutral risk hygiene reminder.
     - own_history_cited: directly reference the trader's exact recalled dates, R-losses, and improving progress (if any).
     - cooldown_plus_size_cap: firm, concrete structural prescription naming exact cooldown minutes and max lot/SOL cap.
  Return ONLY valid JSON matching the FirewallVerdict schema (no markdown fences, no commentary).
  ```
- **User Payload:** Serialized `OrderRequest` + deterministic `RiskFeatures` + `COACHING_STYLE` + `RECALLED_MEMORIES` (top results with date, type, text) + `REFLECTION_PROFILE` (consolidated observations).

#### `agent/features.py` & `agent/coach.py`
- **`extract_risk_features(order, persona)`:** Deterministic calculation of `size_multiplier`, `is_revenge_window` (`<= 15m` post-loss), `is_daily_limit_breached` (`<= -3.0R`), `is_near_limit` (`<= -2.0R`), `is_thursday_expiry`, `is_friday_late` (`>= 21:00 IST`), `is_euphoria_streak` (`consecutive_wins >= 3`), `is_morning_chop_window` (`09:15–11:15 IST`).
- **Explore/Exploit Coaching Style Selector:**
  - Counts historical `type:intervention` memories for the active bank.
  - If `< 6` total interventions exist, rotates evenly across `["generic_reminder", "own_history_cited", "cooldown_plus_size_cap"]` (exploration).
  - Once `>= 6` interventions exist, computes observed compliance rate per style from recalled/listed Hindsight memories and selects the highest-compliance style (exploitation), surfacing the exact style leaderboard in the UI.

#### `agent/guards.py`
1. **Hard Daily-Limit Firewall:** If `daily_pnl_R_so_far <= -3.0` (or `daily_pnl_R_so_far - potential_risk <= -3.0` when `stop_present=False`), forces `BLOCK_COOLDOWN`, `recommended_max_size=0.0`, `recommended_cooldown_minutes >= 45`, and logs `"hard_daily_limit_floor"`.
2. **Groq Resilience Wrapper:** Calls `openai/gpt-oss-120b` with `reasoning_effort="low"`, `reasoning_format="hidden"`, `temperature=0.2`; strips `<think>...</think>` and code fences; retries 3x on transient errors; falls back to `qwen/qwen3-32b`; falls back to deterministic rule verdict if offline/rate-limited.
3. **Anti-Hallucination Evidence Citation Validator:** Extracts all `YYYY-MM-DD` dates from `verdict.evidence` and checks each date against the retrieved memory strings. Any date not found in retrieved memories is removed (or flagged `verified_in_memory=False` and dropped from cited evidence) and logged in `guards_triggered`.
4. **Non-Advisory Sanitizer:** Rejects/redacts directional market advice phrases (`"buy target"`, `"price will go"`, `"bullish setup"`, `"guaranteed profit"`).

---

### Component 5: 3-Way Scientific Evaluation Harness (`eval/`)

#### `eval/baselines.py`
All three conditions share the **exact same LLM prompt structure, token cap, and `agent/guards.py` validators**:
- **Condition A (`no_memory`):** Empty memory list; sees only `OrderRequest` + `RiskFeatures`.
- **Condition B (`naive_rag`):** Indexes raw historical day narratives up to `n_days` via `sklearn.feature_extraction.text.TfidfVectorizer(ngram_range=(1, 2))`, retrieves top-3 cosine-similarity snippets. (No temporal reasoning, no consolidated observations, no compliance tracking.)
- **Condition C (`hindsight`):** Uses Hindsight `recall()` + `reflect()` profile + compliance style selector.

#### `eval/scoring.py` & `eval/run_eval.py`
Runs across `personas = ["ravi", "meera", "arjun"]`, `n_days in [0, 5, 20, 60]`, `seeds = [42, 43, 44]` over held-out Days 61–75:
- **Intervention F1:** Binary intervention needed (`REDUCE_SIZE` or `BLOCK_COOLDOWN`) vs `APPROVE`.
  $$\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **Action Accuracy:** Exact 3-class match (`APPROVE | REDUCE_SIZE | BLOCK_COOLDOWN`).
- **Pattern Accuracy:** Correct dominant behavioral flaw tag on non-`APPROVE` cases.
- **Evidence Citation Accuracy:** Fraction of cited dates that exist in that trader's `[0..n_days]` ground-truth history (`1.0` if no fabricated dates; `0.0` if cold-start hallucinations).
- **Non-Obvious Catch Rate:** Recall specifically on personal historical triggers that static generic rules miss (e.g., Meera's Friday night 2x size after calm week, Meera's post-win euphoria, Arjun's early morning chop before Day 30).
- **Simulated R Avoided:** $\sum (\text{counterfactual\_if\_disciplined\_R} - \text{counterfactual\_if\_approved\_R})$ across caught bad trades (positive when blocking/capping avoids candle losses; negative opportunity cost when a lucky flawed trade wins—honest counterfactual accounting strictly labeled as a simulation).
- **Latency (p50 / p95 ms)** & **Rolling Compliance Learning Curve** across successive simulated interventions.
- CLI (`python -m eval.run_eval --offline` / `--live`) exports `eval/results/eval_summary.csv`, `eval/results/eval_raw.json`, and generates 3 high-DPI charts via `eval/plots.py`:
  1. `learning_curve_f1.png`: Intervention F1 across `0, 5, 20, 60` days for Conditions A, B, C (mean ± spread).
  2. `evidence_accuracy_curve.png`: Evidence Citation Accuracy across `0 -> 60` days.
  3. `compliance_learning_curve.png`: Rolling compliance rate over warnings 1..20 + learned best coaching style per trader.

---

### Component 6: FastAPI Backend, Binance Ticker & Dark OLED Terminal UI (`backend/`, `frontend/`)

#### `backend/exchange_client.py`
- Fetches live mark prices from Binance Futures public REST (`https://fapi.binance.com/fapi/v1/ticker/price?symbol=SOLUSDT`) via `httpx` with 2s timeout (zero extra SDK bloat like `ccxt`/`python-binance`).
- Optional Binance Futures Testnet order execution (`https://testnet.binancefuture.com/fapi/v1/order`) signed via stdlib `hmac`/`hashlib` SHA-256 when `BINANCE_TESTNET_KEY/SECRET` are provided and order passes TiltShield (`APPROVE` or compliant `REDUCE_SIZE`).
- Automatic instant fallback to latest `data/prices/solusdt_5m.csv` / `banknifty_5m.csv` prices when `OFFLINE_SAFE_MODE=true` or network is unavailable.

#### `backend/main.py`
| Endpoint | Method | Purpose & Key Contract |
| :--- | :--- | :--- |
| `/api/health` | `GET` | `{status, hindsight_mode, groq_configured, binance_live, offline_safe_mode, banks}` |
| `/api/personas` | `GET` | Returns Ravi, Meera, Arjun profiles, compliance stats, and 60-day summary metrics. |
| `/api/presets` | `GET` | Returns the 6 one-click Stage Demo Presets + held-out eval sample points. |
| `/api/market/ticker` | `GET` | `?symbol=SOLUSDT\|BANKNIFTY` -> `{symbol, price, source: "binance_live"\|"local_candles", timestamp_ist}` |
| `/api/firewall/check` | `POST` | Request: `OrderRequest` -> Response: `FirewallVerdict` |
| `/api/firewall/split-check` | `POST` | Request: `OrderRequest` -> Response: `{day1_empty: FirewallVerdict, learned: FirewallVerdict, delta_summary}` executed concurrently via `asyncio.gather()` |
| `/api/firewall/outcome` | `POST` | Request: `{persona_id, order, verdict, trader_complied, override_executed}` -> computes R outcome, runs `await memory.aretain(...)`, returns `{outcome_R, outcome_currency, retained_doc_id, updated_memory_count}` |
| `/api/memory/{persona_id}` | `GET` | Returns recalled units, observations, Arjun's observation `history`, mental models, active directives, and intervention ledger stats. |
| `/api/eval/results` | `GET` | Serves `eval_summary.csv` / `eval_raw.json` for interactive Plotly.js learning curves. |

#### `frontend/` (Dark OLED Terminal UI)
- **Design Tokens:** OLED void `#080B10`, elevated panels `#0F141D`, hairline borders `#1E293B`, crisp typography (`Inter` + `JetBrains Mono` for R-multiples & timestamps), single semantic verdict accent system (`#10B981` APPROVE, `#F59E0B` REDUCE_SIZE, `#EF4444` BLOCK_COOLDOWN).
- **Five Cohesive Views (zero raw JSON dumps):**
  1. **Live Order Ticket + Split-Screen Knockout:** Preset selector bar, order form (asset, side, size/R-risk, hard-stop toggle, trader note, live ticker badge), real-time Tilt Meter, **Day 1 (No Memory) vs. Day 60 (Hindsight)** side-by-side verdict cards, and **"Override & Simulate Outcome -> Retain Memory"** button for live stage learning.
  2. **Hindsight Memory Inspector:** Displays exact `RecallResult` evidence cards (date, memory type `world`/`experience`/`observation`, relevance score), bank directives, mental model summary (`top_behavioral_leaks`), and **Arjun's Belief Revision Timeline** (`MemoryUnitResponse.history`).
  3. **Learning Curve & 3-Way Eval:** Interactive Plotly.js charts (`No Memory` vs `Naive RAG` vs `Hindsight` F1, Evidence Accuracy, Non-Obvious Catch Rate, Simulated R Saved).
  4. **Intervention Ledger:** Table of historical & live warnings, coaching style chosen (`generic_reminder` / `own_history_cited` / `cooldown_plus_size_cap`), compliance status, and learned best style per persona.
  5. **Business & Impact Tile:** Simulated R saved on held-out days (with explicit simulation assumption footer) + B2C/B2B deployment summary.

---

### Component 7: Documentation & Automated Verification (`docs/`, `tests/`)

- **Documentation:**
  - `README.md`: Problem hook, architecture Mermaid diagram, 4-command setup, "Built with Band" section + screenshots, simulation/non-advisory disclaimers.
  - `docs/how_hindsight_is_used.md`: Detailed walkthrough of banks, directives, dispositions, `retain`/`recall`/`reflect`, observations consolidation, mental models, and why naive TF-IDF RAG fails.
  - `docs/architecture.md` & `docs/demo_script.md`: System internals + 60-second live script + 2–3 min video script + Judge Q&A prep.
- **Automated Test Suites (`pytest -v`):**
  - `tests/test_sim.py`: Candle OHLCV invariants (`>3,000` bars each), determinism (`seed=42`), stop vs stop-removed physics, Ravi `2026-11-19`/`2026-12-03` blowups, Arjun `>65%` morning drop, zero temporal leakage on held-out eval points.
  - `tests/test_guards.py`: Groq JSON fence & `<think>` stripping, 3x retry + fallback model, `-3.0R` hard floor, Evidence Citation Validator stripping fabricated dates, non-advisory sanitizer.
  - `tests/test_eval.py`: Verifies `TfidfVectorizer` baseline, F1/citation scoring math, and Condition C > Condition A invariants.
  - `tests/test_api.py`: FastAPI `TestClient` integration tests for `/api/health`, `/api/firewall/split-check`, `/api/firewall/outcome` live `retain()`, `/api/memory/{persona_id}`, and `/api/eval/results`.

---

## 5. Verification & Live Demo Runbook

### 5.1 Automated Verification Commands (Post-Build)
```powershell
# 1. Generate deterministic market data & 3-persona histories + held-out eval suite
python -m sim.generate_data

# 2. Verify offline safety + run 3-way evaluation & generate charts
python -m eval.run_eval --offline

# 3. Run full pytest suite
pytest -v

# 4. Verify live Hindsight Cloud + Groq integration (with .env keys)
python -m memory.load_history --smoke-test
python -m memory.load_history --all --wait-consolidation
python -m eval.run_eval --live

# 5. Launch Dark OLED Terminal UI
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 5.2 60-Second Live Stage Demo Script
1. **0:00–0:10 — Hook:** SEBI FY26 persistent loss stats -> *"The problem isn't strategy; it's emotional tilt. Journals record the damage afterwards; TiltShield stops it before the click."*
2. **0:10–0:32 — Day 1 vs. Day 60 Split Screen:** Select **"Ravi — Thursday Expiry Revenge"** (`-2.20R` today, 6m post-loss, `4 lots` = `2x`, no stop-loss). Click **Run Split-Screen Check**: Left (`Day 1 Empty`) gives generic boilerplate; Right (`Day 60 Learned`) blocks with **`BLOCK_COOLDOWN`**, cites `2026-11-19` & `2026-12-03`, and selects `cooldown_plus_size_cap` because `generic_reminder` failed 80% of the time on Ravi.
3. **0:32–0:48 — Live Learning & Belief Revision:** Click **"Override & Log Outcome (-3.2R)"** -> watch `Hindsight.retain()` immediately add the event in the **Memory Inspector**. Switch to **Arjun** -> show observation belief revision (`Days 1–30` -> `Days 31–60`) relaxing warnings. Switch to **Meera (`SOLUSDT`)** -> show live crypto ticker + cross-asset protection.
4. **0:48–1:00 — Proof & Business Case:** Open **Learning Curve** (`No Memory` vs `Naive RAG` vs `Hindsight` from Day 0 -> Day 60) + **Intervention Ledger** -> close on $29–$49/mo retail + prop-firm risk gateway model.

### 5.3 Venue Resilience Checklist
- Pre-load & verify `consolidation_state == "done"` on all 3 banks in Hindsight Cloud UI at least 60 minutes before judging.
- Run one full test pass on venue Wi-Fi (phone hotspot ready as backup).
- Enable `OFFLINE_SAFE_MODE` toggle in UI header (and keep a pre-recorded backup video) so Wi-Fi outages can never break the live pitch.

---

## 6. Risk Register & Judge Q&A Matrix

### 6.1 Engineering & Demo Risks
| Risk | Concrete Mitigation |
| :--- | :--- |
| Groq `qwen/qwen3-32b` emits `<think>` blocks breaking JSON | Force `reasoning_effort="low"` + `reasoning_format="hidden"`, strip `<think>...</think>` + fences before `json.loads()`, retry 3x, deterministic rule fallback. |
| Sync `hindsight_client` deadlocks inside FastAPI `async def` | Enforce `aretain` / `arecall` / `areflect` inside all FastAPI routes; reserve sync wrappers for CLI scripts only. |
| LLM invents historical dates or numbers | `agent/guards.py` Evidence Citation Validator cross-checks every cited date against `RecallResponse.results` & `ReflectResponse.based_on`. |
| Hindsight consolidation lags before demo/eval | `memory/load_history.py --wait-consolidation` polls `list_memories(..., consolidation_state="pending")` until 0 remain; warm cache saved before stage. |
| Venue Wi-Fi fails during live demo | `OFFLINE_SAFE_MODE` uses `data/memory_mirror/` + deterministic local fallback + local 5m candles with clear status badge. |

### 6.2 Crisp Judge Q&A
- **"Why not plain RAG or SQL?"** -> *SQL only checks static rules; TF-IDF RAG retrieves isolated text chunks. Our benchmark proves Hindsight's entity graph, temporal search, consolidated observations, belief revision (Arjun), and closed-loop intervention compliance learning outperform both.*
- **"Isn't this financial advice?"** -> *No. Hard Bank Directives and output sanitizers prohibit buy/sell calls, price targets, or instrument picks—coaching behavior and R-risk only.*
- **"Why synthetic trader behavior?"** -> *Planting known habits over real-style 5m candle walks gives ground-truth labels to compute exact F1, citation accuracy, and counterfactual R avoided, while CSV/Testnet hooks support live user logs.*
- **"What if the trader ignores warnings?"** -> *That override and its subsequent outcome are retained back into Hindsight, lowering that style's compliance score and shifting future warnings toward a style (like `cooldown_plus_size_cap`) that works—or enforcing hard pre-trade blocks in B2B prop-firm deployments.*

---

## 7. Repository Tree, Priorities, Video & Submission Playbook

### 7.1 Target Repository Tree
```text
tiltshield/
├── .env                          # Local API keys (already populated; git-ignored)
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── PLAN.md
├── data/
│   ├── prices/                   # banknifty_5m.csv, solusdt_5m.csv
│   ├── generated/                # ravi/meera/arjun 60d JSONs + held_out_eval_points.json
│   └── memory_mirror/            # Deterministic offline fallback mirror
├── sim/                          # prices.py, personas.py, generate_data.py
├── memory/                       # client.py, bank_config.py, narratives.py, load_history.py
├── agent/                        # schemas.py, features.py, prompts.py, guards.py, coach.py
├── eval/                         # baselines.py, scoring.py, run_eval.py, plots.py, results/
├── backend/                      # exchange_client.py, main.py
├── frontend/                     # index.html, styles.css, app.js
├── docs/                         # how_hindsight_is_used.md, architecture.md, demo_script.md, band/
└── tests/                        # test_sim.py, test_guards.py, test_eval.py, test_api.py
```

### 7.2 Scope Priorities & Cut List
- **P0 (Must Ship):** Simulator (Ravi + Arjun + Meera), Hindsight bank seeding (`retain/recall/reflect`), `agent/` with Evidence Validator & fallbacks, Split-Screen UI + Order Ticket + Memory Inspector, `eval/` Learning Curve (A vs B vs C), `README.md` + `docs/how_hindsight_is_used.md`, Demo Video, Content Deliverables.
- **P1 (Should Ship):** Closed-loop Intervention Ledger (`generic_reminder` / `own_history_cited` / `cooldown_plus_size_cap`), Arjun belief revision timeline, live Binance ticker / Testnet hook.
- **P2 (Stretch):** CSV broker tradebook import, mental-model "Top 3 Leaks" refresh panel, Band debrief room inside product.
- **Strict Cut Order (if pressed for time):** P2 stretch items -> visual CSS micro-animations -> Testnet execution (keep live public ticker + candle simulator) -> **NEVER cut** the Day 1 vs Day 60 Split Screen, Memory Inspector, or 0->60d Learning Curve.

### 7.3 Team Roles & Content Deliverables
- **3-Person Split:** (A) Memory & Coach Agent (`memory/`, `agent/`), (B) Simulator & Eval Harness (`sim/`, `eval/`), (C) Backend, Dark OLED UI & Story (`backend/`, `frontend/`, `docs/`, video). Solo execution order: `sim/` -> `memory/` -> `agent/` -> `eval/` -> `backend/` + `frontend/` -> `docs/`.
- **2–3 Minute Demo Video Structure:** Hook & SEBI/Prop-Firm Pain (30s) -> Live Day 1 vs Day 60 Split Screen + Override Retain (45s) -> Hindsight Architecture & Why Not RAG (30s) -> 3-Way Learning Curve & Evidence Accuracy (30s) -> Compliance Style Learning & Arjun Belief Revision (25s) -> Business Model & Close (20s).
- **Required Team Content (Every Member):** Follow the official Hackathon Content Guide with distinct angles per member (e.g., Hindsight memory architecture, 3-way RAG vs Hindsight eval findings, Band AI workflow + real-world trader risk impact) covering Article + Social Post + Walkthrough Video.

### 7.4 Final Pre-Submission Checklist
- [ ] Clean fresh-clone run (`python -m sim.generate_data; python -m eval.run_eval --offline; pytest -v`) passes 100%.
- [ ] No secrets committed (`.env` stays excluded by `.gitignore`; `.env.example` verified).
- [ ] `docs/how_hindsight_is_used.md` explains `retain`/`recall`/`reflect`, observations, directives, mental models, and why naive RAG fails.
- [ ] Band AI Desktop screenshots committed to `docs/band/` and documented in `README.md`.
- [ ] Benchmark charts in `eval/results/` match all numbers cited in `README.md` and demo video.
- [ ] Demo video, live pitch runbook, and all member content deliverables submitted.
