# TiltShield System Architecture

## 1. End-to-End Runtime Architecture

```mermaid
flowchart TB
    UI["Dark OLED Terminal UI (frontend/ + self-hosted vendor JS)"] -->|"REST JSON"| API["FastAPI Backend (backend/main.py)"]
    API -->|"SOLUSDT Live / 5m Fallback"| EX["Binance Client (backend/exchange_client.py)"]
    API -->|"OrderRequest"| FEAT["Neutral Risk Telemetry Extractor (agent/features.py)"]
    FEAT -->|"RiskFeatures (Zero Planted Labels)"| COACH["TiltShieldCoach (agent/coach.py)"]
    COACH -->|"arecall / areflect / alist_memories"| GW["MemoryGateway (memory/client.py)"]
    GW -->|"Cloud Enabled"| HS["Hindsight Cloud API (hindsight-client==1.3.2)"]
    GW -->|"Offline Safe Mode / Fallback"| MIR["LocalMemoryMirror (data/memory_mirror/)"]
    COACH -->|"System + User Prompt"| GROQ["GroqFirewallClient (openai/gpt-oss-120b)"]
    GROQ -->|"Raw Output"| GUARD["Safety Guard Stack (agent/guards.py)"]
    GUARD -->|"FirewallVerdict"| UI
    UI -->|"Post-Trade Outcome / Override"| RETAIN["aretain() Write-Through"]
    RETAIN --> GW
```

---

## 2. Production SDK & Resilience Design

1. **Strict Async SDK Discipline Inside FastAPI:**
   - `hindsight-client` `v1.3.2` sync methods (`retain`/`recall`) call `asyncio.run_until_complete()` internally and crash inside FastAPI `async def` routes.
   - All FastAPI handlers and `TiltShieldCoach.evaluate_order()` strictly await `aretain`, `arecall`, `areflect`, `alist_memories`, `acreate_bank`, `aupdate_bank_config`, `acreate_directive`, and `acreate_mental_model` using per-event-loop `Hindsight` clients managed cleanly in `MemoryGateway`.
2. **Groq Multi-Stage Sanitizer & Fallback Chain (`agent/guards.py`):**
   - Passes `reasoning_effort="low"`, `reasoning_format="hidden"`, `temperature=0.2`, `max_completion_tokens=700`.
   - Strips `<think>...</think>` blocks and markdown code fences before balanced-brace JSON extraction and Pydantic `LLMVerdictDraft` validation.
   - Fast-skips `403` / `404` unavailable models without sleep penalties, honors `429 Retry-After` backoff on active models (`openai/gpt-oss-120b` -> `openai/gpt-oss-20b` -> `llama-3.3-70b-versatile`), and degrades cleanly to `build_static_safety_fallback` (static prop-firm risk floors + recalled evidence dates, zero hardcoded persona heuristics).
3. **Deterministic Safety & Evidence Guards:**
   - **Evidence Citation Validator & Message Scrubber:** Drops any `YYYY-MM-DD` date not found in retrieved `RecallResult` / `ReflectBasedOn` records.
   - **Non-Advisory Sanitizer:** Redacts directional market forecasts (`"price target"`, `"buy signal"`, `"will go up"`).
   - **Hard Daily-Limit & No-Stop Floor:** Unconditionally blocks (`BLOCK_COOLDOWN`, `max_size=0.0`, `cooldown >= 45m`) whenever `daily_pnl_R_so_far <= -3.0R` or stop removal projects beyond `-3.0R`.
4. **True Offline Resilience (`OFFLINE_SAFE_MODE` + Local Vendor Assets):**
   - Header toggle (`POST /api/config/offline`) switches Hindsight Cloud, Groq LLM, and Binance Futures live ticker seamlessly to `data/memory_mirror/`, `build_static_safety_fallback`, and local 5-minute CSV candles.
   - All frontend JS (`frontend/vendor/plotly-basic.min.js`, `gsap.min.js`) and chart PNG mounts (`/eval/results/*.png`) are self-hosted locally with zero external CDN dependencies.

---

## 3. REST API Contract Summary

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/` | Serves Dark OLED Terminal UI (`frontend/index.html`) |
| `GET` | `/api/health` | Cloud/Mirror status, Groq readiness, Binance live status, bank list |
| `POST` | `/api/config/offline` | Live UI toggle for `OFFLINE_SAFE_MODE` |
| `GET` | `/api/personas` | Ravi, Meera, Arjun profiles + 60-day stats |
| `GET` | `/api/presets` | 6 Stage Demo Presets + 45 held-out evaluation scenarios |
| `GET` | `/api/market/ticker` | Live Binance Futures `SOLUSDT` mark price or `BANKNIFTY`/offline 5m fallback |
| `POST` | `/api/firewall/check` | Pre-trade behavioral firewall verdict for one bank |
| `POST` | `/api/firewall/split-check` | Concurrent `Day 1 Empty` vs `Day 60 Learned` comparison (`asyncio.gather`) |
| `POST` | `/api/firewall/outcome` | Logs execution/override & executes closed-loop `aretain()` |
| `GET` | `/api/memory/{persona_id}` | Bank stats, observations, directives, mental models, style ledger, belief revision bins |
| `GET` | `/api/eval/results` | 3-way evaluation JSON/CSV powering interactive Plotly.js learning curves |
