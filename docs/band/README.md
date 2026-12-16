# Band AI Desktop Workflow Artifacts

This directory tracks TiltShield's **Band AI Desktop** multi-room engineering coordination evidence for HackwithHyderabad 4.0 (`PLAN.md` §2.1 & §7.4).

## Configured Build Rooms
1. **Room 1 — Simulator & Evaluation (`sim/`, `eval/`):** Deterministic 5-minute OHLCV generator, persona simulation, counterfactual candle-walk engine, and 3-way evaluation harness (`No Memory` vs `Naive TF-IDF RAG` vs `Hindsight`).
2. **Room 2 — Memory & Pre-Trade Agent (`memory/`, `agent/`):** Label-free Hindsight Cloud retention (`session` + `intervention`), async `arecall` / `areflect`, explore/exploit style selection, and Groq guard pipeline.
3. **Room 3 — FastAPI Backend & Dark OLED UI (`backend/`, `frontend/`):** Concurrent `Day 1 vs Day 60` split-screen endpoints, live Binance ticker integration, self-hosted Plotly assets, and offline mirror parity.

## Capture Checklist (Host Action Before Final Submission)
- Capture desktop screenshots (`room_overview.png`, `agent_handoff.png`) from **Band AI Desktop** directly into `docs/band/` before submitting on Devpost.
