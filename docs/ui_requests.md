# TiltShield Frontend UI Requests & Cross-Team Dependencies

Recorded on branch `ag/ui-hardening` after Phase A baseline audit against live `backend/main.py` endpoints.

---

## REQ-01: Expose Top-Level Provenance Fields on `GET /api/eval/results` (Priority: Medium — Requirement A4)

- **Endpoint:** `GET /api/eval/results` (`backend/main.py`, lines 388–404)
- **Observed Payload Today:** Returns `mode`, `generated_at_utc`, `simulation_disclaimer`, `aggregate_by_condition_ndays`, `by_persona_condition_ndays`, `compliance_curves`, `history_style_rates`, and `summary_rows`.
- **Missing Top-Level Fields Present in `eval/results/eval_raw.json`:**
  - `held_out_eval_count` (`int`, e.g. `9` or `45`)
  - `total_held_out_pool` (`int`, e.g. `45`)
  - `seeds` (`list[int]`, e.g. `[42]`)
  - `selection_mode` (`str`, e.g. `"stratified_3_per_persona"` or `"full_45"`)
- **Requested Backend Change (Non-Blocking Workaround Active):** Pass those four fields cleanly through from `eval_raw.json` in `get_eval_results()`.
- **Current UI Workaround (`frontend/app.js`):** Per requirement **A4**, `view-eval` reads `mode` and `simulation_disclaimer` directly and derives `n` (`decisions_per_seed`) and `seeds` (`seeds_evaluated`) from `summary_rows` / `aggregate_by_condition_ndays` (showing an explicit stratified sampling note whenever `n < 45`) until these fields are exposed.

---

## REQ-02: Latency Contract & Warm Prefetch Endpoint for B4 (Status: Blocked / Skipped in B4)

- **Gate Check:** Checked workspace for `docs/api_contract.md` and the `"LATENCY CONTRACT READY"` signal — file `docs/api_contract.md` does **not** exist yet.
- **Requested Backend Deliverables (When Ready):**
  1. Publish `docs/api_contract.md` marked `"LATENCY CONTRACT READY"`.
  2. Implement `POST /api/firewall/prefetch` accepting `persona_id` (and optional `eval_id` / `symbol`) to pre-warm Hindsight recall/reflection context cleanly before `POST /api/firewall/split-check`.
- **Current UI Status:** **B4 is skipped** cleanly on `ag/ui-hardening` per instructions and recorded in `docs/ui_qa_report.md`.
