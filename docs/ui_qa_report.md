# TiltShield UI Hardening & Visual QA Report

**Branch:** `ag/ui-hardening` (unmerged cleanly from `main`; not pushed to `main`)  
**Scope Edited:** `frontend/`, `docs/screens/`, `docs/media/`, `docs/ui_qa_report.md`, `docs/ui_requests.md`  
**Read-Only Verified Unmodified:** `agent/`, `memory/`, `eval/`, `sim/`, `backend/`, `data/`, `tests/` (`git status` empty on all read-only paths)

---

## 1. Test Method & Environment

- **Server Startup:** `$env:OFFLINE_SAFE_MODE='true'; python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
- **Browser Audit Harness:**
  - Attempted Antigravity `browser` subagent (`chrome_devtools` MCP), which reported Chrome remote debugging disabled on the host (`DevToolsActivePort` missing under host Chrome User Data; host settings left untouched per environment guardrails).
  - Executed complete automated DOM, network, accessibility, contrast, race-condition, media recording, and screenshot inspection via **Playwright headless Chromium 159.0.8154.6** across all **5 views** (`view-terminal`, `view-memory`, `view-eval`, `view-ledger`, `view-impact`), all **3 personas** (`ravi`, `meera`, `arjun`), and all **6 stage presets**, followed by direct visual inspection of rendered PNG/frame captures.
- **Viewports Verified:** `1920x1080` (Desktop), `1280x720` (Laptop Stage), and `390x844` (Mobile Portrait).
- **Test Suite:** `pytest -q` executed on final code (`27 passed`).

---

## 2. Viewport & Resilience Verification Matrix

| Check | Baseline (Phase A) | Post-Fix (`ag/ui-hardening`) | Evidence |
| :--- | :--- | :--- | :--- |
| **`1920x1080` (All 5 Views)** | 0 overflow; Regime blank & contrast fail on `#runSplitBtn` | `scrollWidth === 1920`, `clipped: []`, `smallTargets: []` | [ravi_size_creep_terminal.png](../docs/screens/ravi_size_creep_terminal.png) |
| **`1280x720` (All 5 Views)** | `view-eval` right card & KPI overflowed (`right: 1516 > 1280`) | `scrollWidth === 1280`, `clipped: []`, full charts inside frames | [all_benchmark_eval.png](../docs/screens/all_benchmark_eval.png) |
| **`390x844` (All 5 Views)** | Severe right-half black clipping (`right: 762 > 390`); single-char table wrap | `scrollWidth === 390`, `clipped: []`, clean table scroll container | Automated matrix (`phase_b_report.json`) |
| **Offline Block (`A2`)** | 0 external calls; `#beliefRevisionChart` blank (`0` bytes) when Plotly aborted | `0` external requests, `0` console errors; PNGs + 6-row table fallback | Blocked-origin & Plotly-abort checks |
| **Accessibility (`A3`)** | Missing `aria-controls`/`tabpanel`, no arrow nav, contrast `2.77` & `4.31` | `0` missing tab/panel attrs, `ArrowRight -> tab-memory`, contrast >= `5.67:1` | Contrast & ARIA telemetry |
| **Honesty & Neutrality (`A4`)** | Hardcoded `45 Evals`, `3 Seeds`, `12.5% vs 72.7%`, `89.5%`, `"Beats"` title | Live `mode`, derived `n=9` / `1 Seed` / sampling note, live `/api/memory/*` copy | [all_benchmark_eval.png](../docs/screens/all_benchmark_eval.png) |

---

## 3. Complete Defect Register (Found, Fixed, Open / Deferred)

| ID | Severity | Area | Found Issue (Baseline) | Resolution & Verification | Status |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **UI-01** | **S1** | Responsive / Plotly Grid | Grid children lacked `min-width: 0` & Plotly SVG defaulted to `700px` inside hidden tabs, clipping `view-eval` at `1280px` (`1516 > 1280`) and chopping right half of `view-memory` / `view-eval` / `view-ledger` at `390px` (`762 > 390`). | Added `min-width: 0` across `.terminal-grid`, `.two-col`, `.split-grid`, `.kpi-strip`, `.metric-row`; deferred/measured Plotly `width` dynamically only on visible panels (`measurePlotWidth`, `resizeVisibleCharts`). Re-verified `clipped: []` at `1920`, `1280`, `390`. | **Fixed** |
| **UI-02** | **S1** | Pre-Trade Ticket Form | `#regimeInput` lacked `<option value="HIGH_VOL">`, causing Preset 1 (`HIGH_VOL`) to render an empty select field. | Added `HIGH_VOL` option to `#regimeInput` and added `ensureSelectHasOption` fallback helper cleanly. Re-verified `HIGH_VOL` renders visibly. | **Fixed** |
| **UI-03** | **S1** | Concurrency & Locking | Mid-request persona switching (`ravi -> meera`), rapid preset mashing, or outcome double-clicks lacked `AbortController`, sequence guards, and control locks. | Added per-channel `AbortController` + `memoryReqSeq` staleness checks (`loadMemoryInspector`), `splitInFlight` full form/control locking (`setInteractiveControlsLocked`), `outcomeInFlight` lock, and `25s` abort timeout. | **Fixed** |
| **UI-04** | **S1** | Offline Chart Fallback | Blocking `plotly-basic.min.js` fell back to PNGs on `view-eval` & `view-ledger` (`2` + `1` imgs), but left `#beliefRevisionChart` blank (`0` HTML bytes). | Implemented `renderBeliefRevisionFallback` generating a dark-themed data summary table with inline progress bars directly from `/api/memory/{persona}` (`6` rows rendered when Plotly is blocked). | **Fixed** |
| **UI-05** | **S2** | WCAG AA Contrast & Targets | `#runSplitBtn` measured `2.77:1` (`#fff` on `#0ea5e9`), `.btn-override` measured `4.31:1` (`#ef4444`), and touch controls were `< 40px` (`#personaSelect` `19px`). | Updated button gradient to `#0369a1 -> #075985` (`5.67:1`), adjusted override/emerald/muted tokens (`>= 7.8:1`, `#fda4af`/`#fca5a5` -> `8.33:1`), and standardized `min-height: 44px` interactive controls (`smallTargets: []`). | **Fixed** |
| **UI-06** | **S2** | Keyboard & WAI-ARIA | `tabsMissingAriaControls: 5`, `panelsMissingTabpanelRole: 5`, `ArrowRight` did not move focus, no skip link. | Added `#mainContent` skip link, `tab-*` / `aria-controls` / `role="tabpanel"` / `aria-labelledby` / `hidden`, roving `tabindex`, and `ArrowLeft`/`ArrowRight`/`Home`/`End` handlers. | **Fixed** |
| **UI-07** | **S2** | Evaluation & Copy Honesty (`A4`) | Hardcoded `(45 Evals)`, `3 Seeds`, `12.5% vs 72.7%`, `89.5%`, and `"Beats"` heading; `/api/eval/results` mode & disclaimer omitted from `view-eval`. | Added `#evalProvenanceStrip` displaying live `mode`, derived `n=9` (`decisions_per_seed`), `Seeds: 1` (`seeds_evaluated`), sampling note, and `simulation_disclaimer`; neutralized `view-impact` heading and bound metrics live to `/api/memory/{persona}`. | **Fixed** |
| **UI-08** | **S2** | Slow Checks, Error States & Evidence Clarity (`B2/B3`) | No staged progress or timer for `~9s` checks; backend-down swallowed silently; no `delta_summary` chips; static unclickable citations. | Built `#splitProgressBanner` (3 staged steps + live elapsed timer + `25s` timeout retaining prior verdict cards), `#systemBanner` retry alert, 4-chip `#deltaStrip`, and accessible `#citationDrawer` (`Escape` + focus return) showing full source memory text. | **Fixed** |
| **UI-09** | **S3** | Table Wrapping & Footer Polish | At `390px`, `#ledgerTable` compressed 5 columns into `~340px`, wrapping dates vertically char-by-char; footer displayed raw backticks `` `seed=42` ``. | Added `min-width: 580px` inside `.table-scroll` (`white-space: nowrap` date column) and clean disclaimer binding in `#footerDisclaimerText`. | **Fixed** |
| **UI-10** | **S3** | Header Ticker Ordering | `applyPresetToForm` invoked `updatePersonaUnits()` before updating `#symbolInput`, fetching prior persona's ticker on preset switch. | Reordered `#symbolInput.value = preset.symbol` prior to `updatePersonaUnits()`, verified `BANKNIFTY` renders immediately on Arjun/Ravi presets. | **Fixed** |
| **REQ-01** | Dep | `/api/eval/results` Metadata | `backend/main.py` omits top-level `held_out_eval_count`, `total_held_out_pool`, `seeds`, and `selection_mode`. | Logged in [`docs/ui_requests.md`](ui_requests.md). UI cleanly derives `n` and `seeds` from `summary_rows` in the interim. | **Open (Backend)** |
| **REQ-02** | Gate | **B4** Prefetch (`POST /api/firewall/prefetch`) | `docs/api_contract.md` (`"LATENCY CONTRACT READY"`) has not been posted by the Band room. | **Skipped B4** cleanly per instructions; dependency documented in [`docs/ui_requests.md`](ui_requests.md). | **Skipped / Blocked** |

---

## 4. Captured Visuals & Media (`C1` / `C2`)

### README Screenshots (`docs/screens/`)
- [`ravi_size_creep_terminal.png`](screens/ravi_size_creep_terminal.png) — Lead Stage Preset 1 (`APPROVE -> REDUCE_SIZE`), Delta Strip chips, high-contrast controls, verified citations (`OFFLINE_SAFE_MODE: ON`)
- [`meera_euphoria_terminal.png`](screens/meera_euphoria_terminal.png) — Stage Preset 2 (`SOLUSDT` 4-win euphoria escalation) with interactive **Evidence Citation Drawer** open showing matched `session-meera-2026-11-24` raw memory text & tags
- [`arjun_morning_reform_memory.png`](screens/arjun_morning_reform_memory.png) — Arjun Memory Inspector (`own_history_cited`, `-89.5%` shift, observations, mental models, directives, responsive 10-day trend chart)
- [`all_benchmark_eval.png`](screens/all_benchmark_eval.png) — 3-Way Learning Curve with live Evaluation Provenance strip (`live_hindsight_groq`, `n=9`, `Seeds: 1`, sampling note, simulation disclaimer), full unclipped F1 & Grounded Evidence charts, and Day 60 table
- [`ravi_style_adaptation_ledger.png`](screens/ravi_style_adaptation_ledger.png) — Explore (`1–6`) -> Exploit (`7–20`) compliance curve, per-style leaderboard (`2/16` vs `8/11`), and intervention ledger

### Walkthrough Media (`docs/media/`)
- [`tiltshield_offline_walkthrough.mp4`](media/tiltshield_offline_walkthrough.mp4) — `67.36s`, `3.47 MB` (`<= 30 MB`), `1280x720` H.264 walkthrough recorded cleanly under `OFFLINE_SAFE_MODE=true` following `docs/demo_script.md`
- [`split_screen_10s.gif`](media/split_screen_10s.gif) — `10.00s`, `5.04 MB` (`960x540`, `12 fps`) crisp split-screen + citation drawer loop

---

## 5. Linked Artifacts & Regression Proof

- **Planning & Execution Artifacts:**
  - [Implementation Plan](file:///C:/Users/ANVESH/.gemini/antigravity/brain/88780dee-a958-4630-9838-bc72fdd5a6df/implementation_plan.md)
  - [Task List](file:///C:/Users/ANVESH/.gemini/antigravity/brain/88780dee-a958-4630-9838-bc72fdd5a6df/task.md)
  - [Walkthrough Summary](file:///C:/Users/ANVESH/.gemini/antigravity/brain/88780dee-a958-4630-9838-bc72fdd5a6df/walkthrough.md)
- **Automated Verification (`pytest -q`):** `27 passed` (`test_api.py`, `test_eval.py`, `test_guards.py`, `test_sim.py`).
