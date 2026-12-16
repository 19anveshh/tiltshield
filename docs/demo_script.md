# TiltShield Demo Runbook & Pitch Script

## 1. 60-Second Live Stage Demo Script

1. **0:00–0:10 — Hook:**
   *"In SEBI's FY26 study, 87.7% of individual F&O traders lost money—not because none of them knew setups, but because emotional tilt wipes out weeks of discipline in one afternoon. Trading journals record damage after the fact; TiltShield stops it before the click."*
2. **0:10–0:32 — Day 1 vs. Day 60 Split Screen (`APPROVE -> Intervention`):**
   - Select **Preset 1 (`Ravi — Post-Loss 1.5x Size Creep`)** or **Preset 2 (`Meera — 4-Win Euphoria 2x Size Cap`)** (active stop-loss, inside `-3.0R` daily limit).
   - Click **Run Day 1 vs. Day 60 Split Check**:
     - Left (`tiltshield_day1_empty`): **`APPROVE`**, generic reminder (`coaching_style = generic_reminder`), **0 historical citations** (no personal tilt evidence yet).
     - Right (`tiltshield_ravi` / `tiltshield_meera`): escalates cleanly (`REDUCE_SIZE` / `BLOCK_COOLDOWN`), explicitly cites verified historical dates from Cloud observations (e.g., `2026-10-21`, `2026-12-01` for Ravi; `2026-11-17`, `2026-10-06` for Meera), and adapts to **`cooldown_plus_size_cap`** because Hindsight learned `generic_reminder` failed on Ravi (`2/16` = `12.5%` compliance vs `8/11` = `72.7%` on `cooldown_plus_size_cap`) and Meera (`0/7` vs `6/6` = `100%`).
3. **0:32–0:48 — Live Expiry Block, Closed-Loop Retain + Longitudinal Shift:**
   - Select **Preset 3 (`Ravi — Thursday Expiry Revenge + No Stop`)** -> click **Override & Log Outcome (-3.2R)** -> Hindsight Cloud immediately retains the new override & compliance miss and updates total bank memory count in the toast.
   - Switch Trader to **Arjun Nair** -> open **Hindsight Memory Inspector** to show longitudinal morning reform (`Days 1–30` averaged `2.533` morning trades/day; `Days 31–60` fell **89.47%** to `0.267`/day), so Arjun's disciplined afternoon entry is **approved** (`own_history_cited`).
4. **0:48–1:00 — Proof & Business Model:**
   - Open **3-Way Learning Curve** (Live Hindsight Cloud + Groq `openai/gpt-oss-120b`, `0 -> 60d`: No Memory `0.800` F1 / `0%` evidence / `0%` style match vs Naive RAG `0.923` F1 / `83.3%` evidence / `0%` style match vs Hindsight **`0.923` F1**, **`100%`** grounded evidence, **`100%`** style accuracy, **`+13.31R`** saved across the 9-point stratified benchmark slice).
   - Open **Intervention Ledger** (`Explore 1–6` -> `Exploit 7–20`) -> close on `$29–$49/mo` retail & prop-challenge copilot + B2B risk gateway licensing.

---

## 2. Concise Judge Q&A Prep

- **Why Hindsight instead of TF-IDF RAG or static SQL rules?**
  *"SQL catches fixed thresholds like `-3.0R` daily limits and missing stops, but approves green-day 4-win euphoria (`Meera Preset 2`) and misses longitudinal reform (`Arjun`). On our live benchmark (`openai/gpt-oss-120b`), Naive TF-IDF RAG drops Grounded Evidence from `100%` (Day 20) to `83.3%` (Day 60) and scores `0%` coaching style adaptation. Hindsight achieves `100%` grounded evidence, `100%` citation precision, `100%` coaching style adaptation, and `+13.31R` highest counterfactual protection."*
- **Does TiltShield give financial or trading advice?**
  *"Never. Hard Hindsight directives (`priority=100`) and regex output sanitizers reject directional forecasts, price targets, and buy/sell recommendations. Every verdict protects R-multiple risk only."*
- **What happens if venue Wi-Fi drops during judging?**
  *"One click on `OFFLINE_SAFE_MODE` in the top bar routes Hindsight to `data/memory_mirror/`, Groq to static safety rules + memory recall (`build_static_safety_fallback`), Binance ticker to `data/prices/*_5m.csv`, and frontend charts to self-hosted `/static/vendor/` scripts plus `/eval/results/*.png` fallbacks with zero external CDN calls."*
