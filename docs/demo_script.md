# TiltShield Demo Runbook & Pitch Script

## 1. 60-Second Live Stage Demo Script

1. **0:00–0:10 — Hook:**
   *"In SEBI's FY26 study, 87.7% of individual F&O traders lost money—not because none of them knew setups, but because emotional tilt wipes out weeks of discipline in one afternoon. Trading journals record damage after the fact; TiltShield stops it before the click."*
2. **0:10–0:32 — Day 1 vs. Day 60 Split Screen (`Ravi — Thursday Expiry Revenge`):**
   - Select **Preset 1 (`Ravi — Thursday Expiry Revenge + No Stop`)** (`-2.20R` today, `6m` post-loss, `4 lots = 2.0x`, no hard stop-loss).
   - Click **Run Day 1 vs. Day 60 Split Check**:
     - Left (`tiltshield_day1_empty`): generic reminder (`coaching_style = generic_reminder`), **0 historical citations**.
     - Right (`tiltshield_ravi`): **`BLOCK_COOLDOWN`**, explicitly cites Ravi's real blowup incidents (`2026-12-03` etc.), and adapts to **`cooldown_plus_size_cap`** because Hindsight learned `generic_reminder` failed `87.5%` of the time on Ravi (`2/16` compliance vs `8/11` `72.7%` on `cooldown_plus_size_cap`).
3. **0:32–0:48 — Live Closed-Loop Retain + Belief Revision:**
   - Click **Override & Log Outcome (-3.2R)** -> Hindsight Cloud immediately retains the new override & compliance miss and updates total bank memory count in the toast.
   - Switch Trader to **Arjun Nair** -> open **Hindsight Memory Inspector** to show longitudinal belief revision (`Days 1–30` averaged `2.53` morning chop trades/day; `Days 31–60` fell **89.47%** to `0.27`/day), so Arjun's clean afternoon entry is **approved**.
   - Switch to **Meera Kulkarni (`SOLUSDT`)** -> highlight live crypto futures mark price + Friday late `2.5x` over-leverage protection.
4. **0:48–1:00 — Proof & Business Model:**
   - Open **3-Way Learning Curve** (`0 -> 60d`: No Memory `0.57` F1 -> Naive TF-IDF RAG `0.79` F1 -> Hindsight **`0.9944` F1**, **`98%`** non-obvious catch, **`+30.42R`** simulated savings).
   - Open **Intervention Ledger** (`Explore 1–6` -> `Exploit 7–20`) -> close on `$29–$49/mo` retail & prop-challenge copilot + B2B risk gateway licensing.

---

## 2. Concise Judge Q&A Prep

- **Why Hindsight instead of TF-IDF RAG or static SQL rules?**
  *"SQL only catches fixed thresholds like `-3.0R` daily limits and misses Meera's green-day Friday night trap or win-streak euphoria. Bigram TF-IDF RAG actually drops from `0.868` F1 at Day 5 to `0.792` F1 at Day 60 because clean trades create lexical noise. Hindsight's entity graph, temporal retrieval, observation synthesis, and intervention style tracking scale cleanly to `0.994` F1."*
- **Does TiltShield give financial or trading advice?**
  *"Never. Hard Hindsight directives (`priority=100`) and regex output sanitizers reject directional forecasts, price targets, and buy/sell recommendations. Every verdict protects R-multiple risk only."*
- **What happens if venue Wi-Fi drops during judging?**
  *"One click on `OFFLINE_SAFE_MODE` in the top bar routes Hindsight to `data/memory_mirror/`, Groq to the memory-grounded deterministic coach, and Binance ticker to local 5m candles with full UI parity."*
