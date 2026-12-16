# How Hindsight Powers TiltShield

TiltShield is built from the ground up around **Hindsight Cloud** (`hindsight-client` `v1.3.2`) as an adaptive, closed-loop behavioral memory engine rather than stateless prompt stuffing or raw vector lookup.

---

## 1. Per-Trader Isolated Memory Banks (`memory/bank_config.py`)

TiltShield isolates each trader into a dedicated Hindsight bank alongside a cold-start empty control bank:

| Bank ID | Persona / Purpose | Seeded Docs (60d) | Consolidated Observations & Nodes |
| :--- | :--- | :---: | :---: |
| `tiltshield_day1_empty` | Day 1 Cold-Start Control (Split-Screen Left) | `0` | `0` (`0` nodes) |
| `tiltshield_ravi` | Ravi Verma (`BANKNIFTY`, 148 trades) | `99` (`60` sessions + `39` interventions) | `331` (`683` nodes, `0` pending) |
| `tiltshield_meera` | Meera Kulkarni (`SOLUSDT`, 75 trades) | `80` (`60` sessions + `20` interventions) | `202` (`434` nodes, `0` pending) |
| `tiltshield_arjun` | Arjun Nair (`BANKNIFTY`, 142 trades, -89.47% morning drop) | `86` (`60` sessions + `26` interventions) | `254` (`569` nodes, `0` pending) |

**Label-Free Ingestion:** Narratives written to Hindsight (`memory/narratives.py`) and tags (`persona:*`, `instrument:*`, `type:session|intervention`, `style:*`, `complied:*`) contain **zero** planted flaw labels (`REVENGE_REENTRY`, `flaw:*`, `[SEVERE BLOWUP DAY]`). All risk observations and mental models are synthesized autonomously by Hindsight Cloud's LLM consolidation pipeline (verified snapshots in [`docs/proof/live_bank_stats.json`](proof/live_bank_stats.json)).

Each bank configures calibrated psychological coach dispositions (`disposition_skepticism=4`, `disposition_literalism=4`, `disposition_empathy=3`), temporal/graph/reranking retrieval, and auto-consolidation.

---

## 2. Three Hard Bank Directives (`acreate_directive`)

1. **`no_financial_advice` (priority 100):** Prohibits predicting price, suggesting entries/exits, forecasting direction, or recommending instruments.
2. **`cite_only_recalled_evidence` (priority 95):** Forces citations strictly to real `YYYY-MM-DD` dates and R-values present in retrieved memories or consolidated observations.
3. **`adapt_to_compliance` (priority 90):** Prioritizes whichever warning style (`generic_reminder`, `own_history_cited`, `cooldown_plus_size_cap`) previously achieved trader compliance.

---

## 3. Auto-Refreshing Mental Models (`acreate_mental_model`)

- `top_behavioral_leaks`: Synthesizes the trader's top 3 recurring emotional leaks, session/temporal triggers, worst R-multiple blowup dates, and habit improvements.
- `effective_coaching_style`: Aggregates empirical compliance vs override rates across the three coaching styles.

---

## 4. Dual Closed-Loop `retain -> recall -> reflect` Flow

1. **Pre-Trade Recall & Reflect (`asyncio.gather`):**
   - `await hs.arecall(...)` matches temporal context (e.g., *Thursday 14:15 IST expiry*, *Friday 21:15 IST SOLUSDT*, *6m post-loss*) and sizing behavior (`stop_present=False`, `2.0x`).
   - `await hs.areflect(..., budget="low", apply_all_directives=True)` synthesizes consolidated observations—capturing multi-week shifts such as **Arjun** dropping morning trades from `2.533/day` (Days 1–30) to `0.267/day` (Days 31–60, `-89.47%`).
   - `await hs.alist_memories(..., tags=["type:intervention"], limit=500)` drives the Explore/Exploit coaching style selector, deduplicating cloud-split memory facts 1:1 by `document_id`.
2. **Post-Trade Live Retain:**
   - Every trade execution, compliance, or override calls `await hs.aretain(...)` with idempotent `document_id`s for both the realized outcome narrative and the structured `type:intervention` compliance record—immediately shifting future verdicts and compliance rates.

---

## 5. Live 3-Way Evaluation (`Naive TF-IDF RAG` vs `Hindsight Cloud`)

Evaluated live with **`openai/gpt-oss-120b`** (`llm_fallback_count = 0` across all `63` unique live LLM calls, log in [`docs/proof/live_eval_run.log`](proof/live_eval_run.log)) over `0 -> 5 -> 20 -> 60` days on a balanced `9`-point stratified subset (`3` held-out scenarios per persona covering `APPROVE`, `REDUCE_SIZE`, `BLOCK_COOLDOWN` from the `45`-point Days 61–75 pool; `Day 0` & `Day 60` query Hindsight Cloud live while `Day 5/20` checkpoints query `LocalMemoryMirror` prefixes under live Groq LLM):
- **Stateless Cold Start (`no_memory`) Hits an `0.8000` F1 Ceiling:** Without historical memory, the model misses green-day euphoria and subtle sizing escalation traps (`0%` grounded evidence, `0%` coaching style match, `+10.97R` simulated R saved).
- **Naive TF-IDF RAG (`naive_rag`) Cannot Adapt Style or Sustain Grounding:** Bigram TF-IDF peaks early (`1.00` F1 at Day 5/20) and drops at Day 60 to `0.9231` F1 as routine sessions dilute retrieval, dropping Grounded Evidence Rate to **`83.33%`** and remaining at **`0.0%`** coaching style adaptation (`+13.06R`).
- **Hindsight Cloud Scales Grounding & Style Adaptation to `100%`:** Combining live Hindsight `arecall` / `areflect` / `alist_memories` with `agent/guards.py` yields **`0.9231` Intervention F1** (`1.00` at Day 20), **`100%` Grounded Evidence Rate** (vs `83.33%` RAG), **`100%` Citation Precision**, **`100%` Coaching Style Accuracy** (vs `0%` RAG/stateless), and the highest counterfactual protection (**`+13.31R`**).
