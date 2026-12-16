# How Hindsight Powers TiltShield

TiltShield is built from the ground up around **Hindsight Cloud** (`hindsight-client` `v1.3.2`) as an adaptive, closed-loop behavioral memory engine rather than stateless prompt stuffing or raw vector lookup.

---

## 1. Per-Trader Isolated Memory Banks (`memory/bank_config.py`)

TiltShield isolates each trader into a dedicated Hindsight bank alongside a cold-start empty control bank:

| Bank ID | Persona / Purpose | Seeded Docs (60d) | Consolidated Cloud Observations |
| :--- | :--- | :---: | :---: |
| `tiltshield_day1_empty` | Day 1 Cold-Start Control (Split-Screen Left) | `0` | `0` |
| `tiltshield_ravi` | Ravi Verma (`BANKNIFTY`, revenge + expiry tilt) | `99` (`60` sessions + `39` interventions) | `303` (`644` nodes) |
| `tiltshield_meera` | Meera Kulkarni (`SOLUSDT`, Friday night + euphoria) | `80` (`60` sessions + `20` interventions) | `209` (`443` nodes) |
| `tiltshield_arjun` | Arjun Nair (`BANKNIFTY`, 89.47% morning chop reform) | `86` (`60` sessions + `26` interventions) | `205` (`506` nodes) |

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

## 5. Why Naive TF-IDF RAG Fails (`eval/` Proof)

Across `0 -> 5 -> 20 -> 60` days of trader history over 3 seeds on 45 held-out evaluation points:
- **Lexical Distractors at Scale:** Naive bigram TF-IDF (`NaiveRagRetriever`) improves briefly at Day 5 (`0.8677` F1) when the corpus is tiny, then **degrades at Day 20 (`0.8380`) and Day 60 (`0.7918`)** as routine calm trades mentioning `"BANKNIFTY"`, `"SOL"`, or `"stop active"` drown out rare severe blowups (`2026-11-19`, `2026-12-03`).
- **Missing Multi-Factor & Belief Revision Synthesis:** TF-IDF chunks cannot detect streak euphoria (`consecutive_wins >= 3`), track longitudinal habit reform (Arjun), or select personalized coaching styles (`0.0%` coaching style accuracy vs `90.0%` with Hindsight).
- **Zero Hallucination Enforcement:** Combining Hindsight retrieval with `agent/guards.py` yields **`0.9944` Intervention F1**, **`98.04%` non-obvious catch rate**, and **`100%` citation precision** at Day 60 (`+30.42R` simulated counterfactual protection vs `+26.80R` stateless).
