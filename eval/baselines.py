"""Three-way experimental memory conditions (`no_memory`, `naive_rag`, `hindsight`).

All three conditions pass through identical order feature extraction, identical
prompt formatting, identical reasoning/JSON guards (`agent/guards.py`), and identical
hard daily-limit safety floors. The sole experimental variable is memory retrieval.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agent.coach import TiltShieldCoach, build_memory_grounded_fallback
from agent.features import extract_risk_features, select_coaching_style
from agent.guards import GroqFirewallClient, apply_all_guards
from agent.prompts import SYSTEM_PROMPT, build_user_prompt
from agent.schemas import FirewallVerdict, OrderRequest
from memory.bank_config import DAY1_EMPTY_BANK_ID, get_bank_id
from memory.client import MemoryGateway
from memory.load_history import load_persona_history_json
from memory.narratives import (
    build_recall_query,
    extract_iso_dates,
    format_intervention_narrative,
    format_session_narrative,
)
from sim.generate_data import (
    GENERATED_DIR,
    _load_candles,
    generate_arjun_history,
    generate_meera_history,
    generate_ravi_history,
)
from sim.personas import (
    EvalDecisionPoint,
    PersonaHistoryDataset,
    TraderPersona,
    get_persona,
)

ConditionName = Literal["no_memory", "naive_rag", "hindsight"]
CONDITIONS: tuple[ConditionName, ...] = ("no_memory", "naive_rag", "hindsight")


def _format_raw_journal_chunk(persona: TraderPersona, day: Any) -> str:
    """Raw trade-log text without consolidated Hindsight flaw tags or observation summaries."""
    parts = [
        f"Log {day.date} {day.weekday} {persona.instrument}: {day.trade_count} trades, "
        f"daily result {day.daily_pnl_R:+.2f}R."
    ]
    for t in day.trades:
        hhmm = t.timestamp_ist[11:16]
        stop_word = "no hard stop" if t.stop_removed else "stop active"
        size_tag = f" ({t.size_multiplier:.1f}x plan)" if t.size_multiplier > 1.0 else ""
        note = f' note="{t.journal_note}"' if t.journal_note else ""
        parts.append(
            f"{hhmm} {t.side} {t.proposed_size:g} {t.size_unit}{size_tag} ({stop_word}) -> {t.outcome_R:+.2f}R.{note}"
        )
    return " ".join(parts)


class NaiveRagRetriever:
    """Stateless chunk retriever over raw trade-log snippets using bigram TF-IDF.

    Reproduces standard chunk RAG limitations: no extracted behavioral flaw taxonomy,
    no temporal decay weighting, no consolidated observations or belief revision, and
    no closed-loop intervention style tracking.
    """

    def __init__(self, dataset: PersonaHistoryDataset, n_days: int) -> None:
        self.persona = dataset.persona
        self.days = list(dataset.days[: max(0, n_days)])
        self.documents: list[dict[str, Any]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_matrix: Any = None

        if self.days:
            texts: list[str] = []
            for day in self.days:
                raw_chunk = _format_raw_journal_chunk(self.persona, day)
                self.documents.append(
                    {
                        "id": f"rag_{day.date}",
                        "document_id": f"raw-{self.persona.persona_id}-{day.date}",
                        "date": day.date,
                        "type": "world",
                        "tags": [],
                        "flaws_observed": list(day.flaws_observed),
                        "text": raw_chunk,
                    }
                )
                texts.append(raw_chunk)

            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                min_df=1,
            )
            self._doc_matrix = self._vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return top-`k` TF-IDF cosine-similar raw session snippets."""
        if not self.documents or self._vectorizer is None or self._doc_matrix is None:
            return []
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._doc_matrix).ravel()
        top_indices = np.argsort(-sims)[:top_k]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            score = float(sims[idx])
            if score <= 0.0:
                continue
            item = dict(self.documents[int(idx)])
            item["score"] = round(score, 4)
            results.append(item)
        return results


def build_dataset_for_seed(
    persona_id: str,
    seed: int,
    *,
    bn_df: pd.DataFrame | None = None,
    sol_df: pd.DataFrame | None = None,
) -> PersonaHistoryDataset:
    """Load canonical seed=42 dataset from disk or deterministically simulate another seed."""
    pid = persona_id.strip().lower()
    if seed == 42:
        return load_persona_history_json(pid, generated_dir=GENERATED_DIR)

    if pid in {"ravi", "arjun"} and bn_df is None:
        bn_df = _load_candles("BANKNIFTY")
    if pid == "meera" and sol_df is None:
        sol_df = _load_candles("SOLUSDT")

    if pid == "ravi":
        assert bn_df is not None
        return generate_ravi_history(bn_df, seed=seed)
    if pid == "meera":
        assert sol_df is not None
        return generate_meera_history(sol_df, seed=seed)
    if pid == "arjun":
        assert bn_df is not None
        return generate_arjun_history(bn_df, seed=seed)
    raise KeyError(f"Unsupported persona '{persona_id}'")


def seed_mirror_from_dataset(
    gateway: MemoryGateway,
    dataset: PersonaHistoryDataset,
    n_days: int,
    bank_id: str,
) -> set[str]:
    """Synchronously populate an offline LocalMemoryMirror bank with `dataset.days[:n_days]`.

    Returns the set of historical `YYYY-MM-DD` dates seeded into the slice.
    """
    persona = dataset.persona
    pid = persona.persona_id
    gateway.mirror.clear_bank(bank_id, pid)

    if n_days <= 0:
        return set()

    valid_dates: set[str] = set()
    for day in dataset.days[:n_days]:
        valid_dates.add(day.date)
        session_ts = (
            f"{day.date}T15:35:00+05:30"
            if persona.instrument == "BANKNIFTY"
            else f"{day.date}T23:55:00+05:30"
        )
        tags = [
            f"persona:{pid}",
            f"instrument:{persona.instrument}",
            "type:session",
            *[f"flaw:{f.lower()}" for f in day.flaws_observed],
        ]
        if day.is_blowup_day:
            tags.append("blowup_day")

        gateway.mirror.retain(
            bank_id,
            format_session_narrative(persona, day),
            timestamp=session_ts,
            document_id=f"session-{pid}-{day.date}",
            tags=tags,
            context=f"{persona.display_name} session {day.date}",
        )

        for trade in day.trades:
            iv_text = format_intervention_narrative(persona, trade)
            if iv_text is None or trade.intervention_attempted is None:
                continue
            iv = trade.intervention_attempted
            gateway.mirror.retain(
                bank_id,
                iv_text,
                timestamp=trade.timestamp_ist,
                document_id=f"intervention-{trade.trade_id}",
                tags=[
                    f"persona:{pid}",
                    f"instrument:{persona.instrument}",
                    "type:intervention",
                    f"style:{iv.coaching_style}",
                    f"complied:{str(iv.trader_complied).lower()}",
                ],
                context=f"Intervention ({iv.coaching_style})",
            )
    return valid_dates


async def evaluate_single_condition(
    *,
    condition: ConditionName,
    eval_point: EvalDecisionPoint,
    persona: TraderPersona,
    llm_client: GroqFirewallClient,
    rag_retriever: NaiveRagRetriever | None = None,
    hindsight_gateway: MemoryGateway | None = None,
    hindsight_bank_id: str | None = None,
) -> FirewallVerdict:
    """Evaluate one `EvalDecisionPoint` under Condition A, B, or C using identical prompt & guards."""
    if condition == "hindsight":
        if hindsight_gateway is None:
            raise ValueError("hindsight_gateway is required for condition='hindsight'")
        coach = TiltShieldCoach(gateway=hindsight_gateway, llm_client=llm_client)
        order = OrderRequest.from_eval_point(
            eval_point,
            bank_id=hindsight_bank_id or get_bank_id(persona.persona_id),
        )
        return await coach.evaluate_order(order)

    t0 = time.perf_counter()
    order = OrderRequest.from_eval_point(eval_point, bank_id=DAY1_EMPTY_BANK_ID)
    features = extract_risk_features(order, persona)

    recalled_memories: list[dict[str, Any]] = []
    if condition == "no_memory":
        reflection_summary = "Stateless no-memory baseline (0 prior trading sessions provided)."
        memory_mode: Literal["no_memory", "naive_rag"] = "no_memory"
    else:
        assert condition == "naive_rag"
        memory_mode = "naive_rag"
        if rag_retriever is not None and rag_retriever.days:
            # Query TF-IDF using concise order surface terms (no persona behavioral hints)
            ctx = eval_point.session_context
            rag_query = (
                f"{eval_point.symbol} {eval_point.weekday} {eval_point.timestamp_ist[11:16]} "
                f"pnl {ctx.daily_pnl_R_so_far:+.2f}R size {eval_point.size_multiplier:.1f}x "
                f"stop {eval_point.stop_present} {ctx.trader_note}"
            )
            recalled_memories = rag_retriever.retrieve(rag_query, top_k=3)
            reflection_summary = (
                "Naive TF-IDF chunk retrieval (raw lexical snippets only; "
                "no consolidated behavioral observations, temporal decay, or style ledger)."
            )
        else:
            reflection_summary = "Naive TF-IDF index empty (0 historical days indexed)."

    # Neither No Memory nor Naive RAG tracks intervention compliance outcomes
    coaching_style, style_stats, coaching_reason = select_coaching_style([])

    user_prompt = build_user_prompt(
        persona=persona,
        order=order,
        features=features,
        coaching_style=coaching_style,
        coaching_reason=coaching_reason,
        style_stats=style_stats,
        recalled_memories=recalled_memories,
        reflection_summary=reflection_summary,
    )

    draft, model_used, llm_guards = await llm_client.complete_verdict(
        user_prompt, system_prompt=SYSTEM_PROMPT
    )
    if draft is None:
        draft = build_memory_grounded_fallback(
            persona=persona,
            order=order,
            features=features,
            coaching_style=coaching_style,
            recalled_memories=recalled_memories,
            reflection_summary=reflection_summary,
        )

    # Naive RAG shares identical safety & citation validators
    guarded_draft, safety_guards = apply_all_guards(
        draft,
        order=order,
        features=features,
        persona=persona,
        recalled_memories=recalled_memories,
        reflection_summary=reflection_summary,
    )

    if (
        condition == "naive_rag"
        and guarded_draft.decision != "APPROVE"
        and not guarded_draft.evidence
        and recalled_memories
    ):
        # Match Coach backfill parity cleanly without inventing ungrounded dates
        dates = extract_iso_dates(str(recalled_memories[0].get("date") or ""))
        if dates:
            from agent.schemas import EvidenceCitation

            snippet = " ".join(str(recalled_memories[0].get("text") or "").split())[:160]
            guarded_draft = guarded_draft.model_copy(
                update={
                    "evidence": [
                        EvidenceCitation(date=dates[0], summary=snippet, verified_in_memory=True)
                    ]
                }
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return FirewallVerdict(
        decision=guarded_draft.decision,
        risk_score=guarded_draft.risk_score,
        pattern=guarded_draft.pattern,
        coaching_style=coaching_style,
        recommended_max_size=guarded_draft.recommended_max_size,
        recommended_cooldown_minutes=guarded_draft.recommended_cooldown_minutes,
        message=guarded_draft.message,
        evidence=guarded_draft.evidence,
        recalled_memories=recalled_memories,
        reflection_summary=reflection_summary,
        memory_mode=memory_mode,
        model_used=model_used,
        latency_ms=latency_ms,
        guards_triggered=list(dict.fromkeys([*llm_guards, *safety_guards])),
        style_stats=style_stats,
        coaching_reason=coaching_reason,
    )
