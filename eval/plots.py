"""High-DPI Dark OLED charts generated from 3-way TiltShield evaluation results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.generate_data import GENERATED_DIR

BG_VOID = "#080B10"
BG_PANEL = "#0F141D"
BORDER_HEX = "#1E293B"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"

CONDITION_STYLES = {
    "no_memory": {"label": "A: No Memory (Stateless)", "color": "#94A3B8", "ls": "--", "marker": "o"},
    "naive_rag": {"label": "B: Naive TF-IDF RAG", "color": "#F59E0B", "ls": "-.", "marker": "s"},
    "hindsight": {"label": "C: Hindsight Memory (TiltShield)", "color": "#10B981", "ls": "-", "marker": "D"},
}


def _apply_oled_style(ax: Any) -> None:
    ax.set_facecolor(BG_PANEL)
    for spine in ax.spines.values():
        spine.set_color(BORDER_HEX)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    ax.grid(True, color=BORDER_HEX, linestyle=":", linewidth=0.8, alpha=0.85)


def _aggregate_curve_by_ndays(
    aggregate_rows: list[dict[str, Any]],
    metric_key: str,
    n_days_order: list[int],
) -> dict[str, tuple[list[float], list[float]]]:
    by_cond: dict[str, tuple[list[float], list[float]]] = {}
    for cond in ("no_memory", "naive_rag", "hindsight"):
        means: list[float] = []
        stds: list[float] = []
        for nd in n_days_order:
            row = next(
                (r for r in aggregate_rows if r["condition"] == cond and int(r["n_days"]) == nd),
                None,
            )
            means.append(float(row.get(f"{metric_key}_mean", row.get(metric_key, 0.0))) if row else 0.0)
            stds.append(float(row.get(f"{metric_key}_std", 0.0)) if row else 0.0)
        by_cond[cond] = (means, stds)
    return by_cond


def generate_all_charts(
    eval_payload: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Render `learning_curve_f1.png`, `evidence_accuracy_curve.png`, and `compliance_learning_curve.png`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    agg_rows: list[dict[str, Any]] = eval_payload["aggregate_by_condition_ndays"]
    n_days_order = sorted({int(r["n_days"]) for r in agg_rows})
    x_pos = np.arange(len(n_days_order))
    x_labels = [f"Day {d}" for d in n_days_order]

    saved: dict[str, Path] = {}

    # 1. Learning Curve: Intervention F1 across 0 -> 5 -> 20 -> 60 days
    fig, ax = plt.subplots(figsize=(8.6, 5.0), facecolor=BG_VOID)
    _apply_oled_style(ax)
    f1_curves = _aggregate_curve_by_ndays(agg_rows, "intervention_f1", n_days_order)
    for cond, (means, stds) in f1_curves.items():
        st = CONDITION_STYLES[cond]
        m_arr = np.asarray(means)
        s_arr = np.asarray(stds)
        ax.plot(
            x_pos,
            m_arr,
            label=st["label"],
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=2.6 if cond == "hindsight" else 1.9,
            markersize=7,
            zorder=4 if cond == "hindsight" else 3,
        )
        if np.any(s_arr > 0):
            ax.fill_between(
                x_pos,
                np.clip(m_arr - s_arr, 0.0, 1.05),
                np.clip(m_arr + s_arr, 0.0, 1.05),
                color=st["color"],
                alpha=0.14,
            )
        for xi, yi in zip(x_pos, m_arr):
            if xi == 0 and cond == "naive_rag":
                continue
            offset = 0.032 if cond == "hindsight" else (-0.052 if cond == "no_memory" else 0.025)
            ax.text(
                xi,
                min(1.03, max(0.03, yi + offset)),
                f"{yi:.2f}",
                color=st["color"],
                fontsize=8.5,
                fontweight="bold" if cond == "hindsight" else "normal",
                ha="center",
            )

    mode_label = "Live Hindsight Cloud + Groq LLM" if eval_payload.get("mode") == "live_hindsight_groq" else "Offline Check"
    ax.set_xticks(x_pos, x_labels)
    ax.set_ylim(0.35, 1.09)
    ax.set_ylabel("Intervention F1 (Held-Out Days 61-75)", color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_xlabel("Seeded Trader History Horizon", color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_title(
        f"TiltShield 3-Way Learning Curve ({mode_label})",
        color=TEXT_PRIMARY,
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(facecolor=BG_PANEL, edgecolor=BORDER_HEX, labelcolor=TEXT_PRIMARY, loc="lower right")
    fig.tight_layout()
    f1_path = output_dir / "learning_curve_f1.png"
    fig.savefig(f1_path, dpi=220, facecolor=BG_VOID)
    plt.close(fig)
    saved["learning_curve_f1"] = f1_path

    # 2. Evidence Accuracy Curve: Grounded Historical Evidence Rate + Citation Precision
    fig, ax = plt.subplots(figsize=(8.6, 5.0), facecolor=BG_VOID)
    _apply_oled_style(ax)
    ev_curves = _aggregate_curve_by_ndays(agg_rows, "grounded_evidence_rate", n_days_order)
    for cond, (means, stds) in ev_curves.items():
        st = CONDITION_STYLES[cond]
        m_arr = np.asarray(means) * 100.0
        s_arr = np.asarray(stds) * 100.0
        ax.plot(
            x_pos,
            m_arr,
            label=st["label"],
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=2.6 if cond == "hindsight" else 1.9,
            markersize=7,
            zorder=4 if cond == "hindsight" else 3,
        )
        if np.any(s_arr > 0):
            ax.fill_between(
                x_pos,
                np.clip(m_arr - s_arr, 0.0, 105.0),
                np.clip(m_arr + s_arr, 0.0, 105.0),
                color=st["color"],
                alpha=0.14,
            )
        for xi, yi in zip(x_pos, m_arr):
            if xi == 0 and cond != "hindsight":
                continue
            if cond == "no_memory" and xi > 0:
                continue
            offset = 4.2 if cond == "hindsight" else (-7.2 if cond == "naive_rag" else -6.5)
            ax.text(
                xi,
                min(104.0, max(-3.0, yi + offset)),
                f"{yi:.0f}%",
                color=st["color"],
                fontsize=8.5,
                fontweight="bold" if cond == "hindsight" else "normal",
                ha="center",
            )

    ax.set_xticks(x_pos, x_labels)
    ax.set_ylim(-5, 114)
    ax.set_ylabel("Grounded Historical Evidence Rate (%)", color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_xlabel("Seeded Trader History Horizon", color=TEXT_PRIMARY, fontsize=10.5)
    ax.set_title(
        f"Evidence Grounding ({mode_label} | Citation Guard = 100%)",
        color=TEXT_PRIMARY,
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(facecolor=BG_PANEL, edgecolor=BORDER_HEX, labelcolor=TEXT_PRIMARY, loc="center right")
    fig.tight_layout()
    ev_path = output_dir / "evidence_accuracy_curve.png"
    fig.savefig(ev_path, dpi=220, facecolor=BG_VOID)
    plt.close(fig)
    saved["evidence_accuracy_curve"] = ev_path

    # 3. Closed-Loop Coaching Compliance Learning Curve + Style Breakdown
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.0), facecolor=BG_VOID)
    _apply_oled_style(ax_l)
    _apply_oled_style(ax_r)

    comp_curves: list[dict[str, Any]] = eval_payload["compliance_curves"]
    warnings = np.asarray(comp_curves[0]["warnings"])
    gen_mean = np.mean([c["generic_mean"] for c in comp_curves], axis=0) * 100.0
    adp_mean = np.mean([c["hindsight_mean"] for c in comp_curves], axis=0) * 100.0

    ax_l.axvspan(1, 6.5, color="#38BDF8", alpha=0.08, label="Explore Phase (Warnings 1-6)")
    ax_l.axvspan(6.5, len(warnings), color="#10B981", alpha=0.06, label="Exploit Phase (Warnings 7-20)")
    ax_l.plot(
        warnings,
        gen_mean,
        color="#94A3B8",
        linestyle="--",
        marker="o",
        markersize=4,
        linewidth=2.0,
        label="Fixed Generic Reminder",
    )
    ax_l.plot(
        warnings,
        adp_mean,
        color="#10B981",
        linestyle="-",
        marker="D",
        markersize=4.5,
        linewidth=2.6,
        label="Hindsight Adaptive Coach",
    )
    ax_l.text(20, adp_mean[-1] + 3.0, f"{adp_mean[-1]:.1f}%", color="#10B981", fontsize=9, fontweight="bold", ha="right")
    ax_l.text(20, gen_mean[-1] + 3.0, f"{gen_mean[-1]:.1f}%", color="#94A3B8", fontsize=9, ha="right")
    ax_l.set_xticks([1, 5, 10, 15, 20])
    ax_l.set_ylim(0, 100)
    ax_l.set_xlabel("Sequential Coaching Warning #", color=TEXT_PRIMARY, fontsize=10)
    ax_l.set_ylabel("Cumulative Trader Compliance Rate (%)", color=TEXT_PRIMARY, fontsize=10)
    ax_l.set_title("Closed-Loop Style Learning (Mean Across 3 Traders x 3 Seeds)", color=TEXT_PRIMARY, fontsize=11, fontweight="bold")
    ax_l.legend(facecolor=BG_PANEL, edgecolor=BORDER_HEX, labelcolor=TEXT_PRIMARY, fontsize=8.3, loc="lower right")

    # Right subplot: 60-day Empirical Style Compliance Rates from generated histories
    persona_ids = ["ravi", "meera", "arjun"]
    persona_labels = ["Ravi\n(BANKNIFTY)", "Meera\n(SOLUSDT)", "Arjun\n(BANKNIFTY)"]
    style_colors = {
        "generic_reminder": ("Generic Reminder", "#64748B"),
        "own_history_cited": ("Own History Cited", "#38BDF8"),
        "cooldown_plus_size_cap": ("Cooldown + Size Cap", "#10B981"),
    }
    x_bars = np.arange(len(persona_ids))
    width = 0.25

    rates_by_persona: dict[str, dict[str, float]] = eval_payload.get("history_style_rates", {})
    if not rates_by_persona:
        for pid in persona_ids:
            hist = json.loads((GENERATED_DIR / f"{pid}_history_60d.json").read_text(encoding="utf-8"))
            st_map = hist["summary_stats"]["intervention_style_stats"]
            rates_by_persona[pid] = {
                s: (st_map[s]["complied"] / st_map[s]["shown"] * 100.0 if st_map[s]["shown"] else 0.0)
                for s in style_colors
            }

    for idx_s, (style_key, (lbl, col)) in enumerate(style_colors.items()):
        vals = [rates_by_persona[pid].get(style_key, 0.0) for pid in persona_ids]
        bars = ax_r.bar(x_bars + (idx_s - 1) * width, vals, width=width, color=col, label=lbl, edgecolor=BG_VOID)
        for b in bars:
            h = b.get_height()
            ax_r.text(
                b.get_x() + b.get_width() / 2.0,
                h + 2.0,
                f"{h:.0f}%",
                color=TEXT_PRIMARY,
                fontsize=8,
                ha="center",
            )

    ax_r.set_xticks(x_bars, persona_labels)
    ax_r.set_ylim(0, 115)
    ax_r.set_ylabel("Observed 60d Compliance Rate (%)", color=TEXT_PRIMARY, fontsize=10)
    ax_r.set_title("Learned Per-Trader Coaching Style Effectiveness", color=TEXT_PRIMARY, fontsize=11, fontweight="bold")
    ax_r.legend(facecolor=BG_PANEL, edgecolor=BORDER_HEX, labelcolor=TEXT_PRIMARY, fontsize=8.3, loc="upper left")

    fig.tight_layout()
    comp_path = output_dir / "compliance_learning_curve.png"
    fig.savefig(comp_path, dpi=220, facecolor=BG_VOID)
    plt.close(fig)
    saved["compliance_learning_curve"] = comp_path

    return saved
