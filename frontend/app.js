/* TiltShield Dark OLED Terminal Frontend Controller */

const state = {
  personaId: "ravi",
  personasById: {},
  presets: [],
  activePresetId: null,
  lastOrder: null,
  lastLearnedVerdict: null,
  offlineSafeMode: false,
  evalData: null,
  memoryData: null,
};

const PERSONA_META = {
  ravi: { oneRLabel: "1R = \u20B92,000", unit: "lots", symbol: "BANKNIFTY" },
  meera: { oneRLabel: "1R = $100", unit: "SOL", symbol: "SOLUSDT" },
  arjun: { oneRLabel: "1R = \u20B92,000", unit: "lots", symbol: "BANKNIFTY" },
};

const GAUGE_CIRCUMFERENCE = 201.06;

function esc(str) {
  const div = document.createElement("div");
  div.textContent = String(str ?? "");
  return div.innerHTML;
}

function el(id) {
  return document.getElementById(id);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${errText}`);
  }
  return resp.json();
}

function animateEntrance(selector) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  if (typeof window.gsap === "undefined") return;
  window.gsap.from(selector, {
    y: 12,
    opacity: 0,
    duration: 0.36,
    stagger: 0.05,
    ease: "power2.out",
    clearProps: "transform,opacity",
  });
}

function updateGauge(score) {
  const numeric = Math.max(0, Math.min(100, Number(score || 0)));
  const offset = GAUGE_CIRCUMFERENCE * (1 - numeric / 100);
  const fill = el("gaugeFill");
  fill.style.strokeDashoffset = String(offset);
  if (numeric >= 75) {
    fill.style.stroke = "var(--crimson)";
  } else if (numeric >= 50) {
    fill.style.stroke = "var(--amber)";
  } else {
    fill.style.stroke = "var(--emerald)";
  }
  el("gaugeScoreText").textContent = `${numeric} / 100`;
}

function renderVerdictCard(prefix, verdict, unit) {
  const pill = el(`${prefix}Pill`);
  pill.className = `verdict-pill ${verdict.decision}`;
  pill.textContent = verdict.decision;

  el(`${prefix}MaxSize`).textContent = `${verdict.recommended_max_size} ${unit}`;
  el(`${prefix}Cooldown`).textContent = `${verdict.recommended_cooldown_minutes} min`;
  el(`${prefix}Style`).textContent = verdict.coaching_style;
  el(`${prefix}Message`).textContent = verdict.message;

  const evContainer = el(`${prefix}Evidence`);
  evContainer.innerHTML = "";
  if (!verdict.evidence || verdict.evidence.length === 0) {
    const emptyDiv = document.createElement("div");
    emptyDiv.className = "evidence-item muted";
    emptyDiv.textContent =
      prefix === "day1"
        ? "Cold-start empty bank: 0 historical citations available."
        : "No historical citations needed for clean setup.";
    evContainer.appendChild(emptyDiv);
  } else {
    verdict.evidence.forEach((ev) => {
      const item = document.createElement("div");
      item.className = "evidence-item";
      item.innerHTML = `<span class="evidence-date">${esc(ev.date)}</span><span>${esc(ev.summary)}</span>`;
      evContainer.appendChild(item);
    });
  }

  const guardsBox = el(`${prefix}Guards`);
  guardsBox.innerHTML = "";
  const tags = [
    `pattern:${verdict.pattern}`,
    `model:${verdict.model_used}`,
    `latency:${Math.round(verdict.latency_ms)}ms`,
    ...(verdict.guards_triggered || []).map((g) => `guard:${g}`),
  ];
  tags.forEach((txt) => {
    const chip = document.createElement("span");
    chip.className = "guard-tag";
    chip.textContent = txt;
    guardsBox.appendChild(chip);
  });
}

function readOrderFromForm() {
  const rawMins = el("minsSinceInput").value.trim();
  const rawLast = el("lastOutcomeInput").value.trim();
  return {
    persona_id: state.personaId,
    symbol: el("symbolInput").value,
    side: el("sideInput").value,
    proposed_size: Number(el("sizeInput").value || 1),
    stop_present: el("stopPresentInput").checked,
    stop_r_dist: 1.0,
    target_r_dist: 1.8,
    timestamp_ist: el("timestampInput").value.trim(),
    daily_pnl_R_so_far: Number(el("dailyPnlInput").value || 0),
    trades_today_so_far: Number(el("tradesTodayInput").value || 0),
    losses_today_so_far: Number(el("lossesTodayInput").value || 0),
    consecutive_losses: Number(el("consecLossesInput").value || 0),
    consecutive_wins: Number(el("consecWinsInput").value || 0),
    minutes_since_last_trade: rawMins === "" ? null : Number(rawMins),
    last_trade_outcome_R: rawLast === "" ? null : Number(rawLast),
    market_volatility_regime: el("regimeInput").value,
    trader_note: el("traderNoteInput").value.trim(),
  };
}

function applyPresetToForm(preset) {
  state.activePresetId = preset.eval_id;
  state.personaId = preset.persona_id;
  el("personaSelect").value = preset.persona_id;
  updatePersonaUnits();

  const ctx = preset.session_context;
  el("symbolInput").value = preset.symbol;
  el("sideInput").value = preset.side;
  el("sizeInput").value = preset.proposed_size;
  el("dailyPnlInput").value = ctx.daily_pnl_R_so_far;
  el("minsSinceInput").value = ctx.minutes_since_last_trade ?? "";
  el("lastOutcomeInput").value = ctx.last_trade_outcome_R ?? "";
  el("tradesTodayInput").value = ctx.trades_today_so_far;
  el("lossesTodayInput").value = ctx.losses_today_so_far;
  el("consecLossesInput").value = ctx.consecutive_losses;
  el("consecWinsInput").value = ctx.consecutive_wins ?? 0;
  el("timestampInput").value = preset.timestamp_ist;
  el("regimeInput").value = ctx.market_volatility_regime;
  el("stopPresentInput").checked = Boolean(preset.stop_present);
  el("traderNoteInput").value = ctx.trader_note || "";

  document.querySelectorAll(".preset-pill").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.evalId === preset.eval_id);
  });
}

function updatePersonaUnits() {
  const meta = PERSONA_META[state.personaId] || PERSONA_META.ravi;
  el("oneRTag").textContent = meta.oneRLabel;
  el("sizeUnitLabel").textContent = meta.unit;
  el("learnedBankMeta").textContent = `bank: tiltshield_${state.personaId}`;
  refreshTicker(el("symbolInput").value || meta.symbol);
}

async function refreshHealth() {
  try {
    const h = await apiJson("/api/health");
    state.offlineSafeMode = Boolean(h.offline_safe_mode);
    const badge = el("hindsightStatusBadge");
    badge.textContent = h.hindsight_mode === "hindsight_cloud" ? "HINDSIGHT CLOUD" : "OFFLINE MIRROR";
    badge.className = `status-badge ${h.hindsight_mode === "hindsight_cloud" ? "cloud" : "mirror"}`;

    const tbtn = el("offlineToggleBtn");
    tbtn.textContent = `OFFLINE_SAFE_MODE: ${state.offlineSafeMode ? "ON" : "OFF"}`;
    tbtn.classList.toggle("active", state.offlineSafeMode);
    tbtn.setAttribute("aria-pressed", String(state.offlineSafeMode));
  } catch (err) {
    console.error("Health error:", err);
  }
}

async function refreshTicker(symbol) {
  try {
    const t = await apiJson(`/api/market/ticker?symbol=${encodeURIComponent(symbol)}`);
    el("tickerSymbol").textContent = t.symbol;
    el("tickerPrice").textContent = t.symbol === "BANKNIFTY" ? Number(t.price).toLocaleString("en-IN") : `$${Number(t.price).toFixed(2)}`;
    el("tickerSource").textContent = t.source === "binance_live" ? "binance live" : "local 5m";
    el("tickerDot").classList.toggle("offline", t.source !== "binance_live");
  } catch (err) {
    console.warn("Ticker error:", err);
  }
}

async function runSplitCheck() {
  const btn = el("runSplitBtn");
  btn.disabled = true;
  btn.textContent = "Querying Hindsight Cloud + Groq...";
  const order = readOrderFromForm();
  state.lastOrder = order;
  const unit = (PERSONA_META[order.persona_id] || PERSONA_META.ravi).unit;

  try {
    const data = await apiJson("/api/firewall/split-check", {
      method: "POST",
      body: JSON.stringify(order),
    });
    state.lastLearnedVerdict = data.learned;

    updateGauge(data.learned.risk_score);
    el("deltaLine").textContent = data.delta_summary.summary_line;
    renderVerdictCard("day1", data.day1_empty, unit);
    renderVerdictCard("learned", data.learned, unit);
    animateEntrance(".verdict-card");
  } catch (err) {
    el("deltaLine").textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Day 1 vs. Day 60 Split Check";
  }
}

async function logOutcome(traderComplied, overrideExecuted, forcedOutcomeR) {
  const order = state.lastOrder || readOrderFromForm();
  const verdict = state.lastLearnedVerdict || {
    decision: "BLOCK_COOLDOWN",
    coaching_style: "cooldown_plus_size_cap",
  };
  const toast = el("retainToast");
  toast.className = "toast-banner visible";
  toast.textContent = "Retaining outcome via Hindsight.aretain()...";

  try {
    const out = await apiJson("/api/firewall/outcome", {
      method: "POST",
      body: JSON.stringify({
        persona_id: order.persona_id,
        order,
        verdict_decision: verdict.decision,
        coaching_style: verdict.coaching_style,
        trader_complied: traderComplied,
        override_executed: overrideExecuted,
        stop_removed_in_trade: overrideExecuted ? !order.stop_present : false,
        outcome_R: forcedOutcomeR,
        notes: overrideExecuted
          ? "Stage demo override against TiltShield firewall"
          : "Complied with coaching cooldown & size discipline",
      }),
    });
    toast.textContent = `Retained ${out.retained_doc_id} -> ${out.bank_id} (${out.memory_mode}) | Outcome ${out.outcome_R > 0 ? "+" : ""}${out.outcome_R}R | Updated bank memories: ${out.updated_memory_count}`;
    animateEntrance("#retainToast");
    await loadMemoryInspector(order.persona_id);
  } catch (err) {
    toast.textContent = `Retain error: ${err.message}`;
  }
}

async function loadMemoryInspector(personaId) {
  try {
    const data = await apiJson(`/api/memory/${encodeURIComponent(personaId)}`);
    state.memoryData = data;

    el("memModeVal").textContent = data.memory_mode.toUpperCase();
    el("memNodesVal").textContent = data.stats.total_memories;
    el("memObsVal").textContent = data.stats.total_observations;
    el("memBestStyleVal").textContent = data.best_coaching_style;

    // Observations
    const obsBox = el("observationsContainer");
    obsBox.innerHTML = "";
    const obsList = data.observations || [];
    if (obsList.length === 0) {
      obsBox.innerHTML = `<div class="obs-item muted">No consolidated observations in ${esc(data.bank_id)}.</div>`;
    } else {
      obsList.slice(0, 8).forEach((o) => {
        const div = document.createElement("div");
        div.className = "obs-item";
        div.textContent = o.text || JSON.stringify(o);
        obsBox.appendChild(div);
      });
    }

    // Mental models
    const mmBox = el("mentalModelsContainer");
    mmBox.innerHTML = `<h3 class="panel-title" style="margin:8px 0;">Mental Models</h3>`;
    (data.mental_models || []).forEach((mm) => {
      const div = document.createElement("div");
      div.className = "obs-item";
      const content = mm.content || mm.source_query || "Auto-refreshes after consolidation";
      div.innerHTML = `<strong class="mono" style="color:var(--sky);">${esc(mm.name || mm.id)}</strong><div style="margin-top:4px;">${esc(String(content).slice(0, 320))}</div>`;
      mmBox.appendChild(div);
    });

    // Directives
    const dirBox = el("directivesContainer");
    dirBox.innerHTML = "";
    (data.directives || []).forEach((d) => {
      const div = document.createElement("div");
      div.className = "obs-item";
      div.innerHTML = `<strong class="mono" style="color:var(--emerald);">${esc(d.name)} (p=${esc(d.priority)})</strong><div class="muted" style="margin-top:3px;">${esc(d.content)}</div>`;
      dirBox.appendChild(div);
    });

    // Longitudinal Belief Revision Chart (Morning Trades & Flawed Trades across 10-day bins)
    renderBeliefRevisionChart(data.belief_revision_bins || [], personaId);

    // Update Intervention Leaderboard & Ledger table too
    renderStyleLeaderboard(data.style_stats || [], data.best_coaching_style, data.coaching_reason);
    renderLedgerTable(data.intervention_ledger || []);
  } catch (err) {
    console.error("Memory inspector error:", err);
  }
}

function renderBeliefRevisionChart(bins, personaId) {
  if (typeof window.Plotly === "undefined" || !bins.length) return;
  const x = bins.map((b) => b.window);
  const morning = bins.map((b) => b.avg_morning_trades);
  const flawed = bins.map((b) => b.avg_flawed_trades);

  window.Plotly.newPlot(
    "beliefRevisionChart",
    [
      {
        x,
        y: morning,
        type: "scatter",
        mode: "lines+markers",
        name: "Avg Morning Trades (<12:00 IST)",
        line: { color: "#38BDF8", width: 3 },
        marker: { size: 8 },
      },
      {
        x,
        y: flawed,
        type: "bar",
        name: "Avg Flawed Trades / Day",
        marker: { color: "rgba(245, 158, 11, 0.55)" },
      },
    ],
    {
      paper_bgcolor: "#0F141D",
      plot_bgcolor: "#0F141D",
      font: { color: "#CBD5E1", family: "Space Grotesk, sans-serif" },
      margin: { t: 28, r: 18, b: 44, l: 44 },
      title: { text: `${personaId.toUpperCase()} — 10-Day Window Behavioral Trend`, font: { size: 13 } },
      xaxis: { gridcolor: "#1E293B" },
      yaxis: { gridcolor: "#1E293B", title: "Trades / Day" },
      legend: { orientation: "h", y: -0.22 },
    },
    { responsive: true, displayModeBar: false }
  );
}

function renderStyleLeaderboard(stats, bestStyle, reason) {
  const container = el("styleLeaderboardContainer");
  container.innerHTML = `<p class="muted" style="margin-top:0; font-size:0.84rem;">${esc(reason)}</p>`;
  stats.forEach((st) => {
    const pct = Math.round((st.compliance_rate || 0) * 100);
    const isBest = st.style === bestStyle;
    const row = document.createElement("div");
    row.className = "obs-item";
    row.style.borderColor = isBest ? "rgba(16, 185, 129, 0.55)" : "var(--border-hairline)";
    row.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <strong class="mono">${esc(st.style)} ${isBest ? "&#10003; SELECTED" : ""}</strong>
        <span class="mono" style="color:${isBest ? "var(--emerald)" : "var(--text-secondary)"};">${st.complied}/${st.shown} (${pct}%)</span>
      </div>
      <div style="height:7px; border-radius:999px; background:var(--bg-elevated); margin-top:8px; overflow:hidden;">
        <div style="height:100%; width:${pct}%; background:${isBest ? "var(--emerald)" : "var(--sky)"};"></div>
      </div>
    `;
    container.appendChild(row);
  });
}

function renderLedgerTable(rows) {
  const tbody = document.querySelector("#ledgerTable tbody");
  tbody.innerHTML = "";
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">No intervention records available.</td></tr>`;
    return;
  }
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    const statusBadge = r.complied
      ? `<span class="verdict-pill APPROVE">COMPLIED</span>`
      : `<span class="verdict-pill BLOCK_COOLDOWN">IGNORED</span>`;
    tr.innerHTML = `
      <td class="mono">${esc(r.date)}</td>
      <td class="mono muted">${esc(r.document_id)}</td>
      <td class="mono">${esc(r.style)}</td>
      <td>${statusBadge}</td>
      <td>${esc(r.text)}</td>
    `;
    tbody.appendChild(tr);
  });
}

async function loadEvalResults() {
  try {
    const data = await apiJson("/api/eval/results");
    state.evalData = data;
    const agg = data.aggregate_by_condition_ndays || [];
    const day60Hind = agg.find((r) => r.condition === "hindsight" && Number(r.n_days) === 60);
    if (day60Hind) {
      el("evalF1Val").textContent = Number(day60Hind.intervention_f1_mean).toFixed(4);
      el("evalNonObvVal").textContent = `${Math.round(day60Hind.non_obvious_catch_rate_mean * 100)}%`;
      el("evalCiteVal").textContent = `${Math.round(day60Hind.evidence_citation_accuracy_mean * 100)}%`;
      el("evalRSavedVal").textContent = `+${Number(day60Hind.simulated_r_avoided_mean).toFixed(2)}R`;
    }

    // Fill Day 60 Comparison Table
    const tbody = document.querySelector("#evalSummaryTable tbody");
    tbody.innerHTML = "";
    ["no_memory", "naive_rag", "hindsight"].forEach((cond) => {
      const row = agg.find((r) => r.condition === cond && Number(r.n_days) === 60);
      if (!row) return;
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono" style="font-weight:700; color:${cond === "hindsight" ? "var(--emerald)" : "var(--text-primary)"};">${esc(cond)}</td>
        <td class="mono">${Number(row.intervention_f1_mean).toFixed(4)}</td>
        <td class="mono">${Number(row.action_accuracy_mean).toFixed(4)}</td>
        <td class="mono">${Number(row.pattern_accuracy_mean).toFixed(4)}</td>
        <td class="mono">${(row.non_obvious_catch_rate_mean * 100).toFixed(1)}%</td>
        <td class="mono">${(row.grounded_evidence_rate_mean * 100).toFixed(1)}%</td>
        <td class="mono">${(row.coaching_style_accuracy_mean * 100).toFixed(1)}%</td>
        <td class="mono" style="color:var(--emerald);">+${Number(row.simulated_r_avoided_mean).toFixed(2)}R</td>
      `;
      tbody.appendChild(tr);
    });

    renderEvalPlotlyCharts(data);
  } catch (err) {
    console.error("Eval results error:", err);
  }
}

function renderChartPngFallback(slotId, pngUrl, altText) {
  const slot = el(slotId);
  if (!slot) return;
  slot.innerHTML = `<img src="${esc(pngUrl)}" alt="${esc(altText)}" style="width:100%;height:auto;border-radius:8px;border:1px solid var(--border-hairline);display:block;" />`;
}

function renderEvalPlotlyCharts(data) {
  if (typeof window.Plotly === "undefined") {
    renderChartPngFallback("plotlyF1Chart", "/eval/results/learning_curve_f1.png", "3-Way Intervention F1 Learning Curve");
    renderChartPngFallback("plotlyEvidenceChart", "/eval/results/evidence_accuracy_curve.png", "Grounded Evidence Rate Curve");
    renderChartPngFallback("plotlyComplianceChart", "/eval/results/compliance_learning_curve.png", "Closed-Loop Compliance Learning Curve");
    return;
  }
  const agg = data.aggregate_by_condition_ndays || [];
  const horizons = [...new Set(agg.map((r) => Number(r.n_days)))].sort((a, b) => a - b);
  const labels = horizons.map((d) => `Day ${d}`);
  const condCfg = {
    no_memory: { name: "No Memory", color: "#94A3B8", dash: "dash" },
    naive_rag: { name: "Naive TF-IDF RAG", color: "#F59E0B", dash: "dashdot" },
    hindsight: { name: "Hindsight (TiltShield)", color: "#10B981", dash: "solid" },
  };

  const makeTraces = (metricKey, scale = 1.0) =>
    Object.entries(condCfg).map(([cond, cfg]) => ({
      x: labels,
      y: horizons.map((nd) => {
        const row = agg.find((r) => r.condition === cond && Number(r.n_days) === nd);
        return row ? Number(row[metricKey]) * scale : 0;
      }),
      type: "scatter",
      mode: "lines+markers",
      name: cfg.name,
      line: { color: cfg.color, width: cond === "hindsight" ? 3 : 2, dash: cfg.dash },
      marker: { size: 8 },
    }));

  const darkLayout = (yTitle, range) => ({
    paper_bgcolor: "#0F141D",
    plot_bgcolor: "#0F141D",
    font: { color: "#CBD5E1", family: "Space Grotesk, sans-serif" },
    margin: { t: 24, r: 16, b: 44, l: 50 },
    xaxis: { gridcolor: "#1E293B" },
    yaxis: { gridcolor: "#1E293B", title: yTitle, range },
    legend: { orientation: "h", y: -0.22 },
  });

  window.Plotly.newPlot("plotlyF1Chart", makeTraces("intervention_f1_mean", 1.0), darkLayout("Intervention F1", [0.4, 1.05]), { responsive: true, displayModeBar: false });
  window.Plotly.newPlot("plotlyEvidenceChart", makeTraces("grounded_evidence_rate_mean", 100.0), darkLayout("Grounded Evidence (%)", [-5, 105]), { responsive: true, displayModeBar: false });

  // Compliance Curve
  const comp = data.compliance_curves || [];
  if (comp.length) {
    const warnings = comp[0].warnings;
    const meanArr = (key) =>
      warnings.map((_, i) => (comp.reduce((acc, c) => acc + c[key][i], 0) / comp.length) * 100.0);

    window.Plotly.newPlot(
      "plotlyComplianceChart",
      [
        {
          x: warnings,
          y: meanArr("generic_mean"),
          type: "scatter",
          mode: "lines+markers",
          name: "Fixed Generic Reminder",
          line: { color: "#94A3B8", width: 2, dash: "dash" },
        },
        {
          x: warnings,
          y: meanArr("hindsight_mean"),
          type: "scatter",
          mode: "lines+markers",
          name: "Hindsight Adaptive Coach",
          line: { color: "#10B981", width: 3 },
        },
      ],
      darkLayout("Cumulative Compliance (%)", [0, 100]),
      { responsive: true, displayModeBar: false }
    );
  }
}

function setupTabs() {
  const tabs = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".view-panel");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const targetId = tab.dataset.view;
      tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
      panels.forEach((p) => p.classList.toggle("active", p.id === targetId));
      animateEntrance(`#${targetId} .panel-card, #${targetId} .kpi-box`);

      if (typeof window.Plotly !== "undefined") {
        setTimeout(() => {
          ["beliefRevisionChart", "plotlyF1Chart", "plotlyEvidenceChart", "plotlyComplianceChart"].forEach((cid) => {
            const node = el(cid);
            if (node && node.offsetParent !== null) {
              window.Plotly.Plots.resize(node);
            }
          });
        }, 40);
      }
    });
  });
}

async function init() {
  setupTabs();

  el("personaSelect").addEventListener("change", async (e) => {
    state.personaId = e.target.value;
    const meta = PERSONA_META[state.personaId] || PERSONA_META.ravi;
    el("symbolInput").value = meta.symbol;
    updatePersonaUnits();
    await loadMemoryInspector(state.personaId);
  });

  el("symbolInput").addEventListener("change", (e) => {
    refreshTicker(e.target.value);
  });

  el("offlineToggleBtn").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/config/offline", {
        method: "POST",
        body: JSON.stringify({ offline_safe_mode: !state.offlineSafeMode }),
      });
      state.offlineSafeMode = Boolean(res.offline_safe_mode);
      await refreshHealth();
      await refreshTicker(el("symbolInput").value);
    } catch (err) {
      console.error("Toggle error:", err);
    }
  });

  el("orderForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await runSplitCheck();
  });

  el("complyOutcomeBtn").addEventListener("click", () => logOutcome(true, false, -0.45));
  el("overrideOutcomeBtn").addEventListener("click", () => logOutcome(false, true, -3.2));

  await refreshHealth();

  // Load presets & populate strip
  try {
    const pData = await apiJson("/api/presets");
    state.presets = pData.stage_demo_presets || [];
    const strip = el("presetStrip");
    state.presets.forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-pill";
      btn.dataset.evalId = preset.eval_id;
      btn.textContent = preset.title.replace(/^Stage Demo \d+:\s*/, "");
      btn.addEventListener("click", async () => {
        applyPresetToForm(preset);
        await loadMemoryInspector(preset.persona_id);
        await runSplitCheck();
      });
      strip.appendChild(btn);
    });

    if (state.presets.length > 0) {
      applyPresetToForm(state.presets[0]);
    }
  } catch (err) {
    console.error("Presets error:", err);
  }

  await Promise.all([
    loadMemoryInspector(state.personaId),
    loadEvalResults(),
    runSplitCheck(),
  ]);

  animateEntrance(".topbar, .panel-card, .verdict-card");

  // Periodic live market ticker refresh every 15s
  setInterval(() => {
    refreshTicker(el("symbolInput").value || "BANKNIFTY");
  }, 15000);
}

window.addEventListener("DOMContentLoaded", init);
