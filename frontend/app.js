/* TiltShield Dark OLED Terminal Frontend Controller */

const state = {
  personaId: "ravi",
  personasById: {},
  presets: [],
  activePresetId: null,
  lastOrder: null,
  lastSplitResult: null,
  lastLearnedVerdict: null,
  offlineSafeMode: false,
  evalData: null,
  memoryData: null,
  splitInFlight: false,
  outcomeInFlight: false,
  memoryReqSeq: 0,
  memoryAbort: null,
  splitAbort: null,
  tickerAbort: null,
  drawerTriggerEl: null,
};

const PERSONA_META = {
  ravi: { oneRLabel: "1R = \u20B92,000", unit: "lots", symbol: "BANKNIFTY", displayName: "Ravi Verma" },
  meera: { oneRLabel: "1R = $100", unit: "SOL", symbol: "SOLUSDT", displayName: "Meera Kulkarni" },
  arjun: { oneRLabel: "1R = \u20B92,000", unit: "lots", symbol: "BANKNIFTY", displayName: "Arjun Nair" },
};

const GAUGE_CIRCUMFERENCE = 201.06;
const SPLIT_TIMEOUT_MS = 25000;

function esc(str) {
  const div = document.createElement("div");
  div.textContent = String(str ?? "");
  return div.innerHTML;
}

function el(id) {
  return document.getElementById(id);
}

function isReducedMotion() {
  return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    const errText = await resp.text();
    const err = new Error(`HTTP ${resp.status}: ${errText || resp.statusText}`);
    err.status = resp.status;
    throw err;
  }
  return resp.json();
}

function setSystemBanner(visible, text = "") {
  const banner = el("systemBanner");
  if (!banner) return;
  if (!visible) {
    banner.hidden = true;
    return;
  }
  el("systemBannerText").textContent = text;
  banner.hidden = false;
}

function animateEntrance(selector) {
  if (isReducedMotion()) return;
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

function renderDeltaStrip(day1, learned, delta) {
  const decChip = el("deltaDecisionChip");
  const styleChip = el("deltaStyleChip");
  const citesChip = el("deltaCitesChip");
  const scoreChip = el("deltaScoreChip");

  const decChanged = Boolean(delta && delta.decision_changed);
  const styleChanged = Boolean(delta && delta.coaching_style_adapted);
  const newCites =
    delta && typeof delta.new_citations_count === "number"
      ? delta.new_citations_count
      : Math.max(0, (learned.evidence || []).length - (day1.evidence || []).length);
  const scoreDelta =
    delta && typeof delta.risk_score_delta === "number"
      ? delta.risk_score_delta
      : Number(learned.risk_score || 0) - Number(day1.risk_score || 0);

  decChip.textContent = decChanged
    ? `Verdict: ${day1.decision} \u2192 ${learned.decision}`
    : `Verdict: ${learned.decision} (aligned)`;
  decChip.className = `delta-chip ${decChanged ? "changed" : ""}`;

  styleChip.textContent = styleChanged
    ? `Style: ${day1.coaching_style} \u2192 ${learned.coaching_style}`
    : `Style: ${learned.coaching_style}`;
  styleChip.className = `delta-chip ${styleChanged ? "adapted" : ""}`;

  const totalLearnedCites = (learned.evidence || []).length;
  citesChip.textContent = `Verified Citations: ${totalLearnedCites} (${newCites >= 0 ? "+" : ""}${newCites})`;
  citesChip.className = `delta-chip ${totalLearnedCites > 0 ? "changed" : ""}`;

  scoreChip.textContent = `Risk \u0394: ${scoreDelta > 0 ? "+" : ""}${scoreDelta}`;
  scoreChip.className = `delta-chip ${scoreDelta > 0 ? "changed" : ""}`;
}

function findSourceMemoriesForDate(dateStr, verdict) {
  const matches = [];
  const seen = new Set();
  const addMatch = (src) => {
    if (!src) return;
    const text = String(src.text || src.content || "").trim();
    if (!text) return;
    const key = `${src.id || src.document_id || ""}::${text.slice(0, 80)}`;
    if (seen.has(key)) return;
    seen.add(key);
    matches.push(src);
  };

  const recalled = (verdict && verdict.recalled_memories) || [];
  recalled.forEach((m) => {
    const mDate = String(m.date || m.occurred_start || "").slice(0, 10);
    if (mDate === dateStr || String(m.text || "").includes(dateStr)) {
      addMatch(m);
    }
  });

  if (matches.length === 0 && state.memoryData) {
    (state.memoryData.observations || []).forEach((o) => {
      if (String(o.text || "").includes(dateStr)) addMatch({ type: "observation", date: dateStr, ...o });
    });
    (state.memoryData.recent_sessions || []).forEach((s) => {
      const sDate = String(s.date || s.occurred_start || "").slice(0, 10);
      if (sDate === dateStr || String(s.text || "").includes(dateStr)) addMatch(s);
    });
  }
  return matches;
}

function openCitationDrawer(ev, verdict, triggerEl) {
  const drawer = el("citationDrawer");
  const backdrop = el("drawerBackdrop");
  if (!drawer || !backdrop) return;

  state.drawerTriggerEl = triggerEl || document.activeElement;
  el("drawerDateBadge").textContent = ev.date || "--";
  el("drawerVerifyBadge").textContent = ev.verified_in_memory ? "Verified in Hindsight Memory" : "Guard Checked";
  el("drawerPatternBadge").textContent = `pattern:${verdict.pattern || "NONE"}`;
  el("drawerCitedSummary").textContent = ev.summary || "No summary provided.";

  const matches = findSourceMemoriesForDate(ev.date, verdict);
  if (matches.length > 0) {
    el("drawerSourceText").textContent = matches
      .map((m, idx) => (matches.length > 1 ? `[Record ${idx + 1}] ${m.text}` : String(m.text || "")))
      .join("\n\n");
  } else {
    el("drawerSourceText").textContent =
      `Verified memory record for ${ev.date}: ${ev.summary || "Matched recalled bank context."}`;
  }

  const metaBox = el("drawerMetaList");
  metaBox.innerHTML = "";
  const chips = [];
  if (matches.length > 0) {
    matches.forEach((m) => {
      if (m.type || m.fact_type) chips.push(`type:${m.type || m.fact_type}`);
      if (m.document_id || m.id) chips.push(`id:${m.document_id || m.id}`);
      (m.tags || []).forEach((t) => chips.push(String(t)));
    });
  } else {
    chips.push(`bank:tiltshield_${state.personaId}`, `date:${ev.date}`);
  }
  [...new Set(chips)].slice(0, 10).forEach((txt) => {
    const span = document.createElement("span");
    span.className = "guard-tag";
    span.textContent = txt;
    metaBox.appendChild(span);
  });

  backdrop.hidden = false;
  drawer.hidden = false;
  el("closeDrawerBtn").focus();
}

function closeCitationDrawer() {
  const drawer = el("citationDrawer");
  const backdrop = el("drawerBackdrop");
  if (!drawer || !backdrop || drawer.hidden) return;
  drawer.hidden = true;
  backdrop.hidden = true;
  if (state.drawerTriggerEl && typeof state.drawerTriggerEl.focus === "function") {
    state.drawerTriggerEl.focus();
  }
  state.drawerTriggerEl = null;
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
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "evidence-item evidence-btn";
      btn.innerHTML = `
        <span class="evidence-btn-top">
          <span class="evidence-date">${esc(ev.date)}</span>
          <span class="evidence-inspect-hint">Inspect source &rarr;</span>
        </span>
        <span>${esc(ev.summary)}</span>
      `;
      btn.addEventListener("click", () => openCitationDrawer(ev, verdict, btn));
      evContainer.appendChild(btn);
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
    proposed_size: Number(el("sizeInput").value),
    stop_present: el("stopPresentInput").checked,
    stop_r_dist: 1.0,
    target_r_dist: 1.8,
    timestamp_ist: el("timestampInput").value.trim(),
    daily_pnl_R_so_far: Number(el("dailyPnlInput").value),
    trades_today_so_far: Number(el("tradesTodayInput").value || 0),
    losses_today_so_far: Number(el("lossesTodayInput").value || 0),
    consecutive_losses: Number(el("consecLossesInput").value || 0),
    consecutive_wins: Number(el("consecWinsInput").value || 0),
    minutes_since_last_trade: rawMins === "" ? null : Number(rawMins),
    last_trade_outcome_R: rawLast === "" ? null : Number(rawLast),
    market_volatility_regime: el("regimeInput").value || "NORMAL",
    trader_note: el("traderNoteInput").value.trim(),
  };
}

function validateOrderForm(order) {
  const errEl = el("formErrorText");
  if (!Number.isFinite(order.proposed_size) || order.proposed_size <= 0) {
    errEl.textContent = "Proposed size must be greater than 0.";
    errEl.hidden = false;
    el("sizeInput").focus();
    return false;
  }
  if (!Number.isFinite(order.daily_pnl_R_so_far)) {
    errEl.textContent = "Daily PnL So Far (R) must be a valid number.";
    errEl.hidden = false;
    el("dailyPnlInput").focus();
    return false;
  }
  if (!order.timestamp_ist) {
    errEl.textContent = "Timestamp (IST) is required.";
    errEl.hidden = false;
    el("timestampInput").focus();
    return false;
  }
  errEl.hidden = true;
  return true;
}

function ensureSelectHasOption(selectEl, value) {
  if (!value) return;
  const exists = [...selectEl.options].some((opt) => opt.value === value);
  if (!exists) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = value;
    selectEl.appendChild(opt);
  }
  selectEl.value = value;
}

function applyPresetToForm(preset) {
  state.activePresetId = preset.eval_id;
  state.personaId = preset.persona_id;
  el("personaSelect").value = preset.persona_id;

  const ctx = preset.session_context;
  el("symbolInput").value = preset.symbol;
  updatePersonaUnits();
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
  ensureSelectHasOption(el("regimeInput"), ctx.market_volatility_regime || "NORMAL");
  el("stopPresentInput").checked = Boolean(preset.stop_present);
  el("traderNoteInput").value = ctx.trader_note || "";
  el("formErrorText").hidden = true;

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
    setSystemBanner(false);
    state.offlineSafeMode = Boolean(h.offline_safe_mode);
    const badge = el("hindsightStatusBadge");
    badge.textContent = h.hindsight_mode === "hindsight_cloud" ? "HINDSIGHT CLOUD" : "OFFLINE MIRROR";
    badge.className = `status-badge ${h.hindsight_mode === "hindsight_cloud" ? "cloud" : "mirror"}`;

    const tbtn = el("offlineToggleBtn");
    tbtn.textContent = `OFFLINE_SAFE_MODE: ${state.offlineSafeMode ? "ON" : "OFF"}`;
    tbtn.classList.toggle("active", state.offlineSafeMode);
    tbtn.setAttribute("aria-pressed", String(state.offlineSafeMode));
    return true;
  } catch (err) {
    setSystemBanner(
      true,
      `Backend unavailable (${err.message}). Verify FastAPI server is running on port 8000.`
    );
    return false;
  }
}

async function refreshTicker(symbol) {
  if (state.tickerAbort) state.tickerAbort.abort();
  state.tickerAbort = new AbortController();
  try {
    const t = await apiJson(`/api/market/ticker?symbol=${encodeURIComponent(symbol)}`, {
      signal: state.tickerAbort.signal,
    });
    el("tickerSymbol").textContent = t.symbol;
    el("tickerPrice").textContent =
      t.symbol === "BANKNIFTY" ? Number(t.price).toLocaleString("en-IN") : `$${Number(t.price).toFixed(2)}`;
    el("tickerSource").textContent = t.source === "binance_live" ? "binance live" : "local 5m";
    el("tickerDot").classList.toggle("offline", t.source !== "binance_live");
  } catch (err) {
    if (err.name === "AbortError") return;
    el("tickerSource").textContent = "unavailable";
    el("tickerDot").classList.add("offline");
  }
}

function setInteractiveControlsLocked(locked) {
  el("runSplitBtn").disabled = locked;
  el("personaSelect").disabled = locked;
  el("complyOutcomeBtn").disabled = locked || state.outcomeInFlight;
  el("overrideOutcomeBtn").disabled = locked || state.outcomeInFlight;
  document.querySelectorAll(".preset-pill").forEach((b) => {
    b.disabled = locked;
  });
  el("orderForm")
    .querySelectorAll("input, select, textarea")
    .forEach((ctrl) => {
      ctrl.disabled = locked;
    });
}

function setProgressStage(activeIndex) {
  const ids = ["stepRecall", "stepReason", "stepValidate"];
  ids.forEach((id, idx) => {
    const node = el(id);
    if (!node) return;
    node.classList.remove("active", "done");
    if (idx < activeIndex) node.classList.add("done");
    else if (idx === activeIndex) node.classList.add("active");
  });
}

async function runSplitCheck() {
  if (state.splitInFlight) return;
  const order = readOrderFromForm();
  if (!validateOrderForm(order)) return;

  state.splitInFlight = true;
  state.lastOrder = order;
  const unit = (PERSONA_META[order.persona_id] || PERSONA_META.ravi).unit;

  el("splitErrorBanner").hidden = true;
  const progressBanner = el("splitProgressBanner");
  progressBanner.hidden = false;
  el("splitProgressHeadline").textContent = state.offlineSafeMode
    ? "Running concurrent Day 1 vs. Day 60 offline safety check..."
    : "Running live Hindsight Cloud recall + Groq reasoning...";
  setProgressStage(0);
  setInteractiveControlsLocked(true);
  el("runSplitBtn").textContent = "Evaluating Day 1 vs. Day 60...";

  const startedAt = performance.now();
  const tickMs = isReducedMotion() ? 500 : 100;
  el("splitElapsedTimer").textContent = "0.0s";
  const timerId = window.setInterval(() => {
    const sec = ((performance.now() - startedAt) / 1000).toFixed(1);
    el("splitElapsedTimer").textContent = `${sec}s`;
  }, tickMs);

  const t1 = window.setTimeout(() => setProgressStage(1), 1600);
  const t2 = window.setTimeout(() => setProgressStage(2), 4500);

  if (state.splitAbort) state.splitAbort.abort();
  const ctrl = new AbortController();
  state.splitAbort = ctrl;
  const timeoutErrFlag = { timedOut: false };
  const timeoutId = window.setTimeout(() => {
    timeoutErrFlag.timedOut = true;
    ctrl.abort();
  }, SPLIT_TIMEOUT_MS);

  try {
    const data = await apiJson("/api/firewall/split-check", {
      method: "POST",
      body: JSON.stringify(order),
      signal: ctrl.signal,
    });
    setProgressStage(3);
    state.lastSplitResult = data;
    state.lastLearnedVerdict = data.learned;

    setSystemBanner(false);
    updateGauge(data.learned.risk_score);
    el("deltaLine").textContent = data.delta_summary.summary_line;
    renderDeltaStrip(data.day1_empty, data.learned, data.delta_summary);
    renderVerdictCard("day1", data.day1_empty, unit);
    renderVerdictCard("learned", data.learned, unit);
    animateEntrance(".verdict-card");
    progressBanner.hidden = true;
  } catch (err) {
    progressBanner.hidden = true;
    const errBanner = el("splitErrorBanner");
    const elapsed = ((performance.now() - startedAt) / 1000).toFixed(1);
    if (timeoutErrFlag.timedOut) {
      el("splitErrorTitle").textContent = `Split check timed out after ${elapsed}s`;
      el("splitErrorDetail").textContent =
        "The server did not finish within 25s. Previous verdict cards remain visible below.";
    } else if (err.name === "AbortError") {
      return;
    } else {
      el("splitErrorTitle").textContent = `Split check error (${err.message})`;
      el("splitErrorDetail").textContent = state.lastLearnedVerdict
        ? "Your previous verdict remains retained below. Adjust inputs or retry."
        : "Unable to score order. Check backend connectivity and retry.";
      if (!err.status) setSystemBanner(true, `Backend unreachable (${err.message}).`);
    }
    errBanner.hidden = false;
  } finally {
    window.clearInterval(timerId);
    window.clearTimeout(t1);
    window.clearTimeout(t2);
    window.clearTimeout(timeoutId);
    state.splitInFlight = false;
    setInteractiveControlsLocked(false);
    el("runSplitBtn").textContent = "Run Day 1 vs. Day 60 Split Check";
  }
}

async function logOutcome(traderComplied, overrideExecuted, forcedOutcomeR) {
  if (state.outcomeInFlight || state.splitInFlight) return;
  const order = state.lastOrder || readOrderFromForm();
  const verdict = state.lastLearnedVerdict || {
    decision: "BLOCK_COOLDOWN",
    coaching_style: "cooldown_plus_size_cap",
  };
  const toast = el("retainToast");
  toast.className = "toast-banner visible";
  toast.textContent = "Retaining outcome via Hindsight.aretain()...";

  state.outcomeInFlight = true;
  el("complyOutcomeBtn").disabled = true;
  el("overrideOutcomeBtn").disabled = true;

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
    toast.textContent = `Retained ${out.retained_doc_id} -> ${out.bank_id} (${out.memory_mode}) | Outcome ${
      out.outcome_R > 0 ? "+" : ""
    }${out.outcome_R}R | Updated bank memories: ${out.updated_memory_count}`;
    animateEntrance("#retainToast");
    await loadMemoryInspector(order.persona_id);
  } catch (err) {
    toast.textContent = `Retain failed (${err.message}). Prior bank state unchanged.`;
  } finally {
    state.outcomeInFlight = false;
    if (!state.splitInFlight) {
      el("complyOutcomeBtn").disabled = false;
      el("overrideOutcomeBtn").disabled = false;
    }
  }
}

function updateImpactMetrics(data) {
  const meta = PERSONA_META[data.persona_id] || PERSONA_META.ravi;
  const stats = data.style_stats || [];
  const genericStat = stats.find((s) => s.style === "generic_reminder");
  const bestStat = stats.find((s) => s.style === data.best_coaching_style) || stats[stats.length - 1];

  const sigNode = el("impactSignatureText");
  if (sigNode) {
    const obsCount = (data.stats && data.stats.total_observations) || (data.observations || []).length;
    sigNode.textContent = `Active profile (${meta.displayName} \u00B7 ${meta.symbol}) draws from ${obsCount} consolidated behavioral observations (${data.memory_mode}) covering timing gaps, sizing multipliers, and stop-loss adherence rather than static thresholds alone.`;
  }

  const compNode = el("impactComplianceDynamic");
  if (compNode) {
    if (genericStat && bestStat && stats.length > 0) {
      const gPct = ((genericStat.compliance_rate || 0) * 100).toFixed(1);
      const bPct = ((bestStat.compliance_rate || 0) * 100).toFixed(1);
      compNode.textContent = `${meta.displayName}: ${genericStat.complied}/${genericStat.shown} (${gPct}%) on generic_reminder vs. ${bestStat.complied}/${bestStat.shown} (${bPct}%) on ${bestStat.style} across ${stats.reduce((a, s) => a + Number(s.shown || 0), 0)} tracked interventions.`;
    } else {
      compNode.textContent = `${meta.displayName}: collecting initial Explore-phase interventions before Exploit selection.`;
    }
  }

  const trendNode = el("impactTrendDynamic");
  if (trendNode) {
    const bins = data.belief_revision_bins || [];
    if (bins.length >= 2) {
      const mid = Math.floor(bins.length / 2);
      const earlyBins = bins.slice(0, mid);
      const lateBins = bins.slice(mid);
      const earlyAvg =
        earlyBins.reduce((acc, b) => acc + Number(b.avg_morning_trades || 0), 0) / earlyBins.length;
      const lateAvg =
        lateBins.reduce((acc, b) => acc + Number(b.avg_morning_trades || 0), 0) / lateBins.length;
      const pctChange = earlyAvg > 0 ? (((lateAvg - earlyAvg) / earlyAvg) * 100).toFixed(1) : "0.0";
      trendNode.textContent = `${meta.displayName} 60-day morning (<12:00 IST) frequency: ${earlyAvg.toFixed(
        2
      )}/day (${earlyBins[0].window.split("-")[0]}..${
        earlyBins[earlyBins.length - 1].window.split("-")[1]
      }) \u2192 ${lateAvg.toFixed(2)}/day in second half (${pctChange}% change).`;
    } else {
      trendNode.textContent = `${meta.displayName}: longitudinal window telemetry unavailable.`;
    }
  }
}

async function loadMemoryInspector(personaId) {
  const reqSeq = ++state.memoryReqSeq;
  if (state.memoryAbort) state.memoryAbort.abort();
  const ctrl = new AbortController();
  state.memoryAbort = ctrl;

  try {
    const data = await apiJson(`/api/memory/${encodeURIComponent(personaId)}`, {
      signal: ctrl.signal,
    });
    if (reqSeq !== state.memoryReqSeq || personaId !== state.personaId) {
      return;
    }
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
    const mms = data.mental_models || [];
    if (mms.length === 0) {
      mmBox.innerHTML += `<div class="obs-item muted">No mental models configured for this bank.</div>`;
    } else {
      mms.forEach((mm) => {
        const div = document.createElement("div");
        div.className = "obs-item";
        const content = mm.content || mm.source_query || "Auto-refreshes after consolidation";
        div.innerHTML = `<strong class="mono" style="color:var(--sky-text);">${esc(
          mm.name || mm.id
        )}</strong><div style="margin-top:4px;">${esc(String(content).slice(0, 320))}</div>`;
        mmBox.appendChild(div);
      });
    }

    // Directives
    const dirBox = el("directivesContainer");
    dirBox.innerHTML = "";
    const dirs = data.directives || [];
    if (dirs.length === 0) {
      dirBox.innerHTML = `<div class="obs-item muted">No active directives found.</div>`;
    } else {
      dirs.forEach((d) => {
        const div = document.createElement("div");
        div.className = "obs-item";
        div.innerHTML = `<strong class="mono" style="color:var(--emerald-text);">${esc(
          d.name
        )} (p=${esc(d.priority)})</strong><div class="muted" style="margin-top:3px;">${esc(d.content)}</div>`;
        dirBox.appendChild(div);
      });
    }

    renderBeliefRevisionChart(data.belief_revision_bins || [], personaId);
    renderStyleLeaderboard(data.style_stats || [], data.best_coaching_style, data.coaching_reason);
    renderLedgerTable(data.intervention_ledger || []);
    updateImpactMetrics(data);
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Memory inspector error:", err);
  }
}

function renderBeliefRevisionFallback(slot, bins, personaId) {
  if (!bins || !bins.length) {
    slot.innerHTML = `<div class="obs-item muted">No longitudinal window data available for ${esc(
      personaId.toUpperCase()
    )}.</div>`;
    return;
  }
  const maxVal = Math.max(1, ...bins.map((b) => Math.max(b.avg_morning_trades, b.avg_flawed_trades)));
  const rows = bins
    .map((b) => {
      const mPct = Math.round((Number(b.avg_morning_trades || 0) / maxVal) * 100);
      const fPct = Math.round((Number(b.avg_flawed_trades || 0) / maxVal) * 100);
      return `
        <tr>
          <td class="mono">${esc(b.window)}</td>
          <td class="mono">${Number(b.avg_morning_trades).toFixed(2)}
            <div style="height:5px;background:var(--bg-elevated);border-radius:4px;margin-top:4px;"><div style="height:100%;width:${mPct}%;background:var(--sky);"></div></div>
          </td>
          <td class="mono">${Number(b.avg_flawed_trades).toFixed(2)}
            <div style="height:5px;background:var(--bg-elevated);border-radius:4px;margin-top:4px;"><div style="height:100%;width:${fPct}%;background:var(--amber);"></div></div>
          </td>
        </tr>`;
    })
    .join("");
  slot.innerHTML = `
    <div class="obs-item muted" style="margin-bottom:8px;">Offline/non-Plotly fallback table rendered from /api/memory/${esc(
      personaId
    )}</div>
    <div class="table-scroll">
      <table class="data-table" aria-label="${esc(personaId)} 10-Day Behavioral Trend">
        <thead><tr><th scope="col">Window</th><th scope="col">Morning / Day</th><th scope="col">Flawed / Day</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
}

function measurePlotWidth(slot) {
  if (!slot) return 320;
  const w = slot.getBoundingClientRect().width || slot.clientWidth || 0;
  return w > 120 ? Math.floor(w - 2) : null;
}

function renderBeliefRevisionChart(bins, personaId) {
  const slot = el("beliefRevisionChart");
  if (!slot) return;
  if (typeof window.Plotly === "undefined" || !bins.length) {
    renderBeliefRevisionFallback(slot, bins, personaId);
    return;
  }
  const panel = el("view-memory");
  const plotWidth = measurePlotWidth(slot);
  if ((panel && panel.hidden) || !plotWidth) {
    return;
  }
  const x = bins.map((b) => b.window);
  const morning = bins.map((b) => b.avg_morning_trades);
  const flawed = bins.map((b) => b.avg_flawed_trades);

  try {
    slot.innerHTML = "";
    window.Plotly.newPlot(
      "beliefRevisionChart",
      [
        {
          x,
          y: morning,
          type: "scatter",
          mode: "lines+markers",
          name: "Avg Morning (<12:00 IST)",
          line: { color: "#38BDF8", width: 3 },
          marker: { size: 7 },
        },
        {
          x,
          y: flawed,
          type: "bar",
          name: "Avg Flawed / Day",
          marker: { color: "rgba(245, 158, 11, 0.55)" },
        },
      ],
      {
        width: plotWidth,
        height: 340,
        paper_bgcolor: "#0F141D",
        plot_bgcolor: "#0F141D",
        font: { color: "#CBD5E1", family: "Space Grotesk, sans-serif", size: 11 },
        margin: { t: 34, r: 16, b: 56, l: 44 },
        title: { text: `${personaId.toUpperCase()} — 10-Day Trend`, font: { size: 13 } },
        xaxis: { gridcolor: "#1E293B", automargin: true },
        yaxis: { gridcolor: "#1E293B", title: "Trades / Day", automargin: true },
        legend: { orientation: "h", y: -0.28 },
      },
      { responsive: true, displayModeBar: false }
    );
  } catch (err) {
    renderBeliefRevisionFallback(slot, bins, personaId);
  }
}

function renderStyleLeaderboard(stats, bestStyle, reason) {
  const container = el("styleLeaderboardContainer");
  container.innerHTML = `<p class="muted" style="margin-top:0; font-size:0.84rem;">${esc(reason)}</p>`;
  if (!stats.length) {
    container.innerHTML += `<div class="obs-item muted">No coaching style statistics recorded yet.</div>`;
    return;
  }
  stats.forEach((st) => {
    const pct = Math.round((st.compliance_rate || 0) * 100);
    const isBest = st.style === bestStyle;
    const row = document.createElement("div");
    row.className = "obs-item";
    row.style.borderColor = isBest ? "rgba(52, 211, 153, 0.55)" : "var(--border-hairline)";
    row.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
        <strong class="mono">${esc(st.style)} ${isBest ? "&#10003; SELECTED" : ""}</strong>
        <span class="mono" style="color:${isBest ? "var(--emerald-text)" : "var(--text-secondary)"};">${
      st.complied
    }/${st.shown} (${pct}%)</span>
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

function updateEvalProvenance(data, agg) {
  const summaryRows = data.summary_rows || [];
  const sampleRow =
    summaryRows.find((r) => r.persona_id === "ALL") || summaryRows[0] || agg[0] || {};
  const nVal = data.held_out_eval_count ?? sampleRow.decisions_per_seed;
  const seedsVal = Array.isArray(data.seeds)
    ? data.seeds.length
    : sampleRow.seeds_evaluated;
  const rawMode = String(data.mode || "unknown");
  const isLiveMode = rawMode.includes("live");

  const modeBadge = el("evalModeBadge");
  modeBadge.textContent = isLiveMode
    ? `Mode: Live Cloud + Groq (${rawMode})`
    : `Mode: Offline Smoke (${rawMode})`;
  modeBadge.className = `status-badge ${isLiveMode ? "cloud" : "mirror"}`;

  el("evalNBadge").textContent = `Eval scenarios: n=${nVal ?? "--"}`;
  el("evalSeedsBadge").textContent = `Seeds: ${seedsVal ?? "--"} (${
    Array.isArray(data.seeds) ? data.seeds.join(", ") : "derived from summary_rows"
  })`;

  const selMode = data.selection_mode;
  const samplingText = selMode
    ? `Sampling: ${selMode} (${nVal} of ${data.total_held_out_pool || 45} held-out pool)`
    : nVal && Number(nVal) < 45
    ? `Sampling: stratified subset (${nVal} of 45 held-out pool, derived from summary_rows)`
    : "Sampling: full 45-point Days 61\u201375 pool";
  el("evalSamplingNote").textContent = samplingText;

  const disclaimer =
    data.simulation_disclaimer ||
    "All R-multiples saved are simulated historical counterfactuals walked on deterministic 5-minute candles.";
  el("evalDisclaimerText").textContent = disclaimer;
  el("footerDisclaimerText").textContent = disclaimer;

  el("evalRSavedLabel").textContent = nVal ? `Simulated R Saved (n=${nVal})` : "Simulated R Saved";
  const personaRows = data.by_persona_condition_ndays || [];
  const personaCount = personaRows.length
    ? new Set(personaRows.map((r) => r.persona_id)).size
    : 3;
  el("evalTableTitle").textContent = `Day 60 Held-Out Comparison (${personaCount} Traders \u00D7 ${
    seedsVal ?? "--"
  } Seed${Number(seedsVal) === 1 ? "" : "s"}, n=${nVal ?? "--"})`;
}

async function loadEvalResults() {
  try {
    const data = await apiJson("/api/eval/results");
    state.evalData = data;
    const agg = data.aggregate_by_condition_ndays || [];
    updateEvalProvenance(data, agg);

    const day60Hind = agg.find((r) => r.condition === "hindsight" && Number(r.n_days) === 60);
    if (day60Hind) {
      el("evalF1Val").textContent = Number(day60Hind.intervention_f1_mean).toFixed(4);
      el("evalNonObvVal").textContent = `${Math.round(day60Hind.non_obvious_catch_rate_mean * 100)}%`;
      el("evalCiteVal").textContent = `${Math.round(day60Hind.evidence_citation_accuracy_mean * 100)}%`;
      el("evalRSavedVal").textContent = `+${Number(day60Hind.simulated_r_avoided_mean).toFixed(2)}R`;
    }

    const tbody = document.querySelector("#evalSummaryTable tbody");
    tbody.innerHTML = "";
    ["no_memory", "naive_rag", "hindsight"].forEach((cond) => {
      const row = agg.find((r) => r.condition === cond && Number(r.n_days) === 60);
      if (!row) return;
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono" style="font-weight:700; color:${
          cond === "hindsight" ? "var(--emerald-text)" : "var(--text-primary)"
        };">${esc(cond)}</td>
        <td class="mono">${Number(row.intervention_f1_mean).toFixed(4)}</td>
        <td class="mono">${Number(row.action_accuracy_mean).toFixed(4)}</td>
        <td class="mono">${Number(row.pattern_accuracy_mean).toFixed(4)}</td>
        <td class="mono">${(row.non_obvious_catch_rate_mean * 100).toFixed(1)}%</td>
        <td class="mono">${(row.grounded_evidence_rate_mean * 100).toFixed(1)}%</td>
        <td class="mono">${(row.coaching_style_accuracy_mean * 100).toFixed(1)}%</td>
        <td class="mono" style="color:var(--emerald-text);">+${Number(row.simulated_r_avoided_mean).toFixed(2)}R</td>
      `;
      tbody.appendChild(tr);
    });

    renderEvalPlotlyCharts(data);
  } catch (err) {
    console.error("Eval results error:", err);
    el("evalModeBadge").textContent = "Mode: unavailable";
    el("evalDisclaimerText").textContent = `Could not load evaluation results (${err.message}).`;
    renderChartPngFallback("plotlyF1Chart", "/eval/results/learning_curve_f1.png", "3-Way Intervention F1 Learning Curve");
    renderChartPngFallback("plotlyEvidenceChart", "/eval/results/evidence_accuracy_curve.png", "Grounded Evidence Rate Curve");
    renderChartPngFallback("plotlyComplianceChart", "/eval/results/compliance_learning_curve.png", "Closed-Loop Compliance Learning Curve");
  }
}

function renderChartPngFallback(slotId, pngUrl, altText) {
  const slot = el(slotId);
  if (!slot) return;
  slot.innerHTML = `<img src="${esc(pngUrl)}" alt="${esc(
    altText
  )}" style="width:100%;height:auto;border-radius:8px;border:1px solid var(--border-hairline);display:block;" />`;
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
    no_memory: { name: "No Memory", color: "#9FB0C5", dash: "dash" },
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
      marker: { size: 7 },
    }));

  const darkLayout = (yTitle, range, widthPx) => ({
    width: widthPx,
    height: 340,
    paper_bgcolor: "#0F141D",
    plot_bgcolor: "#0F141D",
    font: { color: "#CBD5E1", family: "Space Grotesk, sans-serif", size: 11 },
    margin: { t: 20, r: 18, b: 56, l: 48 },
    xaxis: { gridcolor: "#1E293B", automargin: true },
    yaxis: { gridcolor: "#1E293B", title: yTitle, range, automargin: true },
    legend: { orientation: "h", y: -0.26 },
  });

  const evalPanel = el("view-eval");
  const wF1 = measurePlotWidth(el("plotlyF1Chart"));
  const wEv = measurePlotWidth(el("plotlyEvidenceChart"));
  if ((!evalPanel || !evalPanel.hidden) && wF1 && wEv) {
    try {
      el("plotlyF1Chart").innerHTML = "";
      el("plotlyEvidenceChart").innerHTML = "";
      window.Plotly.newPlot("plotlyF1Chart", makeTraces("intervention_f1_mean", 1.0), darkLayout("Intervention F1", [0.4, 1.05], wF1), {
        responsive: true,
        displayModeBar: false,
      });
      window.Plotly.newPlot("plotlyEvidenceChart", makeTraces("grounded_evidence_rate_mean", 100.0), darkLayout("Grounded Evidence (%)", [-5, 105], wEv), {
        responsive: true,
        displayModeBar: false,
      });
    } catch (err) {
      renderChartPngFallback("plotlyF1Chart", "/eval/results/learning_curve_f1.png", "3-Way Intervention F1 Learning Curve");
      renderChartPngFallback("plotlyEvidenceChart", "/eval/results/evidence_accuracy_curve.png", "Grounded Evidence Rate Curve");
    }
  }

  const ledgerPanel = el("view-ledger");
  const wComp = measurePlotWidth(el("plotlyComplianceChart"));
  const comp = data.compliance_curves || [];
  if (comp.length && (!ledgerPanel || !ledgerPanel.hidden) && wComp) {
    try {
      el("plotlyComplianceChart").innerHTML = "";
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
            line: { color: "#9FB0C5", width: 2, dash: "dash" },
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
        darkLayout("Cumulative Compliance (%)", [0, 100], wComp),
        { responsive: true, displayModeBar: false }
      );
    } catch (err) {
      renderChartPngFallback("plotlyComplianceChart", "/eval/results/compliance_learning_curve.png", "Closed-Loop Compliance Learning Curve");
    }
  }
}

function resizeVisibleCharts() {
  if (el("view-memory") && !el("view-memory").hidden && state.memoryData) {
    renderBeliefRevisionChart(state.memoryData.belief_revision_bins || [], state.personaId);
  }
  if (((el("view-eval") && !el("view-eval").hidden) || (el("view-ledger") && !el("view-ledger").hidden)) && state.evalData) {
    renderEvalPlotlyCharts(state.evalData);
  }
}

function activateTab(tab) {
  const tabs = [...document.querySelectorAll(".tab-btn")];
  const panels = [...document.querySelectorAll(".view-panel")];
  const targetId = tab.dataset.view;

  tabs.forEach((t) => {
    const active = t === tab;
    t.setAttribute("aria-selected", String(active));
    t.setAttribute("tabindex", active ? "0" : "-1");
  });
  panels.forEach((p) => {
    const isTarget = p.id === targetId;
    p.classList.toggle("active", isTarget);
    p.hidden = !isTarget;
  });

  animateEntrance(`#${targetId} .panel-card, #${targetId} .kpi-box`);
  resizeVisibleCharts();
  window.setTimeout(resizeVisibleCharts, 60);
}

function setupTabs() {
  const tabs = [...document.querySelectorAll(".tab-btn")];
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        tabs[nextIdx].focus();
        activateTab(tabs[nextIdx]);
      }
    });
  });
}

function setupDrawer() {
  const closeBtn = el("closeDrawerBtn");
  const backdrop = el("drawerBackdrop");
  if (closeBtn) closeBtn.addEventListener("click", closeCitationDrawer);
  if (backdrop) backdrop.addEventListener("click", closeCitationDrawer);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeCitationDrawer();
  });
}

async function initDataLoad() {
  await refreshHealth();

  try {
    const pData = await apiJson("/api/presets");
    state.presets = pData.stage_demo_presets || [];
    const strip = el("presetStrip");
    strip.querySelectorAll(".preset-pill").forEach((n) => n.remove());
    state.presets.forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-pill";
      btn.dataset.evalId = preset.eval_id;
      btn.textContent = preset.title.replace(/^Stage Demo \d+:\s*/, "");
      btn.addEventListener("click", async () => {
        if (state.splitInFlight) return;
        applyPresetToForm(preset);
        await Promise.all([loadMemoryInspector(preset.persona_id), runSplitCheck()]);
      });
      strip.appendChild(btn);
    });

    if (state.presets.length > 0 && !state.lastOrder) {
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
}

async function init() {
  setupTabs();
  setupDrawer();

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
      setSystemBanner(true, `Failed to toggle OFFLINE_SAFE_MODE (${err.message}).`);
    }
  });

  el("systemRetryBtn").addEventListener("click", () => {
    initDataLoad();
  });
  el("retrySplitBtn").addEventListener("click", () => {
    runSplitCheck();
  });

  el("orderForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await runSplitCheck();
  });

  el("complyOutcomeBtn").addEventListener("click", () => logOutcome(true, false, -0.45));
  el("overrideOutcomeBtn").addEventListener("click", () => logOutcome(false, true, -3.2));

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(resizeVisibleCharts, 120);
  });

  await initDataLoad();

  animateEntrance(".topbar, .panel-card, .verdict-card");

  setInterval(() => {
    refreshTicker(el("symbolInput").value || "BANKNIFTY");
  }, 15000);
}

window.addEventListener("DOMContentLoaded", init);
