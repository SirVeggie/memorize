(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const GB = 2 ** 30;
  const gb = (b) => b == null ? "–" : b >= GB ? (b / GB).toFixed(1) + " GB" : Math.round(b / 2 ** 20) + " MB";
  const dur = (s) => {
    if (s == null) return "–";
    s = Math.round(s);
    if (s < 60) return s + " s";
    if (s < 3600) return Math.floor(s / 60) + " min" + (s % 60 && s < 600 ? " " + (s % 60) + " s" : "");
    const m = Math.floor(s % 3600 / 60);
    return Math.floor(s / 3600) + " h" + (m ? " " + m + " min" : "");
  };
  const ago = (t) => t ? dur(Date.now() / 1000 - t) + " ago" : "never";
  const num = (n) => n == null ? "–" : n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e4 ? Math.round(n / 1e3) + "k" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(n);
  const ms = (v) => v == null ? "–" : v >= 10000 ? (v / 1000).toFixed(1) + " s" : v + " ms";
  const time = (t) => new Date(t * 1000).toLocaleTimeString();
  const ttlLabel = (t) => t > 0 ? dur(t) : "never";
  const GROUP_LABEL = { stt: "Speech to text", tts: "Text to speech", llm: "LLMs", decision: "Decision models", embed: "Embeddings", post: "Post processors" };
  const GROUP_SHORT = { stt: "STT", tts: "TTS", llm: "LLM", decision: "Decision", embed: "Embed", post: "Post" };
  const PALETTE = ["var(--sky)", "var(--sage)", "var(--lilac)", "var(--ember)", "var(--accent)", "#9fc7c0", "#d8a6b8", "#b5b98f"];
  const TIMERS = [["", "Default"], ["900", "15 min"], ["3600", "1 h"], ["7200", "2 h"], ["28800", "8 h"], ["0", "Never"], ["custom", "Custom…"]];
  const ICON_TRASH = '<span class="icon"><svg viewBox="0 0 16 16"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5"/></svg></span>';
  const ICON_COPY = '<span class="icon"><svg viewBox="0 0 16 16"><rect x="5" y="5" width="8" height="8" rx="1.5"/><path d="M3 10.5V3.5A.5.5 0 0 1 3.5 3h7"/></svg></span>';

  // ---------------------------------------------------------------- API
  // The session goes along as a header as well as the cookie: browsers drop the cookie in some places (the page
  // shown inside another app, strict privacy settings), and storage may be unavailable too, so memory is the fallback.
  const SESSION_KEY = "memorize.session";
  let session = "";
  try { session = localStorage.getItem(SESSION_KEY) || ""; } catch {}
  function keepSession(token) {
    session = token || "";
    try { if (session) localStorage.setItem(SESSION_KEY, session); else localStorage.removeItem(SESSION_KEY); } catch {}
  }

  async function api(path, body, method) {
    const r = await fetch(path, {
      method: method || (body ? "POST" : "GET"),
      headers: { "X-Memorize": "1", ...(session ? { "X-Memorize-Session": session } : {}), ...(body ? { "Content-Type": "application/json" } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
    if (r.status === 401 && !path.startsWith("/auth/")) { keepSession(""); showAuth(); throw new Error("401"); }
    if (!r.ok) {
      let msg = r.statusText;
      try { const j = await r.json(); msg = j.detail || (j.error && j.error.message) || msg; } catch {}
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return r.json();
  }

  let toastTimer = null;
  function toast(text, bad) {
    const t = $("toast");
    t.textContent = text; t.className = "show" + (bad ? " bad" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.className = bad ? "bad" : ""; }, 2400);
  }
  const fail = (e) => { if (e.message !== "401") toast(e.message, true); };

  // Renders reuse the elements already on the page: only what changed is touched, so the 2 s poll doesn't
  // rebuild buttons under the pointer (their hover flickered) or restart transitions.
  function patch(el, html) {
    if (el._html === html) return;
    el._html = html;
    const box = document.createElement(el.tagName);  // parsed in the same context as el.innerHTML (tables get their tbody)
    box.innerHTML = html;
    morphChildren(el, box);
  }
  function morphChildren(to, from) {
    const a = [...to.childNodes], b = [...from.childNodes];
    b.forEach((n, i) => {
      const o = a[i];
      if (!o) to.appendChild(n);
      else if (o.nodeType !== n.nodeType || o.nodeName !== n.nodeName) to.replaceChild(n, o);
      else if (n.nodeType === 1) morphEl(o, n);
      else if (o.nodeValue !== n.nodeValue) o.nodeValue = n.nodeValue;
    });
    for (let i = b.length; i < a.length; i++) a[i].remove();
  }
  function morphEl(o, n) {
    for (const { name } of [...o.attributes]) if (!n.hasAttribute(name)) o.removeAttribute(name);
    for (const { name, value } of n.attributes) if (o.getAttribute(name) !== value) o.setAttribute(name, value);
    if (o.tagName === "INPUT") {
      if (o.checked !== n.hasAttribute("checked")) o.checked = n.hasAttribute("checked");
      if (o !== document.activeElement && o.value !== (n.getAttribute("value") ?? "")) o.value = n.getAttribute("value") ?? "";
    }
    morphChildren(o, n);
    if (o.tagName === "OPTION" && o.selected !== n.hasAttribute("selected")) o.selected = n.hasAttribute("selected");
  }

  // ---------------------------------------------------------------- login
  async function showAuth() {
    stopPolling();
    $("app").hidden = true; $("tabs").hidden = true; $("meter").hidden = true; $("conn").hidden = true; $("restart").hidden = true; $("logout").hidden = true;
    let st = { has_password: true, can_setup: false };
    try { st = await api("/auth/state"); } catch {}
    const box = $("auth");
    box.hidden = false;
    if (st.has_password) {
      box.innerHTML = `<form class="panel" id="login-form">
        <div class="panel-head"><h2>Log in</h2></div>
        <input class="input" type="password" id="login-pw" placeholder="Password" autocomplete="current-password" autofocus>
        <div class="notice error" id="login-err" hidden></div>
        <button class="btn btn-primary" type="submit">Log in</button></form>`;
      $("login-form").onsubmit = async (e) => {
        e.preventDefault();
        try { keepSession((await api("/auth/login", { password: $("login-pw").value })).session); start(); }
        catch (err) { $("login-err").hidden = false; $("login-err").textContent = err.message; $("login-pw").select(); }
      };
      $("login-pw").focus();
    } else if (st.can_setup) {
      box.innerHTML = `<form class="panel" id="setup-form">
        <div class="panel-head"><h2>Set a password</h2></div>
        <p class="sub" style="margin:0">For this web UI. At least 8 characters.</p>
        <input class="input" type="password" id="setup-pw" placeholder="Password" autocomplete="new-password">
        <input class="input" type="password" id="setup-pw2" placeholder="Again" autocomplete="new-password">
        <div class="notice error" id="setup-err" hidden></div>
        <button class="btn btn-primary" type="submit">Set password</button></form>`;
      $("setup-form").onsubmit = async (e) => {
        e.preventDefault();
        const err = $("setup-err");
        if ($("setup-pw").value !== $("setup-pw2").value) { err.hidden = false; err.textContent = "The passwords differ."; return; }
        try { keepSession((await api("/auth/setup", { password: $("setup-pw").value })).session); start(); }
        catch (x) { err.hidden = false; err.textContent = x.message; }
      };
      $("setup-pw").focus();
    } else {
      box.innerHTML = `<div class="panel"><div class="panel-head"><h2>No password yet</h2></div>
        <div class="notice info">Set the first password on the server itself: open <code>http://localhost:6366/ui</code> there, or run <code>python server/main.py set-password</code>.</div></div>`;
    }
  }

  $("logout").onclick = async () => { try { await api("/auth/logout", {}); } catch {} keepSession(""); showAuth(); };
  $("restart").onclick = async () => {
    const b = $("restart");
    try { await api("/admin/restart", {}); } catch (e) { fail(e); return; }
    b.disabled = true; toast("Restarting…");
    await new Promise((r) => setTimeout(r, 1000));
    for (let i = 0; i < 60; i++) {  // up to a minute for the server to answer again
      try { await api("/admin/status"); toast("Server restarted"); break; } catch (e) { if (e.message === "401") break; }
      await new Promise((r) => setTimeout(r, 1000));
    }
    b.disabled = false; refresh();
  };

  // Hover tooltips for icon buttons: data-tip on the element.
  const tip = document.createElement("div");
  tip.className = "tooltip floating"; tip.hidden = true; document.body.append(tip);
  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest?.("[data-tip]");
    if (!el) { tip.hidden = true; return; }
    tip.textContent = el.dataset.tip; tip.hidden = false;
    tip.classList.toggle("wrap", el.dataset.tip.length > 60);  // long text (model descriptions) wraps
    const r = el.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, r.left + r.width / 2 - w / 2)) + "px";
    tip.style.top = (r.bottom + 6 + h > innerHeight - 8 ? r.top - 6 - h : r.bottom + 6) + "px";
  });
  document.addEventListener("click", () => { tip.hidden = true; });

  // ---------------------------------------------------------------- tabs
  let tab = "overview";
  function setTab(name) {
    tab = ["overview", "models", "keys", "activity"].includes(name) ? name : "overview";
    document.querySelectorAll("#tabs .seg-btn").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
    document.querySelectorAll("main > section").forEach((s) => { s.hidden = s.dataset.page !== tab; });
    if (location.hash !== "#" + tab) history.replaceState(null, "", "#" + tab);
    if (tab === "keys") loadKeys();
    if (tab === "models") $("model-q").focus();
    if (last) renderAll(last);
  }
  $("tabs").onclick = (e) => { const b = e.target.closest(".seg-btn"); if (b) setTab(b.dataset.tab); };
  window.addEventListener("hashchange", () => { if (!$("app").hidden && location.hash.slice(1) !== tab) setTab(location.hash.slice(1)); });

  // ---------------------------------------------------------------- status
  let last = null;
  const timerChoice = {};   // model -> "custom" while its minutes field is open; the saved timer comes from the server
  const modelFilter = { q: "", group: "", loadedOnly: false };
  let recentFilter = "";
  let showProcs = false;    // the per-process detail behind "other apps"

  function editing() {
    const a = document.activeElement;
    return a && $("app").contains(a) && a.id !== "model-q" && (a.tagName === "SELECT" || (a.tagName === "INPUT" && a.type !== "checkbox"));
  }

  function renderAll(d) {
    renderMeter(d);
    renderConfig(d.config || {});
    if (editing()) return; // don't throw away a half-typed value or close an open dropdown
    if (tab === "overview") { renderSystem(d); renderBudget(d.scheduler, (d.system.gpu || {}).total); renderReservations(d.scheduler.reservations || []); renderLoaded(d); renderSets(d.scheduler); }
    if (tab === "models") renderGroups(d);
    if (tab === "activity") { renderRecent(d.recent); renderDecisions(d.scheduler.decisions); }
  }

  function renderMeter(d) {
    const g = d.system.gpu || {};
    const pct = g.total ? Math.min(100, (g.used || 0) / g.total * 100) : 0;
    patch($("meter"), `GPU ${gb(g.used)} / ${gb(g.total)} <span class="progress"><span class="progress-fill" style="width:${pct}%;display:block"></span></span>`);
  }

  // config.yaml is reloaded by itself when it changes: say when the last change didn't load, or needs a restart
  function renderConfig(c) {
    let h = c.error ? `<div class="notice error"><span>config.yaml didn't load, so the last good config is still in use: <code>${esc(c.error)}</code></span></div>` : "";
    if (c.restart && c.restart.length) h += `<div class="notice warn"><span>Restart the server to apply the changed ${c.restart.map((k) => `<code>${esc(k)}</code>`).join(", ")} setting${c.restart.length === 1 ? "" : "s"}.</span></div>`;
    $("config-note").hidden = !h;
    patch($("config-note"), h);
  }

  function splitBar(mine, total, used) {
    const w = (v) => total ? Math.max(0, Math.min(100, v / total * 100)) : 0;
    return `<div class="split"><span style="width:${w(mine)}%;background:var(--sage)"></span><span style="width:${w(used - mine)}%;background:rgba(255,255,255,.22)"></span></div>`;
  }

  function renderSystem(d) {
    const g = d.system.gpu || {}, ram = d.system.ram;
    const loadedN = d.groups.flatMap((x) => x.models).filter((m) => isLoaded(m) && !m.shared_with).length;
    let h = `<div class="panel"><div class="panel-head"><h2>GPU memory</h2><div class="head-right small muted">${esc(g.name || "")}</div></div>
      <div class="big">${gb(g.used)} <span class="sub">of ${gb(g.total)}</span></div>${splitBar(g.memorize || 0, g.total, g.used || 0)}
      <div class="facts legend"><span><i style="background:var(--sage)"></i>Memorize <b>${gb(g.memorize)}</b></span><span><i style="background:rgba(255,255,255,.3)"></i>other apps <b>${gb((g.used || 0) - (g.memorize || 0))}</b></span></div></div>`;
    if (ram) h += `<div class="panel"><div class="panel-head"><h2>System memory</h2></div>
      <div class="big">${gb(ram.used)} <span class="sub">of ${gb(ram.total)}</span></div>${splitBar(ram.memorize || 0, ram.total, ram.used)}
      <div class="facts legend"><span><i style="background:var(--sage)"></i>Memorize <b>${gb(ram.memorize)}</b></span><span><i style="background:rgba(255,255,255,.3)"></i>other apps <b>${gb(ram.used - (ram.memorize || 0))}</b></span></div></div>`;
    h += `<div class="panel"><div class="panel-head"><h2>GPU load</h2></div><div class="big">${g.util ?? "–"}%</div>
      <div class="facts"><span><b>${g.temp ?? "–"}</b> °C</span><span><b>${g.power != null ? Math.round(g.power) : "–"}</b> W</span>${d.system.cpu != null ? `<span>CPU <b>${Math.round(d.system.cpu)}%</b></span>` : ""}<span><b>${loadedN}</b> model${loadedN === 1 ? "" : "s"} loaded</span><span>idle unload <b>${ttlLabel(d.config_ttl)}</b></span></div></div>`;
    patch($("system"), h);
  }

  // The bar spans the whole card (gpuTotal), so its empty end is memory actually free and the ceiling sits where it is.
  function renderBudget(s, gpuTotal) {
    const b = s.budget, total = Math.max(gpuTotal || b.ceiling * 1.08, b.ceiling, b.used + (b.reserved || 0));
    const w = (v) => Math.max(0, v / total * 100);
    let bar = b.units.filter((u) => u.vram > 64 * 2 ** 20).map((u, i) =>
      `<span style="width:${w(u.vram)}%;background:${PALETTE[i % PALETTE.length]}">${w(u.vram) > 7 ? esc(u.name) + " " + gb(u.vram) : ""}</span>`).join("");
    bar += `<span class="others" style="width:${w(b.others)}%">${w(b.others) > 9 ? "other apps " + gb(b.others) : ""}</span>`;
    if (b.reserved) bar += `<span class="reserved" style="width:${w(b.reserved)}%">${w(b.reserved) > 9 ? "reserved " + gb(b.reserved) : ""}</span>`;
    bar += `<i class="over" style="width:${100 - w(b.ceiling)}%"></i>`;
    patch($("budget"), bar);
    patch($("budget-note"), s.loading ? '<span class="state loading"><i></i>loading a model</span>' : `ceiling ${gb(b.ceiling)}`);
    $("procs").hidden = !showProcs || !(b.processes && b.processes.length);
    if (!$("procs").hidden) patch($("procs"), `<table><tr><th>Process</th><th class="num">PID</th><th class="num">VRAM</th><th></th></tr>${b.processes.map((x) =>
      `<tr><td><span class="${x.pid ? "name" : "muted"}">${esc(x.name)}</span></td><td class="num">${x.pid ?? "–"}</td><td class="num">${gb(x.vram)}</td>
      <td>${x.memorize ? '<span class="chip ghost">Memorize</span>' : ""}${x.reservation ? `<span class="chip ghost">reserved · ${esc(x.reservation)}</span>` : ""}</td></tr>`).join("")}</table>`);
    patch($("budget-facts"), `<span><b>${gb(b.used)}</b> used</span><span><b>${gb(Math.max(0, b.free))}</b> free under the ceiling</span><span>Memorize <b>${gb(b.ours)}</b></span>${b.processes && b.processes.length ? `<button class="btn btn-ghost small" id="procs-toggle" aria-expanded="${showProcs}">other apps <b>${gb(b.others)}</b> ${showProcs ? "▴" : "▾"}</button>` : `<span>other apps <b>${gb(b.others)}</b></span>`}${b.reserved ? `<span>reserved <b>${gb(b.reserved)}</b></span>` : ""}` +
      b.units.filter((u) => u.vram > 64 * 2 ** 20).map((u, i) => `<span class="legend"><i style="background:${PALETTE[i % PALETTE.length]}"></i>${esc(u.name)} <b>${gb(u.vram)}</b>${u.protected ? " · protected" : ""}</span>`).join(""));
  }

  function renderReservations(list) {
    $("reservations-panel").hidden = !list.length;
    if (!list.length) return;
    patch($("reservations"), `<div class="scroll"><table><tr><th>Program</th><th>Priority</th><th class="num">Reserved</th><th class="num">In use</th><th class="num">Kept free</th><th>Since</th><th></th></tr>${list.map((r) => `
      <tr><td><span class="name">${esc(r.name)}</span>${r.pid ? ` <span class="sub">pid ${r.pid}</span>` : ""}${r.key ? `<div class="sub">${esc(r.key)}</div>` : ""}</td>
      <td><span class="chip ghost ${r.level === "max" ? "warn" : ""}">${esc(r.level)}</span></td>
      <td class="num">${gb(r.size)}${r.dynamic ? `<div class="sub">${r.starting ? `starting · at least ${gb(r.initial)}` : `use + ${gb(r.headroom)}`}</div>` : ""}</td>
      <td class="num">${gb(r.used)}</td><td class="num">${gb(r.room)}</td>
      <td class="wrap">${ago(r.since)}</td>
      <td><div class="actions">${r.state !== "held" ? `<span class="state loading"><i></i>${r.state}</span>`
        : `<button class="btn" data-reserve="${esc(r.name)}" data-force="0">Release</button>${r.kill ? `<button class="btn btn-ghost" data-reserve="${esc(r.name)}" data-force="1">Kill</button>` : ""}`}</div></td></tr>`).join("")}</table></div>`);
  }

  const isLoaded = (m) => ["loaded", "busy", "error"].includes(m.state);

  function stateCell(m) {
    let h = `<span class="state ${m.state}"><i></i>${m.state === "busy" ? `busy · ${m.inflight}` : m.state}</span>`;
    if (m.shared_with) h += `<div class="sub">via ${esc(m.shared_with)}</div>`;
    if (m.over) h += `<div class="sub">past the ceiling</div>`;
    if (m.stale) h += `<div class="sub">config changed: unload to apply</div>`;
    if (m.error) h += `<div class="err">${esc(m.error)}</div>`;
    else if (m.load_error && m.state === "unloaded") h += `<div class="err">Load failed: ${esc(m.load_error)}</div>`;
    return h;
  }

  function timerControl(m) {
    const cur = timerChoice[m.name] ?? (m.timer == null ? "" : String(m.timer));
    if (cur === "custom") return `<input class="input mono minutes" data-minutes="${esc(m.name)}" placeholder="min" inputmode="numeric">`;
    let opts = TIMERS.map(([v, label]) => `<option value="${v}" ${v === cur ? "selected" : ""}>${v === "" ? `Default · ${ttlLabel(m.default_ttl)}` : label}</option>`).join("");
    if (cur !== "" && !TIMERS.some(([v]) => v === cur)) opts += `<option value="${cur}" selected>${ttlLabel(+cur)}</option>`;
    return `<select class="select timer" data-timer="${esc(m.name)}" aria-label="Idle unload timer">${opts}</select>`;
  }

  // Load is the main action; Force load and Reset size sit behind the arrow beside it.
  let openMenu = null;      // model whose load menu is open, kept across re-renders
  function actions(m) {
    const loaded = isLoaded(m), n = esc(m.name), off = m.state === "loading" ? "disabled" : "";
    if (loaded) return `<div class="actions">${timerControl(m)}<button class="btn" data-act="unload" data-model="${n}">Unload</button></div>`;
    const reset = m.footprint && m.footprint.source === "learned" && !m.shared_with;
    const menu = openMenu === m.name ? `<div class="menu"><button class="menu-item" data-act="force" data-model="${n}">Force load<span class="sub">load without unloading others</span></button>${
      reset ? `<button class="menu-item" data-act="forget" data-model="${n}">Reset size<span class="sub">measure again on the next load</span></button>` : ""}</div>` : "";
    return `<div class="actions">${timerControl(m)}<div class="split-btn"><button class="btn" data-act="load" data-model="${n}" ${off}>Load</button><button class="btn caret ${openMenu === m.name ? "on" : ""}" data-menu="${n}" aria-label="More load actions" ${off}><span class="icon"><svg viewBox="0 0 16 16"><path d="M4.5 6.5 8 10l3.5-3.5"/></svg></span></button>${menu}</div></div>`;
  }

  function idleCell(m) {
    if (!isLoaded(m)) return m.stats.load_s ? `<span class="sub">last load ${dur(m.stats.load_s)}</span>` : "";
    const left = m.unload_in_s == null ? "stays loaded" : `unloads in ${dur(m.unload_in_s)}`;
    return `idle ${dur(m.idle_s)} · ${left}<div class="sub">timer ${ttlLabel(m.ttl)} · up ${dur(m.uptime_s)}${m.load_s ? ` · loaded in ${dur(m.load_s)}` : ""}</div>`;
  }

  function memLine(m) {
    if (m.shared_with) return "";
    if (isLoaded(m)) return `${gb(m.vram)} VRAM${m.ram ? ` · ${gb(m.ram)} RAM` : ""}`;
    if (m.footprint) return m.footprint.vram ? `~${gb(m.footprint.vram)} VRAM` : "CPU";
    return "";
  }

  // Only the stats a model has: a row that never served a request says so instead of a run of dashes.
  function statsFacts(m, g) {
    const s = m.stats;
    if (!s.requests) return `<span class="sub">no requests yet</span>`;
    const f = [`<span><b>${num(s.requests)}</b> req${s.errors ? ` <span class="err">${s.errors} failed</span>` : ""}</span>`];
    if (s.first_ms != null) f.push(`<span>first ${g === "llm" || g === "decision" ? "token" : "audio"} <b>${ms(s.first_ms)}</b></span>`);
    if (s.rtf != null) f.push(`<span>RTF <b>${s.rtf.toFixed(2)}×</b></span>`);
    if (s.audio_s) f.push(`<span>audio <b>${dur(s.audio_s)}</b></span>`);
    if (s.tok_s != null) f.push(`<span><b>${s.tok_s}</b> tok/s</span>`);
    if (s.tokens_in || s.tokens_out) f.push(`<span>tokens <b>${num(s.tokens_in || 0)}</b> in · <b>${num(s.tokens_out || 0)}</b> out</span>`);
    return f.join("");
  }

  // The description's first sentence stays in the row; the whole text is behind the help icon.
  function shortDesc(d) {
    if (!d) return "";
    return (d.match(/^.*?[.!?](?=\s|$)/) || [d])[0];  // a long one is cut with an ellipsis by CSS
  }

  function modelRow(m, g) {
    const tags = [m.default ? "default" : "", m.base ? `variant of ${m.base}` : "", m.post ? `+${m.post}` : "", m.fallback ? `falls back to ${m.fallback}` : ""].filter(Boolean);
    const mem = memLine(m), short = shortDesc(m.description);
    const idle = !isLoaded(m) ? (m.stats.load_s ? `<span>last load <b>${dur(m.stats.load_s)}</b></span>` : "")
      : `<span>idle <b>${dur(m.idle_s)}</b> · ${m.unload_in_s == null ? "stays loaded" : `unloads in <b>${dur(m.unload_in_s)}</b>`}</span><span>timer <b>${ttlLabel(m.ttl)}</b> · up <b>${dur(m.uptime_s)}</b></span>`;
    const err = m.error ? esc(m.error) : m.load_error && m.state === "unloaded" ? "Load failed: " + esc(m.load_error) : "";
    return `<div class="mrow ${isLoaded(m) || m.state === "loading" ? "on" : ""}">
      <div class="m-title"><span class="name">${esc(m.name)}</span>${m.aliases && m.aliases.length ? `<span class="sub">${m.aliases.map(esc).join(", ")}</span>` : ""}
        ${tags.map((t) => `<span class="chip ghost">${esc(t)}</span>`).join("")}${m.sets.map((s) => `<span class="chip ghost">${esc(s)}</span>`).join("")}
        ${short ? `<span class="sub m-desc">${esc(short)}</span>` : ""}${m.description && m.description !== short ? `<span class="tip-dot" data-tip="${esc(m.description)}" tabindex="0">?</span>` : ""}${
          m.description && m.description === short ? `<span class="tip-dot" data-tip="${esc(m.description)}" data-if-cut tabindex="0" hidden>?</span>` : ""}</div>
      <div class="m-line">
        <span class="state ${m.state}"><i></i>${m.state === "busy" ? `busy · ${m.inflight}` : m.state}</span>
        <div class="facts">${mem ? `<span><b>${mem}</b></span>` : ""}${m.shared_with ? `<span>via <b>${esc(m.shared_with)}</b></span>` : ""}${m.over ? "<span>past the ceiling</span>" : ""}${m.stale ? '<span data-tip="Its launch settings changed in the config; it runs on the old ones until it loads again">config changed · unload to apply</span>' : ""}${idle}${statsFacts(m, g)}</div>
        ${actions(m)}</div>
      ${err ? `<div class="err">${err}</div>` : ""}</div>`;
  }

  const modelText = (m) => [m.name, ...(m.aliases || []), m.description, m.base, m.post, m.fallback, ...m.sets].filter(Boolean).join(" ").toLowerCase();

  function renderGroups(d) {
    const groups = d.groups.filter((g) => g.models.length);
    if (modelFilter.group && !groups.some((g) => g.group === modelFilter.group)) modelFilter.group = "";
    patch($("model-group"), [["", "All"], ...groups.map((g) => [g.group, GROUP_SHORT[g.group] || g.group])].map(([v, label]) =>
      `<button class="seg-btn ${modelFilter.group === v ? "on" : ""}" data-g="${esc(v)}">${esc(label)}</button>`).join(""));
    const words = modelFilter.q.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0, total = 0, loaded = 0;
    const html = groups.filter((g) => !modelFilter.group || g.group === modelFilter.group).map((g) => {
      total += g.models.length;
      const models = g.models.filter((m) => (!modelFilter.loadedOnly || isLoaded(m) || m.state === "loading") && words.every((w) => modelText(m).includes(w)));
      shown += models.length;
      const on = g.models.filter(isLoaded).length;
      loaded += on;
      if (!models.length) return "";
      const note = { stt: "/stt/v1", tts: "/tts/v1", llm: "/llm/v1", decision: "/decision/v1", embed: "/embed/v1" }[g.group];
      return `<div class="panel"><div class="panel-head"><h2>${GROUP_LABEL[g.group] || esc(g.group)}</h2>${note ? `<code class="small muted">${note}</code>` : ""}
          <div class="head-right small muted">${models.length < g.models.length ? `${models.length} of ` : ""}${g.models.length} model${g.models.length === 1 ? "" : "s"}${on ? ` · <span class="state loaded">${on} loaded</span>` : ""}</div></div>
        <div class="mlist">${models.map((m) => modelRow(m, g.group)).join("")}</div></div>`;
    }).join("");
    patch($("groups"), html || `<div class="panel"><p class="sub" style="margin:0">No models match.</p></div>`);
    syncCutTips();
    $("model-count").textContent = `${shown < total ? `${shown} of ` : ""}${total} models · ${loaded} loaded`;
  }

  // A description shown whole needs no help icon; one the row's width cuts off gets it.
  function syncCutTips() {
    document.querySelectorAll("#groups [data-if-cut]").forEach((dot) => {
      const d = dot.previousElementSibling;
      dot.hidden = !(d && d.scrollWidth > d.clientWidth + 1);
    });
  }
  window.addEventListener("resize", syncCutTips);

  function renderLoaded(d) {
    const rows = d.groups.flatMap((g) => g.models.filter((m) => (isLoaded(m) || m.state === "loading") && !m.shared_with));
    patch($("loaded"), rows.length ? `<div class="scroll"><table><tr><th>Model</th><th>Group</th><th>State</th><th class="num">VRAM</th><th class="num">RAM</th><th>Idle</th><th></th></tr>${rows.map((m) => `
      <tr><td><span class="name">${esc(m.name)}</span></td><td><span class="chip ghost">${GROUP_SHORT[m.group] || esc(m.group)}</span></td><td>${stateCell(m)}</td>
      <td class="num">${gb(m.vram)}</td><td class="num">${gb(m.ram)}</td><td class="wrap">${idleCell(m)}</td><td>${actions(m)}</td></tr>`).join("")}</table></div>`
      : `<p class="sub" style="margin:0">Nothing loaded. Models load on their first request, or with Load on the Models tab.</p>`);
  }

  function renderSets(s) {
    patch($("sets"), s.sets.map((x) => `<div class="set">
      <div class="row"><span class="name">${esc(x.name)}</span><span class="chip st-${x.state}">${x.state}</span><span class="sub" style="margin-left:auto">priority ${x.priority}</span></div>
      ${x.description ? `<div class="sub">${esc(x.description)}</div>` : ""}
      <ul>${x.members.map((m) => `<li><i class="dot ${m.loaded ? "on" : ""}"></i><span>${m.loaded ? `<b>${esc(m.loaded)}</b>` : `<span class="muted">${esc(m.alternatives[0])}</span>`}${m.alternatives.length > 1 ? `<span class="sub"> · ${m.alternatives.length - 1} alternative${m.alternatives.length > 2 ? "s" : ""}</span>` : ""}${m.optional ? '<span class="sub"> · optional</span>' : ""}</span></li>`).join("")}</ul>
      <div class="row"><span class="sub" style="flex:1">when full: ${esc(x.on_full)}${x.live ? " · live while speech runs" : ""}${x.ceiling ? ` · up to ${gb(x.ceiling)}` : ""}</span>
        ${x.pinned ? `<button class="btn" data-set="${esc(x.name)}" data-active="0">Release</button>` : `<button class="btn" data-set="${esc(x.name)}" data-active="1">Pin</button>`}</div>
    </div>`).join(""));
  }

  function renderRecent(recent) {
    const rows = recent.filter((r) => !recentFilter || r.group === recentFilter);
    patch($("recent"), `<tr><th>Time</th><th>Key</th><th>Model</th><th>Kind</th><th>Size</th><th class="num">Waited</th><th class="num">First</th><th class="num">Total</th><th class="num">Tok/s · audio</th><th>Result</th></tr>` +
      (rows.length ? rows.map((r) => `<tr><td class="num">${time(r.at)}</td><td>${r.key ? esc(r.key) : '<span class="muted">–</span>'}</td><td>${esc(r.model)}</td><td class="sub">${esc(r.kind)}</td><td class="sub">${esc(r.size)}</td>
        <td class="num">${ms(r.wait_ms)}</td><td class="num">${ms(r.first_ms)}</td><td class="num">${ms(r.total_ms)}</td><td class="num">${r.tok_s != null ? r.tok_s : r.audio_s != null ? r.audio_s + " s" : "–"}</td>
        <td class="wrap">${r.ok ? '<span class="state loaded"><i></i>ok</span>' : `<span class="err">${esc(r.error || "failed")}</span>`}</td></tr>`).join("")
        : `<tr><td colspan="10" class="sub">No requests since Memorize started.</td></tr>`));
  }

  function renderDecisions(list) {
    patch($("decisions"), `<tr><th>Time</th><th>Action</th><th>Model</th><th>Why</th></tr>` + (list.length
      ? list.map((x) => `<tr><td class="num">${time(x.at)}</td><td class="a-${esc(x.action.split(" ")[0])}">${esc(x.action)}</td><td>${esc(x.model)}</td><td class="sub wrap">${esc(x.reason)}</td></tr>`).join("")
      : `<tr><td colspan="4" class="sub">Nothing decided yet.</td></tr>`));
  }

  // model and set actions
  document.addEventListener("click", (e) => {
    const caret = e.target.closest("button[data-menu]");
    if (!caret && openMenu === null) return;
    openMenu = caret && openMenu !== caret.dataset.menu ? caret.dataset.menu : null;
    if (last) renderAll(last);
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && openMenu !== null) { openMenu = null; if (last) renderAll(last); } });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#procs-toggle")) return;
    showProcs = !showProcs;
    if (last) renderBudget(last.scheduler, (last.system.gpu || {}).total);
  });
  document.addEventListener("click", async (e) => {
    const act = e.target.closest("button[data-act]");
    const set = e.target.closest("button[data-set]");
    const res = e.target.closest("button[data-reserve]");
    if (!act && !set && !res) return;
    try {
      if (res) {
        const force = res.dataset.force === "1";
        await api("/admin/vram/release", { name: res.dataset.reserve, force });
        toast(force ? `Killing ${res.dataset.reserve}` : `Releasing ${res.dataset.reserve}`);
      } else if (set) {
        await api("/admin/sets", { name: set.dataset.set, active: set.dataset.active === "1" });
        toast(set.dataset.active === "1" ? `Pinned ${set.dataset.set}` : `Released ${set.dataset.set}`);
      } else {
        const model = act.dataset.model;
        if (act.dataset.act === "load") { await api("/admin/load", { model }); toast(`Loading ${model}`); }
        if (act.dataset.act === "force") { await api("/admin/load", { model, force: true }); toast(`Loading ${model} without unloading others`); }
        if (act.dataset.act === "unload") { await api("/admin/unload", { model }); toast(`Unloaded ${model}`); }
        if (act.dataset.act === "forget") { await api("/admin/footprint/reset", { model }); toast(`${model} will measure its size on the next load`); }
      }
    } catch (err) { fail(err); }
    refresh();
  });
  // A timer applies as soon as it is picked and is remembered for the model (null = its configured ttl).
  async function setTimer(model, ttl) {
    try { await api("/admin/ttl", { model, ttl }); toast(ttl == null ? `${model} uses its default timer` : `Timer set for ${model}`); }
    catch (err) { fail(err); }
    refresh();
  }
  document.addEventListener("change", (e) => {
    const sel = e.target.closest("select[data-timer]");
    if (sel) {
      sel.blur();
      if (sel.value === "custom") { timerChoice[sel.dataset.timer] = "custom"; renderAll(last); const i = document.querySelector(`input[data-minutes="${CSS.escape(sel.dataset.timer)}"]`); if (i) i.focus(); }
      else setTimer(sel.dataset.timer, sel.value === "" ? null : +sel.value);
    }
    if (e.target.id === "model-loaded") { modelFilter.loadedOnly = e.target.checked; if (last) renderGroups(last); }
  });
  document.addEventListener("keydown", (e) => {
    const i = e.target.closest && e.target.closest("input[data-minutes]");
    if (!i) return;
    if (e.key === "Enter") {
      const m = parseFloat(i.value);
      delete timerChoice[i.dataset.minutes];
      i.blur();
      if (isNaN(m)) renderAll(last); else setTimer(i.dataset.minutes, Math.max(0, Math.round(m * 60)));
    } else if (e.key === "Escape") { delete timerChoice[i.dataset.minutes]; i.blur(); renderAll(last); }
  });
  $("model-q").addEventListener("input", (e) => { modelFilter.q = e.target.value; if (last) renderGroups(last); });
  $("model-q").addEventListener("keydown", (e) => { if (e.key === "Escape" && e.target.value) { e.preventDefault(); e.target.value = ""; modelFilter.q = ""; if (last) renderGroups(last); } });
  $("model-group").onclick = (e) => { const b = e.target.closest(".seg-btn"); if (b) { modelFilter.group = b.dataset.g; if (last) renderGroups(last); } };
  $("recent-filter").onclick = (e) => {
    const b = e.target.closest(".seg-btn"); if (!b) return;
    recentFilter = b.dataset.f;
    document.querySelectorAll("#recent-filter .seg-btn").forEach((x) => x.classList.toggle("on", x === b));
    if (last) renderRecent(last.recent);
  };

  // ---------------------------------------------------------------- API keys
  let keys = [], catalog = {}, selected = null, draft = null, newSecret = null;
  const GROUPS = ["stt", "tts", "llm", "decision", "embed"];

  async function loadKeys() {
    try {
      const d = await api("/admin/keys");
      keys = d.keys; catalog = d.models;
      if (selected && selected !== "new" && !keys.some((k) => k.id === selected)) selected = null;
      if (!selected && keys.length) select(keys[0].id);
      renderKeyList();
      renderKeyStats();
      if (!draft) renderEditor();
    } catch (e) { fail(e); }
  }

  // Admin areas and their levels, lowest first (the server sends the same in /admin/keys as "levels").
  const ADMIN = [
    ["stats", "Stats", { none: "None", included: "Included", all: "All" }],
    ["models", "Model control", { none: "None", included: "Included", all: "All" }],
    ["keys", "Keys & password", { none: "None", read: "Read + delete", write: "Write" }],
    ["vram", "VRAM reserve", { none: "None", low: "Low", high: "High", max: "Max" }],
  ];
  function adminOf(k) {
    const a = k.admin;
    if (a === true) return { stats: "all", models: "all", keys: "write", vram: "max" };
    return Object.fromEntries(ADMIN.map(([area]) => [area, (a && a[area]) || "none"]));
  }

  function accessChips(k) {
    const on = GROUPS.filter((g) => k.access[g]);
    const admin = Object.entries(adminOf(k)).filter(([, v]) => v !== "none");
    return on.map((g) => `<span class="chip ghost">${GROUP_SHORT[g]}${k.access[g].includes("*") ? "" : ` · ${k.access[g].length}`}</span>`).join("") +
      admin.map(([area, v]) => `<span class="chip ghost ${v === "write" || v === "all" || v === "max" ? "warn" : ""}">${area} · ${v}</span>`).join("") +
      (on.length || admin.length ? "" : '<span class="chip ghost bad">no access</span>');
  }

  function renderKeyList() {
    patch($("keylist"), keys.length ? keys.map((k) => `<button class="keyrow ${k.id === selected ? "on" : ""} ${k.disabled ? "disabled" : ""}" data-key="${k.id}">
      <div class="top"><span class="name">${esc(k.name)}</span>${k.disabled ? '<span class="chip ghost">disabled</span>' : ""}<span class="mono">${esc(k.prefix)}…</span></div>
      <div class="chips">${accessChips(k)}</div>
      <div class="sub">${k.stats.requests} request${k.stats.requests === 1 ? "" : "s"} · used ${ago(k.last_used)}</div></button>`).join("")
      : `<p class="sub" style="margin:0">No keys yet. Clients need one: create it with New key.</p>`);
  }

  function select(id) {
    selected = id;
    newSecret = null;
    const k = keys.find((x) => x.id === id);
    draft = k ? { name: k.name, access: JSON.parse(JSON.stringify(k.access)), admin: adminOf(k) } : null;
    if (id === "new") draft = { name: "", access: {}, admin: adminOf({}) };
    renderKeyList(); renderEditor(); renderKeyStats();
  }
  $("keylist").onclick = (e) => { const r = e.target.closest(".keyrow"); if (r) select(r.dataset.key); };
  $("new-key").onclick = () => select("new");

  function changed() {
    if (selected === "new") return true;
    const k = keys.find((x) => x.id === selected);
    return k && draft && (k.name !== draft.name || JSON.stringify(adminOf(k)) !== JSON.stringify(draft.admin) || JSON.stringify(k.access) !== JSON.stringify(draft.access));
  }

  function renderEditor() {
    const box = $("key-editor");
    const k = keys.find((x) => x.id === selected);
    if (!draft || (!k && selected !== "new")) { patch(box, `<div class="panel-head"><h2>Key</h2></div><p class="sub" style="margin:0">Pick a key, or create one.</p>`); return; }
    const isNew = selected === "new";
    const groupRow = (g) => {
      const models = catalog[g] || [];
      const acc = draft.access[g];
      const all = acc && acc.includes("*");
      let h = `<div class="opt"><span>${GROUP_LABEL[g]} <span class="sub">${models.length} model${models.length === 1 ? "" : "s"}</span></span>
        <div class="row">${acc ? `<div class="seg"><button class="seg-btn ${all ? "on" : ""}" data-scope="${g}" data-v="all">All models</button><button class="seg-btn ${all ? "" : "on"}" data-scope="${g}" data-v="some">Selected</button></div>` : ""}
        <label class="pill"><input type="checkbox" data-group="${g}" ${acc ? "checked" : ""}><span class="pill-track"><span class="pill-knob"></span></span></label></div></div>`;
      if (acc && !all) h += `<div class="models chips">${models.map((m) => `<button class="chip ${acc.includes(m.name) ? "on" : ""}" data-pick="${g}" data-model="${esc(m.name)}">${esc(m.name)}</button>`).join("")}</div>`;
      return h;
    };
    patch(box, `<div class="panel-head"><h2>${isNew ? "New key" : "Key"}</h2>
        <div class="head-right">${!isNew ? `<button class="btn" id="key-toggle">${k.disabled ? "Enable" : "Disable"}</button><button class="icon-btn danger" id="key-delete" aria-label="Delete key">${ICON_TRASH}</button>` : ""}</div></div>
      ${newSecret ? `<div class="notice info" style="flex-direction:column"><span>Copy the key now; it isn't shown again.</span>
        <div class="secret"><input class="input mono" id="secret" readonly value="${esc(newSecret)}"><button class="btn" id="copy-secret">${ICON_COPY}Copy</button></div></div>` : ""}
      <div class="field"><label for="key-name">Name</label><input class="input" id="key-name" value="${esc(draft.name)}" placeholder="e.g. Voice assistant"></div>
      <div class="field"><label>Access</label><div class="access">${GROUPS.map(groupRow).join("")}</div></div>
      <div class="field"><label>Admin <span class="sub">· “Included” means the models this key may use</span></label><div class="access">${ADMIN.map(([area, label, levels]) => `<div class="opt"><span>${label}</span>
        <div class="seg">${Object.entries(levels).map(([v, text]) => `<button class="seg-btn ${draft.admin[area] === v ? "on" : ""}" data-admin="${area}" data-v="${v}">${text}</button>`).join("")}</div></div>`).join("")}</div></div>
      <div class="row"><button class="btn btn-primary" id="key-save" ${changed() ? "" : "disabled"}>${isNew ? "Create key" : "Save"}</button>
        ${!isNew ? `<span class="sub">created ${new Date(k.created * 1000).toLocaleDateString()} · ${esc(k.prefix)}…</span>` : ""}</div>`);
  }

  function refreshSave() { const b = $("key-save"); if (b) b.disabled = !changed(); }

  $("key-editor").addEventListener("input", (e) => { if (e.target.id === "key-name") { draft.name = e.target.value; refreshSave(); } });
  $("key-editor").addEventListener("change", (e) => {
    const g = e.target.dataset && e.target.dataset.group;
    if (g) { if (e.target.checked) draft.access[g] = ["*"]; else delete draft.access[g]; renderEditor(); }
  });
  let armed = null;
  $("key-editor").addEventListener("click", async (e) => {
    const scope = e.target.closest("[data-scope]");
    const pick = e.target.closest("[data-pick]");
    if (scope) { draft.access[scope.dataset.scope] = scope.dataset.v === "all" ? ["*"] : []; renderEditor(); return; }
    const level = e.target.closest("[data-admin]");
    if (level) { draft.admin[level.dataset.admin] = level.dataset.v; renderEditor(); return; }
    if (pick) {
      const list = draft.access[pick.dataset.pick].filter((x) => x !== "*");
      const m = pick.dataset.model;
      draft.access[pick.dataset.pick] = list.includes(m) ? list.filter((x) => x !== m) : [...list, m];
      renderEditor(); return;
    }
    const id = e.target.closest("button") && e.target.closest("button").id;
    try {
      if (id === "copy-secret") { await navigator.clipboard.writeText(newSecret); toast("Copied"); }
      if (id === "key-save") {
        const access = Object.fromEntries(Object.entries(draft.access).filter(([, v]) => v.length));
        if (selected === "new") {
          const r = await api("/admin/keys", { name: draft.name, access, admin: draft.admin });
          await loadKeys(); select(r.key.id); newSecret = r.secret; renderEditor(); toast("Key created");
        } else {
          await api(`/admin/keys/${selected}`, { name: draft.name, access, admin: draft.admin });
          await loadKeys(); select(selected); toast("Key saved");
        }
      }
      if (id === "key-toggle") {
        const k = keys.find((x) => x.id === selected);
        await api(`/admin/keys/${selected}`, { disabled: !k.disabled }); await loadKeys(); renderEditor();
        toast(k.disabled ? "Key enabled" : "Key disabled");
      }
      if (id === "key-delete") {
        const b = $("key-delete");
        if (armed !== selected) { // two-step: the first click arms it for 2.5 s
          armed = selected; b.classList.add("on"); b.style.color = "var(--danger)";
          setTimeout(() => { armed = null; if ($("key-delete")) { $("key-delete").classList.remove("on"); $("key-delete").style.color = ""; } }, 2500);
          toast("Click again to delete the key");
          return;
        }
        armed = null;
        await api(`/admin/keys/${selected}`, null, "DELETE");
        selected = null; draft = null; await loadKeys(); toast("Key deleted");
      }
    } catch (err) { fail(err); }
  });

  function renderKeyStats() {
    const box = $("key-stats");
    const k = keys.find((x) => x.id === selected);
    if (!k) { box.hidden = true; return; }
    box.hidden = false;
    const s = k.stats;
    const days = [];
    for (let i = 13; i >= 0; i--) {
      const d = new Date(Date.now() - i * 86400000);
      const id = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
      days.push([id, (s.days[id] || {}).requests || 0]);
    }
    const peak = Math.max(1, ...days.map(([, n]) => n));
    const models = Object.entries(s.models).sort((a, b) => b[1].requests - a[1].requests);
    patch(box, `<div class="panel-head"><h2>Usage</h2><div class="head-right small muted">${k.last_used ? `last used ${ago(k.last_used)}${k.last_ip ? " from " + esc(k.last_ip) : ""}` : "not used yet"}</div></div>
      <div class="row">
        <div class="stat"><b>${num(s.requests)}</b><span>requests</span></div>
        <div class="stat"><b>${num(s.errors)}</b><span>errors</span></div>
        <div class="stat"><b>${num(s.tokens_in)}</b><span>tokens in</span></div>
        <div class="stat"><b>${num(s.tokens_out)}</b><span>tokens out</span></div>
        <div class="stat"><b>${s.audio_s ? dur(s.audio_s) : "–"}</b><span>audio</span></div>
      </div>
      <div class="field"><label>Requests, last 14 days</label><div class="days">${days.map(([id, n]) => `<div class="${n ? "" : "zero"}" style="height:${n ? Math.max(6, n / peak * 100) : 4}%"></div>`).join("")}</div></div>
      ${models.length ? `<div class="scroll"><table><tr><th>Model</th><th>Group</th><th class="num">Requests</th><th class="num">Errors</th><th class="num">Tokens in</th><th class="num">Tokens out</th><th class="num">Audio</th></tr>
        ${models.map(([name, m]) => `<tr><td>${esc(name)}</td><td><span class="chip ghost">${GROUP_SHORT[m.group] || esc(m.group)}</span></td><td class="num">${num(m.requests)}</td><td class="num">${m.errors || 0}</td>
          <td class="num">${m.tokens_in ? num(m.tokens_in) : "–"}</td><td class="num">${m.tokens_out ? num(m.tokens_out) : "–"}</td><td class="num">${m.audio_s ? dur(m.audio_s) : "–"}</td></tr>`).join("")}</table></div>` : ""}
      <div class="row"><button class="btn btn-ghost" id="reset-stats">Reset usage</button></div>`);
  }
  $("key-stats").addEventListener("click", async (e) => {
    if (!e.target.closest("#reset-stats")) return;
    try { await api(`/admin/keys/${selected}`, { reset_stats: true }); await loadKeys(); toast("Usage reset"); } catch (err) { fail(err); }
  });

  $("password-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      keepSession((await api("/auth/password", { password: $("pw-current").value, new_password: $("pw-new").value })).session);
      $("pw-current").value = ""; $("pw-new").value = ""; toast("Password changed");
    } catch (err) { fail(err); }
  };

  // ---------------------------------------------------------------- polling
  let timer = null, keyTimer = null;
  async function refresh() {
    try {
      last = await api("/admin/status");
      renderAll(last);
      $("conn").className = "dot";
    } catch (e) {
      if (e.message !== "401") $("conn").className = "dot bad";
    }
  }
  function stopPolling() { clearInterval(timer); clearInterval(keyTimer); }
  function start() {
    $("auth").hidden = true; $("app").hidden = false; $("tabs").hidden = false; $("meter").hidden = false; $("conn").hidden = false; $("restart").hidden = false; $("logout").hidden = false;
    setTab(location.hash.slice(1));
    refresh();
    stopPolling();
    timer = setInterval(() => { if (!document.hidden) refresh(); }, 2000);
    keyTimer = setInterval(() => { if (!document.hidden && tab === "keys") loadKeys(); }, 5000);
  }

  (async () => {
    try { const st = await api("/auth/state"); if (st.logged_in) start(); else showAuth(); }
    catch { showAuth(); }
  })();
})();
