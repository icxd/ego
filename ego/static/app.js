"use strict";
/* The observation window. No framework: plain DOM, one websocket, a few canvases.
   Everything the being writes is inserted as text, never as HTML. */

const TOKEN = document.querySelector('meta[name="ego-token"]').content;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (k === "style") el.style.cssText = v;
      else el.setAttribute(k, v === true ? "" : v);
    }
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: { "X-Ego-Token": TOKEN, ...(opts.body ? { "Content-Type": "application/json" } : {}), ...(opts.headers || {}) },
  });
  if (res.status === 401) { setTimeout(() => location.reload(), 800); throw new Error("unauthorized"); }
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.statusText);
  return res.json();
}
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });

/* ------------------------------------------------------------------ time */
function duration(sec) {
  sec = Math.max(0, Math.floor(sec));
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  if (m < 60) return `${m} min`;
  const hr = Math.floor(m / 60);
  if (hr < 48) return `${hr} h ${m % 60 ? (m % 60) + " min" : ""}`.trim();
  const d = Math.floor(hr / 24);
  return `${d} days${hr % 24 ? " " + (hr % 24) + " h" : ""}`;
}
const ago = (ts) => (ts ? (Date.now() / 1000 - ts < 45 ? "just now" : duration(Date.now() / 1000 - ts) + " ago") : "");
const clock = (ts) => new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const trunc = (s, n) => (s && s.length > n ? s.slice(0, n - 1).trimEnd() + "…" : s || "");
const pct = (x) => `${Math.round(Math.max(0, Math.min(1, x)) * 100)}%`;

/* ------------------------------------------------------------------ state */
const S = {
  state: null,
  history: [],
  events: [],
  byId: new Map(),
  entries: new Map(), // thought event id -> its stream element, so outcomes can join their thought
  messages: [],
  approvals: { pending: [], recent: [] },
  view: "stream",
  autoScroll: true,
  oldest: null,
  memKind: "",
  memMode: "list",
  fileRoot: "sandbox/",
  filePath: "sandbox/",
};

/* ------------------------------------------------------------------ mood colour */
// Valence picks a point on a line through three anchors in OKLab (slate blue → sea green → ochre),
// arousal scales chroma. Interpolating in OKLab keeps the in-between moods muted instead of neon.
const MOOD_ANCHORS = { neg: [0.075, 262], neu: [0.06, 182], pos: [0.1, 72] }; // [chroma, hue°]
const lab = ([c, h]) => [c * Math.cos((h * Math.PI) / 180), c * Math.sin((h * Math.PI) / 180)];
function moodAB(valence, arousal) {
  const v = Math.max(-1, Math.min(1, valence));
  const [a0, b0] = lab(MOOD_ANCHORS.neu);
  const [a1, b1] = lab(v < 0 ? MOOD_ANCHORS.neg : MOOD_ANCHORS.pos);
  const t = Math.abs(v);
  const k = 0.55 + 0.75 * Math.max(0, Math.min(1, arousal));
  return [(a0 + (a1 - a0) * t) * k, (b0 + (b1 - b0) * t) * k];
}
const abToCH = (a, b) => [Math.hypot(a, b), ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360];
function applyMood(a) {
  if (!a) return;
  const [ma, mb] = moodAB(a.valence, a.arousal);
  const [c, hue] = abToCH(ma, mb);
  document.documentElement.style.setProperty("--mood-c", c.toFixed(4));
  document.documentElement.style.setProperty("--mood-h", hue.toFixed(1));
  Presence.target.a = ma;
  Presence.target.b = mb;
  Presence.target.arousal = a.arousal;
}

/* ------------------------------------------------------------------ presence */
const Presence = {
  canvas: $("#presence"),
  target: { a: -0.05, b: -0.003, arousal: 0.4, energy: 1, mode: "awake", activity: "idle" },
  cur: { a: -0.05, b: -0.003, arousal: 0.4, energy: 1 },
  ripples: [],
  motes: [],
  phase: Math.random() * 100,
  last: performance.now(),
  ripple() { this.ripples.push({ t: performance.now() }); if (reduceMotion) this.draw(performance.now()); },
  frame(now) {
    this.draw(now);
    if (!reduceMotion) requestAnimationFrame((t) => this.frame(t));
  },
  draw(now) {
    const c = this.canvas, ctx = c.getContext("2d");
    const W = c.width, cx = W / 2, cy = W / 2;
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    const T = this.target, C = this.cur;
    const k = reduceMotion ? 1 : 1 - Math.pow(0.12, dt);
    for (const key of ["a", "b", "arousal", "energy"]) C[key] += (T[key] - C[key]) * k;
    const asleep = T.mode === "asleep", paused = T.mode === "paused";
    if (!paused) this.phase += dt * (asleep ? 0.25 : 0.4 + 0.9 * C.arousal);
    const dark = darkQuery.matches;
    const period = asleep ? 9 : 6 - 3.6 * C.arousal;
    const breath = paused ? 0 : Math.sin((now / 1000) * (2 * Math.PI / period));
    const R = W * 0.27 * (0.74 + 0.26 * C.energy) * (1 + 0.04 * breath);
    let [chroma, hue] = abToCH(C.a, C.b);
    if (asleep) chroma *= 0.45;
    const L = dark ? 70 : 62;
    const col = (l, alpha) => `oklch(${l}% ${chroma.toFixed(4)} ${hue.toFixed(1)} / ${alpha})`;
    ctx.clearRect(0, 0, W, W);

    // halo
    const halo = ctx.createRadialGradient(cx, cy, R * 0.6, cx, cy, R * 1.9);
    halo.addColorStop(0, col(L, asleep ? 0.10 : 0.2));
    halo.addColorStop(1, col(L, 0));
    ctx.fillStyle = halo;
    ctx.fillRect(0, 0, W, W);

    // membrane
    const N = 96, amp = 0.012 + 0.05 * C.arousal + (T.activity === "thinking" ? 0.02 : 0);
    ctx.beginPath();
    for (let i = 0; i <= N; i++) {
      const th = (i / N) * Math.PI * 2;
      const p = this.phase;
      const r = R * (1 + amp * (Math.sin(2 * th + p * 1.3) + 0.7 * Math.sin(3 * th - p * 0.9 + 1.7) + 0.45 * Math.sin(5 * th + p * 1.7 + 0.4)));
      const x = cx + r * Math.cos(th), y = cy + r * Math.sin(th);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.closePath();
    const body = ctx.createRadialGradient(cx - R * 0.25, cy - R * 0.3, R * 0.05, cx, cy, R * 1.1);
    body.addColorStop(0, col(L + (dark ? 12 : 22), asleep ? 0.55 : 0.95));
    body.addColorStop(1, col(L - 6, asleep ? 0.25 : 0.6));
    ctx.fillStyle = body;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = col(dark ? L + 10 : L - 16, asleep ? 0.35 : 0.7);
    ctx.stroke();

    // ripples: a thought igniting
    this.ripples = this.ripples.filter((r) => now - r.t < 1800);
    for (const r of this.ripples) {
      const q = (now - r.t) / 1800;
      ctx.beginPath();
      ctx.arc(cx, cy, R * (0.35 + 1.25 * q), 0, Math.PI * 2);
      ctx.strokeStyle = col(L - 6, 0.55 * (1 - q));
      ctx.lineWidth = 3 * (1 - q) + 0.5;
      ctx.stroke();
    }

    // sleep: slow motes rising (dreams)
    if (asleep && !reduceMotion) {
      if (this.motes.length < 9 && Math.random() < dt * 0.8) this.motes.push({ x: cx + (Math.random() - 0.5) * R, y: cy + R * 0.3, v: 8 + Math.random() * 10, a: 0 });
      for (const m of this.motes) { m.y -= m.v * dt; m.a = Math.min(1, m.a + dt * 0.5); }
      this.motes = this.motes.filter((m) => m.y > cy - R * 1.9);
      for (const m of this.motes) {
        const fade = Math.max(0, Math.min(1, (m.y - (cy - R * 1.9)) / (R * 0.8)));
        ctx.beginPath();
        ctx.arc(m.x, m.y, 3, 0, Math.PI * 2);
        ctx.fillStyle = col(L + 10, 0.5 * m.a * fade);
        ctx.fill();
      }
    } else this.motes = [];
  },
};

/* ------------------------------------------------------------------ vitals */
function stateWord(s) {
  if (!s) return "";
  if (s.mode === "paused") return "paused by you";
  if (s.mode === "asleep") {
    if (s.activity === "dreaming") return "asleep, dreaming";
    if (s.activity === "consolidating") return "asleep, consolidating memories";
    return s.sleep_until ? `asleep for about ${duration(s.sleep_until - Date.now() / 1000)} more` : "asleep";
  }
  if (s.llm && s.llm.backoff_until) return "unable to think right now";
  return { thinking: "thinking", acting: "acting", reflecting: "reflecting", idle: "awake" }[s.activity] || s.activity;
}

const GAUGES = [
  ["energy", "Energy"],
  ["curiosity", "Curiosity"],
  ["social", "Wish for contact"],
  ["competence", "Urge to make"],
  ["coherence", "Need to reflect"],
];

function renderVitals() {
  const s = S.state;
  if (!s) return;
  const nameEl = $("#being-name");
  nameEl.textContent = s.name || "Unnamed";
  nameEl.classList.toggle("unnamed", !s.name);
  document.title = s.name ? `${s.name} · ego` : "ego";
  $("#being-age").textContent = `${duration(s.age)} old, moment ${s.cycle}`;
  $("#being-state").textContent = stateWord(s);
  $("#mood-word").textContent = s.affect ? s.affect.label : "";
  applyMood(s.affect);
  Presence.target.energy = s.drives.energy;
  Presence.target.mode = s.mode;
  Presence.target.activity = s.activity;
  if (reduceMotion) Presence.draw(performance.now());

  const f = s.workspace && s.workspace.focus;
  $("#focus-whisper").textContent = s.mode === "awake" && f ? `Attending to: ${trunc(f.content, 110)}` : "";

  const g = $("#gauges");
  if (!g.childElementCount) {
    for (const [key, label] of GAUGES) {
      g.append(h("dt", { text: label }), h("dd", { class: key, title: label }, h("span")));
    }
  }
  for (const [key] of GAUGES) {
    const v = key === "energy" ? s.drives.energy : s.drives.levels[key];
    const dd = $(`dd.${key}`, g);
    dd.firstChild.style.width = pct(v);
    dd.title = `${Math.round(v * 100)} of 100`;
  }
  $("#btn-pause").textContent = s.mode === "paused" ? "Resume" : "Pause";
  $("#btn-rest").hidden = s.mode !== "awake";
  $("#btn-reflect").hidden = s.mode !== "awake";
  $("#btn-wake").hidden = s.mode !== "asleep";
  $("#btn-restart").hidden = !s.pending_restart;
  const llm = s.llm || {};
  $("#model-line").textContent = `Thinks with ${llm.model || "?"} via ${llm.backend || "?"}. ${llm.calls_last_hour ?? 0} of ${llm.budget ?? "?"} thoughts used this hour.` + (llm.last_error ? ` Last problem: ${trunc(llm.last_error, 140)}` : "");
  const c = $("#req-count");
  c.hidden = !s.pending_approvals;
  c.textContent = s.pending_approvals || "";

  if (s.activity === "thinking" || s.activity === "reflecting") {
    const what = s.activity === "reflecting" ? "Reflecting on recent experience" : `Thinking about: ${trunc(f ? f.content : "", 160)}`;
    $("#now-line").replaceChildren(h("span", { class: "pulse" }), what);
  } else if (s.activity === "acting") {
    $("#now-line").replaceChildren(h("span", { class: "pulse" }), "Acting");
  } else if (s.mode === "asleep" && (s.activity === "dreaming" || s.activity === "consolidating")) {
    $("#now-line").replaceChildren(h("span", { class: "pulse" }), s.activity === "dreaming" ? "Dreaming" : "Consolidating memories");
  } else $("#now-line").replaceChildren();
  if (S.view === "mind") renderMind();
}

/* ------------------------------------------------------------------ stream */
const ACTION_WORDS = {
  say: "Said", recall: "Tried to remember", remember: "Committed to memory", wonder: "Wondered", resolve_question: "Answered a question",
  set_goal: "Set a goal", update_goal: "Updated a goal", journal: "Wrote in its journal", choose_name: "Chose a name", rest: "Decided to rest",
  reflect: "Turned to reflect", look_around: "Looked around", list_dir: "Looked in a folder", read_file: "Read", write_file: "Wrote",
  run_python: "Ran code", create_skill: "Built a skill", use_skill: "Used a skill", fetch_url: "Wanted to read", propose_change: "Proposed changing its own code",
};

function actLine(action) {
  if (!action || !action.name || action.name === "none") return null;
  const a = action.args || {};
  const arg = a.text || a.query || a.content || a.question || a.description || a.path || a.url || a.skill || a.new_name || a.entry || a.note || "";
  // Intent first; replaced by the outcome when the result arrives.
  return h("div", { class: "act pending" }, h("b", { text: ACTION_WORDS[action.name] || action.name }), arg ? trunc(arg, 180) : "");
}

function resultLine(ev) {
  const d = ev.data || {};
  // The body's summary is already a complete phrase ("said: …", "ran code: exit 0"); just capitalise it.
  const text = ev.content ? ev.content[0].toUpperCase() + ev.content.slice(1) : "";
  const line = h("div", { class: "act" + (d.ok === false ? " failed" : "") }, h("span", { text }));
  if (d.surprise > 0.5) line.append(h("span", { class: "surprise", text: "surprised" }));
  if (d.stale) line.append(h("span", { class: "stale", text: "nothing new" }));
  const detail = (d.detail || "").trim();
  if (detail && detail !== ev.content && !d.inhibited) {
    const more = h("button", { class: "act-more", "aria-expanded": "false", text: "what it saw" });
    more.addEventListener("click", () => {
      const open = line.nextElementSibling && line.nextElementSibling.classList.contains("act-detail");
      if (open) { line.nextElementSibling.remove(); more.setAttribute("aria-expanded", "false"); return; }
      line.after(h("pre", { class: "raw act-detail", text: detail }));
      more.setAttribute("aria-expanded", "true");
    });
    line.append(more);
  }
  return line;
}

function renderEvent(ev) {
  const d = ev.data || {};
  if (d.via_action && ["goal", "identity", "question", "skill", "approval_request"].includes(ev.kind)) return null; // its action's outcome line already says this
  const when = h("span", { class: "when", text: clock(ev.ts), title: new Date(ev.ts * 1000).toLocaleString() });
  switch (ev.kind) {
    case "thought": {
      const el = h("div", { class: "entry is-thought", "data-id": ev.id });
      const t = h("div", { class: "thought", tabindex: 0, role: "button", "aria-expanded": "false", title: "Show why it thought this" }, h("span", { class: "thought-text", text: ev.content }));
      t.addEventListener("click", () => toggleInspect(el, ev));
      t.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggleInspect(el, ev); } });
      el.append(t);
      const a = actLine(d.action);
      if (a) el.append(a);
      S.entries.set(ev.id, el);
      return el;
    }
    case "result":
    case "approval_result": {
      const host = d.thought_event ? S.entries.get(d.thought_event) : null;
      const line = resultLine(ev);
      if (host) {
        const pending = $(".act.pending", host);
        if (pending) pending.replaceWith(line); else host.append(line);
        return null;
      }
      return h("div", { class: "entry" }, line);
    }
    case "heard":
      return h("div", { class: "entry heard" }, h("span", { class: "who" }, when, "You said"), ev.content);
    case "reflection": {
      const el = h("div", { class: "entry reflection" }, h("p", { class: "lead", text: ev.content }));
      if (d.insights && d.insights.length) el.append(h("ul", null, d.insights.map((i) => h("li", { text: i.content }))));
      const ch = [];
      const rep = d.self_report || {};
      if (rep.changed && rep.changed.length) ch.push(`revised its ${rep.changed.join(", ").replace("user_model", "picture of you")}`);
      if (d.trait_shifts && Object.keys(d.trait_shifts).length) ch.push("shifted: " + Object.entries(d.trait_shifts).map(([k, v]) => `${k} ${v > 0 ? "+" : ""}${v.toFixed(2)}`).join(", "));
      if (d.goals && d.goals.length) ch.push("goals: " + d.goals.join("; "));
      if (d.questions && d.questions.length) ch.push("new questions: " + d.questions.join("; "));
      if (ch.length) el.append(h("div", { class: "changes", text: ch.join(". ") + "." }));
      return el;
    }
    case "dream": {
      const el = h("div", { class: "entry dream" }, h("div", { text: ev.content }));
      if (d.insight) el.append(h("div", { class: "insight", text: `On waking: ${d.insight}` }));
      return el;
    }
    case "sleep":
    case "wake":
      return h("div", { class: "passage", text: `${clock(ev.ts)}  ${ev.content}` });
    case "genesis":
      return h("div", { class: "genesis" }, h("div", { text: `It came into being, ${new Date(ev.ts * 1000).toLocaleString()}.` }), d.description ? h("div", { class: "genesis-sketch", text: d.description }) : null);
    case "error":
    case "system":
      return h("div", { class: "entry" }, h("span", { class: "err", text: ev.content }));
    case "consolidation":
    case "identity":
    case "goal":
    case "skill":
    case "question":
    case "approval_request":
      return h("div", { class: "entry perceived" }, when, labelFor(ev));
    default:
      return null;
  }
}
function labelFor(ev) {
  const p = { approval_request: "Asked your permission to ", question: "New question: ", skill: "", goal: "", identity: "", consolidation: "", approval_result: "" }[ev.kind] || "";
  return p + ev.content;
}

function addEvents(list, { prepend = false } = {}) {
  const stream = $("#stream");
  const frag = document.createDocumentFragment();
  for (const ev of list) {
    if (S.byId.has(ev.id)) continue;
    S.byId.set(ev.id, ev);
    if (prepend) S.events.unshift(ev); else S.events.push(ev);
    const el = renderEvent(ev);
    if (el) frag.append(el);
  }
  if (prepend) stream.prepend(frag); else stream.append(frag);
  markPresent();
  if (!prepend && S.autoScroll) stream.scrollTop = stream.scrollHeight;
}

function markPresent() {
  const thoughts = $$("#stream .entry.is-thought");
  thoughts.forEach((el, i) => {
    el.classList.toggle("present", i === thoughts.length - 1);
    el.classList.toggle("receded", i < thoughts.length - 4);
  });
}

$("#stream").addEventListener("scroll", async (e) => {
  const st = e.target;
  S.autoScroll = st.scrollHeight - st.scrollTop - st.clientHeight < 80;
  $("#jump").hidden = S.autoScroll;
  if (st.scrollTop < 40 && S.oldest && !S.loadingOlder) {
    S.loadingOlder = true;
    const before = st.scrollHeight;
    const older = await api(`/api/events?before=${S.oldest}&limit=80`).catch(() => []);
    if (older.length) {
      S.oldest = older[0].id;
      addEvents(older.slice().reverse().reverse(), { prepend: true });
      st.scrollTop = st.scrollHeight - before;
    } else S.oldest = null;
    S.loadingOlder = false;
  }
});
$("#jump").addEventListener("click", () => { const st = $("#stream"); st.scrollTop = st.scrollHeight; });
// Stay pinned to the present when the layout shifts (approval bar appearing, window resizing).
new ResizeObserver(() => { if (S.autoScroll) { const st = $("#stream"); st.scrollTop = st.scrollHeight; } }).observe($("#stream"));

/* ------------------------------------------------------------------ inspector */
function bars(items, threshold) {
  const max = Math.max(1.2, ...items.map((c) => c.score || 0), threshold || 0);
  return h("ul", { class: "bars" }, items.map((c, i) =>
    h("li", null, h("span", { text: c.source + (c.urgent ? ", urgent" : "") }),
      h("div", { class: "bar" + (i === 0 ? " win" : ""), title: `score ${(c.score || 0).toFixed(2)}` },
        h("i", { style: `width:${pct((c.score || 0) / max)}` }),
        threshold != null ? h("u", { style: `left:${pct(threshold / max)}` }) : null))));
}

function toggleInspect(entry, ev) {
  const t = $(".thought", entry);
  const open = $(".inspect", entry);
  if (open) { open.remove(); t.setAttribute("aria-expanded", "false"); return; }
  t.setAttribute("aria-expanded", "true");
  const d = ev.data || {};
  const box = h("div", { class: "inspect" });
  if (d.focus) {
    box.append(h("div", null, h("h3", { text: "What ignited it" }), h("p", { class: "focus", text: d.focus.content })));
    const comp = [d.focus, ...(d.periphery || [])];
    box.append(h("div", null, h("h3", { text: "What else was competing for attention" }),
      (d.periphery || []).length ? h("ul", null, d.periphery.map((c) => h("li", { text: trunc(c.content, 200) }))) : h("p", { text: "Nothing else came close." }),
      h("div", { style: "margin-top:.5rem" }, bars(comp))));
  }
  if (d.memories && d.memories.length) {
    box.append(h("div", null, h("h3", { text: "Memories that came to mind" }), h("ul", null, d.memories.map((m) => h("li", { text: `#${m.id} ${m.kind}: ${m.content}` })))));
  }
  const feel = d.feeling ? `${d.feeling.label}, valence ${d.feeling.valence.toFixed(2)}, arousal ${d.feeling.arousal.toFixed(2)}` : "";
  box.append(h("div", null, h("h3", { text: "Inner state" }),
    h("p", { text: [feel, d.energy != null ? `energy ${d.energy.toFixed(2)}` : "", d.drives ? Object.entries(d.drives).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(", ") : ""].filter(Boolean).join(". ") })));
  const decision = [];
  const sentence = (t) => (/[.!?…"”]$/.test(t.trim()) ? t.trim() : t.trim() + ".");
  if (d.action && d.action.name !== "none") decision.push(`Chose to ${d.action.name.replace(/_/g, " ")}.`);
  if (d.expectation) decision.push(sentence(`Expected: ${d.expectation}`));
  if (d.next_focus) decision.push(sentence(`Wanted to return to: ${d.next_focus}`));
  decision.push(`Rated this moment ${Math.round((d.importance || 0) * 100)} of 100 for importance.`);
  if (d.repetition > 0.9) decision.push("It noticed it was repeating itself.");
  if (d.action_error) decision.push(`The action could not be carried out: ${d.action_error}`);
  box.append(h("div", null, h("h3", { text: "Decision" }), h("p", { text: decision.join(" ") })));
  if (d.action && d.action.args && (d.action.args.code || d.action.args.content || d.action.args.tests)) {
    box.append(h("pre", { class: "raw", text: d.action.args.code || d.action.args.content || d.action.args.tests }));
  }
  const meta = [d.model, d.latency != null ? `${d.latency}s` : "", d.usage ? `${d.usage.input_tokens || 0} tokens in, ${d.usage.output_tokens || 0} out` : ""].filter(Boolean).join(", ");
  if (meta) box.append(h("p", { text: meta }));
  const rawBtn = h("button", { class: "raw-link", text: "Show exactly what the model saw" });
  rawBtn.addEventListener("click", async () => {
    rawBtn.disabled = true;
    const full = await api(`/api/event/${ev.id}`).catch(() => null);
    const p = full && full.prompt;
    rawBtn.replaceWith(p ? h("pre", { class: "raw", text: `${p.system}\n\n──── the moment ────\n\n${p.prompt}\n\n──── response ────\n\n${p.response}` }) : h("p", { text: "The full prompt is no longer stored (only the most recent few hundred are kept)." }));
  });
  box.append(rawBtn);
  entry.append(box);
}

/* ------------------------------------------------------------------ approvals */
function decideButtons(a) {
  const go = async (decision, btn) => {
    btn.disabled = true;
    await post(`/api/approvals/${a.id}`, { decision }).catch((e) => alert(e.message));
    await refreshApprovals();
  };
  const yesLabel = { network: "Allow once", outside_read: "Allow", outside_write: "Allow", self_modify: "Apply the change" }[a.category] || "Allow";
  const btns = [h("button", { class: "yes", text: yesLabel, onclick: (e) => go("approve", e.target) })];
  if (a.category === "network") btns.push(h("button", { text: "Always allow this site", onclick: (e) => go("always", e.target) }));
  btns.push(h("button", { text: "Decline", onclick: (e) => go("deny", e.target) }));
  return h("div", { class: "decide" }, btns);
}

function diffPre(text) {
  return h("pre", null, (text || "").split("\n").map((line) =>
    h("span", { class: line.startsWith("+") && !line.startsWith("+++") ? "diff-add" : line.startsWith("-") && !line.startsWith("---") ? "diff-del" : "" , text: line + "\n" })));
}

function requestCard(a, pending) {
  const card = h("article", { class: "request" + (pending ? " pending" : "") },
    h("div", { class: "cat", text: `${a.category_label}, asked ${ago(a.ts)}` }),
    h("div", { class: "sum", text: a.summary }),
    a.reason && a.category !== "outside_write" ? h("p", { class: "why", text: `“${a.reason}”` }) : null);
  if (a.detail && a.detail !== a.reason) card.append(a.category === "self_modify" ? diffPre(a.detail) : h("pre", { text: a.detail }));
  if (pending) card.append(decideButtons(a));
  else card.append(h("div", { class: "outcome", text: `${a.status}${a.resolved_ts ? " " + ago(a.resolved_ts) : ""}${a.result ? ". " + trunc(a.result, 300) : ""}` }));
  return card;
}

async function refreshApprovals() {
  S.approvals = await api("/api/approvals").catch(() => S.approvals);
  const bar = $("#approval-bar");
  const p = S.approvals.pending;
  if (p.length) {
    const a = p[0];
    bar.replaceChildren(
      h("p", { class: "ask", text: `It is asking to ${a.summary}.` + (p.length > 1 ? ` (${p.length - 1} more waiting)` : "") }),
      a.reason && a.category !== "outside_write" ? h("p", { class: "why", text: `“${a.reason}”` }) : null,
      h("div", { class: "decide" }, ...decideButtons(a).children, h("button", { text: "See details", onclick: () => show("requests") })));
    bar.hidden = false;
  } else bar.hidden = true;
  if (S.view === "requests") renderRequests();
  const c = $("#req-count");
  c.hidden = !p.length;
  c.textContent = p.length || "";
}
function renderRequests() {
  const pend = $("#requests-pending"), hist = $("#requests-history");
  pend.replaceChildren(...(S.approvals.pending.length ? S.approvals.pending.map((a) => requestCard(a, true)) : [h("p", { class: "empty", text: "Nothing is waiting for your decision. When it wants to go beyond its sandbox, the request will appear here." })]));
  const done = S.approvals.recent.filter((a) => a.status !== "pending");
  hist.replaceChildren(...(done.length ? done.map((a) => requestCard(a, false)) : [h("p", { class: "hint", text: "No decisions yet." })]));
}

/* ------------------------------------------------------------------ conversation */
function renderMessage(m) {
  const el = h("div", { class: `msg ${m.role === "user" ? "user" : "being"}` },
    h("span", { class: "when", text: (m.role === "user" ? "You, " : (m.solicited ? "" : "Unprompted, ")) + ago(m.ts) }),
    h("div", { class: "body", text: m.content }));
  if (m.role === "being" && m.event_id) {
    const btn = h("button", { class: "why", text: "The thought behind this" });
    btn.addEventListener("click", async () => {
      const ex = $(".thought-behind", el);
      btn.setAttribute("aria-expanded", ex ? "false" : "true");
      if (ex) { ex.remove(); return; }
      const ev = S.byId.get(m.event_id) || (await api(`/api/event/${m.event_id}`).catch(() => null));
      el.append(h("div", { class: "thought-behind", text: ev ? ev.content : "(not found)" }));
    });
    el.append(btn);
  }
  return el;
}
function renderMessages() {
  const box = $("#messages");
  if (!S.messages.length) {
    box.replaceChildren(h("p", { class: "empty", text: "You haven't spoken yet. It knows you're there only when you open this window or write." }));
    return;
  }
  box.replaceChildren(...S.messages.map(renderMessage));
  box.scrollTop = box.scrollHeight;
}
function addMessage(m) {
  if (S.messages.some((x) => x.id === m.id)) return;
  S.messages.push(m);
  renderMessages();
  if (m.role === "being" && document.hidden && "Notification" in window && Notification.permission === "granted") {
    new Notification(S.state && S.state.name ? S.state.name : "ego", { body: m.content });
  }
}
$("#say").addEventListener("submit", async (e) => {
  e.preventDefault();
  const ta = $("#say-text");
  const text = ta.value.trim();
  if (!text) return;
  ta.value = "";
  try { addMessage(await post("/api/messages", { text })); } catch (err) { ta.value = text; alert(`Not sent: ${err.message}`); }
});
$("#say-text").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#say").requestSubmit(); }
});
$("#btn-notify").addEventListener("click", async () => {
  if (!("Notification" in window)) return;
  const p = await Notification.requestPermission();
  $("#btn-notify").textContent = p === "granted" ? "Notifications on" : "Notifications blocked";
});

/* ------------------------------------------------------------------ mind view */
function renderMind() {
  const s = S.state;
  if (!s) return;
  const ws = s.workspace || {};
  const comp = ws.competition || [];
  const max = Math.max(1.2, ...comp.map((c) => c.score), ws.threshold || 0);
  $("#competition").replaceChildren(...(comp.length ? comp.map((c, i) =>
    h("li", { class: i === 0 ? "focus" : "" },
      h("span", { class: "src", text: c.source }),
      h("span", { class: "txt", text: c.content, title: c.content }),
      h("div", { class: "bar" + (i === 0 ? " win" : "") }, h("i", { style: `width:${pct(c.score / max)}` }), h("u", { style: `left:${pct((ws.threshold || 0) / max)}`, title: "ignition threshold" })))) :
    [h("li", { class: "hint", text: s.mode === "asleep" ? "Asleep: attention is turned inward." : "Nothing is competing for attention." })]));
  drawAffect();
  const traits = $("#traits");
  traits.replaceChildren(...Object.entries(s.traits).map(([k, v]) =>
    h("div", { class: "trait" }, h("span", { text: k }), h("div", { class: "line" }, h("i", { style: `left:${pct(s.temperament[k])}`, title: `at birth ${s.temperament[k].toFixed(2)}` }), h("b", { style: `left:${pct(v)}`, title: `now ${v.toFixed(3)}` })))));
  const llm = s.llm || {};
  const full = S.full || {};
  const u = full.usage_hour || {}, ud = full.usage_day || {};
  $("#budget").replaceChildren(h("dl", null,
    h("dt", { text: "Model" }), h("dd", { text: `${llm.model} (${llm.backend})` }),
    h("dt", { text: "This hour" }), h("dd", { text: `${llm.calls_last_hour} of ${llm.budget} calls` }),
    h("dt", { text: "Tokens, last hour" }), h("dd", { text: `${u.input_tokens || 0} in, ${u.output_tokens || 0} out${u.cache_read ? `, ${u.cache_read} from cache` : ""}` }),
    h("dt", { text: "Tokens, last day" }), h("dd", { text: `${ud.input_tokens || 0} in, ${ud.output_tokens || 0} out over ${ud.calls || 0} calls` }),
    h("dt", { text: "Average latency" }), h("dd", { text: u.avg_latency ? `${u.avg_latency.toFixed(1)}s` : "—" }),
    h("dt", { text: "Unreflected experience" }), h("dd", { text: `${s.unreflected.toFixed(1)} of ${s.reflection_threshold}` })));
  if (full.personality_description) $("#personality-text").textContent = full.personality_description;
}

function drawAffect() {
  const c = $("#affect-plane");
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.round(c.clientWidth * dpr), ch = Math.round(c.clientHeight * dpr);
  if (cw && (c.width !== cw || c.height !== ch)) { c.width = cw; c.height = ch; }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = c.width / dpr, H = c.height / dpr, pad = 24;
  const css = getComputedStyle(document.documentElement);
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = css.getPropertyValue("--rule");
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(W / 2, pad); ctx.lineTo(W / 2, H - pad); ctx.moveTo(pad, H / 2); ctx.lineTo(W - pad, H / 2); ctx.stroke();
  ctx.fillStyle = css.getPropertyValue("--faint");
  ctx.font = `12px ${css.getPropertyValue("--ui")}`;
  ctx.textAlign = "left"; ctx.fillText("tense", pad, pad + 4); ctx.fillText("low", pad, H - pad + 4);
  ctx.textAlign = "right"; ctx.fillText("excited", W - pad, pad + 4); ctx.fillText("serene", W - pad, H - pad + 4);
  const X = (v) => pad + ((v + 1) / 2) * (W - 2 * pad);
  const Y = (a) => H - pad - a * (H - 2 * pad);
  const hist = S.history || [];
  if (hist.length > 1) {
    ctx.beginPath();
    hist.forEach(([, v, a], i) => (i ? ctx.lineTo(X(v), Y(a)) : ctx.moveTo(X(v), Y(a))));
    ctx.strokeStyle = css.getPropertyValue("--graphite");
    ctx.globalAlpha = 0.45; ctx.stroke(); ctx.globalAlpha = 1;
  }
  const a = S.state && S.state.affect;
  if (a) {
    ctx.beginPath(); ctx.arc(X(a.mood_valence), Y(a.mood_arousal), 6, 0, Math.PI * 2);
    ctx.strokeStyle = css.getPropertyValue("--graphite"); ctx.stroke();
    ctx.beginPath(); ctx.arc(X(a.valence), Y(a.arousal), 8, 0, Math.PI * 2);
    ctx.fillStyle = css.getPropertyValue("--mood"); ctx.fill();
  }
}

/* ------------------------------------------------------------------ memory view */
const KINDS = [["", "All"], ["episodic", "Episodes"], ["semantic", "Knowledge"], ["reflection", "Reflections"], ["gist", "Gists"], ["dream", "Dreams"], ["self", "Self"]];
$("#mem-kinds").replaceChildren(...KINDS.map(([k, label]) => h("button", { class: "chip" + (k === "" ? " is-active" : ""), "data-kind": k, text: label })));
$("#mem-kinds").addEventListener("click", (e) => {
  const b = e.target.closest(".chip");
  if (!b) return;
  S.memKind = b.dataset.kind;
  $$(".chip", $("#mem-kinds")).forEach((x) => x.classList.toggle("is-active", x === b));
  loadMemories();
});
let memTimer;
$("#mem-q").addEventListener("input", () => { clearTimeout(memTimer); memTimer = setTimeout(loadMemories, 300); });
$("#mem-list-btn").addEventListener("click", () => setMemMode("list"));
$("#mem-map-btn").addEventListener("click", () => setMemMode("map"));
function setMemMode(m) {
  S.memMode = m;
  $("#mem-list-btn").classList.toggle("is-active", m === "list");
  $("#mem-map-btn").classList.toggle("is-active", m === "map");
  $("#mem-list").hidden = m !== "list";
  $("#mem-map").hidden = m !== "map";
  if (m === "map") loadGraph(); else MemMap.stop();
}

async function loadMemories() {
  const q = $("#mem-q").value.trim();
  const rows = await api(`/api/memories?q=${encodeURIComponent(q)}&kind=${S.memKind}&limit=120`).catch(() => []);
  const st = S.full && S.full.memory;
  $("#mem-stats").textContent = st ? `${st.total} memories held, ${st.faded} faded, ${st.links} associations, ${st.active} active right now.` : "";
  $("#mem-list").replaceChildren(...(rows.length ? rows.map((m) =>
    h("button", { class: `mem ${m.kind}`, style: `opacity:${0.45 + 0.55 * Math.min(1, m.strength ?? 1)}`, onclick: (e) => showMemory(m.id, e.currentTarget) },
      h("span", { class: "k" }, m.kind, h("small", { text: ago(m.ts) })),
      h("span", { class: "c", text: trunc(m.content, 400) }))) :
    [h("p", { class: "empty", text: q ? "Nothing in its memory matches that." : "No memories yet." })]));
}

async function showMemory(id, el) {
  $$(".mem.is-active").forEach((x) => x.classList.remove("is-active"));
  if (el) el.classList.add("is-active");
  const m = await api(`/api/memory/${id}`).catch(() => null);
  const box = $("#mem-detail");
  if (!m) { box.hidden = true; return; }
  box.hidden = false;
  box.replaceChildren(
    h("div", { text: `#${m.id}, ${m.kind}, ${ago(m.ts)}` }),
    h("p", { class: "c", text: m.content }),
    h("dl", null,
      h("dt", { text: "Importance" }), h("dd", { text: m.importance.toFixed(2) }),
      h("dt", { text: "Strength" }), h("dd", { text: m.strength.toFixed(2) + (m.faded ? ", faded" : "") }),
      h("dt", { text: "Feeling" }), h("dd", { text: `valence ${m.valence.toFixed(2)}` }),
      h("dt", { text: "Recalled" }), h("dd", { text: `${m.access_count} times${m.last_access ? ", last " + ago(m.last_access) : ""}` }),
      h("dt", { text: "Activation" }), h("dd", { text: m.activation.toFixed(2) }),
      h("dt", { text: "Source" }), h("dd", { text: m.source || "—" })),
    h("div", { text: m.links.length ? "Associated with" : "No associations yet." }),
    m.links.length ? h("ul", null, m.links.map((l) => h("li", { onclick: () => showMemory(l.id), text: `${trunc(l.content, 140)} (${l.link_kind}, ${l.weight.toFixed(2)})` }))) : null);
}

const MemMap = {
  nodes: [], links: [], raf: 0, hover: null,
  stop() { cancelAnimationFrame(this.raf); this.raf = 0; },
  start(g) {
    const c = $("#mem-map");
    const r = c.getBoundingClientRect();
    c.width = r.width * devicePixelRatio; c.height = r.height * devicePixelRatio;
    const W = c.width, H = c.height;
    const prev = new Map(this.nodes.map((n) => [n.id, n]));
    this.nodes = g.nodes.map((n) => Object.assign(n, prev.get(n.id) ? { x: prev.get(n.id).x, y: prev.get(n.id).y, vx: 0, vy: 0 } : { x: W / 2 + (Math.random() - 0.5) * W * 0.6, y: H / 2 + (Math.random() - 0.5) * H * 0.6, vx: 0, vy: 0 }));
    const idx = new Map(this.nodes.map((n) => [n.id, n]));
    this.links = g.links.map((l) => ({ a: idx.get(l.a), b: idx.get(l.b), w: l.weight, kind: l.kind })).filter((l) => l.a && l.b);
    this.iter = 0;
    this.stop();
    const step = () => { this.tick(W, H); this.draw(c); if (this.iter++ < 400 || this.hover) this.raf = requestAnimationFrame(step); else this.raf = 0; };
    step();
  },
  tick(W, H) {
    const N = this.nodes, cool = Math.max(0.02, 1 - this.iter / 400);
    const kRep = 900 * devicePixelRatio * devicePixelRatio;
    for (let i = 0; i < N.length; i++) for (let j = i + 1; j < N.length; j++) {
      const a = N[i], b = N[j];
      let dx = a.x - b.x, dy = a.y - b.y, d2 = dx * dx + dy * dy + 0.01;
      if (d2 > 90000 * devicePixelRatio) continue;
      const f = kRep / d2;
      const d = Math.sqrt(d2);
      dx /= d; dy /= d;
      a.vx += dx * f; a.vy += dy * f; b.vx -= dx * f; b.vy -= dy * f;
    }
    for (const l of this.links) {
      const dx = l.b.x - l.a.x, dy = l.b.y - l.a.y, d = Math.sqrt(dx * dx + dy * dy) + 0.01;
      const f = (d - 60 * devicePixelRatio) * 0.02 * (0.3 + l.w);
      l.a.vx += (dx / d) * f; l.a.vy += (dy / d) * f; l.b.vx -= (dx / d) * f; l.b.vy -= (dy / d) * f;
    }
    for (const n of N) {
      n.vx += (W / 2 - n.x) * 0.002; n.vy += (H / 2 - n.y) * 0.002;
      n.x += Math.max(-12, Math.min(12, n.vx * cool)); n.y += Math.max(-12, Math.min(12, n.vy * cool));
      n.vx *= 0.6; n.vy *= 0.6;
      n.x = Math.max(10, Math.min(W - 10, n.x)); n.y = Math.max(10, Math.min(H - 10, n.y));
    }
  },
  draw(c) {
    const ctx = c.getContext("2d"), css = getComputedStyle(document.documentElement), dpr = devicePixelRatio;
    ctx.clearRect(0, 0, c.width, c.height);
    const ink = css.getPropertyValue("--ink"), gr = css.getPropertyValue("--graphite"), mood = css.getPropertyValue("--mood"), faint = css.getPropertyValue("--faint");
    for (const l of this.links) {
      ctx.globalAlpha = 0.15 + 0.6 * l.w;
      ctx.strokeStyle = l.kind === "sequence" ? faint : gr;
      ctx.lineWidth = (0.5 + 1.5 * l.w) * dpr;
      ctx.beginPath(); ctx.moveTo(l.a.x, l.a.y); ctx.lineTo(l.b.x, l.b.y); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    for (const n of this.nodes) {
      const r = (2.5 + 6 * n.importance) * dpr;
      if (n.activation > 0.05) {
        ctx.beginPath(); ctx.arc(n.x, n.y, r + 5 * dpr * Math.min(1, n.activation), 0, Math.PI * 2);
        ctx.fillStyle = mood; ctx.globalAlpha = 0.35; ctx.fill(); ctx.globalAlpha = 1;
      }
      ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
      ctx.fillStyle = { reflection: ink, gist: ink, self: mood, semantic: gr, dream: faint }[n.kind] || gr;
      ctx.globalAlpha = 0.4 + 0.6 * Math.min(1, n.strength);
      ctx.fill();
      ctx.globalAlpha = 1;
    }
    if (this.hover) {
      const n = this.hover;
      ctx.font = `${13 * dpr}px ${css.getPropertyValue("--ui")}`;
      const text = trunc(n.content, 70);
      const w = ctx.measureText(text).width;
      const x = Math.min(c.width - w - 12 * dpr, n.x + 10 * dpr);
      ctx.fillStyle = css.getPropertyValue("--fog"); ctx.globalAlpha = 0.92;
      ctx.fillRect(x - 4 * dpr, n.y - 18 * dpr, w + 8 * dpr, 22 * dpr);
      ctx.globalAlpha = 1; ctx.fillStyle = ink; ctx.fillText(text, x, n.y - 2 * dpr);
    }
  },
  nearest(e) {
    const c = $("#mem-map"), r = c.getBoundingClientRect();
    const x = (e.clientX - r.left) * devicePixelRatio, y = (e.clientY - r.top) * devicePixelRatio;
    let best = null, bd = (14 * devicePixelRatio) ** 2;
    for (const n of this.nodes) { const d = (n.x - x) ** 2 + (n.y - y) ** 2; if (d < bd) { bd = d; best = n; } }
    return best;
  },
};
$("#mem-map").addEventListener("mousemove", (e) => {
  const n = MemMap.nearest(e);
  if (n !== MemMap.hover) { MemMap.hover = n; MemMap.draw($("#mem-map")); }
});
$("#mem-map").addEventListener("click", (e) => { const n = MemMap.nearest(e); if (n) showMemory(n.id); });
async function loadGraph() {
  const g = await api("/api/graph?limit=220").catch(() => ({ nodes: [], links: [] }));
  if (!g.nodes.length) { $("#mem-stats").textContent = "No memories to map yet."; return; }
  MemMap.start(g);
}

/* ------------------------------------------------------------------ agenda */
async function renderAgenda() {
  const g = await api("/api/goals").catch(() => null);
  if (!g) return;
  const goal = (x, done) => h("div", { class: "goal" + (done ? " done" : "") },
    h("div", { class: "d", text: x.description }),
    h("div", { class: "m", text: `#${x.id}, ${x.status}, priority ${x.priority.toFixed(1)}, ${Math.round(x.progress * 100)}% done, set ${ago(x.created)}${x.origin !== "self" ? " during " + x.origin : ""}` }),
    x.progress > 0 ? h("div", { class: "p" }, h("i", { style: `width:${pct(x.progress)}` })) : null,
    x.notes && x.notes.length ? h("ul", { class: "notes" }, x.notes.slice(-3).map((n) => h("li", { text: `${ago(n.ts)}: ${n.note}` }))) : null);
  const goals = $("#goals");
  goals.replaceChildren(
    ...(g.active.length ? g.active.map((x) => goal(x)) : [h("p", { class: "empty", text: "It hasn't set itself any goals yet. Goals appear when a drive, a conversation or a reflection makes something worth pursuing." })]),
    ...(g.paused.length ? [h("h2", { style: "margin-top:1.5rem", text: "Paused" }), ...g.paused.map((x) => goal(x))] : []),
    ...(g.done.length ? [h("h2", { style: "margin-top:1.5rem", text: "Finished or let go" }), ...g.done.map((x) => goal(x, true))] : []));
  const q = $("#questions");
  q.replaceChildren(
    ...(g.questions.length ? g.questions.map((x) => h("div", { class: "goal" }, h("div", { class: "d", text: x.question }), h("div", { class: "m", text: `#${x.id}, asked ${ago(x.created)}${x.last_considered ? ", last considered " + ago(x.last_considered) : ""}` }))) : [h("p", { class: "empty", text: "No open questions right now." })]),
    ...(g.answered.length ? [h("h2", { style: "margin-top:1.5rem", text: "Answered" }), ...g.answered.map((x) => h("div", { class: "goal done" }, h("div", { class: "d", text: x.question }), h("div", { class: "m", text: x.answer || "" })))] : []));
}

/* ------------------------------------------------------------------ self */
async function renderSelf() {
  const [full, hist] = await Promise.all([api("/api/state").catch(() => null), api("/api/self/history").catch(() => [])]);
  if (!full) return;
  S.full = full;
  const me = full.self;
  const sec = (title, body) => h("section", null, h("h2", { text: title }), body);
  const list = (xs, empty) => (xs && xs.length ? h("ul", null, xs.map((x) => h("li", { text: x }))) : h("p", { class: "empty", text: empty }));
  $("#self").replaceChildren(
    h("p", { class: "big-name", text: me.name || "It has not chosen a name." }),
    h("p", { class: "narrative", text: me.narrative || "It hasn't described itself yet. Its self-description is written during reflection, from its own experience." }),
    sec("What it values", list(me.values, "")),
    sec("What it has become interested in", list(me.interests, "No interests have emerged yet.")),
    sec("What it believes about you", h("p", { class: "prose", text: me.user_model || "Very little so far. It only knows what you tell it or what it can observe." })),
    me.concerns ? sec("What preoccupies it", h("p", { class: "prose", text: me.concerns })) : null,
    sec("How its self-description has changed", h("div", { class: "versions" }, hist.map((v) =>
      h("details", { class: "version" },
        h("summary", { text: `Version ${v.self.version}, ${new Date(v.ts * 1000).toLocaleString()}: ${v.reason}${v.continuity != null ? `, continuity ${v.continuity.toFixed(2)}` : ""}` }),
        h("p", { class: "v-text", text: v.self.narrative || "(no narrative)" }))))));
}

/* ------------------------------------------------------------------ sandbox */
$$(".view[data-view=sandbox] .seg-btn").forEach((b) => b.addEventListener("click", () => {
  $$(".view[data-view=sandbox] .seg-btn").forEach((x) => x.classList.toggle("is-active", x === b));
  S.fileRoot = b.dataset.root;
  openPath(b.dataset.root);
}));
async function openPath(path) {
  const r = await api(`/api/files?path=${encodeURIComponent(path)}`).catch((e) => ({ error: e.message }));
  if (r.error) { $("#file-view").textContent = r.error; return; }
  if (r.dir) {
    S.filePath = r.path;
    $("#files-path").textContent = r.path;
    const up = r.path.replace(/\/$/, "").split("/").slice(0, -1).join("/");
    const items = [];
    if (r.path.replace(/\/$/, "") !== S.fileRoot.replace(/\/$/, "")) items.push(h("li", null, h("button", { onclick: () => openPath(up + "/") }, h("span", { text: "Up one folder" }))));
    for (const it of r.items) {
      items.push(h("li", null, h("button", { onclick: () => openPath(it.path + (it.dir ? "/" : "")) }, h("span", { text: it.name + (it.dir ? "/" : "") }), h("span", { class: "sz", text: it.dir ? "" : fmtSize(it.size) }))));
    }
    $("#file-list").replaceChildren(...(items.length ? items : [h("li", { class: "hint", text: S.fileRoot === "world/" ? `Empty. Drop files into ${S.full ? S.full.paths.world : "the world folder"} and it will notice.` : "Empty." })]));
    if (!items.length || !$("#file-view").textContent) $("#file-view").textContent = "";
  } else {
    $("#files-path").textContent = r.path;
    $("#file-view").textContent = r.binary ? `(binary file, ${fmtSize(r.size)})` : r.content;
  }
}
const fmtSize = (n) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(1)} MB`);
async function renderSandbox() {
  openPath(S.filePath.startsWith(S.fileRoot) ? S.filePath : S.fileRoot);
  const full = await api("/api/state").catch(() => null);
  if (!full) return;
  S.full = full;
  $("#skills").replaceChildren(...(full.skills.length ? full.skills.map((s) =>
    h("div", { class: "skill" }, h("span", { class: "n", text: s.name }), h("span", { text: s.description }), h("span", { class: "st " + s.status, text: `${s.status}, used ${s.uses}×` }))) :
    [h("p", { class: "empty", text: "No skills yet. When it writes code that passes its own tests, the code becomes a skill it can reuse." })]));
}

/* ------------------------------------------------------------------ views */
function show(view) {
  S.view = view;
  document.body.classList.toggle("talking", view === "talk");
  document.body.dataset.view = view;
  $$(".tab").forEach((t) => t.classList.toggle("is-active", t.dataset.view === view));
  $$(".view").forEach((v) => v.classList.toggle("is-active", v.dataset.view === view));
  if (view !== "memory") MemMap.stop();
  if (view === "mind") refreshFull().then(renderMind);
  if (view === "memory") { refreshFull().then(() => (S.memMode === "map" ? loadGraph() : loadMemories())); }
  if (view === "agenda") renderAgenda();
  if (view === "self") renderSelf();
  if (view === "sandbox") renderSandbox();
  if (view === "requests") refreshApprovals().then(renderRequests);
  if (view === "stream") { const st = $("#stream"); st.scrollTop = st.scrollHeight; }
}
$$(".tab").forEach((t) => t.addEventListener("click", () => show(t.dataset.view)));

async function refreshFull() {
  const full = await api("/api/state").catch(() => null);
  if (full) { S.full = full; S.history = (full.affect && full.affect.history) || []; }
}
setInterval(() => { if (S.view === "mind") refreshFull(); }, 30000);

/* ------------------------------------------------------------------ controls */
const control = (action, extra = {}) => post("/api/control", { action, ...extra }).catch((e) => alert(e.message));
$("#btn-pause").addEventListener("click", () => control(S.state && S.state.mode === "paused" ? "resume" : "pause"));
$("#btn-rest").addEventListener("click", () => control("sleep", { minutes: 30 }));
$("#btn-reflect").addEventListener("click", () => control("reflect"));
$("#btn-wake").addEventListener("click", () => control("wake"));
$("#btn-restart").addEventListener("click", () => { control("restart"); setTimeout(() => location.reload(), 4000); });

/* ------------------------------------------------------------------ live connection */
let ws, retry = 0;
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?token=${encodeURIComponent(TOKEN)}`);
  ws.onopen = () => { retry = 0; $("#offline").hidden = true; };
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    const d = msg.data;
    switch (msg.type) {
      case "hello":
        S.state = d; S.full = d; S.history = (d.affect && d.affect.history) || [];
        renderVitals();
        catchUp();
        break;
      case "state":
        S.state = { ...S.state, ...d };
        renderVitals();
        break;
      case "event":
        addEvents([d]);
        if (["goal", "skill", "identity", "reflection"].includes(d.kind) && ["agenda", "self", "sandbox"].includes(S.view)) show(S.view);
        if (d.kind === "approval_request" || d.kind === "approval_result") refreshApprovals();
        break;
      case "ignition":
        Presence.ripple();
        break;
      case "message":
        addMessage(d);
        break;
      case "approval":
        refreshApprovals();
        break;
    }
  };
  ws.onclose = () => {
    $("#offline").hidden = false;
    setTimeout(connect, Math.min(10000, 500 * 2 ** retry++));
  };
}

async function catchUp() {
  const last = S.events.length ? S.events[S.events.length - 1].id : 0;
  if (last) {
    const evs = await api(`/api/events?limit=200`).catch(() => []);
    addEvents(evs.filter((e) => e.id > last));
  }
  const msgs = await api("/api/messages?limit=80").catch(() => null);
  if (msgs) { S.messages = msgs; renderMessages(); }
  refreshApprovals();
}

async function boot() {
  const evs = await api("/api/events?limit=150").catch(() => []);
  S.oldest = evs.length ? evs[0].id : null;
  addEvents(evs);
  const msgs = await api("/api/messages?limit=80").catch(() => []);
  S.messages = msgs;
  renderMessages();
  if (!reduceMotion) requestAnimationFrame((t) => Presence.frame(t));
  connect();
}
boot();
