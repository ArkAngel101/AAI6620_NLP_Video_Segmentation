/**
 * Lecture Navigator plugin (OWNER: Abhishek) -- dependency-free ES module.
 *
 *   import { mountNavigator, Html5Player, YouTubePlayer } from "./lecture-navigator.js";
 *   const player = new Html5Player(document.querySelector("video"));
 *   mountNavigator(document.querySelector("#ln"), { apiBase, lectureId, player });
 *
 * Talks to the FastAPI backend (docs/interfaces.md):
 *   POST /search                  {query, lecture_id, top_k, method} -> ranked segments
 *   GET  /lectures/{id}/segments  -> chapter list + boundary ticks on the timeline
 * and seeks the player to results[0].segment.start (proposal §3, Stage 5).
 *
 * Also exports the user-test pieces: TranscriptFindBaseline (the "Ctrl+F in the transcript"
 * control condition) and UserTestSession (task timing, success under the ±15 s rule, export).
 */

// ------------------------------------------------------------------------------------------
// utilities
// ------------------------------------------------------------------------------------------
export function fmtTime(sec) {
  sec = Math.max(0, Math.round(Number(sec) || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return (h ? `${h}:` : "") + `${mm}:${String(s).padStart(2, "0")}`;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null) node.append(c);
  return node;
}

function excerpt(text, n = 140) {
  const t = (text || "").replace(/\s+/g, " ").trim();
  return t.length > n ? t.slice(0, n).replace(/\s\S*$/, "") + "…" : t;
}

// ------------------------------------------------------------------------------------------
// player adapters: { seek(t), reset(t), currentTime(), duration(), onReady(cb), onTime(cb) }
//   seek(t)  jump and play (search result / chapter click)
//   reset(t) jump and PAUSE (user test: every task starts from the same, paused position)
// ------------------------------------------------------------------------------------------
export class Html5Player {
  constructor(video) { this.video = video; }
  seek(t) {
    const go = () => { this.video.currentTime = t; this.video.play?.().catch(() => {}); };
    // seeking before metadata is loaded is silently ignored by some browsers
    if (this.video.readyState >= 1) go(); else this.video.addEventListener("loadedmetadata", go, { once: true });
  }
  reset(t = 0) {
    this.video.pause?.();
    const go = () => { this.video.pause?.(); this.video.currentTime = t; };
    if (this.video.readyState >= 1) go(); else this.video.addEventListener("loadedmetadata", go, { once: true });
  }
  currentTime() { return this.video.currentTime || 0; }
  duration() { return Number.isFinite(this.video.duration) ? this.video.duration : 0; }
  onReady(cb) { this.video.readyState >= 1 ? cb() : this.video.addEventListener("loadedmetadata", cb, { once: true }); }
  onTime(cb) { this.video.addEventListener("timeupdate", () => cb(this.currentTime())); }
}

let ytApiPromise = null;
function loadYouTubeApi() {
  if (window.YT?.Player) return Promise.resolve(window.YT);
  ytApiPromise ??= new Promise((resolve, reject) => {
    const prev = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => { prev?.(); resolve(window.YT); };
    const s = el("script", { src: "https://www.youtube.com/iframe_api", async: true });
    s.onerror = () => reject(new Error("could not load the YouTube player API"));
    document.head.append(s);
  });
  return ytApiPromise;
}

/** MIT OCW lectures are hosted on YouTube; this adapter wraps the IFrame Player API. */
export class YouTubePlayer {
  constructor(container, videoId) {
    this._ready = loadYouTubeApi().then((YT) => new Promise((resolve) => {
      this.player = new YT.Player(container, {
        videoId, width: "100%", height: "100%",
        playerVars: { rel: 0, modestbranding: 1, playsinline: 1 },
        events: { onReady: () => resolve(this) },
      });
    }));
  }
  seek(t) { this._ready.then(() => { this.player.seekTo(t, true); this.player.playVideo(); }); }
  // seekTo() starts playback unless the player is already paused (e.g. a cued video), so pause after it
  reset(t = 0) { this._ready.then(() => { this.player.seekTo(t, true); this.player.pauseVideo(); }); }
  currentTime() { return this.player?.getCurrentTime?.() || 0; }
  duration() { return this.player?.getDuration?.() || 0; }
  onReady(cb) { this._ready.then(cb); }
  onTime(cb) { this._ready.then(() => setInterval(() => cb(this.currentTime()), 500)); }
}

export function youTubeId(url) {
  const m = String(url).match(/(?:youtu\.be\/|v=|embed\/)([\w-]{11})/);
  return m ? m[1] : null;
}

// ------------------------------------------------------------------------------------------
// API client
// ------------------------------------------------------------------------------------------
export class NavigatorApi {
  constructor(base, { timeoutMs = 8000 } = {}) {
    this.base = base.replace(/\/$/, "");
    this.timeoutMs = timeoutMs;
    this._inflight = null;
  }
  async _json(path, init = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(new DOMException("timeout", "TimeoutError")), this.timeoutMs);
    init.signal?.addEventListener("abort", () => ctrl.abort(init.signal.reason), { once: true });
    try {
      const res = await fetch(this.base + path, { ...init, signal: ctrl.signal });
      if (!res.ok) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail ?? detail; } catch { /* non-JSON error body */ }
        throw new Error(`${res.status}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
      }
      return await res.json();
    } finally {
      clearTimeout(timer);
    }
  }
  segments(lectureId) {
    return this._json(`/lectures/${encodeURIComponent(lectureId)}/segments`);
  }
  /** Only the latest search wins: a new query aborts the previous request. */
  search(query, { lectureId, topK = 5, method } = {}) {
    this._inflight?.abort();
    const ctrl = (this._inflight = new AbortController());
    return this._json("/search", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query, lecture_id: lectureId ?? null, top_k: topK, method: method || null }),
      signal: ctrl.signal,
    });
  }
}

// ------------------------------------------------------------------------------------------
// control condition: literal find-in-transcript (what students do today)
// ------------------------------------------------------------------------------------------
export class TranscriptFindBaseline {
  constructor(transcript) { this.sentences = transcript?.sentences || []; }
  /** Case-insensitive literal substring match, results in transcript order (find-next). */
  search(query, topK = 50) {
    const q = query.trim().toLowerCase().replace(/\s+/g, " ");
    if (!q) return [];
    const out = [];
    for (const s of this.sentences) {
      if (s.text.toLowerCase().replace(/\s+/g, " ").includes(q)) {
        out.push({ rank: out.length + 1, score: 1, segment: { start: s.start, end: s.end, title: "", text: s.text } });
        if (out.length >= topK) break;
      }
    }
    return out;
  }
}

// ------------------------------------------------------------------------------------------
// the widget
// ------------------------------------------------------------------------------------------
const STOP = new Set("a an and are as at be but by can do does for from how i in is it of on or so that the this to what when where which who why with you your".split(" "));

/** Text with the query's words wrapped in <mark> (built from text nodes: never innerHTML). */
function highlighted(text, query) {
  const words = [...new Set((query.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter((w) => w.length > 2 && !STOP.has(w)))];
  if (!words.length) return [text];
  const re = new RegExp(`\\b(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})\\w*`, "giu");
  const out = [];
  let last = 0;
  for (const m of text.matchAll(re)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push(el("mark", { text: m[0] }));
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function fmtDuration(sec) {
  const m = Math.round(sec / 60);
  return m < 1 ? `${Math.max(1, Math.round(sec))} s` : `${m} min`;
}

/**
 * @param {HTMLElement} root   container for the widget
 * @param {object} opts
 *   apiBase, lectureId, player   required (player: Html5Player | YouTubePlayer)
 *   method      retrieval method sent to the API (default: server default)
 *   topK        results to show (default 5)
 *   autoSeek    jump to the top result immediately (default true)
 *   timeline    element to draw the chapter bar into (optional)
 *   nowPlaying  element that shows the chapter being played (optional)
 *   mode        "navigator" (default) | "baseline" (transcript find; needs opts.transcript)
 *   transcript  schemas.Transcript JSON, for baseline mode
 *   onEvent     callback(type, detail) for logging (user test)
 */
export function mountNavigator(root, opts) {
  const o = { topK: 5, autoSeek: true, mode: "navigator", onEvent: () => {}, ...opts };
  const api = o.mode === "navigator" ? new NavigatorApi(o.apiBase) : null;
  const finder = o.mode === "baseline" ? new TranscriptFindBaseline(o.transcript) : null;
  const uid = Math.random().toString(36).slice(2, 8);

  const input = el("input", {
    id: `ln-q-${uid}`, type: "search", name: "q", autocomplete: "off", required: true, enterkeyhint: "search",
    placeholder: o.mode === "baseline" ? "Find exact words in the transcript…" : "Ask a question, e.g. why does relaxation work?",
  });
  const button = el("button", { type: "submit", class: "ln-go", text: o.mode === "baseline" ? "Find" : "Search" });
  const status = el("p", { class: "ln-status", role: "status", "aria-live": "polite" });
  const error = el("p", { class: "ln-error", role: "alert", hidden: true });
  const list = el("ol", { class: "ln-results", "aria-label": "Search results" });
  const resultsHead = el("h2", { class: "ln-section-head", hidden: true, text: "Results" });
  const resultsNote = el("p", { class: "ln-note", hidden: true, text: "Titles marked “auto” are generated by a model and may be wrong." });
  const chapterError = el("p", { class: "ln-error", role: "alert", hidden: true });
  const form = el("form", { class: "ln-form", role: "search", "aria-label": "Search this lecture" },
    el("label", { for: input.id, class: "ln-label", text: o.mode === "baseline" ? "Find in transcript" : "Search this lecture" }),
    el("div", { class: "ln-searchbox" }, input, button),
    el("p", { class: "ln-hint" }, "Press ", el("kbd", { text: "/" }), " to search from anywhere."));
  const chapters = el("ol", { class: "ln-chapters" });
  const chapterCount = el("span", { class: "ln-count" });
  const chapterNav = el("nav", { class: "ln-chapter-nav", "aria-label": "Lecture chapters", hidden: true },
    el("h2", { class: "ln-section-head" }, "Chapters", chapterCount),
    el("p", { class: "ln-note", text: "Boundaries and titles are generated automatically and may be imperfect." }),
    chapters);
  const scroll = el("div", { class: "ln-scroll" }, status, error, resultsHead, list, resultsNote, chapterError, chapterNav);
  root.classList.add("ln-widget");
  root.replaceChildren(form, scroll);

  // "/" focuses the search box from anywhere on the page (not while typing elsewhere)
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "/" || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (ev.target.closest?.("input, textarea, select, [contenteditable]")) return;
    ev.preventDefault();
    input.focus();
    input.select();
  });

  const seek = (seg, how, rank) => {
    o.player.seek(seg.start);
    o.onEvent("seek", { to: seg.start, how, rank, segment_id: seg.segment_id });
  };

  function renderResults(results, query) {
    list.replaceChildren();
    results.forEach((r, i) => {
      const s = r.segment;
      const label = s.title ? `${s.title}` : excerpt(s.text, 60);
      list.append(el("li", {},
        el("button", {
          type: "button", class: "ln-result" + (i === 0 && o.autoSeek ? " ln-current" : ""),
          "aria-label": `Jump to ${fmtTime(s.start)}: ${label}${s.title ? " (auto-generated title)" : ""}`,
          onclick: (ev) => {
            list.querySelectorAll(".ln-current").forEach((b) => b.classList.remove("ln-current"));
            ev.currentTarget.classList.add("ln-current");
            seek(s, "click", r.rank);
          },
        },
          el("span", { class: "ln-rank", "aria-hidden": "true", text: String(i + 1) }),
          el("span", { class: "ln-body" },
            el("span", { class: "ln-result-head" },
              el("span", { class: "ln-time", text: fmtTime(s.start) }),
              s.title ? el("span", { class: "ln-title" }, s.title) : null,
              s.title ? el("span", { class: "ln-badge", title: "Title generated by a model", text: "auto" }) : null),
            el("span", { class: "ln-excerpt" }, highlighted(excerpt(s.text, 180), query))))));
    });
    resultsHead.hidden = !results.length;
    status.textContent = results.length
      ? `${results.length} result${results.length > 1 ? "s" : ""} for “${query}”` + (o.autoSeek ? ` · playing from ${fmtTime(results[0].segment.start)}` : "")
      : `No matches for “${query}”.` + (o.mode === "baseline" ? " The transcript must contain the exact words." : " Try different words.");
    resultsNote.hidden = !results.some((r) => r.segment.title);
    scroll.scrollTop = 0;
  }

  let latestRequest = 0;
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const query = input.value.trim();
    if (!query) return;
    error.hidden = true;
    root.setAttribute("aria-busy", "true");
    button.disabled = true;
    const req = ++latestRequest;
    const t0 = performance.now();
    o.onEvent("query", { query, mode: o.mode });
    try {
      let results, serverMs = null, method = o.method;
      if (finder) {
        results = finder.search(query);
      } else {
        const resp = await api.search(query, { lectureId: o.lectureId, topK: o.topK, method: o.method });
        results = resp.results;
        serverMs = resp.latency_ms;
        method = resp.method;
      }
      renderResults(results, query);
      o.onEvent("results", { query, n: results.length, starts: results.map((r) => r.segment.start), client_ms: Math.round(performance.now() - t0), server_ms: serverMs, method });
      if (results.length && o.autoSeek) seek(results[0].segment, "auto", 1);
    } catch (e) {
      if (e.name === "AbortError") return; // superseded by a newer query
      // don't leave the previous query's results on screen under this query's error
      list.replaceChildren();
      resultsHead.hidden = true;
      resultsNote.hidden = true;
      status.textContent = "";
      error.textContent = e.name === "TimeoutError"
        ? "The search server did not answer in time. Is it running?"
        : `Search failed (${e.message}).`;
      error.hidden = false;
      o.onEvent("error", { query, message: String(e.message || e) });
    } finally {
      // an aborted (superseded) request must not clear the busy state of the newer one
      if (req === latestRequest) {
        root.removeAttribute("aria-busy");
        button.disabled = false;
      }
    }
  });

  // chapters, chapter bar and "now playing", all following the playhead
  let segs = [];
  let active = -1;
  const chapterButtons = [];
  const barButtons = [];
  let playhead = null;

  function setActive(t) {
    if (playhead) playhead.style.insetInlineStart = `${Math.min(100, (100 * t) / (o.player.duration() || segs.at(-1)?.end || 1))}%`;
    let i = segs.length - 1;
    while (i > 0 && segs[i].start > t + 0.25) i -= 1;
    if (i === active || !segs.length) return;
    for (const b of [chapterButtons[active], barButtons[active]]) b?.removeAttribute("aria-current");
    active = i;
    for (const b of [chapterButtons[i], barButtons[i]]) b?.setAttribute("aria-current", "true");
    // follow the playing chapter inside the sidebar only, and never pull search results out of view
    const b = chapterButtons[i];
    if (b && !list.children.length) {
      const r = b.getBoundingClientRect(), c = scroll.getBoundingClientRect();
      if (r.top < c.top || r.bottom > c.bottom) scroll.scrollTop += r.top - c.top - c.height / 3;
    }
    if (o.nowPlaying) {
      const s = segs[i];
      o.nowPlaying.replaceChildren(
        el("span", { class: "ln-now-label", text: `Chapter ${i + 1} of ${segs.length}` }),
        el("span", { class: "ln-now-title", text: s.title || excerpt(s.text, 60) }),
        el("span", { class: "ln-now-time", text: `${fmtTime(s.start)} – ${fmtTime(s.end)}` }));
    }
  }

  async function loadChapters() {
    if (!api) return;
    try {
      segs = await api.segments(o.lectureId);
      chapterButtons.length = 0;
      chapters.replaceChildren(...segs.map((s, i) => {
        const b = el("button", { type: "button", class: "ln-chapter", onclick: () => seek(s, "chapter") },
          el("span", { class: "ln-num", "aria-hidden": "true", text: String(i + 1).padStart(2, "0") }),
          el("span", { class: "ln-body" },
            el("span", { class: "ln-title", text: s.title || excerpt(s.text, 50) }),
            el("span", { class: "ln-meta", text: `${fmtTime(s.start)} · ${fmtDuration(s.end - s.start)}` })));
        chapterButtons.push(b);
        return el("li", {}, b);
      }));
      chapterCount.textContent = String(segs.length);
      chapterNav.hidden = segs.length === 0;
      if (o.timeline) drawTimeline(o.timeline);
      setActive(o.player.currentTime());
      o.player.onTime?.(setActive);
    } catch (e) {
      chapterError.textContent = `Chapters could not be loaded (${e.message || e}). Search may still work.`;
      chapterError.hidden = false;
      o.onEvent("error", { where: "segments", message: String(e.message || e) });
    }
  }

  function drawTimeline(container) {
    // draw at once against the transcript length, then redraw with the media duration
    const draw = () => {
      const dur = o.player.duration() || segs.at(-1)?.end || 1;
      container.classList.add("ln-timeline");
      barButtons.length = 0;
      const blocks = segs.map((s, i) => {
        const b = el("button", {
          type: "button", class: "ln-tick" + (i % 2 ? " ln-alt" : ""),
          style: `inset-inline-start:${(100 * s.start) / dur}%;inline-size:${(100 * Math.max(0, s.end - s.start)) / dur}%`,
          "aria-label": `Chapter ${i + 1} at ${fmtTime(s.start)}${s.title ? `: ${s.title}` : ""}`,
          title: `${i + 1}. ${fmtTime(s.start)}  ${s.title || ""}`.trim(),
          onclick: () => seek(s, "tick"),
        });
        if (i === active) b.setAttribute("aria-current", "true");
        barButtons.push(b);
        return b;
      });
      playhead = el("span", { class: "ln-playhead", "aria-hidden": "true" });
      container.replaceChildren(...blocks, playhead);
      setActive(o.player.currentTime());
    };
    draw();
    o.player.onReady(draw);
  }

  loadChapters();
  return { input, search: (q) => { input.value = q; form.requestSubmit(); }, chapters: () => segs };
}

// ------------------------------------------------------------------------------------------
// user test session
// ------------------------------------------------------------------------------------------
/**
 * Runs a list of find-the-moment tasks. Each task: {task_id, lecture_id, prompt, answer_start,
 * answer_end, start_at?}. Success = player position within [answer_start - 15, answer_end + 15]
 * when the participant presses "Found it" (same rule as the offline Hit@1 metric).
 *
 * Validity guards: the player is paused and reset to ``start_at`` (default 0) when each task
 * starts, so a position carried over from the previous task cannot count as a find; ``gate``
 * (an element or array of elements: the search widget, the timeline) is made inert outside a
 * running task, so nobody can search or jump before the clock starts; a task still running
 * after ``timeLimit`` seconds ends as a give-up.
 */
export class UserTestSession {
  constructor({ participant, condition, tasks, player, root, gate = null, tolerance = 15, timeLimit = 180, onDone }) {
    Object.assign(this, { participant, condition, tasks, player, root, gate, tolerance, timeLimit, onDone });
    this.i = -1;
    this.active = false;
    this.log = [];
    this.results = [];
    this.storageKey = `ln-usertest-${participant}-${condition}`;
  }
  _lock(locked) { for (const g of [this.gate].flat()) if (g) g.inert = locked; }
  event(type, detail = {}) {
    // events outside a running task (between tasks) belong to no task
    this.log.push({ t: Date.now(), task: this.active ? this.tasks[this.i]?.task_id ?? null : null, type, ...detail });
    try { localStorage.setItem(this.storageKey, JSON.stringify(this.export())); } catch { /* storage may be unavailable */ }
  }
  start() { this.next(); }
  next() {
    this.i += 1;
    this.active = false;
    if (this.i >= this.tasks.length) return this.finish();
    this._lock(true);
    const task = this.tasks[this.i];
    this.player.reset?.(task.start_at ?? 0);
    const begin = el("button", { type: "button", class: "ln-go", text: "Start task" });
    const found = el("button", { type: "button", class: "ln-go", text: "Found it", hidden: true });
    const giveUp = el("button", { type: "button", class: "ln-secondary", text: "Give up", hidden: true });
    this.root.replaceChildren(
      el("p", { class: "ln-chapter-head", text: `Task ${this.i + 1} of ${this.tasks.length}` }),
      el("p", { class: "ln-prompt", text: task.prompt }),
      el("div", { class: "ln-row" }, begin, found, giveUp));
    begin.focus(); // keep keyboard focus in the task panel between tasks
    let t0 = 0;
    let timer = null;
    let ended = false;
    begin.addEventListener("click", () => {
      this.player.reset?.(task.start_at ?? 0); // again: the participant may have pressed play while reading
      t0 = performance.now();
      this.active = true;
      this._lock(false);
      begin.hidden = true; found.hidden = false; giveUp.hidden = false;
      this.event("task_start");
      if (this.timeLimit) timer = setTimeout(() => end(true, true), this.timeLimit * 1000);
      found.focus();
    });
    const end = (gaveUp, timedOut = false) => {
      if (ended) return;
      ended = true;
      clearTimeout(timer);
      const pos = this.player.currentTime();
      const ok = !gaveUp && pos >= task.answer_start - this.tolerance && pos <= task.answer_end + this.tolerance;
      const qs = this.log.filter((e) => e.task === task.task_id && e.type === "query").length;
      const seconds = timedOut ? this.timeLimit : (performance.now() - t0) / 1000;
      const r = { task_id: task.task_id, lecture_id: task.lecture_id, success: ok, gave_up: gaveUp, timed_out: timedOut, seconds, position: pos, queries: qs };
      this.results.push(r);
      this.event("task_end", r);
      this.active = false;
      this.next();
    };
    found.addEventListener("click", () => end(false));
    giveUp.addEventListener("click", () => end(true));
  }
  export() {
    return { participant: this.participant, condition: this.condition, tolerance: this.tolerance, user_agent: navigator.userAgent, results: this.results, events: this.log };
  }
  finish() {
    this._lock(false);
    const blob = new Blob([JSON.stringify(this.export(), null, 2)], { type: "application/json" });
    const a = el("a", { href: URL.createObjectURL(blob), download: `usertest_${this.participant}_${this.condition}.json`, class: "ln-go", text: "Download session log" });
    this.root.replaceChildren(el("p", { class: "ln-prompt", text: "All tasks done — thank you! Please hand the log file to the facilitator." }), a);
    a.focus();
    this.onDone?.(this.export());
  }
}
