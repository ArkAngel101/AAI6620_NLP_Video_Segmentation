// Lecture Navigator content script: adds a search panel to any page that plays a video.
// The panel asks the local backend to index the page's video (audio -> Whisper -> chapters + titles),
// then searches it and seeks the page's <video> element to the chosen moment.
(() => {
  if (window.top !== window || window.__lectureNavigator) return;
  window.__lectureNavigator = true;

  const api = (method, path, body) => new Promise((resolve) =>
    chrome.runtime.sendMessage({ type: "api", method, path, body }, (r) => resolve(r || { ok: false, error: "extension error" })));

  const fmt = (t) => {
    t = Math.max(0, Math.floor(t));
    const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    return (h ? `${h}:${String(m).padStart(2, "0")}` : `${m}`) + `:${String(s).padStart(2, "0")}`;
  };

  // the main video = the largest visible <video> on the page
  const mainVideo = () => [...document.querySelectorAll("video")]
    .map((v) => [v, v.getBoundingClientRect()])
    .filter(([, r]) => r.width > 120 && r.height > 80)
    .sort((a, b) => b[1].width * b[1].height - a[1].width * a[1].height)[0]?.[0] || null;

  // ---------- UI (shadow DOM so the page's CSS cannot break it) ----------
  const host = document.createElement("div");
  host.style.cssText = "position:fixed;right:16px;bottom:16px;z-index:2147483647;";
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
  <style>
    :host { all: initial; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
    .fab { display:flex; align-items:center; gap:8px; background:#4338ca; color:#fff; border:0; border-radius:999px;
           padding:10px 16px; font-size:14px; font-weight:600; cursor:pointer; box-shadow:0 6px 20px rgba(0,0,0,.3); }
    .fab:hover { background:#3730a3; }
    .panel { width:380px; max-height:min(640px, calc(100vh - 90px)); display:none; flex-direction:column; background:#fff;
             color:#0f172a; border-radius:14px; box-shadow:0 12px 40px rgba(0,0,0,.35); overflow:hidden; margin-bottom:10px; }
    .panel.open { display:flex; }
    header, .bar, .title, form, .status { flex-shrink:0; }
    header { display:flex; align-items:center; justify-content:space-between; padding:12px 14px; background:#4338ca; color:#fff; }
    header b { font-size:15px; } header button { background:none; border:0; color:#fff; font-size:20px; cursor:pointer; line-height:1; }
    .title { padding:10px 14px 0; line-height:1.5; font-size:12px; color:#475569; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    form { display:flex; gap:6px; padding:10px 14px; }
    input { flex:1; padding:9px 10px; border:1px solid #cbd5e1; border-radius:8px; font-size:14px; color:#0f172a; background:#fff; }
    input:focus { outline:2px solid #6366f1; border-color:transparent; }
    .go { background:#4338ca; color:#fff; border:0; border-radius:8px; padding:0 14px; font-weight:600; cursor:pointer; font-size:14px; }
    .go:disabled { background:#94a3b8; cursor:default; }
    .status { padding:0 14px 8px; font-size:12px; color:#475569; }
    .status.err { color:#b91c1c; }
    .bar { height:3px; background:#e0e7ff; overflow:hidden; display:none; } .bar.on { display:block; }
    .bar i { display:block; height:100%; width:40%; background:#6366f1; animation:slide 1.2s infinite ease-in-out; }
    @keyframes slide { 0% { margin-left:-40%; } 100% { margin-left:100%; } }
    .scroll { overflow:auto; padding:0 10px 12px; }
    h3 { font-size:11px; letter-spacing:.06em; text-transform:uppercase; color:#64748b; margin:10px 4px 6px; }
    .item { display:block; width:100%; text-align:left; background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;
            padding:8px 10px; margin-bottom:6px; cursor:pointer; color:#0f172a; font-size:13px; }
    .item:hover { border-color:#6366f1; background:#eef2ff; }
    .t { color:#4338ca; font-weight:700; margin-right:6px; font-variant-numeric:tabular-nums; }
    .snip { display:block; color:#475569; font-size:12px; margin-top:3px; overflow:hidden; display:-webkit-box;
            -webkit-line-clamp:2; -webkit-box-orient:vertical; }
    .auto { font-size:10px; border:1px solid #cbd5e1; color:#64748b; border-radius:4px; padding:0 4px; margin-left:4px; }
    .note { font-size:11px; color:#94a3b8; margin:4px 4px 0; }
  </style>
  <div class="panel" part="panel">
    <header><b>🔎 Lecture Navigator</b><button class="x" title="Close">×</button></header>
    <div class="bar"><i></i></div>
    <div class="title"></div>
    <form><input type="search" placeholder="Ask in your own words…" disabled><button class="go" disabled>Search</button></form>
    <div class="status"></div>
    <div class="scroll"><div class="results"></div><div class="chapters"></div>
      <p class="note">Chapters and titles are generated automatically (“auto”) and may be imperfect.</p></div>
  </div>
  <button class="fab" title="Search inside this video">🔎 Lecture Navigator</button>`;

  const $ = (s) => root.querySelector(s);
  const panel = $(".panel"), fab = $(".fab"), input = $("input"), go = $(".go"), statusEl = $(".status");
  const bar = $(".bar"), results = $(".results"), chapters = $(".chapters"), titleEl = $(".title");
  let key = null, pageUrl = null, pollTimer = null;

  const setStatus = (msg, err = false) => { statusEl.textContent = msg; statusEl.classList.toggle("err", err); };
  const busy = (on) => bar.classList.toggle("on", on);
  const ready = (on) => { input.disabled = go.disabled = !on; if (on) input.focus(); };

  const seek = (t) => {
    const v = mainVideo();
    if (!v) return setStatus("No video found on this page.", true);
    v.currentTime = t;
    v.play().catch(() => {});
  };

  const item = (s, extra) => {
    const b = document.createElement("button");
    b.className = "item";
    b.innerHTML = `<span class="t">${fmt(s.start)}</span><b></b>${s.title ? '<span class="auto">auto</span>' : ""}${extra ? '<span class="snip"></span>' : ""}`;
    b.querySelector("b").textContent = s.title || "Untitled";
    if (extra) b.querySelector(".snip").textContent = s.text;
    b.onclick = () => seek(s.start);
    return b;
  };

  async function loadChapters() {
    const r = await api("GET", `/lectures/${encodeURIComponent(key)}/segments`);
    chapters.innerHTML = "";
    if (!r.ok) return;
    const h = document.createElement("h3");
    h.textContent = `Chapters (${r.data.length})`;
    chapters.append(h, ...r.data.map((s) => item(s, false)));
  }

  async function poll() {
    const r = await api("GET", `/videos/${encodeURIComponent(key)}`);
    if (!r.ok) { busy(false); return setStatus(r.error, true); }
    const st = r.data;
    if (st.state === "working") { setStatus(`Preparing this video: ${st.message}…`); pollTimer = setTimeout(poll, 2000); return; }
    busy(false);
    if (st.state === "error") return setStatus(`Could not index this video: ${st.message}`, true);
    setStatus(`Ready: ${st.chapters} chapters. Ask a question about the video.`);
    ready(true);
    loadChapters();
  }

  async function start() {
    clearTimeout(pollTimer);
    key = null; pageUrl = location.href; results.innerHTML = chapters.innerHTML = ""; ready(false);
    titleEl.textContent = document.title.replace(/ - YouTube$/, "");
    if (!mainVideo()) return setStatus("No video found on this page yet. Start the video, then reopen the panel.", true);
    busy(true);
    setStatus("Contacting the backend…");
    const r = await api("POST", "/videos", { url: pageUrl });
    if (!r.ok) { busy(false); return setStatus(r.error, true); }
    key = r.data.key;
    titleEl.textContent = r.data.title || titleEl.textContent;
    poll();
  }

  root.querySelector("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q || !key) return;
    go.disabled = true;
    const r = await api("POST", "/search", { query: q, lecture_id: key, top_k: 5 });
    go.disabled = false;
    if (!r.ok) return setStatus(r.error, true);
    results.innerHTML = "";
    const h = document.createElement("h3");
    h.textContent = `Results for “${q}”`;
    results.append(h, ...r.data.results.map((x) => item(x.segment, true)));
    if (r.data.results.length) {
      seek(r.data.results[0].segment.start);
      setStatus(`Jumped to ${fmt(r.data.results[0].segment.start)} (${Math.round(r.data.latency_ms)} ms).`);
    } else setStatus("No match found.");
  });

  fab.onclick = () => {
    const open = !panel.classList.contains("open");
    panel.classList.toggle("open", open);
    if (open && pageUrl !== location.href) start();
  };
  $(".x").onclick = () => panel.classList.remove("open");

  // single-page sites (YouTube) change the URL without reloading: reset when the video changes
  setInterval(() => {
    const hasVideo = !!mainVideo();
    host.style.display = hasVideo ? "" : "none";
    if (pageUrl && pageUrl !== location.href) {
      pageUrl = null; key = null; clearTimeout(pollTimer); busy(false);
      results.innerHTML = chapters.innerHTML = ""; ready(false); setStatus("");
      if (panel.classList.contains("open")) start();
    }
  }, 1000);

  (document.body || document.documentElement).appendChild(host);
})();
