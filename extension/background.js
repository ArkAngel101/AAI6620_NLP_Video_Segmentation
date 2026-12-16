// Relays API calls from the content script to the local backend. Requests made here come from the
// extension (host_permissions), so pages never talk to localhost directly (no CORS / private-network blocks).
const DEFAULT_BACKEND = "http://127.0.0.1:8000";

async function backend() {
  const { backend } = await chrome.storage.sync.get({ backend: DEFAULT_BACKEND });
  return backend.replace(/\/+$/, "");
}

async function call({ method = "GET", path, body }) {
  const base = await backend();
  let res;
  try {
    res = await fetch(base + path, {
      method,
      headers: body ? { "content-type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    return { ok: false, status: 0, error: `Backend not reachable at ${base}. Start it with: python scripts/serve.py` };
  }
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  return res.ok ? { ok: true, status: res.status, data }
    : { ok: false, status: res.status, error: (data && data.detail) || `HTTP ${res.status}` };
}

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg && msg.type === "api") {
    call(msg).then(reply);
    return true; // async reply
  }
});
