const DEFAULT_BACKEND = "http://127.0.0.1:8000";
const be = document.getElementById("be"), st = document.getElementById("st");

async function test() {
  const base = be.value.trim().replace(/\/+$/, "") || DEFAULT_BACKEND;
  st.className = ""; st.textContent = "Checking…";
  try {
    const r = await fetch(base + "/health");
    const d = await r.json();
    st.className = "ok";
    st.textContent = `Connected: ${Object.keys(d.lectures || {}).length} videos indexed.`;
  } catch {
    st.className = "bad";
    st.textContent = "Backend not running. In the project folder run: .venv/bin/python scripts/serve.py";
  }
}

chrome.storage.sync.get({ backend: DEFAULT_BACKEND }, ({ backend }) => { be.value = backend; test(); });
document.getElementById("save").onclick = () =>
  chrome.storage.sync.set({ backend: be.value.trim() || DEFAULT_BACKEND }, test);
