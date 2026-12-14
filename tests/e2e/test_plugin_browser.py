"""End-to-end browser test: real API (BM25 over a baseline index) + plugin page in headless
Chrome. Verifies search -> results -> the <video> actually seeks into the ±15 s window, chapter
ticks render, and the user-test baseline condition logs a session.

Needs: playwright (pip install playwright && playwright install chromium) and ffmpeg.
Run:   pytest tests/e2e -m e2e        (skipped automatically when tools are missing)
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")  # the API imports the T5 generator module at start-up
playwright = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(url: str, timeout: float = 30) -> None:
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:
            time.sleep(0.3)
    raise TimeoutError(url)


def _chrome() -> str | None:
    for c in (os.environ.get("CHROME_PATH"), shutil.which("google-chrome"), shutil.which("chromium")):
        if c:
            return c
    return None  # let playwright use its own download


@pytest.fixture(scope="module")
def site():
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    smoke = ROOT / "smoke_e2e"
    shutil.rmtree(smoke, ignore_errors=True)
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, check=True, capture_output=True)  # noqa: E731
    api_port, web_port = _free_port(), _free_port()
    base = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())
    base["smoke"].update(out=str(smoke), tiny_models=False)
    base["plugin_server"].update(port=web_port, root=str(ROOT))
    (ROOT / "smoke_e2e.yaml").write_text(yaml.safe_dump(base))
    run("scripts/make_smoke_data.py", "--config", str(ROOT / "smoke_e2e.yaml"))
    cfg = yaml.safe_load((smoke / "eval_smoke.yaml").read_text())
    cfg.update(run=["baseline_index"], plugin_server=base["plugin_server"])
    cfg["baseline_index"]["segmenter"] = "texttiling"
    (smoke / "index.yaml").write_text(yaml.safe_dump(cfg))
    run("scripts/run.py", "--config", str(smoke / "index.yaml"))
    (ROOT / "smoke_e2e.yaml").unlink()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=160x90:d=700",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "45", str(smoke / "lec0.mp4")], check=True)
    pipe = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text())
    pipe["index_path"] = str(smoke / "index.json")
    pipe["retrieval"]["default_method"] = "bm25"
    (smoke / "pipeline.yaml").write_text(yaml.safe_dump(pipe))
    (smoke / "plugin-config.json").write_text(json.dumps({
        "apiBase": f"http://127.0.0.1:{api_port}", "method": "bm25",
        "lectures": [{"lecture_id": "smoke-lec0", "title": "Smoke 0", "video": {"type": "html5", "src": "../smoke_e2e/lec0.mp4"},
                      "transcript_url": "../smoke_e2e/eval/transcripts/smoke-lec0.json"}]}))
    q = [json.loads(x) for x in (smoke / "eval" / "queries_all.jsonl").read_text().splitlines()][:2]
    (smoke / "tasks.json").write_text(json.dumps([{"task_id": f"T{i}", "lecture_id": x["lecture_id"], "prompt": x["query"],
                                                    "answer_start": x["answer_start"], "answer_end": x["answer_end"]} for i, x in enumerate(q)]))
    env = {**os.environ, "LN_CONFIG": str(smoke / "pipeline.yaml")}
    procs = [
        subprocess.Popen([sys.executable, "scripts/serve.py", "--port", str(api_port)], cwd=ROOT, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
        subprocess.Popen([sys.executable, "scripts/serve_plugin.py", "--config", str(smoke / "index.yaml")], cwd=ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
    ]
    try:
        _wait(f"http://127.0.0.1:{api_port}/health")
        _wait(f"http://127.0.0.1:{web_port}/plugin/index.html")
        yield {"web": f"http://127.0.0.1:{web_port}", "smoke": smoke, "query": q[0]}
    finally:
        for p in procs:
            p.terminate()
        shutil.rmtree(smoke, ignore_errors=True)


def test_search_seeks_video_into_answer_window(site):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=_chrome())
        page = b.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{site['web']}/plugin/?config=../smoke_e2e/plugin-config.json")
        page.wait_for_selector(".ln-chapter")
        page.wait_for_function("document.querySelector('video').readyState >= 1")
        assert page.locator(".ln-tick").count() >= 1
        q = site["query"]
        page.fill("form input[type=search]", q["query"])
        page.click("form .ln-go")
        page.wait_for_selector(".ln-result")
        page.wait_for_timeout(600)
        t = page.evaluate("document.querySelector('video').currentTime")
        assert q["answer_start"] - 15 <= t <= q["answer_end"] + 15, (t, q)
        assert "auto" in page.locator(".ln-result .ln-badge").first.inner_text().lower()
        assert not errors
        b.close()


def test_user_test_baseline_condition_logs_session(site):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=_chrome())
        page = b.new_page()
        page.goto(f"{site['web']}/plugin/?config=../smoke_e2e/plugin-config.json&mode=baseline&participant=P99&tasks=../smoke_e2e/tasks.json")
        for _ in range(2):
            page.click("text=Start task")
            page.click("text=Give up")
        with page.expect_download() as dl:
            page.click("text=Download session log")
        log = json.loads(Path(dl.value.path()).read_text())
        assert log["participant"] == "P99" and log["condition"] == "baseline" and len(log["results"]) == 2
        b.close()
