#!/usr/bin/env python
"""Record the demo video: plugin page + API (learned segments, T5 titles, dense + rerank search).

Starts `serve_plugin.py` on a free port, drives the page in headless Chromium with Playwright and
writes docs/report/demo.mp4 (needs ffmpeg and the lecture videos in data/eval/media/).

    .venv/bin/python scripts/record_demo.py
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import yaml
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report" / "demo.mp4"
SCENES = [  # (lecture_id, query)
    ("18.065-s18-lec06", "what is the singular value decomposition"),
    ("18.650-f16-lec04", "how do we build a confidence interval"),
    ("6.034-f10-lec16", "why maximize the margin between the classes"),
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait(url: str, timeout: float = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(url)


def caption(page, text: str) -> None:
    page.evaluate(
        """t => { let d = document.getElementById('demo-cap');
        if (!d) { d = document.createElement('div'); d.id = 'demo-cap';
          d.style.cssText = 'position:fixed;left:50%;bottom:18px;transform:translateX(-50%);z-index:9999;' +
            'background:rgba(15,23,42,.88);color:#fff;font:600 18px system-ui;padding:10px 18px;border-radius:10px;max-width:80%;text-align:center';
          document.body.appendChild(d); }
        d.textContent = t; }""",
        text,
    )


def main() -> int:
    port = free_port()
    cfg = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())
    cfg["plugin_server"].update(port=port)
    tmp = Path(tempfile.mkdtemp())
    (tmp / "eval.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "USE_HUB_KERNELS": "NO", "TOKENIZERS_PARALLELISM": "false"}
    server = subprocess.Popen([sys.executable, "scripts/serve_plugin.py", "--config", str(tmp / "eval.yaml")], cwd=ROOT, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        wait(f"{base}/api/health")
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
            ctx = b.new_context(viewport={"width": 1366, "height": 768}, record_video_dir=str(tmp / "vid"),
                                record_video_size={"width": 1366, "height": 768})
            page = ctx.new_page()
            for i, (lid, query) in enumerate(SCENES):
                page.goto(f"{base}/plugin/?config=ocw-config.json&lecture={lid}")
                page.wait_for_selector(".ln-chapter", timeout=60000)
                page.wait_for_function("document.querySelector('video') && document.querySelector('video').readyState >= 1", timeout=60000)
                if i == 0:
                    caption(page, "Auto-generated chapters: fine-tuned boundary classifier + T5 titles")
                    page.wait_for_timeout(3500)
                    page.mouse.wheel(0, 400)
                    page.wait_for_timeout(2000)
                    page.mouse.wheel(0, -400)
                caption(page, f"Ask in your own words: “{query}”")
                page.click("form input[type=search]")
                page.keyboard.type(query, delay=45)
                page.wait_for_timeout(500)
                page.click("form .ln-go")
                page.wait_for_selector(".ln-result", timeout=30000)
                page.wait_for_timeout(700)
                top = page.locator(".ln-result").first.inner_text().replace("\n", " ")
                caption(page, f"Ranked segments; the player jumps to the top match → {top[:70]}")
                page.evaluate("document.querySelector('video').play().catch(()=>{})")
                page.wait_for_timeout(6000)
            caption(page, "Dense retrieval + cross-encoder rerank · FastAPI backend · titles labelled “auto”")
            page.wait_for_timeout(3000)
            video = page.video.path()
            ctx.close()
            b.close()
        OUT.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", video, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-movflags", "+faststart", str(OUT)], check=True)
        print("demo ->", OUT)
    finally:
        server.terminate()
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
