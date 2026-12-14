#!/usr/bin/env python
"""The whole plugin demo on ONE port: the page (static files) and the search API.

    python scripts/serve_plugin.py --config configs/eval.yaml   # everything under plugin_server in the config

* ``/``      the repository root as static files, so ``plugin/`` can reach ``data/eval/...``. Byte
  ranges are supported: Chrome cannot seek inside an HTML5 ``<video>`` served without them (every
  jump snaps back to ~0 s), which is why ``python -m http.server`` is not enough.
* ``/api``   Bijay's FastAPI app (``lecture_navigator.api.main``), mounted unchanged and started in
  this process, so the plugin configs use ``"apiBase": "/api"`` (same origin, no CORS). Set
  ``plugin_server.api: false`` to serve the page only (e.g. when the API runs elsewhere).

One Ctrl+C stops everything.
"""

from __future__ import annotations

import argparse
import os
import socket

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from lecture_navigator.utils.config import load_config


class NoCacheStaticFiles(StaticFiles):
    """Static files (with Range support) that the browser never caches, so edits show on reload."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response


def build_app(root: str, api: bool = True, api_prefix: str = "/api") -> FastAPI:
    if api:
        from lecture_navigator.api.main import app as api_app

        # a mounted app's lifespan does not run on its own: run the API's (it loads the index) here
        app = FastAPI(lifespan=api_app.router.lifespan_context, docs_url=None, redoc_url=None, openapi_url=None)
        app.mount(api_prefix, api_app)
    else:
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/", NoCacheStaticFiles(directory=root, html=True), name="site")
    return app


def _in_use(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    c = load_config(ap.parse_args(argv).config)["plugin_server"]
    host, port, api, prefix = c["host"], c["port"], c.get("api", True), c.get("api_prefix", "/api")
    if _in_use(host, port):
        raise SystemExit(f"port {port} is already in use: the demo is probably running in another terminal "
                         f"(stop it there with Ctrl+C), or change plugin_server.port in the config")
    app = build_app(c["root"], api=api, api_prefix=prefix)
    print(f"serving {os.path.abspath(c['root'])}" + (f" and the search API at {prefix}" if api else "")
          + f"\n\n  open  http://{host}:{port}/{c.get('page', 'plugin/')}\n\n(Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host=host, port=port, log_level=c.get("log_level", "warning"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
