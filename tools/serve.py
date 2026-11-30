#!/usr/bin/env python3
"""Serve the Memora website with the C++ engine behind it.

    python tools/serve.py          (or MEMORA.bat -> option 6)

The page in docs/ asks this server for every graph, benchmark and eviction
step; the server runs the compiled C++ program (`memora --web ...`) and
passes its JSON straight through. So the website draws exactly what the C++
engine computes. Opened without this server (double-clicked, or on GitHub
Pages) the page falls back to its built-in JavaScript engine and says so.

Standard library only: no Flask, no pip install. Listens on 127.0.0.1 only.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CANDIDATES = [
    "build/Release/memora.exe", "build/memora.exe", "build/RelWithDebInfo/memora.exe",
    "build/Debug/memora.exe", "bin/memora.exe", "bin/memora", "build/memora",
]
PORTS = range(8765, 8785)

# name -> (memora flag, type, min, max, default). Anything else is ignored.
PARAMS = {
    "n": ("--n", int, 2, 2000, 150),
    "categories": ("--categories", int, 1, 64, 8),
    "degree": ("--degree", float, 0.5, 50.0, 4.0),
    "bridges": ("--bridges", float, 0.0, 1.0, 0.05),
    "seed": ("--seed", int, 0, 10**9, 42),
    "budget": ("--budget", float, 1.0, 100.0, 25.0),  # percent here, fraction for memora
}
ACTIONS = {"info", "generate", "compare", "steps"}
POLICY_RE = re.compile(r"^[a-z_]+(,[a-z_]+)*$")


def find_engine() -> Path | None:
    for rel in CANDIDATES:
        p = ROOT / rel
        if p.is_file():
            return p
    return None


ENGINE = find_engine()


def engine_args(action: str, query: dict[str, list[str]]) -> list[str]:
    args = [str(ENGINE), "--web", action]
    if action == "info":
        return args
    for name, (flag, cast, lo, hi, default) in PARAMS.items():
        raw = query.get(name, [None])[0]
        try:
            value = cast(raw) if raw not in (None, "") else default
        except ValueError:
            raise ValueError(f"{name} must be a number")
        if not lo <= value <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}")
        if name == "budget":
            value = value / 100.0
        args += [flag, str(value)]
    policies = query.get("policies", [""])[0]
    if policies:
        if not POLICY_RE.match(policies):
            raise ValueError("bad policy list")
        args += ["--policies", policies]
    return args


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (http.server naming)
        url = urlparse(self.path)
        if url.path.startswith("/api/"):
            self.api(url.path[len("/api/"):], parse_qs(url.query))
        else:
            super().do_GET()

    def api(self, action: str, query: dict[str, list[str]]):
        if action not in ACTIONS:
            return self.reply(404, {"error": f"unknown action {action}"})
        if ENGINE is None:
            return self.reply(503, {"error": "C++ engine not built"})
        try:
            args = engine_args(action, query)
        except ValueError as e:
            return self.reply(400, {"error": str(e)})
        try:
            done = subprocess.run(args, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return self.reply(504, {"error": "engine timed out"})
        if done.returncode != 0:
            return self.reply(500, {"error": done.stderr.strip() or "engine failed"})
        body = done.stdout.encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        # Always serve the latest app.js / index.html after an edit.
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):  # keep the console readable
        if args and str(args[1]) not in ("200", "304"):
            sys.stderr.write("  " + (fmt % args) + "\n")


def main() -> int:
    if ENGINE is None:
        print("The C++ engine is not built yet.")
        print("Run MEMORA.bat -> option 1 (or `make`), then start this again.")
        return 1
    if not (DOCS / "index.html").is_file():
        print(f"Website not found at {DOCS}")
        return 1

    handler = partial(Handler, directory=str(DOCS))
    server = None
    for port in PORTS:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    if server is None:
        print(f"No free port in {PORTS.start}-{PORTS.stop - 1}.")
        return 1

    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print()
    print("  MEMORA website, running on the C++ engine")
    print(f"  engine : {ENGINE.relative_to(ROOT)}")
    print(f"  open   : {url}")
    print()
    print("  Keep this window open while you use the site.")
    print("  Close it (or press Ctrl+C) to stop.")
    print()
    if "--no-browser" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
