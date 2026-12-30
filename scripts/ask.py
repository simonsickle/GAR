"""Start a pinned Mac server for a single local question, then release its memory."""

from __future__ import annotations

import http.client
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from gar.cli import argument_parser, query
from gar.model import LocalModel, ModelError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "Qwen4-35B-A3B-Q4_K_M"
SMALL = "Qwen3.5-4B-Q4_K_M"


def ready(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/health")
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


@contextmanager
def local_server(small=False):
    port = int(os.getenv("GAR_PORT", "8080"))
    if not 0 < port <= 65535:
        raise ValueError("GAR_PORT must be between 1 and 65535")
    url = f"http://127.0.0.1:{port}/v1"
    expected, script = (SMALL, "small.sh") if small else (DEFAULT, "qwen4.sh")
    proc = None
    try:
        if not ready(port):
            log = ROOT / ".cache" / f"ask-{port}.log"
            log.parent.mkdir(exist_ok=True)
            print(f"Loading {expected} locally…", file=sys.stderr)
            with log.open("w") as dest:
                proc = subprocess.Popen(
                    [str(ROOT / "scripts" / script), "serve"], stdout=dest, stderr=dest
                )
            deadline = time.monotonic() + 150
            while not ready(port):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise ModelError(f"Could not load {expected}. See {log}")
                time.sleep(0.3)
        if LocalModel(url).model != expected:
            raise ModelError(f"Another model is on port {port}. Choose GAR_PORT or provide --url.")
        yield url
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def ask():
    parser = argument_parser()
    parser.set_defaults(url=os.getenv("GAR_URL"))
    parser.add_argument("--small", action="store_true", help="Use the 3 GB Qwen3.5-4B model")
    args = parser.parse_args()
    if args.url:
        if args.small:
            parser.error("Use --small on its own, or point --url at your model.")
        query(parser, args)
        return
    if args.model and args.model != (SMALL if args.small else DEFAULT):
        parser.error("Provide --url for a custom model.")
    try:
        with local_server(args.small) as args.url:
            query(parser, args)
    except (OSError, ValueError, ModelError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    ask()
