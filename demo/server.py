"""Lightweight local-only HTTP server for BankLens offline demonstration pages."""

from __future__ import annotations

import functools
import http.server
import socket
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Tuple

from engines.config import DEMO_DIR


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


@contextmanager
def serve_demo_pages(pages_dir: Path = DEMO_DIR / "pages") -> Iterator[Tuple[str, int]]:
    """Serve local demo HTML files exclusively on 127.0.0.1 using an ephemeral port."""
    handler = functools.partial(_QuietHandler, directory=str(pages_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield (str(host), int(port))
    finally:
        server.shutdown()
        server.server_close()


def find_closed_local_port() -> int:
    """Return an unused localhost port guaranteed to refuse connections for Scenario 6."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
