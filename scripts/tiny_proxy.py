#!/usr/bin/env python3
"""A minimal HTTP CONNECT proxy for testing the graded network path.

    python3 scripts/tiny_proxy.py 8899

By default it listens only on loopback. If Docker cannot reach that address,
use --bind with the host address of a trusted Docker interface.

The grading box reaches the model API only through an HTTPS proxy.  This is
the smallest such proxy (tunnels only, no caching, no TLS interception) so
that the run can be rehearsed with ``HTTPS_PROXY`` set exactly as it will be
there.  Standard library only.
"""
from __future__ import annotations

import argparse
import socket
import threading

ALLOWED = frozenset({"api.openai.com:443", "api.anthropic.com:443"})
MAX_HEADER_BYTES = 16384


def pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def handle(client: socket.socket, log: list[str], lock: threading.Lock) -> None:
    try:
        client.settimeout(30)
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = client.recv(4096)
            if not chunk:
                return
            req += chunk
            if len(req) > MAX_HEADER_BYTES:
                client.sendall(b"HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\n\r\n")
                return
        first = req.split(b"\r\n", 1)[0].decode("latin-1")
        parts = first.split()
        if len(parts) != 3 or parts[0] != "CONNECT" or parts[1] not in ALLOWED:
            client.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            return
        target = parts[1]
        host, port = target.rsplit(":", 1)
        with lock:
            log.append(target)
        with socket.create_connection((host, int(port)), timeout=30) as upstream:
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            client.settimeout(None)
            upstream.settimeout(None)
            t = threading.Thread(target=pipe, args=(upstream, client), daemon=True)
            t.start()
            pipe(client, upstream)
    except OSError as e:
        with lock:
            log.append(f"error {e}")
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, nargs="?", default=8899)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.bind, args.port))
    srv.listen(64)
    print(f"tiny_proxy listening on {args.bind}:{args.port}", flush=True)
    log: list[str] = []
    lock = threading.Lock()
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn, log, lock), daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
