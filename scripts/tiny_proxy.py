#!/usr/bin/env python3
"""A minimal HTTP CONNECT proxy for testing the graded path offline.

    python3 scripts/tiny_proxy.py 8899

The grading box reaches the model API only through an HTTPS proxy.  This is
the smallest such proxy (tunnels only, no caching, no TLS interception) so
that the run can be rehearsed with ``HTTPS_PROXY`` set exactly as it will be
there.  Standard library only.
"""
from __future__ import annotations

import socket
import sys
import threading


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
            chunk = client.recv(65536)
            if not chunk:
                return
            req += chunk
        first = req.split(b"\r\n", 1)[0].decode("latin-1")
        method, target = first.split(" ")[0], first.split(" ")[1]
        if method != "CONNECT":
            client.sendall(b"HTTP/1.1 501 Not Implemented\r\nContent-Length: 0\r\n\r\n")
            return
        host, port = target.rsplit(":", 1)
        with lock:
            log.append(target)
        upstream = socket.create_connection((host, int(port)), timeout=30)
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
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(64)
    print(f"tiny_proxy listening on {port}", flush=True)
    log: list[str] = []
    lock = threading.Lock()
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn, log, lock), daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
