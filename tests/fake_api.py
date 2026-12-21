"""A fake OpenAI-compatible endpoint, so the failure paths can be tested without a network or a key.

    api = FakeAPI(); api.start()      # then point llm.OPENAI_CHAT at api.url
    api.mode = "refuse"               # what the next requests answer
    api.requests                      # parsed request bodies, oldest first
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeAPI:
    MODES = ("ok", "refuse", "quota", "auth", "missing", "rate", "garbage", "shape", "empty", "slow", "hang")

    def __init__(
        self,
        reply: str = '{"codes": ["CA23.32"], "why": "test"}',
        in_tokens: int = 1000,
        out_tokens: int = 50,
        extract_reply: str = '{"diagnosis": ["asthma"], "details": [], "ruled_out": [], "patient": "adult", "icd11": []}',
    ) -> None:
        self.mode = "ok"
        self.reply = reply  # what the selection call gets
        self.extract_reply = extract_reply  # what the extraction call gets
        self.in_tokens = in_tokens
        self.out_tokens = out_tokens
        self.by_model: dict[str, str] = {}  # a selection reply for one model name, overriding ``reply``
        self.requests: list[dict] = []
        self.rate_hits = 0
        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}/v1/chat/completions"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def start(self) -> "FakeAPI":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()

    def _handler(self):
        api = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep test output clean
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw or b"{}")
                except json.JSONDecodeError:
                    body = {"_raw": raw.decode("latin-1")}
                body["_auth"] = self.headers.get("Authorization", "")
                api.requests.append(body)
                m = api.mode
                if "input" in body and m == "ok":  # embeddings: a fixed vector per input, by its first letter
                    dims = int(body.get("dimensions", 8))
                    def vec(t):
                        return [float(ord(t[:1] or "a") % 7 == k) + 0.1 for k in range(dims)]
                    data = [{"index": i, "embedding": vec(t)} for i, t in enumerate(body["input"])]
                    return self._send(200, {"data": data, "usage": {"prompt_tokens": 3 * len(body["input"])}})
                if m == "hang":
                    time.sleep(30)
                    return
                if m == "slow":
                    time.sleep(3)
                if m == "refuse":
                    return self._send(402, {"error": {"message": "This key has exceeded its budget"}})
                if m == "quota":  # what OpenAI answers once a key's spend limit is reached
                    return self._send(429, {"error": {"message": "Your API key has reached its configured spend limit.", "type": "insufficient_quota", "code": "api_key_spend_limit_exceeded"}})
                if m == "auth":
                    return self._send(401, {"error": {"message": "Incorrect API key provided"}})
                if m == "missing":
                    return self._send(404, {"error": {"message": "The model does not exist"}})
                if m == "rate":
                    api.rate_hits += 1
                    if api.rate_hits == 1:
                        return self._send(429, {"error": {"message": "Rate limit reached"}})
                if m == "garbage":
                    return self._send(200, None, raw=b"<html>proxy error</html>")
                if m == "shape":
                    return self._send(200, {"object": "chat.completion", "choices": []})
                if m == "empty" and len(api.requests) == 1:
                    return self._send(200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {}})
                content = json.dumps(body.get("messages", ""))
                text = api.by_model.get(body.get("model"), api.reply)
                if "Reply with the word OK" in content:
                    text = "OK"
                elif "Return JSON exactly in this shape" in content:  # the extraction prompt
                    text = api.extract_reply
                self._send(
                    200,
                    {
                        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": api.in_tokens, "completion_tokens": api.out_tokens},
                    },
                )

            def _send(self, status: int, data, raw: bytes | None = None) -> None:
                payload = raw if raw is not None else json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    if api.mode not in ("slow", "hang"):
                        raise

        return H
