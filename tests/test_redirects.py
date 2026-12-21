"""Exercise the real urllib opener with in-memory HTTP responses."""

import io
import os
import unittest
from email.message import Message
from unittest.mock import patch
from urllib.response import addinfourl

from common import NoProxy
from icdcoder.llm import Budget, Client, LLMError, PRICES


def response(status, location=None):
    headers = Message()
    if location:
        headers["Location"] = location
    reply = addinfourl(io.BytesIO(b"{}"), headers, "https://api.openai.com/", status)
    reply.msg = "Synthetic response"
    return reply


class TestRedirects(NoProxy):
    @patch("urllib.request.AbstractHTTPHandler.do_open")
    def test_provider_requests_never_follow_redirects(self, send):
        client = Client(Budget(0.5))
        for method in ("POST", "GET"):
            for code in (301, 302, 303, 307, 308):
                with self.subTest(method=method, status=code):
                    send.reset_mock()
                    send.side_effect = [
                        response(code, "https://example.invalid/path"),
                        response(200),
                    ]
                    with self.assertRaises(LLMError) as err:
                        client._request(
                            method,
                            "https://api.openai.com/v1/models",
                            {"Authorization": "test", "x-api-key": "test"},
                        )
                    self.assertEqual(err.exception.kind, "redirect")
                    self.assertNotIn("example.invalid", str(err.exception))
                    send.assert_called_once()

    @patch("urllib.request.AbstractHTTPHandler.do_open")
    def test_reject_relative_redirect_without_retry(self, send):
        send.side_effect = [response(302, "/new"), response(200), response(200)]
        client = Client(Budget(0.5))
        with self.assertRaises(LLMError) as err:
            client.complete(
                PRICES["gpt-6-luna"], [{"role": "user", "content": "test"}], 8
            )
        self.assertEqual(err.exception.kind, "redirect")
        send.assert_called_once()

    @patch("urllib.request.AbstractHTTPHandler.do_open")
    def test_malformed_location_cannot_interrupt_provider_probe(self, send):
        send.return_value = response(302, "https://[")
        client = Client(Budget(0.5))
        with self.assertRaises(LLMError) as err:
            client._request("GET", "https://api.openai.com/v1/models", {})
        self.assertEqual(err.exception.kind, "redirect")
        send.assert_called_once()

    @patch.dict(os.environ, {"HTTPS_PROXY": "http://proxy.invalid:8080"})
    @patch("urllib.request.AbstractHTTPHandler.do_open")
    def test_https_proxy_preserved_for_normal_requests(self, send):
        send.return_value = response(200)
        client = Client(Budget(0.5))
        status, body = client._request("GET", "https://api.openai.com/v1/models", {})
        self.assertEqual((status, body), (200, b"{}"))
        self.assertEqual(send.call_args.args[1].host, "proxy.invalid:8080")


if __name__ == "__main__":
    unittest.main()
