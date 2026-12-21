"""Exercise submission checks with local stand-ins. No Docker, API calls or keys."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from scripts import tiny_proxy


class TestRehearsal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name)
        self.notes = self.cwd / "input notes.jsonl"
        self.notes.write_text('{"id": 42, "text": "note"}\n')
        self.install("git", """if [ "$1" = clone ]; then
  mkdir -p "$4/public/data"
  echo '[{"code":"CA07.0"}]' > "$4/public/data/mms-2026-01.json"
else
  echo '123abc snapshot'
fi""")
        self.install("docker", """if [ "$1 $2" = "compose run" ]; then
  cp "$PRED" out/predictions.jsonl
elif [ "$1 $2" = "container ls" ]; then
  case "$*" in
    *"status=exited"*"label=com.docker.compose.project=$COMPOSE_PROJECT_NAME"*"label=com.docker.compose.service=coder"*) echo test-rehearsal ;;
  esac
elif [ "$*" = "container rm test-rehearsal" ]; then
  touch "$PRED.cleaned"
fi""")

    def install(self, name, body):
        path = self.cwd / name
        path.write_text(f"#!/bin/sh\nset -eu\n{body}\n")
        path.chmod(0o700)

    def rehearse(self, rows, relative=False):
        pred = self.cwd / "results"
        pred.write_text("".join(json.dumps(row) + "\n" for row in rows))
        script = Path(__file__).resolve().parents[1] / "scripts/rehearse.sh"
        return subprocess.run(
            ["sh", str(script), "dummy.bundle", self.notes.name if relative else str(self.notes)],
            env={"PATH": f"{self.cwd}:{os.environ['PATH']}", "PRED": str(pred)},
            cwd=self.cwd, text=True, capture_output=True, timeout=10,
        )

    def test_relative_notes_path_resolves_before_changing_directory(self):
        result = self.rehearse([{"id": 42, "codes": ["CA07.0"]}], relative=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK", result.stdout)

    def test_stopped_one_off_container_is_removed_even_when_validation_fails(self):
        self.assertNotEqual(self.rehearse([]).returncode, 0)
        self.assertTrue((self.cwd / "results.cleaned").is_file())

    def test_bad_predictions_exit_nonzero(self):
        valid = {"id": 42, "codes": ["CA07.0"]}
        for rows in ([], [valid, valid], [valid, dict(valid, id=5)],
                     [dict(valid, codes=[])], [dict(valid, codes=["bad"])],
                     [dict(valid, codes=["CA07.0"] * 4)]):
            with self.subTest(rows=rows):
                result = self.rehearse(rows)
                self.assertIn("FAIL", result.stdout)
                self.assertNotEqual(result.returncode, 0)


class TestProxy(unittest.TestCase):
    def test_default_and_explicit_binding(self):
        for args, expected in (([], "127.0.0.1"), (["--bind", "192.0.2.1"], "192.0.2.1")):
            with self.subTest(args=args), mock.patch.object(sys, "argv", ["proxy", "8899", *args]), \
                    mock.patch.object(tiny_proxy.socket, "socket") as socket:
                socket.return_value.bind.side_effect = OSError("test stop")
                with self.assertRaises(OSError):
                    tiny_proxy.main()
                socket.return_value.bind.assert_called_once_with((expected, 8899))

    def request(self, target, extra=b""):
        client = mock.Mock()
        client.recv.side_effect = [b"CONNECT " + target + b" HTTP/1.1\r\n" + extra + b"\r\n", b""]
        with mock.patch.object(tiny_proxy.socket, "create_connection", side_effect=OSError) as connect:
            tiny_proxy.handle(client, [], threading.Lock())
        return connect

    def test_only_two_grading_destinations(self):
        for host in ("api.openai.com", "api.anthropic.com"):
            self.request(f"{host}:443".encode()).assert_called_once_with((host, 443), timeout=30)
        for target in (b"localhost:443", b"api.openai.com:80", b"api.openai.com.example:443"):
            self.request(target).assert_not_called()

    def test_headers_have_a_size_limit(self):
        self.request(b"api.openai.com:443", b"X-Test: " + b"a" * 65536 + b"\r\n").assert_not_called()
