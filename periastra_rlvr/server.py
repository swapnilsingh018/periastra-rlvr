"""Localhost HTTP+JSON RLVR grading microservice for distributed GRPO rollout workers."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple

from .envs.registry import get_env, list_envs
from .receipts import verify_grade_receipt


def handle_grade_request(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        env_id = str(body["env_id"])
        seed = int(body.get("seed", 101))
        difficulty = int(body.get("difficulty", 3))
        completion = str(body["completion"])
        isolated = bool(body.get("isolated", False))
        strict_ipt = bool(body.get("strict_ipt", True))
        env = get_env(env_id)
        task = env.generate(seed=seed, difficulty=difficulty)
        res = env.grade(task, completion, isolated=isolated, strict_ipt=strict_ipt)
        return 200, res.to_dict()
    except KeyError as exc:
        return 400, {"error": f"Missing or invalid key: {exc}"}
    except Exception as exc:
        return 400, {"error": f"{type(exc).__name__}: {exc}"}


def handle_generate_request(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        env_id = str(body["env_id"])
        seed = int(body.get("seed", 101))
        difficulty = int(body.get("difficulty", 3))
        env = get_env(env_id)
        task = env.generate(seed=seed, difficulty=difficulty)
        return 200, task.to_dict()
    except Exception as exc:
        return 400, {"error": f"{type(exc).__name__}: {exc}"}


def handle_verify_receipt_request(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    receipt = body.get("receipt", body)
    ok, expected, claimed = verify_grade_receipt(receipt)
    return 200, {"valid": ok, "expected_sha256": expected, "claimed_sha256": claimed}


class _RLVRHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "periastra-rlvr", "envs": list_envs()})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if self.path == "/v1/grade":
            st, out = handle_grade_request(body)
            self._send_json(st, out)
        elif self.path == "/v1/generate":
            st, out = handle_generate_request(body)
            self._send_json(st, out)
        elif self.path == "/v1/verify-receipt":
            st, out = handle_verify_receipt_request(body)
            self._send_json(st, out)
        else:
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})


def serve_http(host: str = "127.0.0.1", port: int = 8090) -> None:
    srv = ThreadingHTTPServer((host, port), _RLVRHandler)
    print(f"Periastra RLVR grading worker listening on http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()
