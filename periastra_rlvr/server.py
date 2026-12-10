"""Localhost HTTP+JSON RLVR grading microservice for distributed GRPO rollout workers.

Endpoints:
  GET  /health             -> {"status": "ok", "service": "periastra-rlvr", "envs": [...]}
  POST /v1/generate        -> {"env_id", "seed", "difficulty"} -> RLVRTask JSON
  POST /v1/grade           -> {"env_id", "seed", "difficulty", "completion", "isolated", "strict_ipt", "timeout_s"} -> GradeResult JSON
  POST /v1/grade-batch     -> {"items": [...], "max_workers": 4} -> {"results": [...], "count": N}
  POST /v1/verify-receipt  -> {"receipt": {...}} -> {"valid", "expected_sha256", "claimed_sha256"}
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

from .envs.registry import get_env, list_envs
from .receipts import verify_grade_receipt
from .sandbox import IsolatedWorkerPool

MAX_BODY_BYTES = 4 * 1024 * 1024  # 4 MiB hard cap against OOM payloads
MAX_BATCH_ITEMS = 512


def handle_grade_request(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        env_id = str(body["env_id"])
        seed = int(body.get("seed", 101))
        difficulty = int(body.get("difficulty", 3))
        completion = str(body["completion"])
        isolated = bool(body.get("isolated", False))
        strict_ipt = bool(body.get("strict_ipt", True))
        timeout_s = max(0.1, min(30.0, float(body.get("timeout_s", 2.0))))
        env = get_env(env_id)
        task = env.generate(seed=seed, difficulty=difficulty)
        res = env.grade(task, completion, isolated=isolated, strict_ipt=strict_ipt, timeout_s=timeout_s)
        return 200, res.to_dict()
    except KeyError as exc:
        return 400, {"error": f"Missing or invalid key: {exc}"}
    except Exception as exc:
        return 400, {"error": f"{type(exc).__name__}: {exc}"}


def handle_grade_batch_request(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    items = body.get("items")
    if not isinstance(items, list) or not items:
        return 400, {"error": "Field 'items' must be a non-empty list of grade request objects"}
    if len(items) > MAX_BATCH_ITEMS:
        return 400, {"error": f"Batch size {len(items)} exceeds maximum {MAX_BATCH_ITEMS}"}
    workers = max(1, min(32, int(body.get("max_workers", 4))))

    def _run_one(item: Any, wpool=None) -> Dict[str, Any]:
        if not isinstance(item, dict):
            return {"status": 400, "error": "Each item must be a JSON object"}
        if wpool is not None and bool(item.get("isolated", False)):
            with wpool.activate():
                st, out = handle_grade_request(item)
        else:
            st, out = handle_grade_request(item)
        return out if st == 200 else {"status": st, **out}

    any_iso = any(isinstance(it, dict) and bool(it.get("isolated", False)) for it in items)
    if any_iso and len(items) > 1:
        with IsolatedWorkerPool(max_workers=min(workers, len(items))) as wpool:
            if workers > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
                    results: List[Dict[str, Any]] = list(pool.map(lambda it: _run_one(it, wpool), items))
            else:
                results = [_run_one(it, wpool) for it in items]
    elif workers <= 1 or len(items) <= 1:
        results = [_run_one(it, None) for it in items]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            results = list(pool.map(lambda it: _run_one(it, None), items))
    return 200, {"count": len(results), "results": results}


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
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return
        if length < 0:
            self._send_json(400, {"error": "Negative Content-Length header"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": f"Payload exceeds {MAX_BODY_BYTES} byte limit"})
            return

        raw = self.rfile.read(length) if length > 0 else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if not isinstance(body, dict):
            self._send_json(400, {"error": "Request body must be a JSON object"})
            return

        if self.path == "/v1/grade":
            st, out = handle_grade_request(body)
            self._send_json(st, out)
        elif self.path == "/v1/grade-batch":
            st, out = handle_grade_batch_request(body)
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
        srv.shutdown()
