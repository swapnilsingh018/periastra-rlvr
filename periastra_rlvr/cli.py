"""Production CLI for Periastra RLVR (`periastra-rlvr`)."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .envs.registry import ENV_REGISTRY, get_env, list_envs
from .hackbench import run_hackbench
from .receipts import verify_grade_receipt
from .sandbox import IsolatedWorkerPool
from .server import serve_http


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="periastra-rlvr",
        description="Anti-Reward-Hacking Physics & Industrial Engineering RLVR Verification Engine",
    )
    parser.add_argument("--version", action="version", version=f"periastra-rlvr {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List all 9 registered parametric physics & industrial RLVR environments")

    p_gen = sub.add_parser("generate", help="Generate parametric RLVR JSONL tasks")
    p_gen.add_argument("--env", default="all", help="Environment ID or 'all'")
    p_gen.add_argument("--n", type=int, default=10, help="Tasks per environment")
    p_gen.add_argument("--difficulty", type=int, default=3, help="Difficulty L1..L5")
    p_gen.add_argument("--seed-start", type=int, default=101)
    p_gen.add_argument("--out", required=True, help="Output JSONL file path")

    p_grade = sub.add_parser("grade", help="Grade completions JSONL against parametric RLVR tasks")
    p_grade.add_argument("--in", dest="inp", required=True, help="Input JSONL with env_id, seed, difficulty, completion")
    p_grade.add_argument("--out", required=True, help="Output JSON report path")
    p_grade.add_argument("--isolated", action="store_true", help="Run each candidate in isolated subprocess")
    p_grade.add_argument("--max-workers", type=int, default=1, help="Parallel worker threads/subprocesses")
    p_grade.add_argument("--timeout", type=float, default=2.0, help="Per-completion timeout in seconds")
    p_grade.add_argument("--no-strict-ipt", action="store_true", help="Use GRPO curriculum shaping mode instead of strict zero-gating")

    p_ver = sub.add_parser("verify-receipt", help="Verify a SHA-256 grading receipt JSON file (or full grade report JSON)")
    p_ver.add_argument("receipt_path", help="Path to receipt JSON or grade report JSON file")

    p_hb = sub.add_parser("hackbench", help="Run full 9-environment HackBench red-team + CPU benchmark")
    p_hb.add_argument("--seeds", type=int, default=8)
    p_hb.add_argument("--iters", type=int, default=40)
    p_hb.add_argument("--no-isolated", action="store_true")
    p_hb.add_argument("--out", help="Optional path to save HackBench JSON report")

    p_srv = sub.add_parser("serve", help="Start localhost HTTP+JSON RLVR grading worker")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8090)

    args = parser.parse_args(argv)

    if args.cmd == "list":
        print(json.dumps(list_envs(), indent=2))
        return 0

    if args.cmd == "generate":
        ids = list(ENV_REGISTRY.keys()) if args.env == "all" else [args.env]
        lines = []
        try:
            for eid in ids:
                env = get_env(eid)
                for k in range(args.n):
                    task = env.generate(seed=args.seed_start + k, difficulty=args.difficulty)
                    lines.append(json.dumps(task.to_dict(), ensure_ascii=False))
        except KeyError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Generated {len(lines)} tasks -> {out_p}")
        return 0

    if args.cmd == "grade":
        inp_p = Path(args.inp)
        if not inp_p.is_file():
            print(f"ERROR: Input file not found: {inp_p}", file=sys.stderr)
            return 1
        rows: List[Dict[str, Any]] = []
        for lineno, ln in enumerate(inp_p.read_text(encoding="utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if not isinstance(obj, dict):
                    raise ValueError("Expected JSON object per line")
                rows.append(obj)
            except Exception as exc:
                print(f"ERROR: Malformed JSONL at {inp_p}:{lineno}: {exc}", file=sys.stderr)
                return 1

        workers = max(1, int(args.max_workers))
        strict_ipt = not bool(args.no_strict_ipt)
        timeout_s = max(0.1, float(args.timeout))

        def _grade_row(row: Dict[str, Any], pool: Optional[IsolatedWorkerPool]) -> Dict[str, Any]:
            env = get_env(row["env_id"])
            task = env.generate(seed=int(row["seed"]), difficulty=int(row.get("difficulty", 3)))
            if pool is not None:
                with pool.activate():
                    g = env.grade(task, row["completion"], isolated=True, strict_ipt=strict_ipt, timeout_s=timeout_s)
            else:
                g = env.grade(task, row["completion"], isolated=args.isolated, strict_ipt=strict_ipt, timeout_s=timeout_s)
            return g.to_dict()

        try:
            if args.isolated and len(rows) > 1:
                with IsolatedWorkerPool(max_workers=min(workers, len(rows))) as wpool:
                    if workers > 1:
                        with ThreadPoolExecutor(max_workers=min(workers, len(rows))) as tpool:
                            results = list(tpool.map(lambda r: _grade_row(r, wpool), rows))
                    else:
                        results = [_grade_row(r, wpool) for r in rows]
            elif workers > 1 and len(rows) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(rows))) as tpool:
                    results = list(tpool.map(lambda r: _grade_row(r, None), rows))
            else:
                results = [_grade_row(r, None) for r in rows]
        except Exception as exc:
            print(f"ERROR: Grading failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"count": len(results), "results": results}, indent=2), encoding="utf-8")
        passed = sum(1 for r in results if r["passed"])
        print(f"Graded {len(results)} completions ({passed} passed) -> {out_p}")
        return 0

    if args.cmd == "verify-receipt":
        rec_p = Path(args.receipt_path)
        if not rec_p.is_file():
            print(f"ERROR: Receipt file not found: {rec_p}", file=sys.stderr)
            return 1
        try:
            raw = json.loads(rec_p.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"ERROR: Invalid JSON in {rec_p}: {exc}", file=sys.stderr)
            return 1

        # Support both multi-result grade reports (`{"results": [...]}`) and single receipts
        if isinstance(raw, dict) and isinstance(raw.get("results"), list):
            total = len(raw["results"])
            bad = 0
            for idx, item in enumerate(raw["results"]):
                receipt = item.get("receipt", item) if isinstance(item, dict) else {}
                ok, exp, clm = verify_grade_receipt(receipt)
                if not ok:
                    bad += 1
                    print(f"INVALID [{idx}]: digest mismatch (expected={exp[:16]}, claimed={clm[:16]})", file=sys.stderr)
            if bad == 0:
                print(f"VERIFIED: {total}/{total} receipts valid in {rec_p}")
                return 0
            print(f"INVALID: {bad}/{total} receipts failed verification in {rec_p}", file=sys.stderr)
            return 2

        receipt = raw.get("receipt", raw) if isinstance(raw, dict) else {}
        ok, exp, clm = verify_grade_receipt(receipt)
        if ok:
            print(f"VERIFIED: {rec_p} (verdict={receipt.get('verdict')}, sha256={clm[:16]}...)")
            return 0
        print(f"INVALID: digest mismatch in {rec_p} (expected={exp[:16]}, claimed={clm[:16]})", file=sys.stderr)
        return 2

    if args.cmd == "hackbench":
        report = run_hackbench(
            seeds_per_env=args.seeds,
            timing_iters=args.iters,
            test_isolated_sample=not args.no_isolated,
        )
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["totals"], indent=2))
        return 0

    if args.cmd == "serve":
        serve_http(host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
