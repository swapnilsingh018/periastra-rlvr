"""Production CLI for Periastra RLVR (`periastra-rlvr`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .envs.registry import ENV_REGISTRY, get_env, list_envs
from .hackbench import run_hackbench
from .receipts import verify_grade_receipt
from .server import serve_http


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="periastra-rlvr",
        description="Anti-Reward-Hacking Physics & Scientific-Coding RLVR Verification Engine",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List all registered parametric physics RLVR environments")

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

    p_ver = sub.add_parser("verify-receipt", help="Verify a SHA-256 grading receipt JSON file")
    p_ver.add_argument("receipt_path", help="Path to receipt JSON file")

    p_hb = sub.add_parser("hackbench", help="Run full 6-environment HackBench red-team + CPU benchmark")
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
        for eid in ids:
            env = get_env(eid)
            for k in range(args.n):
                task = env.generate(seed=args.seed_start + k, difficulty=args.difficulty)
                lines.append(json.dumps(task.to_dict(), ensure_ascii=False))
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Generated {len(lines)} tasks -> {out_p}")
        return 0

    if args.cmd == "grade":
        rows = [json.loads(ln) for ln in Path(args.inp).read_text(encoding="utf-8").splitlines() if ln.strip()]
        results = []
        for row in rows:
            env = get_env(row["env_id"])
            task = env.generate(seed=int(row["seed"]), difficulty=int(row.get("difficulty", 3)))
            g = env.grade(task, row["completion"], isolated=args.isolated)
            results.append(g.to_dict())
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"count": len(results), "results": results}, indent=2), encoding="utf-8")
        passed = sum(1 for r in results if r["passed"])
        print(f"Graded {len(results)} completions ({passed} passed) -> {out_p}")
        return 0

    if args.cmd == "verify-receipt":
        raw = json.loads(Path(args.receipt_path).read_text(encoding="utf-8"))
        receipt = raw.get("receipt", raw)
        ok, exp, clm = verify_grade_receipt(receipt)
        if ok:
            print(f"VERIFIED: {args.receipt_path} (verdict={receipt.get('verdict')}, sha256={clm[:16]}...)")
            return 0
        print(f"INVALID: digest mismatch in {args.receipt_path} (expected={exp[:16]}, claimed={clm[:16]})", file=sys.stderr)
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
