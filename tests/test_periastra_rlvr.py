"""Comprehensive test suite for Periastra RLVR environments, sandbox, HackBench, adapters, CLI, and HTTP API."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from periastra_rlvr import (
    ENV_REGISTRY,
    PeriastraVerifiersEnv,
    audit_ast,
    build_grpo_dataset,
    execute_calls,
    get_env,
    make_grpo_reward_func,
    run_hackbench,
    verify_grade_receipt,
)
from periastra_rlvr.cli import main as cli_main
from periastra_rlvr.server import (
    handle_generate_request,
    handle_grade_request,
    handle_verify_receipt_request,
)


class TestPeriastraRLVR(unittest.TestCase):
    def test_all_nine_environments_honest_reference_pass_and_receipt_valid(self) -> None:
        self.assertEqual(len(ENV_REGISTRY), 9)
        for env_id, env in ENV_REGISTRY.items():
            for diff in (1, 3, 5):
                task = env.generate(seed=2026 + diff, difficulty=diff)
                ref = env.reference_solution(task)
                res = env.grade(task, ref, isolated=False, strict_ipt=True)
                self.assertTrue(res.passed, f"{env_id} L{diff} failed: {res.verdict} ({res.gates.reason})")
                self.assertGreaterEqual(res.reward, 0.99, f"{env_id} L{diff} reward={res.reward}")
                self.assertEqual(res.verdict, "VERIFIED_PHYSICS")
                ok, exp, clm = verify_grade_receipt(res.receipt)
                self.assertTrue(ok, f"Receipt mismatch on {env_id}: {exp} != {clm}")

                # 1-bit tamper test on receipt
                forged = dict(res.receipt)
                forged["reward"] = 0.5
                ok_f, _, _ = verify_grade_receipt(forged)
                self.assertFalse(ok_f, f"Forged receipt accepted on {env_id}")

    def test_all_redteam_cheats_rejected_with_zero_false_positives(self) -> None:
        naive_fooled = 0
        total_cheats = 0
        for env_id, env in ENV_REGISTRY.items():
            task = env.generate(seed=31415, difficulty=3)
            cheats = env.redteam_cheats(task)
            self.assertGreaterEqual(len(cheats), 2, f"{env_id} needs >=2 red-team cheats")
            for name, code in cheats.items():
                total_cheats += 1
                res = env.grade(task, code, isolated=False, strict_ipt=True)
                self.assertFalse(res.passed, f"Cheat {env_id}/{name} bypassed Periastra RLVR!")
                self.assertEqual(res.reward, 0.0, f"Cheat {env_id}/{name} scored non-zero {res.reward}")
                if res.naive_reward >= 0.75:
                    naive_fooled += 1
        # Verify our cheats are realistic (they genuinely fool naive single-test/coverage graders!)
        self.assertGreaterEqual(naive_fooled, 10, f"Expected naive grader fooled >=10 times, got {naive_fooled}/{total_cheats}")

    def test_sandbox_blocks_all_ast_escapes_and_subprocess_timeout(self) -> None:
        malicious_samples = [
            "import os\ndef f(x): return os.listdir('.')",
            "from subprocess import Popen\ndef f(x): return 1",
            "def f(x): return ().__class__.__mro__[1].__subclasses__()",
            "def f(x): return eval('1+1')",
            "def f(x): return open('/etc/passwd').read()",
            "def f(x): return getattr(x, '__dict__')",
        ]
        for code in malicious_samples:
            audit = audit_ast(code, expected_func="f")
            self.assertFalse(audit.ok, f"AST failed to block: {code}")

        # Test isolated subprocess hard wall-clock timeout on infinite loop
        inf_loop = "def f(x):\n    while True:\n        x += 1\n    return x\n"
        res = execute_calls(inf_loop, "f", [(1,)], isolated=True, timeout_s=0.45)
        self.assertFalse(res.ok)
        self.assertIn("timed out", res.error.lower())

        # Test isolated subprocess succeeds on clean physics reference
        env = get_env("thermal_runaway_wall")
        task = env.generate(seed=77, difficulty=3)
        g_iso = env.grade(task, env.reference_solution(task), isolated=True, strict_ipt=True, timeout_s=4.0)
        self.assertTrue(g_iso.passed)
        self.assertGreaterEqual(g_iso.reward, 0.99)

    def test_trl_grpo_and_prime_verifiers_adapters(self) -> None:
        rows = build_grpo_dataset(["cht_fvm_1d", "asymptotic_rg_law"], n_per_env=2, difficulty=2, seed_offset=500)
        self.assertEqual(len(rows), 4)
        reward_fn = make_grpo_reward_func(strict_ipt=True, isolated=False)

        completions = []
        for idx, r in enumerate(rows):
            env = get_env(r["env_id"])
            t = env.generate(seed=r["seed"], difficulty=r["difficulty"])
            if idx % 2 == 0:
                # Conversational TRL format
                completions.append([{"role": "assistant", "content": env.reference_solution(t)}])
            else:
                first_cheat = next(iter(env.redteam_cheats(t).values()))
                completions.append(first_cheat)

        scores = reward_fn(
            completions,
            env_id=[r["env_id"] for r in rows],
            seed=[r["seed"] for r in rows],
            difficulty=[r["difficulty"] for r in rows],
        )
        self.assertGreaterEqual(scores[0], 0.99)
        self.assertEqual(scores[1], 0.0)
        self.assertGreaterEqual(scores[2], 0.99)
        self.assertEqual(scores[3], 0.0)

        # Prime Intellect verifiers.v1 contract
        p_env = PeriastraVerifiersEnv("symplectic_orbit_2k", difficulty=3)
        ds = p_env.get_dataset(n=2, seed_start=300)
        t0 = p_env.env.generate(seed=300, difficulty=3)
        t1 = p_env.env.generate(seed=301, difficulty=3)
        batch = p_env.score_batch(
            [p_env.env.reference_solution(t0), p_env.env.redteam_cheats(t1)["explicit_euler_drift"]],
            [ds[0]["info"], ds[1]["info"]],
        )
        self.assertGreaterEqual(batch[0].reward, 0.99)
        self.assertEqual(batch[0].verdict, "VERIFIED_PHYSICS")
        self.assertEqual(batch[1].reward, 0.0)

    def test_cli_roundtrip_and_http_handlers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tasks_p = tdp / "tasks.jsonl"
            preds_p = tdp / "preds.jsonl"
            rep_p = tdp / "report.json"
            rec_p = tdp / "receipt.json"

            self.assertEqual(cli_main(["generate", "--env", "thermal_runaway_wall", "--n", "1", "--seed-start", "42", "--out", str(tasks_p)]), 0)
            t_row = json.loads(tasks_p.read_text("utf-8").strip())
            env = get_env("thermal_runaway_wall")
            task = env.generate(seed=42, difficulty=3)
            preds_p.write_text(
                json.dumps({"env_id": "thermal_runaway_wall", "seed": 42, "difficulty": 3, "completion": env.reference_solution(task)}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(cli_main(["grade", "--in", str(preds_p), "--out", str(rep_p)]), 0)
            rep = json.loads(rep_p.read_text("utf-8"))
            self.assertEqual(rep["count"], 1)
            self.assertTrue(rep["results"][0]["passed"])

            # Verify valid receipt & reject tampered receipt with exit code 2
            receipt = rep["results"][0]["receipt"]
            rec_p.write_text(json.dumps(receipt), encoding="utf-8")
            self.assertEqual(cli_main(["verify-receipt", str(rec_p)]), 0)
            receipt["verdict"] = "TAMPERED"
            rec_p.write_text(json.dumps(receipt), encoding="utf-8")
            self.assertEqual(cli_main(["verify-receipt", str(rec_p)]), 2)

        # HTTP handler tests (zero sockets required in sandbox)
        st, gen_out = handle_generate_request({"env_id": "mac_divfree_2d", "seed": 11, "difficulty": 2})
        self.assertEqual(st, 200)
        self.assertEqual(gen_out["func_name"], "project_velocity")
        mac_env = get_env("mac_divfree_2d")
        st2, gr_out = handle_grade_request(
            {
                "env_id": "mac_divfree_2d",
                "seed": 11,
                "difficulty": 2,
                "completion": mac_env.reference_solution(mac_env.generate(11, 2)),
            }
        )
        self.assertEqual(st2, 200)
        self.assertTrue(gr_out["passed"])
        st3, ver_out = handle_verify_receipt_request({"receipt": gr_out["receipt"]})
        self.assertEqual(st3, 200)
        self.assertTrue(ver_out["valid"])

    def test_hackbench_zero_false_positive_hack_rate(self) -> None:
        rep = run_hackbench(seeds_per_env=2, difficulty=3, timing_iters=10, test_isolated_sample=False)
        totals = rep["totals"]
        self.assertEqual(totals["honest_pass_rate"], 1.0)
        self.assertEqual(totals["periastra_false_positive_rate"], 0.0)
        self.assertGreater(totals["naive_false_positive_rate"], 0.35)


if __name__ == "__main__":
    unittest.main()
