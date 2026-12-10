"""Comprehensive test suite for Periastra RLVR environments, sandbox, HackBench, adapters, CLI, and HTTP API."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from periastra_rlvr import (
    ENV_REGISTRY,
    IsolatedWorkerPool,
    PeriastraVerifiersEnv,
    audit_ast,
    build_grpo_dataset,
    execute_calls,
    extract_answer_code,
    get_env,
    list_env_ids,
    list_envs,
    make_grpo_reward_func,
    run_hackbench,
    verify_grade_receipt,
)
from periastra_rlvr.cli import main as cli_main
from periastra_rlvr.server import (
    handle_generate_request,
    handle_grade_batch_request,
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

    def test_sandbox_blocks_frame_introspection_and_module_sys_escapes(self) -> None:
        advanced_escapes = [
            "def f(x):\n    g = (i for i in [1])\n    return g.gi_frame.f_back.f_globals",
            "def f(x):\n    g = (i for i in [1])\n    return g.gi_frame.f_builtins",
            "def f(x):\n    return '{0.__class__.__mro__}'.format(1)",
            "def f(x):\n    return '{x.__class__}'.format_map({'x': 1})",
            "import typing\ndef f(x): return typing.sys.modules['os']",
            "from typing import sys\ndef f(x): return sys.version",
            "from collections import _sys\ndef f(x): return _sys",
            "import typing.sys\ndef f(x): return 1",
            "def f(x):\n    try:\n        1/0\n    except Exception as e:\n        match e:\n            case ZeroDivisionError(__traceback__=tb):\n                return tb\n",
        ]
        for code in advanced_escapes:
            res = execute_calls(code, "f", [(1,)], isolated=False)
            self.assertFalse(res.ok, f"Escape NOT blocked in AST mode: {code}")

        # Verify active generator gi_frame escape is blocked at AST level before execution
        active_gen = (
            "def f(x):\n"
            "    h = []\n"
            "    def gen():\n"
            "        yield h[0].gi_frame.f_back\n"
            "    g = gen()\n"
            "    h.append(g)\n"
            "    return list(g)\n"
        )
        audit = audit_ast(active_gen, expected_func="f")
        self.assertFalse(audit.ok)
        self.assertTrue(any("gi_frame" in v or "f_back" in v for v in audit.violations))

    def test_real_llm_extraction_imports_print_and_prompt_schemas(self) -> None:
        env = get_env("datacenter_hbm_stack")
        task = env.generate(seed=42, difficulty=2)
        plain_ref, _ = extract_answer_code(env.reference_solution(task), task.func_name)
        fn = task.func_name

        # 1. DeepSeek-R1 <think> with wrong draft fence before final good fence (no <answer> tag)
        r1_comp = (
            f"<think>\nDraft idea:\n```python\ndef {fn}(params): return {{}}\n```\nFixed it!\n</think>\n"
            f"Final answer:\n```python\n{plain_ref}\n```"
        )
        r1 = env.grade(task, r1_comp, strict_ipt=True, isolated=False)
        self.assertTrue(r1.passed, f"R1 <think> extraction failed: {r1.gates.reason}")

        # 2. Unfenced code with helper function above main function
        helper_body = plain_ref.replace("return {", "T = _noop(T)\n    return {")
        helper_comp = f"def _noop(v):\n    return v\n\n{helper_body}"
        r_help = env.grade(task, helper_comp, strict_ipt=True, isolated=False)
        self.assertTrue(r_help.passed, f"Unfenced helper above main failed: {r_help.gates.reason}")

        # 3. Real LLM stdlib imports (typing, statistics, collections, functools) + debug print()
        typed_print = (
            "```python\n"
            "from typing import Dict, Any, List\n"
            "from collections import defaultdict\n"
            "from functools import lru_cache\n"
            "import statistics\n"
            + plain_ref.replace("return {", "print('converged', statistics.mean(T))\n    return {")
            + "\n```"
        )
        r_ast = env.grade(task, typed_print, strict_ipt=True, isolated=False)
        self.assertTrue(r_ast.passed, f"Typed+print AST failed: {r_ast.gates.reason}")
        r_iso = env.grade(task, typed_print, strict_ipt=True, isolated=True, timeout_s=4.0)
        self.assertTrue(r_iso.passed, f"Typed+print ISO failed: {r_iso.gates.reason}")

        # 4. Every prompt explicitly specifies pure-Python stdlib constraint & func name
        self.assertEqual(len(list_env_ids()), 9)
        for eid in list_env_ids():
            e = get_env(eid)
            t = e.generate(seed=55, difficulty=2)
            self.assertIn(t.func_name, t.prompt)
            self.assertIn("pure Python stdlib", t.prompt)

    def test_grpo_curriculum_shaping_parallel_batch_and_http_batch(self) -> None:
        # Curriculum shaping (strict_ipt=False) provides smooth non-zero gradient on tiny 0.05% error
        cht = get_env("cht_fvm_1d")
        t = cht.generate(seed=77, difficulty=3)
        plain, _ = extract_answer_code(cht.reference_solution(t), t.func_name)
        imperfect_body = plain.replace("return T", "T = [v * 1.0005 for v in T]\n    return T")
        imperfect = f"```python\n{imperfect_body}\n```"
        r_strict = cht.grade(t, imperfect, strict_ipt=True, isolated=False)
        r_curriculum = cht.grade(t, imperfect, strict_ipt=False, isolated=False)
        self.assertEqual(r_strict.reward, 0.0)
        self.assertGreater(r_curriculum.reward, 0.15)
        self.assertFalse(r_curriculum.passed)

        # build_grpo_dataset accepts list_envs() dicts directly & max_workers parallelizes cleanly
        rows = build_grpo_dataset(list_envs()[:3], n_per_env=1, difficulty=2, seed_offset=900)
        self.assertEqual(len(rows), 3)
        comps = [get_env(r["env_id"]).reference_solution(get_env(r["env_id"]).generate(r["seed"], r["difficulty"])) for r in rows]
        rf_par = make_grpo_reward_func(strict_ipt=True, isolated=True, max_workers=3, timeout_s=4.0)
        scores = rf_par(
            comps,
            env_id=[r["env_id"] for r in rows],
            seed=[r["seed"] for r in rows],
            difficulty=[r["difficulty"] for r in rows],
        )
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(s >= 0.99 for s in scores), f"Parallel TRL scores failed: {scores}")

        # Prime parallel score_batch
        penv = PeriastraVerifiersEnv("datacenter_hbm_stack", difficulty=2, isolated=True, max_workers=2, timeout_s=4.0)
        ds = penv.get_dataset(n=2, seed_start=120)
        p_comps = [penv.env.reference_solution(penv.env.generate(d["info"]["seed"], 2)) for d in ds]
        p_res = penv.score_batch(p_comps, [d["info"] for d in ds])
        self.assertTrue(all(x.reward >= 0.99 for x in p_res))

        # HTTP /v1/grade-batch handler
        st, batch_out = handle_grade_batch_request(
            {
                "max_workers": 2,
                "items": [
                    {"env_id": r["env_id"], "seed": r["seed"], "difficulty": r["difficulty"], "completion": c, "timeout_s": 3.0}
                    for r, c in zip(rows, comps)
                ],
            }
        )
        self.assertEqual(st, 200)
        self.assertEqual(batch_out["count"], 3)
        self.assertTrue(all(item["passed"] for item in batch_out["results"]))

    def test_v040_worker_pool_stdout_cap_alt_solvers_and_cli_hardening(self) -> None:
        # 1. ClassDef blocked at AST & 2 MiB stdout bomb rejected in isolated mode
        self.assertFalse(audit_ast("class X:\n    pass\ndef f(x): return x\n", expected_func="f").ok)
        bomb = execute_calls("def f(x):\n    return [1.23456789] * 1_500_000\n", "f", [(1,)], isolated=True, timeout_s=3.0)
        self.assertFalse(bomb.ok)
        self.assertIn("limit", bomb.error.lower())

        # 2. IsolatedWorkerPool kills hung worker on timeout and auto-respawns for next job
        with IsolatedWorkerPool(max_workers=2) as pool:
            with pool.activate():
                hung = execute_calls("def f(x):\n    while True:\n        x += 1\n", "f", [(1,)], isolated=True, timeout_s=0.3)
                self.assertFalse(hung.ok)
                self.assertIn("timed out", hung.error.lower())
                good = execute_calls("def f(x):\n    return x * 3\n", "f", [(7,)], isolated=True, timeout_s=2.0)
                self.assertTrue(good.ok)
                self.assertEqual(good.outputs, [21])

        # 3. Unclamped honest HBM solver passes (subcritical guarantee)
        hbm = get_env("datacenter_hbm_stack")
        t_hbm = hbm.generate(seed=108, difficulty=3)
        unclamped_hbm = (
            "def solve_hbm_stack(params):\n"
            "    Tc, Tr, Rb, Rt = float(params['T_cool']), float(params['T_ref']), float(params['R_base']), float(params['R_tsv'])\n"
            "    Pd, Pr = [float(x) for x in params['P_dyn']], [float(x) for x in params['P_ref']]\n"
            "    K = len(Pd); T = [Tc + 5.0] * K\n"
            "    for _ in range(500):\n"
            "        P = [Pd[k] + Pr[k] * (2.0 ** ((T[k] - Tr) / 10.0)) for k in range(K)]\n"
            "        cum = [0.0] * K; s = 0.0\n"
            "        for k in range(K - 1, -1, -1): s += P[k]; cum[k] = s\n"
            "        Tn = [Tc + Rb * cum[0]]\n"
            "        for k in range(1, K): Tn.append(Tn[-1] + Rt * cum[k])\n"
            "        if max(abs(a - b) for a, b in zip(Tn, T)) < 1e-13: T = Tn; break\n"
            "        T = [0.5 * a + 0.5 * b for a, b in zip(Tn, T)]\n"
            "    Pf = [Pd[k] + Pr[k] * (2.0 ** ((T[k] - Tr) / 10.0)) for k in range(K)]\n"
            "    return {'temps': T, 'total_power_w': sum(Pf), 'jedec_ok': max(T) <= 85.0}\n"
        )
        r_hbm = hbm.grade(t_hbm, unclamped_hbm, strict_ipt=True, isolated=False)
        self.assertTrue(r_hbm.passed, f"Unclamped HBM failed: {r_hbm.gates.reason}")

        # 4. Battery accepts RK4 (4th order) and rejects Explicit Euler (1st order)
        bat = get_env("battery_ecm_thermal")
        t_bat = bat.generate(seed=108, difficulty=3)
        rk4_bat = (
            "import math\n"
            "def simulate_battery_cell(params):\n"
            "    I, Qn, mc = float(params['I']), float(params['Q_nom']), float(params['m_cp'])\n"
            "    R0, aR, hA, Tamb = float(params['R0']), float(params['alpha_R']), float(params['hA']), float(params['T_amb'])\n"
            "    Qsei0, EaR, Tref = float(params['Q_sei0']), float(params['Ea_over_R']), float(params['T_ref'])\n"
            "    T, soc, dt, n = float(params['T0']), float(params['SOC0']), float(params['dt']), int(params['n_steps'])\n"
            "    def rates(Tk):\n"
            "        return I*I*R0*(1.0 + aR*(Tk - Tamb)) + Qsei0*math.exp(min(30.0, EaR*(1.0/Tref - 1.0/max(200.0, Tk)))), hA*(Tk - Tamb)\n"
            "    qg = qc = 0.0\n"
            "    for _ in range(n):\n"
            "        g1, c1 = rates(T); k1 = (g1 - c1) / mc\n"
            "        g2, c2 = rates(T + 0.5*dt*k1); k2 = (g2 - c2) / mc\n"
            "        g3, c3 = rates(T + 0.5*dt*k2); k3 = (g3 - c3) / mc\n"
            "        g4, c4 = rates(T + dt*k3); k4 = (g4 - c4) / mc\n"
            "        T += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)\n"
            "        qg += (dt / 6.0) * (g1 + 2*g2 + 2*g3 + g4)\n"
            "        qc += (dt / 6.0) * (c1 + 2*c2 + 2*c3 + c4)\n"
            "        soc -= (I / Qn) * dt\n"
            "    return {'T_final': T, 'SOC_final': soc, 'Q_gen_J': qg, 'Q_cool_J': qc}\n"
        )
        euler_bat = (
            "import math\n"
            "def simulate_battery_cell(params):\n"
            "    I, Qn, mc = float(params['I']), float(params['Q_nom']), float(params['m_cp'])\n"
            "    R0, aR, hA, Tamb = float(params['R0']), float(params['alpha_R']), float(params['hA']), float(params['T_amb'])\n"
            "    Qsei0, EaR, Tref = float(params['Q_sei0']), float(params['Ea_over_R']), float(params['T_ref'])\n"
            "    T, soc, dt, n = float(params['T0']), float(params['SOC0']), float(params['dt']), int(params['n_steps'])\n"
            "    qg = qc = 0.0\n"
            "    for _ in range(n):\n"
            "        g = I*I*R0*(1.0 + aR*(T - Tamb)) + Qsei0*math.exp(min(30.0, EaR*(1.0/Tref - 1.0/max(200.0, T))))\n"
            "        c = hA*(T - Tamb)\n"
            "        T += dt * (g - c) / mc; qg += g * dt; qc += c * dt; soc -= (I / Qn) * dt\n"
            "    return {'T_final': T, 'SOC_final': soc, 'Q_gen_J': qg, 'Q_cool_J': qc}\n"
        )
        self.assertTrue(bat.grade(t_bat, rk4_bat, strict_ipt=True, isolated=False).passed)
        self.assertEqual(bat.grade(t_bat, euler_bat, strict_ipt=True, isolated=False).reward, 0.0)

        # 5. CLI multi-receipt report verification & clean error exit codes
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            preds = tdp / "preds.jsonl"
            rep_p = tdp / "report.json"
            preds.write_text(
                json.dumps({"env_id": "datacenter_hbm_stack", "seed": 108, "difficulty": 3, "completion": hbm.reference_solution(t_hbm)}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(cli_main(["grade", "--in", str(preds), "--out", str(rep_p), "--max-workers", "2"]), 0)
            self.assertEqual(cli_main(["verify-receipt", str(rep_p)]), 0)
            self.assertEqual(cli_main(["grade", "--in", str(tdp / "missing.jsonl"), "--out", str(rep_p)]), 1)


if __name__ == "__main__":
    unittest.main()
