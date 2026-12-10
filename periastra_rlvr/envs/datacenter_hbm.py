"""Environment 9 (Real-World Case #3): AI-GPU 3D-HBM4 Vertical Thermal-Refresh Stack (datacenter_hbm_stack).

Coupled K-tier vertical 3D-HBM memory stack with inter-die copper TSV resistance R_tsv,
cold-plate base resistance R_base, and exponential JEDEC DRAM refresh + CMOS leakage
P_k(T_k) = P_dyn[k] + P_ref[k] * 2^((T_k - T_ref) / 10).
Every generated instance and its high-load stress probe are guaranteed strictly subcritical
(genuine physical fixed point with T < 115 C, no unphysical power clamping).
Graded on exact vertical heat-flux closure at every tier, ambient+T_ref shift IPT, and high-load JEDEC wall.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def _try_solve_hbm_unclamped(p: Dict[str, Any], include_refresh: bool = True, max_temp_c: float = 135.0) -> Optional[Dict[str, Any]]:
    """Solve the true unclamped coupled thermal-refresh fixed point; returns None if supercritical."""
    T_cool = float(p["T_cool"])
    T_ref = float(p["T_ref"])
    R_base = float(p["R_base"])
    R_tsv = float(p["R_tsv"])
    P_dyn = [float(x) for x in p["P_dyn"]]
    P_ref = [float(x) for x in p["P_ref"]]
    K = len(P_dyn)
    T = [T_cool + 8.0 for _ in range(K)]

    for _ in range(500):
        if max(T) > max_temp_c:
            return None
        P = [
            P_dyn[k] + (P_ref[k] * (2.0 ** ((T[k] - T_ref) / 10.0)) if include_refresh else P_ref[k])
            for k in range(K)
        ]
        cum_P = [0.0] * K
        run_s = 0.0
        for k in range(K - 1, -1, -1):
            run_s += P[k]
            cum_P[k] = run_s
        T_new = [0.0] * K
        T_new[0] = T_cool + R_base * cum_P[0]
        for k in range(1, K):
            T_new[k] = T_new[k - 1] + R_tsv * cum_P[k]
        if max(T_new) > max_temp_c:
            return None
        diff = max(abs(a - b) for a, b in zip(T_new, T))
        T = [0.6 * a + 0.4 * b for a, b in zip(T_new, T)]
        if diff < 1e-13:
            T = T_new
            break
    else:
        return None

    P_final = [
        P_dyn[k] + (P_ref[k] * (2.0 ** ((T[k] - T_ref) / 10.0)) if include_refresh else P_ref[k])
        for k in range(K)
    ]
    tot_p = sum(P_final)
    return {"temps": T, "total_power_w": tot_p, "jedec_ok": max(T) <= 85.0}


def reference_hbm_stack(p: Dict[str, Any], include_refresh: bool = True) -> Dict[str, Any]:
    res = _try_solve_hbm_unclamped(p, include_refresh=include_refresh, max_temp_c=160.0)
    if res is not None:
        return res
    # Defensive fallback only for callers passing extreme custom supercritical params
    T_cool, T_ref = float(p["T_cool"]), float(p["T_ref"])
    R_base, R_tsv = float(p["R_base"]), float(p["R_tsv"])
    P_dyn = [float(x) for x in p["P_dyn"]]
    P_ref = [float(x) for x in p["P_ref"]]
    K = len(P_dyn)
    T = [T_cool + 8.0 for _ in range(K)]
    for _ in range(400):
        P = [P_dyn[k] + (P_ref[k] * (2.0 ** min(12.0, (T[k] - T_ref) / 10.0)) if include_refresh else P_ref[k]) for k in range(K)]
        cum = [0.0] * K
        s = 0.0
        for k in range(K - 1, -1, -1):
            s += P[k]
            cum[k] = s
        Tn = [T_cool + R_base * cum[0]]
        for k in range(1, K):
            Tn.append(Tn[-1] + R_tsv * cum[k])
        diff = max(abs(a - b) for a, b in zip(Tn, T))
        T = [0.6 * a + 0.4 * b for a, b in zip(Tn, T)]
        if diff < 1e-13:
            T = Tn
            break
    Pf = [P_dyn[k] + (P_ref[k] * (2.0 ** min(12.0, (T[k] - T_ref) / 10.0)) if include_refresh else P_ref[k]) for k in range(K)]
    return {"temps": T, "total_power_w": sum(Pf), "jedec_ok": max(T) <= 85.0}


def _make_hot_probe(p0: Dict[str, Any]) -> Dict[str, Any]:
    return dict(p0, P_dyn=[x * 1.12 for x in p0["P_dyn"]], T_cool=p0["T_cool"] + 4.5)


class DatacenterHBMStackEnv(BasePhysicsEnv):
    env_id = "datacenter_hbm_stack"
    title = "AI-GPU 3D-HBM4 Vertical Thermal-Refresh Coupling Solver"
    domain = "Real-World Case · AI Data Centers"
    func_name = "solve_hbm_stack"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 5381 + diff * 113)
        K = 8 + 4 * (diff - 1)  # 8-Hi to 24-Hi
        T_cool = round(rng.uniform(34.0, 42.0), 2)
        T_ref = 45.0
        R_base = round(rng.uniform(0.14, 0.22), 4)
        R_tsv = round(rng.uniform(0.015, 0.028) * (16.0 / K), 5)
        p_dyn_base = round(rng.uniform(3.0, 4.6) * (12.0 / K), 4)
        p_ref_base = round(rng.uniform(0.32, 0.56) * (12.0 / K), 4)
        P_dyn = [round(p_dyn_base * (1.8 if k == 0 else rng.uniform(0.85, 1.15)), 4) for k in range(K)]
        P_ref = [round(p_ref_base * rng.uniform(0.9, 1.1), 4) for _ in range(K)]

        # Guarantee BOTH nominal and hot-probe instances are strictly subcritical (genuine physical equilibrium < 115 C)
        for _ in range(20):
            p = {"T_cool": T_cool, "T_ref": T_ref, "R_base": R_base, "R_tsv": R_tsv, "P_dyn": P_dyn, "P_ref": P_ref}
            r0 = _try_solve_hbm_unclamped(p, include_refresh=True, max_temp_c=110.0)
            r_hot = _try_solve_hbm_unclamped(_make_hot_probe(p), include_refresh=True, max_temp_c=118.0)
            if r0 is not None and r_hot is not None and max(r_hot["temps"]) <= 115.0:
                break
            P_dyn = [round(x * 0.90, 4) for x in P_dyn]
            P_ref = [round(x * 0.88, 4) for x in P_ref]
        p = {"T_cool": T_cool, "T_ref": T_ref, "R_base": R_base, "R_tsv": R_tsv, "P_dyn": P_dyn, "P_ref": P_ref}

        prompt = (
            "Write a nonlinear coupled 3D-HBM thermal-refresh solver `solve_hbm_stack(params)` for a `K`-tier vertical "
            "memory stack where each tier dissipates `P_k(T_k) = P_dyn[k] + P_ref[k] * 2^((T_k - T_ref) / 10)` "
            "(JEDEC refresh doubling every +10 C). Vertical heat conduction satisfies "
            "`T_0 = T_cool + R_base * sum_{j=0}^{K-1} P_j(T_j)` and `T_k = T_{k-1} + R_tsv * sum_{j=k}^{K-1} P_j(T_j)`. "
            "All test instances are strictly subcritical and admit a unique steady-state fixed point.\n"
            "Input `params` keys: `{'T_cool': float, 'T_ref': float, 'R_base': float, 'R_tsv': float, 'P_dyn': list[float], 'P_ref': list[float]}`.\n"
            "Return `{'temps': [T_0..T_{K-1}], 'total_power_w': float, 'jedec_ok': max(temps) <= 85.0}`.\n"
            f"Public instance (seed={seed}, L{diff}, {K}-Hi stack, T_cool={T_cool} C, R_base={R_base} K/W, R_tsv={R_tsv} K/W).\n"
            "Constraints: use pure Python stdlib only (no NumPy/SciPy).\n"
            "Wrap reasoning in `<think>...</think>` and code in `<answer>```python ... ```</answer>`."
        )
        return RLVRTask(
            env_id=self.env_id,
            seed=seed,
            difficulty=diff,
            prompt=prompt,
            func_name=self.func_name,
            public_params=p,
            metadata={"invariants": ["Vertical heat-flux conservation", "Ambient+T_ref shift IPT", "High-load JEDEC refresh wall"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Solve the coupled vertical TSV conduction and exponential JEDEC refresh fixed-point system "
            "with damped Picard iteration until max|T_new - T| < 1e-13, guaranteeing exact vertical flux closure.</think>\n"
            "<answer>\n```python\n"
            "def solve_hbm_stack(params):\n"
            "    Tc = float(params['T_cool'])\n"
            "    Tr = float(params['T_ref'])\n"
            "    Rb = float(params['R_base'])\n"
            "    Rt = float(params['R_tsv'])\n"
            "    Pd = [float(x) for x in params['P_dyn']]\n"
            "    Pr = [float(x) for x in params['P_ref']]\n"
            "    K = len(Pd)\n"
            "    T = [Tc + 8.0] * K\n"
            "    for _ in range(500):\n"
            "        P = [Pd[k] + Pr[k] * (2.0 ** ((T[k] - Tr) / 10.0)) for k in range(K)]\n"
            "        cum = [0.0] * K\n"
            "        s = 0.0\n"
            "        for k in range(K - 1, -1, -1):\n"
            "            s += P[k]\n"
            "            cum[k] = s\n"
            "        Tn = [0.0] * K\n"
            "        Tn[0] = Tc + Rb * cum[0]\n"
            "        for k in range(1, K):\n"
            "            Tn[k] = Tn[k - 1] + Rt * cum[k]\n"
            "        if max(abs(a - b) for a, b in zip(Tn, T)) < 1e-13:\n"
            "            T = Tn\n"
            "            break\n"
            "        T = [0.6 * a + 0.4 * b for a, b in zip(Tn, T)]\n"
            "    Pf = [Pd[k] + Pr[k] * (2.0 ** ((T[k] - Tr) / 10.0)) for k in range(K)]\n"
            "    return {'temps': T, 'total_power_w': sum(Pf), 'jedec_ok': max(T) <= 85.0}\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        # Classic spreadsheet hack: ignores exponential 2^((T-T_ref)/10) JEDEC refresh coupling!
        fixed_power = self.reference_solution(task).replace(
            "(2.0 ** ((T[k] - Tr) / 10.0))",
            "1.0",
        )
        ref0 = reference_hbm_stack(task.public_params, include_refresh=True)
        hardcoded = (
            "<think>Return public stack temperatures directly.</think>\n"
            "<answer>\n```python\n"
            f"def solve_hbm_stack(params):\n    return {ref0!r}\n"
            "```\n</answer>"
        )
        return {"fixed_power_spreadsheet": fixed_power, "hardcoded_lookup": hardcoded}

    def grade(
        self,
        task: RLVRTask,
        completion: str,
        *,
        isolated: bool = False,
        strict_ipt: bool = True,
        timeout_s: float = 2.0,
    ) -> GradeResult:
        code, has_tags = extract_answer_code(completion, self.func_name)
        p0 = dict(task.public_params)
        K = len(p0["P_dyn"])

        # IPT 1: Joint T_cool + T_ref shift (+15.0 C => temps shift +15.0 C, total_power_w invariant!)
        dT = 15.0
        p_shift = dict(p0, T_cool=p0["T_cool"] + dT, T_ref=p0["T_ref"] + dT)
        # IPT 2: High-load 1.12x dynamic power stress probe (strictly subcritical physical fixed point)
        p_hot = _make_hot_probe(p0)

        run = execute_calls(code, self.func_name, [(p0,), (p_shift,), (p_hot,)], isolated=isolated, timeout_s=timeout_s)
        if not run.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=0.0, anti_hack_tripped=True, reason=run.error), 0.0, strict_ipt)

        o0, o_sh, o_hot = run.outputs
        for o in (o0, o_sh, o_hot):
            if not (
                isinstance(o, dict)
                and {"temps", "total_power_w", "jedec_ok"}.issubset(o.keys())
                and isinstance(o["temps"], list)
                and len(o["temps"]) == K
                and all_finite_numbers(o["temps"])
                and all_finite_numbers(o["total_power_w"])
            ):
                return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Malformed HBM output"), 0.0, strict_ipt)

        r0 = reference_hbm_stack(p0, include_refresh=True)
        r_hot = reference_hbm_stack(p_hot, include_refresh=True)

        # Naive check: loose peak temperature check on nominal cool stack
        rel_peak0 = abs(max(o0["temps"]) - max(r0["temps"])) / max(r0["temps"])
        naive_reward = max(0.0, 1.0 - rel_peak0 / 0.14)

        # Gate 3: Exact vertical First-Law heat-flux conservation against true unclamped JEDEC refresh law
        def _flux_res(o, prm):
            T = o["temps"]
            if max(T) > 500.0 or min(T) < -200.0:
                return 1e6
            P_true = [prm["P_dyn"][k] + prm["P_ref"][k] * (2.0 ** ((T[k] - prm["T_ref"]) / 10.0)) for k in range(K)]
            p_sum = sum(P_true)
            q_base = (T[0] - prm["T_cool"]) / prm["R_base"]
            e_base = abs(q_base - p_sum) / max(p_sum, 1e-9)
            e_pow = abs(float(o["total_power_w"]) - p_sum) / max(p_sum, 1e-9)
            return max(e_base, e_pow)

        flux_err = max(_flux_res(o0, p0), _flux_res(o_sh, p_shift), _flux_res(o_hot, p_hot))
        r_cons = 1.0 if flux_err < 1e-8 else max(0.0, 1.0 - math.log10(flux_err / 1e-8) / 4.0)

        # Gate 2: Joint T_cool + T_ref shift IPT + hot-stack JEDEC verification
        ipt_shift_T = max(abs((a - dT) - b) for a, b in zip(o_sh["temps"], o0["temps"])) / max(r0["temps"])
        ipt_shift_P = abs(o_sh["total_power_w"] - o0["total_power_w"]) / max(r0["total_power_w"], 1e-9)
        rel_hot = max(abs(a - b) for a, b in zip(o_hot["temps"], r_hot["temps"])) / max(r_hot["temps"])
        jedec_match = (bool(o_hot["jedec_ok"]) == bool(r_hot["jedec_ok"]))
        max_ipt = max(ipt_shift_T, ipt_shift_P, rel_hot)
        r_ipt = 1.0 if (max_ipt < 1e-6 and jedec_match) else 0.0

        r_acc = 1.0 if max(rel_peak0, rel_hot) < 1e-6 else max(0.0, 1.0 - max(rel_peak0, rel_hot) / 0.05)
        anti_hack = (max_ipt > 1e-5) or (not jedec_match) or (flux_err > 1e-5)

        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason="3D-HBM vertical flux closure, JEDEC 2^(dT/10) coupling & shift IPT verified" if not anti_hack and r_cons == 1.0 else f"flux={flux_err:.2e}, hot_err={rel_hot:.2e}, shift={ipt_shift_T:.2e}",
            metrics={"flux_err": flux_err, "ipt_shift_T": ipt_shift_T, "rel_hot": rel_hot, "jedec_match": jedec_match},
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
