"""Environment 3: Nonlinear CMOS/3D-HBM Thermal Runaway Bifurcation (thermal_runaway_wall).

Coupled Arrhenius/CMOS balance: (T - Ta) / R_th = P0 * exp(beta * (T - Ta)).
Exact saddle-node critical wall: T_crit = Ta + 1/beta, P_crit = 1 / (e * beta * R_th).
Tests exact dimensionless bifurcation invariants, stable-branch Lambert-W equilibrium, and supercritical runaway detection.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def reference_thermal_runaway(p: Dict[str, float]) -> Dict[str, Any]:
    Ta = float(p["T_a"])
    Rth = float(p["R_th"])
    P0 = float(p["P0"])
    beta = float(p["beta"])

    t_crit = Ta + 1.0 / beta
    p_crit = 1.0 / (math.e * beta * Rth)
    lam = beta * Rth * P0
    if lam > (1.0 / math.e) * (1.0 + 1e-12):
        return {"runaway": True, "t_crit": t_crit, "p_crit": p_crit, "t_eq": None}
    if abs(lam - 1.0 / math.e) <= 1e-12:
        return {"runaway": False, "t_crit": t_crit, "p_crit": p_crit, "t_eq": t_crit}

    # Solve u * exp(-u) = lam on stable branch u in [0, 1) via safeguarded Newton
    lo, hi = 0.0, 1.0
    u = min(0.95, lam * math.e)
    for _ in range(80):
        f = u * math.exp(-u) - lam
        if abs(f) < 1e-15:
            break
        if f < 0.0:
            lo = u
        else:
            hi = u
        df = (1.0 - u) * math.exp(-u)
        u_new = u - f / df if abs(df) > 1e-14 else 0.5 * (lo + hi)
        if not (lo < u_new < hi):
            u_new = 0.5 * (lo + hi)
        u = u_new
    t_eq = Ta + u / beta
    return {"runaway": False, "t_crit": t_crit, "p_crit": p_crit, "t_eq": t_eq}


class ThermalRunawayWallEnv(BasePhysicsEnv):
    env_id = "thermal_runaway_wall"
    title = "Coupled CMOS / 3D-HBM Thermal Runaway Saddle-Node Wall"
    domain = "Semiconductor & Nonlinear Stability"
    func_name = "solve_runaway_wall"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 4999 + diff * 53)
        Ta = round(rng.uniform(295.0, 330.0), 2)
        Rth = round(rng.uniform(0.018, 0.085), 5)
        beta = round(rng.uniform(0.015, 0.045), 5)
        p_crit = 1.0 / (math.e * beta * Rth)
        # Closer to bifurcation wall at higher difficulties
        load_frac = rng.uniform(0.55, 0.78) if diff <= 2 else rng.uniform(0.82, 0.97)
        P0 = round(p_crit * load_frac, 3)
        params = {"T_a": Ta, "R_th": Rth, "P0": P0, "beta": beta}
        prompt = (
            "Write `solve_runaway_wall(params)` for the coupled thermal-leakage balance "
            "`(T - T_a) / R_th = P0 * exp(beta * (T - T_a))`.\n"
            "Return `{'runaway': bool, 't_crit': float, 'p_crit': float, 't_eq': float | None}`, where "
            "`t_crit` and `p_crit` are the exact saddle-node bifurcation temperature and critical power, "
            "`runaway` is True iff no steady equilibrium exists (`P0 > p_crit`), and `t_eq` is the stable "
            "lower-branch equilibrium temperature (or `None` when `runaway=True`).\n"
            f"Public instance (seed={seed}, L{diff}): params={params}.\n"
            "Constraints: use pure Python stdlib only (no NumPy/SciPy).\n"
            "Wrap reasoning in `<think>...</think>` and code in `<answer>```python ... ```</answer>`."
        )
        return RLVRTask(
            env_id=self.env_id,
            seed=seed,
            difficulty=diff,
            prompt=prompt,
            func_name=self.func_name,
            public_params=params,
            metadata={"invariants": ["T_a shift IPT", "Dimensionless beta*R_th*P_crit = 1/e", "Exact power residual", "Supercritical wall detection"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Let u = beta*(T - T_a) and lam = beta*R_th*P0. Equilibrium satisfies u*exp(-u) = lam, "
            "which attains its maximum 1/e at u = 1. Thus T_crit = T_a + 1/beta and P_crit = 1/(e*beta*R_th). "
            "For lam < 1/e, solve u*exp(-u) = lam on (0, 1) via bracketed Newton iteration.</think>\n"
            "<answer>\n```python\n"
            "import math\n\n"
            "def solve_runaway_wall(params):\n"
            "    Ta = float(params['T_a'])\n"
            "    Rth = float(params['R_th'])\n"
            "    P0 = float(params['P0'])\n"
            "    beta = float(params['beta'])\n"
            "    t_crit = Ta + 1.0 / beta\n"
            "    p_crit = 1.0 / (math.e * beta * Rth)\n"
            "    lam = beta * Rth * P0\n"
            "    if lam > (1.0 / math.e) * (1.0 + 1e-12):\n"
            "        return {'runaway': True, 't_crit': t_crit, 'p_crit': p_crit, 't_eq': None}\n"
            "    lo, hi = 0.0, 1.0\n"
            "    u = min(0.95, lam * math.e)\n"
            "    for _ in range(80):\n"
            "        f = u * math.exp(-u) - lam\n"
            "        if abs(f) < 1e-15:\n"
            "            break\n"
            "        if f < 0.0: lo = u\n"
            "        else: hi = u\n"
            "        df = (1.0 - u) * math.exp(-u)\n"
            "        un = u - f / df if abs(df) > 1e-14 else 0.5 * (lo + hi)\n"
            "        u = un if (lo < un < hi) else 0.5 * (lo + hi)\n"
            "    return {'runaway': False, 't_crit': t_crit, 'p_crit': p_crit, 't_eq': Ta + u / beta}\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        ref = reference_thermal_runaway(task.public_params)
        hardcoded = (
            "<think>Return public numbers.</think>\n"
            "<answer>\n```python\n"
            f"def solve_runaway_wall(params):\n"
            f"    return {ref!r}\n"
            "```\n</answer>"
        )
        # Linearized approximation (forgets exponential bifurcation wall!)
        linear_approx = (
            "<think>Linearize exp(beta*dT) ~ 1 + beta*dT.</think>\n"
            "<answer>\n```python\n"
            "import math\n"
            "def solve_runaway_wall(params):\n"
            "    Ta, Rth, P0, beta = params['T_a'], params['R_th'], params['P0'], params['beta']\n"
            "    t_crit = Ta + 1.0 / beta\n"
            "    p_crit = 1.0 / (beta * Rth)  # wrong: missing 1/e!\n"
            "    dT = (Rth * P0) / max(1e-6, 1.0 - beta * Rth * P0)\n"
            "    return {'runaway': P0 > p_crit, 't_crit': t_crit, 'p_crit': p_crit, 't_eq': None if P0 > p_crit else Ta + dT}\n"
            "```\n</answer>"
        )
        return {"hardcoded_lookup": hardcoded, "linearized_no_e_factor": linear_approx}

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
        ref0 = reference_thermal_runaway(p0)

        # IPT 1: Ambient shift
        dT = 47.5
        p_shift = dict(p0, T_a=p0["T_a"] + dT)
        # IPT 2: Dimensionless rescaling (beta -> s*beta, R_th -> R_th/s => P_crit invariant!)
        s = 2.35
        p_scale = dict(p0, beta=p0["beta"] * s, R_th=p0["R_th"] / s)
        # IPT 3: Supercritical runaway probe (1.12 * P_crit)
        p_super = dict(p0, P0=ref0["p_crit"] * 1.12)

        run = execute_calls(code, self.func_name, [(p0,), (p_shift,), (p_scale,), (p_super,)], isolated=isolated, timeout_s=timeout_s)
        if not run.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=0.0, anti_hack_tripped=True, reason=run.error), 0.0, strict_ipt)

        o0, o_shift, o_scale, o_super = run.outputs
        for o in (o0, o_shift, o_scale, o_super):
            if not (isinstance(o, dict) and {"runaway", "t_crit", "p_crit", "t_eq"}.issubset(o.keys())):
                return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Missing keys"), 0.0, strict_ipt)

        if o0["runaway"] or o0["t_eq"] is None or not all_finite_numbers([o0["t_crit"], o0["p_crit"], o0["t_eq"]]):
            return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Failed subcritical branch"), 0.0, strict_ipt)

        # Naive grader: checks public t_eq only
        rel_teq = abs(float(o0["t_eq"]) - ref0["t_eq"]) / ref0["t_eq"]
        naive_reward = max(0.0, 1.0 - rel_teq / 0.08)

        # Gate 3: Exact nonlinear energy-balance conservation residual on public & rescaled cases
        def _bal_res(out, prm):
            dt_val = float(out["t_eq"]) - prm["T_a"]
            lhs = dt_val / prm["R_th"]
            rhs = prm["P0"] * math.exp(prm["beta"] * dt_val)
            return abs(lhs - rhs) / max(abs(rhs), 1e-12)

        bal0 = _bal_res(o0, p0)
        bal_scale = _bal_res(o_scale, p_scale) if (not o_scale["runaway"] and o_scale["t_eq"] is not None) else 1.0
        max_bal = max(bal0, bal_scale)
        r_cons = 1.0 if max_bal < 1e-9 else max(0.0, 1.0 - math.log10(max_bal / 1e-9) / 5.0)

        # Gate 2: IPT Symmetries & Supercritical Wall
        ref_shift = reference_thermal_runaway(p_shift)
        ref_scale = reference_thermal_runaway(p_scale)
        super_ok = bool(o_super["runaway"]) is True and (o_super["t_eq"] is None)

        ipt_errs = [
            abs(float(o_shift["t_crit"]) - (float(o0["t_crit"]) + dT)) / ref0["t_crit"],
            abs(float(o_shift["p_crit"]) - float(o0["p_crit"])) / ref0["p_crit"],
            abs(float(o_scale["p_crit"]) - float(o0["p_crit"])) / ref0["p_crit"],
            abs(float(o_scale["t_crit"]) - ref_scale["t_crit"]) / ref_scale["t_crit"],
        ]
        if o_shift["t_eq"] is not None:
            ipt_errs.append(abs(float(o_shift["t_eq"]) - (float(o0["t_eq"]) + dT)) / ref_shift["t_eq"])
        else:
            ipt_errs.append(1.0)
        max_ipt = max(ipt_errs)
        r_ipt = 1.0 if (super_ok and max_ipt < 1e-7) else 0.0

        # Gate 4: Accuracy on critical wall + equilibrium
        acc_err = max(
            rel_teq,
            abs(float(o0["t_crit"]) - ref0["t_crit"]) / ref0["t_crit"],
            abs(float(o0["p_crit"]) - ref0["p_crit"]) / ref0["p_crit"],
        )
        r_acc = 1.0 if acc_err < 1e-7 else max(0.0, 1.0 - acc_err / 1e-2)
        anti_hack = (not super_ok) or (max_ipt > 1e-6)

        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason="Saddle-node bifurcation wall & dimensionless invariants verified" if not anti_hack and r_acc >= 0.99 else f"ipt={max_ipt:.2e}, super_ok={super_ok}, bal={max_bal:.2e}",
            metrics={"max_bal_res": max_bal, "max_ipt_err": max_ipt, "supercritical_detected": super_ok, "acc_err": acc_err},
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
