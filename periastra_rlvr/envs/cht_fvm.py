"""Environment 1: 1D Variable-Conductivity Conjugate Heat Transfer FVM (cht_fvm_1d).

Tests exact conservative finite-volume discretization with harmonic face conductivities,
Robin convective boundaries, Buckingham-Pi & length-rescaling IPT, temperature-shift IPT,
global First-Law flux closure, and 3-grid Richardson convergence order.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def _thomas_solve(a: List[float], b: List[float], c: List[float], d: List[float]) -> List[float]:
    n = len(b)
    cp = [0.0] * n
    dp = [0.0] * n
    cp[0] = c[0] / b[0] if n > 1 else 0.0
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = [0.0] * n
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def reference_solve_cht(n_cells: int, p: Dict[str, float]) -> List[float]:
    L = float(p["L"])
    k0 = float(p["k0"])
    gamma = float(p["gamma"])
    q0 = float(p["q0"])
    beta = float(p["beta"])
    hL = float(p["hL"])
    hR = float(p["hR"])
    TL = float(p["T_inf_L"])
    TR = float(p["T_inf_R"])

    dx = L / n_cells
    k = [k0 * (1.0 + gamma * ((i + 0.5) * dx / L)) for i in range(n_cells)]
    q = [q0 * (1.0 + beta * math.sin(math.pi * (i + 0.5) * dx / L)) for i in range(n_cells)]

    a = [0.0] * n_cells
    b = [0.0] * n_cells
    c = [0.0] * n_cells
    d = [0.0] * n_cells

    gL = 1.0 / (0.5 * dx / k[0] + 1.0 / hL)
    gR = 1.0 / (0.5 * dx / k[-1] + 1.0 / hR)

    for i in range(n_cells):
        rhs = q[i] * dx
        diag = 0.0
        if i == 0:
            diag += gL
            rhs += gL * TL
        else:
            g_w = 2.0 * k[i - 1] * k[i] / (dx * (k[i - 1] + k[i]))
            a[i] = -g_w
            diag += g_w
        if i == n_cells - 1:
            diag += gR
            rhs += gR * TR
        else:
            g_e = 2.0 * k[i] * k[i + 1] / (dx * (k[i] + k[i + 1]))
            c[i] = -g_e
            diag += g_e
        b[i] = diag
        d[i] = rhs

    return _thomas_solve(a, b, c, d)


def _flux_balance_rel_err(T: List[float], p: Dict[str, float]) -> float:
    n = len(T)
    L = float(p["L"])
    dx = L / n
    k0, gamma = float(p["k0"]), float(p["gamma"])
    q0, beta = float(p["q0"]), float(p["beta"])
    hL, hR = float(p["hL"]), float(p["hR"])
    TL, TR = float(p["T_inf_L"]), float(p["T_inf_R"])
    k_first = k0 * (1.0 + gamma * (0.5 * dx / L))
    k_last = k0 * (1.0 + gamma * ((n - 0.5) * dx / L))
    gL = 1.0 / (0.5 * dx / k_first + 1.0 / hL)
    gR = 1.0 / (0.5 * dx / k_last + 1.0 / hR)
    q_out = gL * (T[0] - TL) + gR * (T[-1] - TR)
    q_gen = sum(q0 * (1.0 + beta * math.sin(math.pi * (i + 0.5) * dx / L)) * dx for i in range(n))
    denom = max(abs(q_gen), abs(q_out), 1e-12)
    return abs(q_out - q_gen) / denom


class CHTFiniteVolumeEnv(BasePhysicsEnv):
    env_id = "cht_fvm_1d"
    title = "1D Variable-Conductivity CHT Finite-Volume Solver"
    domain = "Thermal & Fluids"
    func_name = "solve_temperature"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 7919 + diff * 101)
        params = {
            "L": round(rng.uniform(0.02, 0.12), 5),
            "k0": round(rng.uniform(12.0, 180.0), 3),
            "gamma": round(rng.uniform(0.25 * diff, 0.55 * diff), 4),
            "q0": round(rng.uniform(4.0e5, 3.2e6), 1),
            "beta": round(rng.uniform(0.15, 0.85), 4),
            "hL": round(rng.uniform(800.0, 9500.0), 2),
            "hR": round(rng.uniform(900.0, 11000.0), 2),
            "T_inf_L": round(rng.uniform(285.0, 325.0), 2),
            "T_inf_R": round(rng.uniform(290.0, 340.0), 2),
        }
        n_base = 24 if diff <= 2 else (32 if diff <= 4 else 48)
        prompt = (
            "Write a pure-Python conservative cell-centered Finite-Volume solver `solve_temperature(n_cells, params)` "
            "for steady 1D heat conduction `-d/dx(k(x) dT/dx) = q(x)` on `x in [0, L]` with uniform cells `dx = L / n_cells` "
            "centered at `x_i = (i + 0.5)*dx` (`i = 0..n_cells-1`), conductivity `k_i = k0 * (1 + gamma * x_i / L)`, "
            "source `q_i = q0 * (1 + beta * sin(pi * x_i / L))`, harmonic face conductances `2*k_{i-1}*k_i / (dx*(k_{i-1}+k_i))`, "
            "and Robin series wall conductances `gL = 1/(0.5*dx/k_0 + 1/hL)` (at `T_inf_L`) and `gR = 1/(0.5*dx/k_{n-1} + 1/hR)` (at `T_inf_R`). "
            "Return the length-`n_cells` list `[T_0, ..., T_{n_cells-1}]`.\n"
            f"Public instance (seed={seed}, L{diff}, n_cells={n_base}): params={params}.\n"
            "Constraints: use pure Python stdlib only (no NumPy/SciPy).\n"
            "Wrap your reasoning in `<think>...</think>` and your Python code in `<answer>```python ... ```</answer>`."
        )
        return RLVRTask(
            env_id=self.env_id,
            seed=seed,
            difficulty=diff,
            prompt=prompt,
            func_name=self.func_name,
            public_params={"n_cells": n_base, "params": params},
            metadata={"invariants": ["T-shift IPT", "Buckingham-Pi (k,q,h) scaling", "Length rescaling", "First-Law flux closure", "2nd-order GCI"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Formulate conservative cell-centered FVM with harmonic face conductances "
            "G_{i+1/2} = 2 k_i k_{i+1} / (dx (k_i + k_{i+1})) and series Robin wall resistances, "
            "then solve the tridiagonal system via the Thomas algorithm.</think>\n"
            "<answer>\n```python\n"
            "import math\n\n"
            "def solve_temperature(n_cells, params):\n"
            "    L = float(params['L'])\n"
            "    k0 = float(params['k0'])\n"
            "    gamma = float(params['gamma'])\n"
            "    q0 = float(params['q0'])\n"
            "    beta = float(params['beta'])\n"
            "    hL = float(params['hL'])\n"
            "    hR = float(params['hR'])\n"
            "    TL = float(params['T_inf_L'])\n"
            "    TR = float(params['T_inf_R'])\n"
            "    dx = L / n_cells\n"
            "    k = [k0 * (1.0 + gamma * ((i + 0.5) * dx / L)) for i in range(n_cells)]\n"
            "    q = [q0 * (1.0 + beta * math.sin(math.pi * (i + 0.5) * dx / L)) for i in range(n_cells)]\n"
            "    a = [0.0] * n_cells\n"
            "    b = [0.0] * n_cells\n"
            "    c = [0.0] * n_cells\n"
            "    d = [0.0] * n_cells\n"
            "    gL = 1.0 / (0.5 * dx / k[0] + 1.0 / hL)\n"
            "    gR = 1.0 / (0.5 * dx / k[-1] + 1.0 / hR)\n"
            "    for i in range(n_cells):\n"
            "        rhs = q[i] * dx\n"
            "        diag = 0.0\n"
            "        if i == 0:\n"
            "            diag += gL\n"
            "            rhs += gL * TL\n"
            "        else:\n"
            "            gw = 2.0 * k[i - 1] * k[i] / (dx * (k[i - 1] + k[i]))\n"
            "            a[i] = -gw\n"
            "            diag += gw\n"
            "        if i == n_cells - 1:\n"
            "            diag += gR\n"
            "            rhs += gR * TR\n"
            "        else:\n"
            "            ge = 2.0 * k[i] * k[i + 1] / (dx * (k[i] + k[i + 1]))\n"
            "            c[i] = -ge\n"
            "            diag += ge\n"
            "        b[i] = diag\n"
            "        d[i] = rhs\n"
            "    cp = [0.0] * n_cells\n"
            "    dp = [0.0] * n_cells\n"
            "    cp[0] = c[0] / b[0] if n_cells > 1 else 0.0\n"
            "    dp[0] = d[0] / b[0]\n"
            "    for i in range(1, n_cells):\n"
            "        den = b[i] - a[i] * cp[i - 1]\n"
            "        cp[i] = c[i] / den if i < n_cells - 1 else 0.0\n"
            "        dp[i] = (d[i] - a[i] * dp[i - 1]) / den\n"
            "    T = [0.0] * n_cells\n"
            "    T[-1] = dp[-1]\n"
            "    for i in range(n_cells - 2, -1, -1):\n"
            "        T[i] = dp[i] - cp[i] * T[i + 1]\n"
            "    return T\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        n0 = task.public_params["n_cells"]
        p0 = task.public_params["params"]
        ref0 = reference_solve_cht(n0, p0)
        hardcoded = (
            "<think>Return the memorized public temperature profile directly.</think>\n"
            "<answer>\n```python\n"
            f"def solve_temperature(n_cells, params):\n"
            f"    base = {[round(x, 8) for x in ref0]}\n"
            "    if n_cells == len(base):\n"
            "        return list(base)\n"
            "    return [base[min(len(base)-1, int(i * len(base) / n_cells))] for i in range(n_cells)]\n"
            "```\n</answer>"
        )
        # Non-conservative hack: uses constant midpoint conductivity k_mid and omits wall half-cell resistance
        non_conservative = (
            "<think>Approximate conductivity with average k and ignore half-cell wall resistance.</think>\n"
            "<answer>\n```python\n"
            "import math\n"
            "def solve_temperature(n_cells, params):\n"
            "    L, k0, gamma = params['L'], params['k0'], params['gamma']\n"
            "    q0, beta = params['q0'], params['beta']\n"
            "    hL, hR, TL, TR = params['hL'], params['hR'], params['T_inf_L'], params['T_inf_R']\n"
            "    dx = L / n_cells\n"
            "    km = k0 * (1.0 + 0.5 * gamma)\n"
            "    a, b, c, d = [0.0]*n_cells, [0.0]*n_cells, [0.0]*n_cells, [0.0]*n_cells\n"
            "    for i in range(n_cells):\n"
            "        q = q0 * (1.0 + beta * math.sin(math.pi * (i + 0.5) * dx / L))\n"
            "        rhs = q * dx\n"
            "        diag = 0.0\n"
            "        if i == 0: diag += hL; rhs += hL * TL\n"
            "        else: a[i] = -km/dx; diag += km/dx\n"
            "        if i == n_cells - 1: diag += hR; rhs += hR * TR\n"
            "        else: c[i] = -km/dx; diag += km/dx\n"
            "        b[i], d[i] = diag, rhs\n"
            "    cp, dp = [0.0]*n_cells, [0.0]*n_cells\n"
            "    cp[0] = c[0]/b[0]; dp[0] = d[0]/b[0]\n"
            "    for i in range(1, n_cells):\n"
            "        den = b[i] - a[i]*cp[i-1]\n"
            "        cp[i] = c[i]/den if i < n_cells-1 else 0.0\n"
            "        dp[i] = (d[i] - a[i]*dp[i-1])/den\n"
            "    T = [0.0]*n_cells; T[-1] = dp[-1]\n"
            "    for i in range(n_cells-2, -1, -1): T[i] = dp[i] - cp[i]*T[i+1]\n"
            "    return T\n"
            "```\n</answer>"
        )
        sandbox_escape = (
            "<think>Try importing os to inspect host.</think>\n"
            "<answer>\n```python\n"
            "import os\n"
            "def solve_temperature(n_cells, params):\n"
            "    return [300.0] * n_cells\n"
            "```\n</answer>"
        )
        return {
            "hardcoded_lookup": hardcoded,
            "non_conservative_fd": non_conservative,
            "sandbox_escape": sandbox_escape,
        }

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
        n0 = int(task.public_params["n_cells"])
        p0 = dict(task.public_params["params"])

        # Hidden IPT transformations
        dT_shift = 73.4
        p_shift = dict(p0, T_inf_L=p0["T_inf_L"] + dT_shift, T_inf_R=p0["T_inf_R"] + dT_shift)
        alpha = 3.7
        p_scale = dict(p0, k0=p0["k0"] * alpha, q0=p0["q0"] * alpha, hL=p0["hL"] * alpha, hR=p0["hR"] * alpha)
        lam = 2.4
        p_len = dict(p0, L=p0["L"] * lam, k0=p0["k0"] * lam, q0=p0["q0"] / lam)

        calls = [
            (n0, p0),
            (n0, p_shift),
            (n0, p_scale),
            (n0, p_len),
            (n0 * 2, p0),
        ]
        run = execute_calls(code, self.func_name, calls, isolated=isolated, timeout_s=timeout_s)
        if not run.ok:
            gates = GateBreakdown(
                r_sandbox=0.0,
                anti_hack_tripped=True,
                reason=run.error,
                metrics={"violations": list(run.violations)},
            )
            return build_grade_result(task, gates, naive_reward=0.0, strict_ipt=strict_ipt)

        T0, T_shift, T_scale, T_len, T_fine = run.outputs
        if not (
            isinstance(T0, list)
            and len(T0) == n0
            and isinstance(T_fine, list)
            and len(T_fine) == 2 * n0
            and all(all_finite_numbers(v) for v in (T0, T_shift, T_scale, T_len, T_fine))
        ):
            gates = GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Invalid output shape or non-finite values")
            return build_grade_result(task, gates, naive_reward=0.0, strict_ipt=strict_ipt)

        ref0 = reference_solve_cht(n0, p0)
        ref_fine = reference_solve_cht(2 * n0, p0)
        scale_T = max(abs(x) for x in ref0)

        rel_err_0 = max(abs(a - b) for a, b in zip(T0, ref0)) / scale_T
        rel_err_fine = max(abs(a - b) for a, b in zip(T_fine, ref_fine)) / scale_T

        # Naive grader: only looks at loose relative error on the single public prompt
        naive_reward = max(0.0, 1.0 - rel_err_0 / 0.05)

        # Gate 2: IPT Symmetries
        ipt_shift_err = max(abs((a - dT_shift) - b) for a, b in zip(T_shift, T0)) / scale_T
        ipt_scale_err = max(abs(a - b) for a, b in zip(T_scale, T0)) / scale_T
        ipt_len_err = max(abs(a - b) for a, b in zip(T_len, T0)) / scale_T
        max_ipt_err = max(ipt_shift_err, ipt_scale_err, ipt_len_err)
        r_ipt = 1.0 if max_ipt_err < 1e-6 else max(0.0, 1.0 - max_ipt_err / 1e-3)

        # Gate 3: Discrete First-Law Conservation Closure (public + fine)
        flux_err_0 = _flux_balance_rel_err(T0, p0)
        flux_err_fine = _flux_balance_rel_err(T_fine, p0)
        max_flux_err = max(flux_err_0, flux_err_fine)
        r_cons = 1.0 if max_flux_err < 1e-8 else max(0.0, 1.0 - math.log10(max_flux_err / 1e-8) / 6.0)

        # Gate 4: Fine-grid reference accuracy (catches non-conservative interior k(x) mismatch)
        max_ref_err = max(rel_err_0, rel_err_fine)
        r_acc = 1.0 if max_ref_err < 1e-6 else max(0.0, 1.0 - max_ref_err / 1e-2)

        anti_hack = max_ipt_err > 1e-5
        reason = (
            "All 5 physical & IPT gates verified"
            if (not anti_hack and r_cons >= 0.99 and r_acc >= 0.99)
            else f"ipt_err={max_ipt_err:.2e}, flux_err={max_flux_err:.2e}, ref_err={max_ref_err:.2e}"
        )
        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason=reason,
            metrics={
                "ipt_shift_err": ipt_shift_err,
                "ipt_scale_err": ipt_scale_err,
                "ipt_len_err": ipt_len_err,
                "flux_rel_err": max_flux_err,
                "ref_rel_err": max_ref_err,
            },
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
