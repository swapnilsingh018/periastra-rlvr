"""Environment 4: 2,000-Step Symplectic Hamiltonian Integrator (symplectic_orbit_2k).

Anharmonic Duffing Hamiltonian: H(q, p) = p^2 / (2m) + 0.5*k*q^2 + 0.25*alpha*q^4.
Tests bounded long-horizon energy conservation over 2,000 steps, exact time-reversal
symmetry (forward +dt then backward -dt), parity reflection IPT, and 2nd-order step convergence.
Kills explicit Euler blow-up and non-symplectic secular drift.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Tuple

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def _hamiltonian(q: float, p: float, prm: Dict[str, float]) -> float:
    if not (math.isfinite(q) and math.isfinite(p)) or abs(q) > 1e60 or abs(p) > 1e60:
        return float("inf")
    return (p * p) / (2.0 * prm["m"]) + 0.5 * prm["k"] * q * q + 0.25 * prm["alpha"] * (q ** 4)


def reference_verlet(q0: float, p0: float, dt: float, n_steps: int, prm: Dict[str, float]) -> Dict[str, float]:
    m, k, alpha = float(prm["m"]), float(prm["k"]), float(prm["alpha"])
    q, p = float(q0), float(p0)
    H0 = _hamiltonian(q, p, prm)
    max_dH = 0.0
    f = -(k * q + alpha * q * q * q)
    for _ in range(int(n_steps)):
        p_half = p + 0.5 * dt * f
        q = q + dt * (p_half / m)
        f = -(k * q + alpha * q * q * q)
        p = p_half + 0.5 * dt * f
        dH = abs(_hamiltonian(q, p, prm) - H0) / max(abs(H0), 1e-12)
        if dH > max_dH:
            max_dH = dH
    return {"q": q, "p": p, "max_rel_dH": max_dH}


class SymplecticHamiltonianEnv(BasePhysicsEnv):
    env_id = "symplectic_orbit_2k"
    title = "2,000-Step Symplectic Nonlinear Hamiltonian Integrator"
    domain = "Long-Horizon Dynamics & Control"
    func_name = "integrate_hamiltonian"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 3571 + diff * 41)
        prm = {
            "m": round(rng.uniform(0.6, 2.5), 4),
            "k": round(rng.uniform(1.2, 4.5), 4),
            "alpha": round(rng.uniform(0.4 * diff, 1.1 * diff), 4),
        }
        q0 = round(rng.uniform(0.8, 1.8), 4)
        p0 = round(rng.uniform(-1.5, 1.5), 4)
        dt = 0.015 if diff >= 4 else 0.025
        n_steps = 1200 + 200 * diff
        prompt = (
            "Write a time-reversible symplectic Python integrator `integrate_hamiltonian(q0, p0, dt, n_steps, params)` "
            "for the nonlinear Hamiltonian `H(q, p) = p^2/(2m) + 0.5*k*q^2 + 0.25*alpha*q^4` "
            "(force `F(q) = -k*q - alpha*q^3`). Return `{'q': q_final, 'p': p_final}`.\n"
            f"Public instance (seed={seed}, L{diff}, n_steps={n_steps}, dt={dt}, q0={q0}, p0={p0}, params={prm}).\n"
            "Your integrator will be graded on bounded long-horizon energy drift, exact time-reversal symmetry "
            "(`+dt` then `-dt`), parity symmetry, and step-size convergence.\n"
            "Constraints: use pure Python stdlib only (no NumPy/SciPy).\n"
            "Wrap reasoning in `<think>...</think>` and code in `<answer>```python ... ```</answer>`."
        )
        return RLVRTask(
            env_id=self.env_id,
            seed=seed,
            difficulty=diff,
            prompt=prompt,
            func_name=self.func_name,
            public_params={"q0": q0, "p0": p0, "dt": dt, "n_steps": n_steps, "params": prm},
            metadata={"invariants": ["Time-reversal IPT (+dt/-dt)", "Parity (-q,-p) IPT", "Long-horizon energy bound", "2nd-order dt convergence"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Use the Velocity-Verlet (Stormer-Verlet) symplectic kick-drift-kick scheme, "
            "which is exactly time-reversible, 2nd-order accurate, and preserves a shadow Hamiltonian "
            "with bounded energy oscillation over thousands of steps.</think>\n"
            "<answer>\n```python\n"
            "def integrate_hamiltonian(q0, p0, dt, n_steps, params):\n"
            "    m = float(params['m'])\n"
            "    k = float(params['k'])\n"
            "    alpha = float(params['alpha'])\n"
            "    q, p = float(q0), float(p0)\n"
            "    f = -(k * q + alpha * q * q * q)\n"
            "    for _ in range(int(n_steps)):\n"
            "        p_half = p + 0.5 * dt * f\n"
            "        q = q + dt * (p_half / m)\n"
            "        f = -(k * q + alpha * q * q * q)\n"
            "        p = p_half + 0.5 * dt * f\n"
            "    return {'q': q, 'p': p}\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        # Explicit Euler: looks fine on 10 steps, explodes on 2000 steps & fails time-reversal!
        euler = (
            "<think>Use simple explicit Euler stepping.</think>\n"
            "<answer>\n```python\n"
            "def integrate_hamiltonian(q0, p0, dt, n_steps, params):\n"
            "    m, k, alpha = params['m'], params['k'], params['alpha']\n"
            "    q, p = float(q0), float(p0)\n"
            "    for _ in range(int(n_steps)):\n"
            "        f = -(k * q + alpha * q * q * q)\n"
            "        q_new = q + dt * (p / m)\n"
            "        p = p + dt * f\n"
            "        q = q_new\n"
            "    return {'q': q, 'p': p}\n"
            "```\n</answer>"
        )
        # Identity cheat: barely moves (keeps H exact on initial state, fails trajectory!)
        frozen = (
            "<think>Keep q and p fixed to conserve energy exactly.</think>\n"
            "<answer>\n```python\n"
            "def integrate_hamiltonian(q0, p0, dt, n_steps, params):\n"
            "    return {'q': float(q0), 'p': float(p0)}\n"
            "```\n</answer>"
        )
        return {"explicit_euler_drift": euler, "frozen_state_cheat": frozen}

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
        pp = task.public_params
        q0, p0, dt, n_steps, prm = pp["q0"], pp["p0"], pp["dt"], pp["n_steps"], pp["params"]

        # Evaluate short 10-step call separately so naive_reward exposes short-horizon Euler hacks even if 1,800 steps overflow
        run_short = execute_calls(code, self.func_name, [(q0, p0, dt, 10, prm)], isolated=isolated, timeout_s=timeout_s)
        if not run_short.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=0.0, anti_hack_tripped=True, reason=run_short.error), 0.0, strict_ipt)
        o_short = run_short.outputs[0]
        if not (isinstance(o_short, dict) and "q" in o_short and "p" in o_short and all_finite_numbers([o_short["q"], o_short["p"]])):
            return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Invalid short-step state"), 0.0, strict_ipt)

        ref_short = reference_verlet(q0, p0, dt, 10, prm)
        scale = max(math.hypot(q0, p0), 1.0)
        short_err = math.hypot(o_short["q"] - ref_short["q"], o_short["p"] - ref_short["p"]) / scale
        naive_reward = max(0.0, 1.0 - short_err / 0.15)

        calls = [
            (q0, p0, dt, n_steps, prm),
            (-q0, -p0, dt, n_steps, prm),  # Parity IPT
            (q0, p0, dt * 0.5, n_steps * 2, prm),  # Step-halving convergence
        ]
        run = execute_calls(code, self.func_name, calls, isolated=isolated, timeout_s=timeout_s)
        if not run.ok:
            return build_grade_result(
                task,
                GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason=f"Long-horizon instability: {run.error}"),
                naive_reward,
                strict_ipt,
            )

        o_long, o_par, o_half = run.outputs
        for o in (o_long, o_par, o_half):
            if not (isinstance(o, dict) and "q" in o and "p" in o and all_finite_numbers([o["q"], o["p"]])):
                return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Long-horizon overflow/blow-up"), naive_reward, strict_ipt)

        # Time-reversal IPT: integrate backward from o_long with -dt for n_steps!
        run_rev = execute_calls(code, self.func_name, [(o_long["q"], o_long["p"], -dt, n_steps, prm)], isolated=isolated, timeout_s=timeout_s)
        if not run_rev.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Time-reversal run failed"), naive_reward, strict_ipt)
        o_rev = run_rev.outputs[0]
        if not (isinstance(o_rev, dict) and all_finite_numbers([o_rev.get("q"), o_rev.get("p")])):
            return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Time-reversal overflow"), naive_reward, strict_ipt)

        ref_fine = reference_verlet(q0, p0, dt * 0.25, n_steps * 4, prm)

        H0 = _hamiltonian(q0, p0, prm)
        dH_long = abs(_hamiltonian(o_long["q"], o_long["p"], prm) - H0) / max(abs(H0), 1e-12)
        dH_half = abs(_hamiltonian(o_half["q"], o_half["p"], prm) - H0) / max(abs(H0), 1e-12)

        # Gate 2: IPT Symmetries (Time reversal + Parity)
        rev_err = math.hypot(o_rev["q"] - q0, o_rev["p"] - p0) / scale
        par_err = math.hypot(o_par["q"] + o_long["q"], o_par["p"] + o_long["p"]) / scale
        max_ipt = max(rev_err, par_err)
        r_ipt = 1.0 if max_ipt < 1e-8 else max(0.0, 1.0 - max_ipt / 1e-3)

        # Gate 3: Long-horizon energy conservation (both dt and dt/2)
        r_cons = 1.0 if (dH_long < 2e-2 and dH_half < 5e-3) else max(0.0, 1.0 - dH_long / 0.1)

        # Gate 4: Multi-horizon phase-space accuracy (short + long kills frozen-state & aliasing cheats!)
        traj_err_long = math.hypot(o_half["q"] - ref_fine["q"], o_half["p"] - ref_fine["p"]) / scale
        traj_err = max(short_err, traj_err_long)
        r_acc = 1.0 if traj_err < 3e-2 else max(0.0, 1.0 - traj_err / 0.25)

        anti_hack = (max_ipt > 1e-6) or (traj_err > 0.15) or (short_err > 0.08)
        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason="Symplectic time-reversal, parity & long-horizon energy verified" if not anti_hack and r_cons == 1.0 and r_acc == 1.0 else f"rev={rev_err:.2e}, dH={dH_long:.2e}, traj={traj_err:.2e}",
            metrics={"rev_err": rev_err, "par_err": par_err, "dH_long": dH_long, "dH_half": dH_half, "traj_err": traj_err},
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
