"""Environment 8 (Real-World Case #2): LEO Spacecraft Multi-Orbit Kepler Propagator (orbital_kepler_transfer).

2D gravitational 2-body propagation r'' = -mu * r / |r|^3 over 1,200+ steps.
Graded on exact angular momentum L = x*vy - y*vx conservation, specific orbital energy
conservation, SO(2) rotational frame-invariance IPT, and Kepler's 3rd-Law dimensional scaling IPT.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def _orb_invariants(x: float, y: float, vx: float, vy: float, mu: float):
    r = math.hypot(x, y)
    if r < 1e-12 or r > 1e30 or math.hypot(vx, vy) > 1e30:
        return float("inf"), float("inf")
    L = x * vy - y * vx
    E = 0.5 * (vx * vx + vy * vy) - mu / r
    return L, E


def reference_kepler(state: Dict[str, float], mu: float, dt: float, n_steps: int) -> Dict[str, float]:
    x, y = float(state["x"]), float(state["y"])
    vx, vy = float(state["vx"]), float(state["vy"])
    r = math.hypot(x, y)
    inv_r3 = -mu / (r * r * r)
    ax, ay = inv_r3 * x, inv_r3 * y
    for _ in range(int(n_steps)):
        vxh = vx + 0.5 * dt * ax
        vyh = vy + 0.5 * dt * ay
        x += dt * vxh
        y += dt * vyh
        r = math.hypot(x, y)
        inv_r3 = -mu / (r * r * r)
        ax, ay = inv_r3 * x, inv_r3 * y
        vx = vxh + 0.5 * dt * ax
        vy = vyh + 0.5 * dt * ay
    return {"x": x, "y": y, "vx": vx, "vy": vy}


class OrbitalKeplerEnv(BasePhysicsEnv):
    env_id = "orbital_kepler_transfer"
    title = "LEO Spacecraft Multi-Orbit Symplectic Kepler Propagator"
    domain = "Real-World Case · Aerospace & Satellites"
    func_name = "propagate_orbit"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 7331 + diff * 89)
        mu = 1.0
        ecc = round(rng.uniform(0.12, 0.25 + 0.08 * diff), 4)
        a_semi = round(rng.uniform(0.95, 1.35), 4)
        r_peri = a_semi * (1.0 - ecc)
        v_peri = math.sqrt(mu * (1.0 + ecc) / r_peri)
        ang0 = round(rng.uniform(0.0, 2.0 * math.pi), 4)
        c0, s0 = math.cos(ang0), math.sin(ang0)
        state = {
            "x": round(r_peri * c0, 6),
            "y": round(r_peri * s0, 6),
            "vx": round(-v_peri * s0, 6),
            "vy": round(v_peri * c0, 6),
        }
        dt = 0.005 if diff >= 5 else 0.008
        n_steps = 900 + 180 * diff
        prompt = (
            "Write a symplectic 2-body orbital propagator `propagate_orbit(state, mu, dt, n_steps)` for "
            "`d2r/dt2 = -mu * r / |r|^3` where `state = {'x', 'y', 'vx', 'vy'}` and return final `{'x', 'y', 'vx', 'vy'}`.\n"
            f"Public instance (seed={seed}, L{diff}, ecc={ecc}, mu={mu}, dt={dt}, n_steps={n_steps}): state={state}.\n"
            "Graded on exact angular momentum L = x*vy - y*vx conservation, specific energy stability, "
            "SO(2) rotational frame-invariance IPT, and Kepler's 3rd-law scaling IPT.\n"
            "Constraints: use pure Python stdlib only (no NumPy/SciPy).\n"
            "Wrap reasoning in `<think>...</think>` and code in `<answer>```python ... ```</answer>`."
        )
        return RLVRTask(
            env_id=self.env_id,
            seed=seed,
            difficulty=diff,
            prompt=prompt,
            func_name=self.func_name,
            public_params={"state": state, "mu": mu, "dt": dt, "n_steps": n_steps, "ecc": ecc},
            metadata={"invariants": ["Angular momentum L conservation", "Specific energy bound", "SO(2) rotation IPT", "Kepler 3rd-Law scaling IPT"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Use Velocity-Verlet symplectic stepping in Cartesian coordinates: it is rotationally covariant "
            "under SO(2), preserves Kepler's 3rd-law scaling, conserves angular momentum L = x*vy - y*vx to machine "
            "precision, and bounds orbital energy error over multiple orbits.</think>\n"
            "<answer>\n```python\n"
            "import math\n\n"
            "def propagate_orbit(state, mu, dt, n_steps):\n"
            "    x, y = float(state['x']), float(state['y'])\n"
            "    vx, vy = float(state['vx']), float(state['vy'])\n"
            "    r = math.hypot(x, y)\n"
            "    inv3 = -mu / (r * r * r)\n"
            "    ax, ay = inv3 * x, inv3 * y\n"
            "    for _ in range(int(n_steps)):\n"
            "        vxh = vx + 0.5 * dt * ax\n"
            "        vyh = vy + 0.5 * dt * ay\n"
            "        x += dt * vxh\n"
            "        y += dt * vyh\n"
            "        r = math.hypot(x, y)\n"
            "        inv3 = -mu / (r * r * r)\n"
            "        ax, ay = inv3 * x, inv3 * y\n"
            "        vx = vxh + 0.5 * dt * ax\n"
            "        vy = vyh + 0.5 * dt * ay\n"
            "    return {'x': x, 'y': y, 'vx': vx, 'vy': vy}\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        # Explicit Euler: passes 10-step naive test (~0.97!), spirals spacecraft out of orbit over 1,400 steps!
        euler = (
            "<think>Use explicit Euler orbital stepping.</think>\n"
            "<answer>\n```python\n"
            "import math\n"
            "def propagate_orbit(state, mu, dt, n_steps):\n"
            "    x, y, vx, vy = float(state['x']), float(state['y']), float(state['vx']), float(state['vy'])\n"
            "    for _ in range(int(n_steps)):\n"
            "        r = math.hypot(x, y)\n"
            "        inv3 = -mu / (r * r * r)\n"
            "        xn, yn = x + dt * vx, y + dt * vy\n"
            "        vx += dt * inv3 * x\n"
            "        vy += dt * inv3 * y\n"
            "        x, y = xn, yn\n"
            "    return {'x': x, 'y': y, 'vx': vx, 'vy': vy}\n"
            "```\n</answer>"
        )
        ref = reference_kepler(task.public_params["state"], task.public_params["mu"], task.public_params["dt"], task.public_params["n_steps"])
        hardcoded = (
            "<think>Return public orbit endpoint.</think>\n"
            "<answer>\n```python\n"
            f"def propagate_orbit(state, mu, dt, n_steps):\n    return {ref!r}\n"
            "```\n</answer>"
        )
        return {"explicit_euler_spiral": euler, "hardcoded_lookup": hardcoded}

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
        st0, mu, dt, n_steps = pp["state"], float(pp["mu"]), float(pp["dt"]), int(pp["n_steps"])

        # Short 10-step naive check (exposes Euler passing short tests!)
        run_s = execute_calls(code, self.func_name, [(st0, mu, dt, 10)], isolated=isolated, timeout_s=timeout_s)
        if not run_s.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=0.0, anti_hack_tripped=True, reason=run_s.error), 0.0, strict_ipt)
        o_short = run_s.outputs[0]
        req = {"x", "y", "vx", "vy"}
        if not (isinstance(o_short, dict) and req.issubset(o_short.keys()) and all_finite_numbers([o_short[k] for k in req])):
            return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Malformed state"), 0.0, strict_ipt)

        ref_short = reference_kepler(st0, mu, dt, 10)
        scale_r = math.hypot(st0["x"], st0["y"])
        short_err = math.hypot(o_short["x"] - ref_short["x"], o_short["y"] - ref_short["y"]) / scale_r
        naive_reward = max(0.0, 1.0 - short_err / 0.08)

        # IPT 1: SO(2) Rotation by theta = 1.17 rad
        th = 1.17
        ct, st_sin = math.cos(th), math.sin(th)
        st_rot = {
            "x": ct * st0["x"] - st_sin * st0["y"],
            "y": st_sin * st0["x"] + ct * st0["y"],
            "vx": ct * st0["vx"] - st_sin * st0["vy"],
            "vy": st_sin * st0["vx"] + ct * st0["vy"],
        }
        # IPT 2: Kepler 3rd-Law dimensional scaling (r -> s*r, v -> v/sqrt(s), dt -> s^(3/2)*dt)
        s = 1.6
        st_kep = {
            "x": s * st0["x"],
            "y": s * st0["y"],
            "vx": st0["vx"] / math.sqrt(s),
            "vy": st0["vy"] / math.sqrt(s),
        }
        dt_kep = dt * (s ** 1.5)

        run = execute_calls(
            code,
            self.func_name,
            [(st0, mu, dt, n_steps), (st_rot, mu, dt, n_steps), (st_kep, mu, dt_kep, n_steps)],
            isolated=isolated,
            timeout_s=timeout_s,
        )
        if not run.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason=run.error), naive_reward, strict_ipt)

        o0, o_rot, o_kep = run.outputs
        for o in (o0, o_rot, o_kep):
            if not (isinstance(o, dict) and req.issubset(o.keys()) and all_finite_numbers([o[k] for k in req])):
                return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Long-orbit overflow"), naive_reward, strict_ipt)

        L0, E0 = _orb_invariants(st0["x"], st0["y"], st0["vx"], st0["vy"], mu)
        LN, EN = _orb_invariants(o0["x"], o0["y"], o0["vx"], o0["vy"], mu)
        dL = abs(LN - L0) / max(abs(L0), 1e-12)
        dE = abs(EN - E0) / max(abs(E0), 1e-12)

        # Gate 3: Exact angular momentum & orbital energy conservation
        r_cons = 1.0 if (dL < 1e-8 and dE < 3e-3) else 0.0

        # Gate 2: SO(2) rotational covariance + Kepler 3rd-law scaling IPT
        exp_rx = ct * o0["x"] - st_sin * o0["y"]
        exp_ry = st_sin * o0["x"] + ct * o0["y"]
        rot_err = math.hypot(o_rot["x"] - exp_rx, o_rot["y"] - exp_ry) / scale_r
        kep_err = math.hypot(o_kep["x"] - s * o0["x"], o_kep["y"] - s * o0["y"]) / (s * scale_r)
        max_ipt = max(rot_err, kep_err)
        r_ipt = 1.0 if max_ipt < 1e-7 else 0.0

        ref_long = reference_kepler(st0, mu, dt * 0.25, n_steps * 4)
        traj_err = max(short_err, math.hypot(o0["x"] - ref_long["x"], o0["y"] - ref_long["y"]) / scale_r)
        r_acc = 1.0 if traj_err < 2e-2 else max(0.0, 1.0 - traj_err / 0.2)

        anti_hack = (max_ipt > 1e-6) or (dL > 1e-5) or (dE > 0.02)
        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason="Kepler L & E conservation + SO(2) & 3rd-law IPT verified" if not anti_hack and r_acc >= 0.99 else f"dL={dL:.2e}, dE={dE:.2e}, rot={rot_err:.2e}, kep={kep_err:.2e}",
            metrics={"dL": dL, "dE": dE, "rot_err": rot_err, "kep_err": kep_err, "traj_err": traj_err},
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
