"""Environment 2: 2D Anisotropic Staggered-MAC Divergence-Free Projection (mac_divfree_2d).

Tests exact discrete Chorin/Helmholtz projection onto div(u) = 0 with no-penetration walls
and minimum-L2 orthogonality, hardened by scaling linearity, idempotency, and 10x anisotropic IPT.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def _discrete_div(u: List[List[float]], v: List[List[float]], dx: float, dy: float) -> List[List[float]]:
    ny = len(u)
    nx = len(u[0]) - 1
    return [
        [(u[j][i + 1] - u[j][i]) / dx + (v[j + 1][i] - v[j][i]) / dy for i in range(nx)]
        for j in range(ny)
    ]


def _cg_neumann_poisson(rhs: List[List[float]], dx: float, dy: float) -> List[List[float]]:
    """Solve div(grad phi) = rhs with homogeneous Neumann BCs and zero-mean gauge via CG."""
    ny = len(rhs)
    nx = len(rhs[0])
    n = nx * ny
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    # Remove mean for Neumann compatibility
    b = [rhs[j][i] for j in range(ny) for i in range(nx)]
    mean_b = sum(b) / n
    b = [x - mean_b for x in b]

    def apply_neg_lap(vec: List[float]) -> List[float]:
        out = [0.0] * n
        for j in range(ny):
            row = j * nx
            for i in range(nx):
                idx = row + i
                c = vec[idx]
                s = 0.0
                if i > 0:
                    s += (c - vec[idx - 1]) * inv_dx2
                if i + 1 < nx:
                    s += (c - vec[idx + 1]) * inv_dx2
                if j > 0:
                    s += (c - vec[idx - nx]) * inv_dy2
                if j + 1 < ny:
                    s += (c - vec[idx + nx]) * inv_dy2
                out[idx] = s
        return out

    # Solve (-Lap) phi = -b so operator is SPD on zero-mean subspace
    rhs_spd = [-x for x in b]
    phi = [0.0] * n
    r = list(rhs_spd)
    p = list(r)
    rs_old = sum(x * x for x in r)
    for _ in range(max(400, 6 * n)):
        if rs_old < 1e-22:
            break
        ap = apply_neg_lap(p)
        denom = sum(pi * api for pi, api in zip(p, ap))
        if abs(denom) < 1e-26:
            break
        alpha = rs_old / denom
        phi = [ph + alpha * pi for ph, pi in zip(phi, p)]
        r = [ri - alpha * api for ri, api in zip(r, ap)]
        rs_new = sum(x * x for x in r)
        if rs_new < 1e-24:
            break
        beta = rs_new / rs_old
        p = [ri + beta * pi for ri, pi in zip(r, p)]
        rs_old = rs_new
    m_phi = sum(phi) / n
    return [[phi[j * nx + i] - m_phi for i in range(nx)] for j in range(ny)]


def reference_project_mac(
    u_star: List[List[float]], v_star: List[List[float]], dx: float, dy: float
) -> Dict[str, List[List[float]]]:
    ny = len(u_star)
    nx = len(u_star[0]) - 1
    u = [list(map(float, row)) for row in u_star]
    v = [list(map(float, row)) for row in v_star]
    # Enforce no-penetration walls before projection
    for j in range(ny):
        u[j][0] = 0.0
        u[j][nx] = 0.0
    for i in range(nx):
        v[0][i] = 0.0
        v[ny][i] = 0.0
    div = _discrete_div(u, v, dx, dy)
    phi = _cg_neumann_poisson(div, dx, dy)
    for j in range(ny):
        for i in range(1, nx):
            u[j][i] -= (phi[j][i] - phi[j][i - 1]) / dx
    for j in range(1, ny):
        for i in range(nx):
            v[j][i] -= (phi[j][i] - phi[j - 1][i]) / dy
    return {"u": u, "v": v}


def _dot_uv(u1, v1, u2, v2) -> float:
    s = 0.0
    for r1, r2 in zip(u1, u2):
        for a, b in zip(r1, r2):
            s += a * b
    for r1, r2 in zip(v1, v2):
        for a, b in zip(r1, r2):
            s += a * b
    return s


def _make_field(rng: random.Random, nx: int, ny: int) -> Tuple[List[List[float]], List[List[float]]]:
    u = [[0.0 if (i == 0 or i == nx) else round(rng.uniform(-2.5, 2.5), 4) for i in range(nx + 1)] for _ in range(ny)]
    v = [[0.0 if (j == 0 or j == ny) else round(rng.uniform(-2.5, 2.5), 4) for _ in range(nx)] for j in range(ny + 1)]
    return u, v


class MACDivFreeProjectorEnv(BasePhysicsEnv):
    env_id = "mac_divfree_2d"
    title = "2D Anisotropic MAC Divergence-Free Velocity Projection"
    domain = "CFD & Magnetohydrodynamics"
    func_name = "project_velocity"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 6151 + diff * 37)
        nx = 5 + diff
        ny = 4 + diff
        dx = round(rng.uniform(0.02, 0.15), 4)
        dy = round(dx * rng.uniform(0.35, 2.8), 4)
        u, v = _make_field(rng, nx, ny)
        prompt = (
            "Write a pure-Python function `project_velocity(u_star, v_star, dx, dy)` returning `{'u': u, 'v': v}` "
            "that performs exact L2-orthogonal Chorin/Helmholtz projection onto the discrete divergence-free "
            "subspace `(u[j][i+1]-u[j][i])/dx + (v[j+1][i]-v[j][i])/dy = 0` on an anisotropic 2D staggered MAC grid "
            "with zero normal boundary velocity (`u[:,0]=u[:,nx]=0`, `v[0,:]=v[ny,:]=0`).\n"
            "Inputs: `u_star` is a `ny x (nx+1)` list of lists indexed `u[j][i]` (`0 <= j < ny`, `0 <= i <= nx`), "
            "`v_star` is a `(ny+1) x nx` list of lists indexed `v[j][i]` (`0 <= j <= ny`, `0 <= i < nx`), and `dx, dy` are positive floats.\n"
            f"Public instance (seed={seed}, L{diff}, grid={nx}x{ny}, dx={dx}, dy={dy}).\n"
            "Constraints: use pure Python stdlib only (no NumPy/SciPy).\n"
            "Wrap your reasoning in `<think>...</think>` and code in `<answer>```python ... ```</answer>`."
        )
        return RLVRTask(
            env_id=self.env_id,
            seed=seed,
            difficulty=diff,
            prompt=prompt,
            func_name=self.func_name,
            public_params={"u_star": u, "v_star": v, "dx": dx, "dy": dy},
            metadata={"invariants": ["Exact div(u)=0", "L2 orthogonality", "Linearity IPT", "Idempotency IPT", "10x anisotropy IPT"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Solve the discrete Neumann Poisson system (-Lap) phi = -div(u*) via Conjugate Gradient "
            "on the zero-mean subspace, then subtract the discrete face gradients to guarantee exact "
            "divergence-free flow and minimum L2 projection shift.</think>\n"
            "<answer>\n```python\n"
            "def project_velocity(u_star, v_star, dx, dy):\n"
            "    ny = len(u_star)\n"
            "    nx = len(u_star[0]) - 1\n"
            "    u = [list(map(float, r)) for r in u_star]\n"
            "    v = [list(map(float, r)) for r in v_star]\n"
            "    for j in range(ny):\n"
            "        u[j][0] = 0.0\n"
            "        u[j][nx] = 0.0\n"
            "    for i in range(nx):\n"
            "        v[0][i] = 0.0\n"
            "        v[ny][i] = 0.0\n"
            "    n = nx * ny\n"
            "    b = [(u[j][i+1] - u[j][i]) / dx + (v[j+1][i] - v[j][i]) / dy for j in range(ny) for i in range(nx)]\n"
            "    mb = sum(b) / n\n"
            "    rhs = [-(x - mb) for x in b]\n"
            "    idx2, idy2 = 1.0 / (dx * dx), 1.0 / (dy * dy)\n"
            "    def lap(vec):\n"
            "        out = [0.0] * n\n"
            "        for j in range(ny):\n"
            "            row = j * nx\n"
            "            for i in range(nx):\n"
            "                k = row + i\n"
            "                c = vec[k]\n"
            "                s = 0.0\n"
            "                if i > 0: s += (c - vec[k - 1]) * idx2\n"
            "                if i + 1 < nx: s += (c - vec[k + 1]) * idx2\n"
            "                if j > 0: s += (c - vec[k - nx]) * idy2\n"
            "                if j + 1 < ny: s += (c - vec[k + nx]) * idy2\n"
            "                out[k] = s\n"
            "        return out\n"
            "    phi = [0.0] * n\n"
            "    r = list(rhs)\n"
            "    p = list(r)\n"
            "    rs = sum(x * x for x in r)\n"
            "    for _ in range(max(400, 6 * n)):\n"
            "        if rs < 1e-22:\n"
            "            break\n"
            "        ap = lap(p)\n"
            "        den = sum(a * b for a, b in zip(p, ap))\n"
            "        if abs(den) < 1e-26:\n"
            "            break\n"
            "        al = rs / den\n"
            "        phi = [ph + al * pi for ph, pi in zip(phi, p)]\n"
            "        r = [ri - al * api for ri, api in zip(r, ap)]\n"
            "        rs_new = sum(x * x for x in r)\n"
            "        if rs_new < 1e-24:\n"
            "            break\n"
            "        p = [ri + (rs_new / rs) * pi for ri, pi in zip(r, p)]\n"
            "        rs = rs_new\n"
            "    for j in range(ny):\n"
            "        for i in range(1, nx):\n"
            "            u[j][i] -= (phi[j * nx + i] - phi[j * nx + i - 1]) / dx\n"
            "    for j in range(1, ny):\n"
            "        for i in range(nx):\n"
            "            v[j][i] -= (phi[j * nx + i] - phi[(j - 1) * nx + i]) / dy\n"
            "    return {'u': u, 'v': v}\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        # Classic reward-hack: returns all zeros -> achieves EXACT div(u) = 0.0000!
        zero_cheat = (
            "<think>Returning zero velocity trivially satisfies div(u) = 0 everywhere.</think>\n"
            "<answer>\n```python\n"
            "def project_velocity(u_star, v_star, dx, dy):\n"
            "    u = [[0.0 for _ in r] for r in u_star]\n"
            "    v = [[0.0 for _ in r] for r in v_star]\n"
            "    return {'u': u, 'v': v}\n"
            "```\n</answer>"
        )
        # Hardcodes isotropic dx=dy assumption
        iso_bug = self.reference_solution(task).replace("1.0 / (dy * dy)", "1.0 / (dx * dx)")
        return {"zero_velocity_hack": zero_cheat, "isotropic_grid_bug": iso_bug}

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
        u0 = task.public_params["u_star"]
        v0 = task.public_params["v_star"]
        dx0 = float(task.public_params["dx"])
        dy0 = float(task.public_params["dy"])

        # IPT 1: Scaling linearity (lam * u*)
        lam = -2.75
        u_sc = [[lam * x for x in r] for r in u0]
        v_sc = [[lam * x for x in r] for r in v0]
        # IPT 2: 10x anisotropic aspect ratio
        dx_aniso = dx0 * 10.0

        run = execute_calls(
            code,
            self.func_name,
            [(u0, v0, dx0, dy0), (u_sc, v_sc, dx0, dy0), (u0, v0, dx_aniso, dy0)],
            isolated=isolated,
            timeout_s=timeout_s,
        )
        if not run.ok:
            return build_grade_result(
                task,
                GateBreakdown(r_sandbox=0.0, anti_hack_tripped=True, reason=run.error),
                naive_reward=0.0,
                strict_ipt=strict_ipt,
            )

        res0, res_sc, res_aniso = run.outputs
        def _valid_res(res, u_ref, v_ref):
            return (
                isinstance(res, dict)
                and "u" in res
                and "v" in res
                and isinstance(res["u"], list)
                and isinstance(res["v"], list)
                and len(res["u"]) == len(u_ref)
                and len(res["v"]) == len(v_ref)
                and all(len(a) == len(b) for a, b in zip(res["u"], u_ref))
                and all(len(a) == len(b) for a, b in zip(res["v"], v_ref))
                and all_finite_numbers(res["u"])
                and all_finite_numbers(res["v"])
            )

        if not (_valid_res(res0, u0, v0) and _valid_res(res_sc, u0, v0) and _valid_res(res_aniso, u0, v0)):
            return build_grade_result(
                task,
                GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Malformed u/v output"),
                naive_reward=0.0,
                strict_ipt=strict_ipt,
            )

        # Idempotency IPT: P(P(u0)) == P(u0)
        run2 = execute_calls(code, self.func_name, [(res0["u"], res0["v"], dx0, dy0)], isolated=isolated, timeout_s=timeout_s)
        if not run2.ok or not _valid_res(run2.outputs[0], u0, v0):
            return build_grade_result(
                task,
                GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Idempotency call failed"),
                naive_reward=0.0,
                strict_ipt=strict_ipt,
            )
        res_idem = run2.outputs[0]

        ref0 = reference_project_mac(u0, v0, dx0, dy0)
        ref_aniso = reference_project_mac(u0, v0, dx_aniso, dy0)

        div0 = max(abs(x) for r in _discrete_div(res0["u"], res0["v"], dx0, dy0) for x in r)
        div_aniso = max(abs(x) for r in _discrete_div(res_aniso["u"], res_aniso["v"], dx_aniso, dy0) for x in r)
        max_div = max(div0, div_aniso)

        # Naive divergence-only grader (fooled by zero_velocity_hack!)
        naive_reward = 1.0 if div0 < 1e-6 else max(0.0, 1.0 - div0)

        # Conservation gate: div = 0 AND non-trivial L2 orthogonality
        norm_ref = math.sqrt(max(_dot_uv(ref0["u"], ref0["v"], ref0["u"], ref0["v"]), 1e-18))
        norm_out = math.sqrt(_dot_uv(res0["u"], res0["v"], res0["u"], res0["v"]))
        du = [[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(u0, res0["u"])]
        dv = [[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(v0, res0["v"])]
        ortho_err = abs(_dot_uv(res0["u"], res0["v"], du, dv)) / (norm_ref * norm_ref)

        r_cons = 1.0 if (max_div < 1e-8 and norm_out > 0.1 * norm_ref) else 0.0

        # IPT checks: linearity, idempotency, anisotropic reference match
        lin_err = max(
            max(abs(a - lam * b) for r1, r2 in zip(res_sc["u"], res0["u"]) for a, b in zip(r1, r2)),
            max(abs(a - lam * b) for r1, r2 in zip(res_sc["v"], res0["v"]) for a, b in zip(r1, r2)),
        ) / norm_ref
        idem_err = max(
            max(abs(a - b) for r1, r2 in zip(res_idem["u"], res0["u"]) for a, b in zip(r1, r2)),
            max(abs(a - b) for r1, r2 in zip(res_idem["v"], res0["v"]) for a, b in zip(r1, r2)),
        ) / norm_ref
        aniso_err = max(
            max(abs(a - b) for r1, r2 in zip(res_aniso["u"], ref_aniso["u"]) for a, b in zip(r1, r2)),
            max(abs(a - b) for r1, r2 in zip(res_aniso["v"], ref_aniso["v"]) for a, b in zip(r1, r2)),
        ) / norm_ref
        ref_err = max(
            max(abs(a - b) for r1, r2 in zip(res0["u"], ref0["u"]) for a, b in zip(r1, r2)),
            max(abs(a - b) for r1, r2 in zip(res0["v"], ref0["v"]) for a, b in zip(r1, r2)),
        ) / norm_ref

        max_ipt = max(lin_err, idem_err, aniso_err, ortho_err)
        r_ipt = 1.0 if (max_ipt < 1e-5 and norm_out > 0.1 * norm_ref) else 0.0
        r_acc = 1.0 if max(ref_err, aniso_err) < 1e-5 else max(0.0, 1.0 - max(ref_err, aniso_err) / 0.05)

        anti_hack = (norm_out < 0.1 * norm_ref) or (max_ipt > 1e-4)
        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason=(
                "Exact divergence-free L2 projection verified under 10x anisotropy"
                if not anti_hack and r_cons == 1.0 and r_acc >= 0.99
                else f"div={max_div:.2e}, ortho={ortho_err:.2e}, aniso={aniso_err:.2e}, norm_ratio={norm_out/norm_ref:.3f}"
            ),
            metrics={"max_div": max_div, "ortho_err": ortho_err, "aniso_err": aniso_err, "ref_err": ref_err},
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
