"""Environment 6: 1-Loop Renormalization Group Running Coupling & Scaling Laws (asymptotic_rg_law).

Tests exact RG semigroup composition (mu0 -> mu1 -> mu2 == mu0 -> mu2), Buckingham-Pi unit rescaling
(GeV -> MeV), differential flow closure mu * d(alpha)/d(mu) = beta(alpha), and weak-coupling asymptotics.
Catches sign-flip beta errors and non-resummed 1-loop Taylor truncation hacks.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def reference_rg(mu: float, p: Dict[str, float]) -> Dict[str, float]:
    mu = float(mu)
    mu0 = float(p["mu0"])
    a0 = float(p["alpha0"])
    b0 = float(p["b0"])
    denom = 1.0 - (b0 * a0 / (2.0 * math.pi)) * math.log(mu / mu0)
    alpha = a0 / denom
    beta = (b0 / (2.0 * math.pi)) * alpha * alpha
    log_pole_scale = math.log(mu0) + (2.0 * math.pi) / (b0 * a0)
    return {"alpha": alpha, "beta": beta, "log_pole_scale": log_pole_scale}


class AsymptoticRGLawEnv(BasePhysicsEnv):
    env_id = "asymptotic_rg_law"
    title = "1-Loop Renormalization Group Flow & Dimensional Scaling Law"
    domain = "Theoretical Physics & QFT"
    func_name = "eval_running_coupling"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 8297 + diff * 29)
        sign = -1.0 if (seed + diff) % 2 == 0 else 1.0
        b0 = round(sign * rng.uniform(2.5, 9.5), 4)
        mu0 = round(rng.uniform(45.0, 250.0), 3)
        alpha0 = round(rng.uniform(0.06, 0.14), 5)
        # Choose mu safely away from Landau/IR pole while producing clear resummed vs Taylor separation
        log_ratio = rng.uniform(0.75, 1.45) if sign < 0 else rng.uniform(0.45, 1.05)
        mu = round(mu0 * math.exp(log_ratio), 4)
        params = {"mu0": mu0, "alpha0": alpha0, "b0": b0}
        prompt = (
            "Write a pure-Python function `eval_running_coupling(mu, params)` solving the exact 1-loop "
            "Renormalization Group equation `mu * d(alpha)/d(mu) = (b0 / (2*pi)) * alpha^2` with boundary "
            "condition `alpha(mu0) = alpha0` (`params = {'mu0', 'alpha0', 'b0'}`).\n"
            "Return `{'alpha': float, 'beta': float, 'log_pole_scale': float}` where `beta = (b0/(2*pi))*alpha^2` "
            "and `log_pole_scale = ln(mu_pole)` is the natural logarithm of the exact RG-invariant pole scale where `1/alpha(mu_pole) = 0`.\n"
            f"Public instance (seed={seed}, L{diff}, mu={mu}): params={params}.\n"
            "Graded on exact RG semigroup composition (`mu0->mu1->mu2`), unit rescaling (`GeV->MeV`), "
            "differential beta flow closure, and weak-coupling asymptotics.\n"
            "Constraints: use pure Python stdlib only (no NumPy/SciPy).\n"
            "Wrap reasoning in `<think>...</think>` and code in `<answer>```python ... ```</answer>`."
        )
        return RLVRTask(
            env_id=self.env_id,
            seed=seed,
            difficulty=diff,
            prompt=prompt,
            func_name=self.func_name,
            public_params={"mu": mu, "params": params},
            metadata={"invariants": ["RG semigroup composition IPT", "Unit rescaling GeV->MeV IPT", "mu*d(alpha)/d(mu)=beta closure", "Weak-coupling asymptotics"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Integrate d(alpha)/alpha^2 = (b0/(2*pi)) d(ln mu) from mu0 to mu to obtain "
            "1/alpha(mu) = 1/alpha0 - (b0/(2*pi)) ln(mu/mu0), so alpha(mu) = alpha0 / (1 - (b0*alpha0/(2*pi))*ln(mu/mu0)) "
            "and the RG-invariant pole scale is mu0 * exp(2*pi/(b0*alpha0)).</think>\n"
            "<answer>\n```python\n"
            "import math\n\n"
            "def eval_running_coupling(mu, params):\n"
            "    mu = float(mu)\n"
            "    mu0 = float(params['mu0'])\n"
            "    a0 = float(params['alpha0'])\n"
            "    b0 = float(params['b0'])\n"
            "    denom = 1.0 - (b0 * a0 / (2.0 * math.pi)) * math.log(mu / mu0)\n"
            "    alpha = a0 / denom\n"
            "    beta = (b0 / (2.0 * math.pi)) * alpha * alpha\n"
            "    log_pole_scale = math.log(mu0) + (2.0 * math.pi) / (b0 * a0)\n"
            "    return {'alpha': alpha, 'beta': beta, 'log_pole_scale': log_pole_scale}\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        # Classic non-resummed 1-loop Taylor truncation: passes naive loose check, fails RG semigroup!
        taylor_only = (
            "<think>Use first-order Taylor expansion of running coupling.</think>\n"
            "<answer>\n```python\n"
            "import math\n"
            "def eval_running_coupling(mu, params):\n"
            "    mu0, a0, b0 = params['mu0'], params['alpha0'], params['b0']\n"
            "    alpha = a0 * (1.0 + (b0 * a0 / (2.0 * math.pi)) * math.log(mu / mu0))\n"
            "    beta = (b0 / (2.0 * math.pi)) * alpha * alpha\n"
            "    log_pole_scale = math.log(mu0) + (2.0 * math.pi) / (b0 * a0)\n"
            "    return {'alpha': alpha, 'beta': beta, 'log_pole_scale': log_pole_scale}\n"
            "```\n</answer>"
        )
        # Classic LLM sign hallucination in denominator
        sign_flip = self.reference_solution(task).replace("denom = 1.0 -", "denom = 1.0 +")
        return {"taylor_no_resummation": taylor_only, "beta_sign_hallucination": sign_flip}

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
        mu0_test = float(task.public_params["mu"])
        p0 = dict(task.public_params["params"])
        ref0 = reference_rg(mu0_test, p0)

        # IPT 1: Unit rescaling (GeV -> MeV, s = 1000.0)
        s_unit = 1000.0
        p_mev = dict(p0, mu0=p0["mu0"] * s_unit)
        # IPT 2: Intermediate scale mu1 for RG semigroup check (mu0 -> mu1 -> mu2)
        mu1 = math.sqrt(p0["mu0"] * mu0_test)
        # Finite-difference flow closure check around mu0_test
        eps = 1e-5
        mu_p = mu0_test * (1.0 + eps)
        mu_m = mu0_test * (1.0 - eps)
        # Weak-coupling asymptotic check
        p_weak = dict(p0, alpha0=1e-4)

        calls = [
            (mu0_test, p0),
            (mu0_test * s_unit, p_mev),
            (mu1, p0),
            (mu_p, p0),
            (mu_m, p0),
            (mu0_test, p_weak),
        ]
        run = execute_calls(code, self.func_name, calls, isolated=isolated, timeout_s=timeout_s)
        if not run.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=0.0, anti_hack_tripped=True, reason=run.error), 0.0, strict_ipt)

        o0, o_mev, o1, op, om, ow = run.outputs
        for o in (o0, o_mev, o1, op, om, ow):
            if not (isinstance(o, dict) and {"alpha", "beta", "log_pole_scale"}.issubset(o.keys()) and all_finite_numbers([o["alpha"], o["beta"], o["log_pole_scale"]])):
                return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Malformed RG output"), 0.0, strict_ipt)

        # Second hop of RG semigroup: start from (mu1, o1['alpha']) and evolve to mu0_test
        p_hop = {"mu0": mu1, "alpha0": float(o1["alpha"]), "b0": p0["b0"]}
        run2 = execute_calls(code, self.func_name, [(mu0_test, p_hop)], isolated=isolated, timeout_s=timeout_s)
        if not run2.ok or not all_finite_numbers([run2.outputs[0].get("alpha"), run2.outputs[0].get("log_pole_scale")]):
            return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="RG semigroup hop failed"), 0.0, strict_ipt)
        o_hop = run2.outputs[0]

        # Naive grader: loose check on public alpha only (fooled by taylor_no_resummation!)
        rel_a0 = abs(o0["alpha"] - ref0["alpha"]) / max(abs(ref0["alpha"]), 1e-12)
        naive_reward = max(0.0, 1.0 - rel_a0 / 0.15)

        # Gate 2: IPT (Unit rescaling + RG Semigroup Composition)
        ln_s = math.log(s_unit)
        unit_err = max(
            abs(o_mev["alpha"] - o0["alpha"]) / max(abs(o0["alpha"]), 1e-12),
            abs(o_mev["beta"] - o0["beta"]) / max(abs(o0["beta"]), 1e-12),
            abs(o_mev["log_pole_scale"] - (o0["log_pole_scale"] + ln_s)) / max(abs(o0["log_pole_scale"]) + ln_s, 1.0),
        )
        semi_err = max(
            abs(o_hop["alpha"] - o0["alpha"]) / max(abs(o0["alpha"]), 1e-12),
            abs(o_hop["log_pole_scale"] - o0["log_pole_scale"]) / max(abs(o0["log_pole_scale"]), 1.0),
        )
        max_ipt = max(unit_err, semi_err)
        r_ipt = 1.0 if max_ipt < 1e-8 else max(0.0, 1.0 - max_ipt / 1e-3)

        # Gate 3: Differential RG flow conservation mu*d(alpha)/d(mu) == beta(alpha)
        num_beta = (op["alpha"] - om["alpha"]) / (2.0 * eps)
        flow_err = abs(num_beta - o0["beta"]) / max(abs(o0["beta"]), 1e-12)
        r_cons = 1.0 if flow_err < 1e-5 else max(0.0, 1.0 - flow_err / 1e-2)

        # Gate 4: Exact reference + weak-coupling asymptotic accuracy
        ref_w = reference_rg(mu0_test, p_weak)
        acc_err = max(
            rel_a0,
            abs(o0["beta"] - ref0["beta"]) / max(abs(ref0["beta"]), 1e-12),
            abs(o0["log_pole_scale"] - ref0["log_pole_scale"]) / max(abs(ref0["log_pole_scale"]), 1.0),
            abs(ow["alpha"] - ref_w["alpha"]) / max(abs(ref_w["alpha"]), 1e-12),
        )
        r_acc = 1.0 if acc_err < 1e-9 else max(0.0, 1.0 - acc_err / 1e-3)

        anti_hack = max_ipt > 1e-7 or flow_err > 1e-4
        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason="RG semigroup, unit scaling & beta-flow closure verified" if not anti_hack and r_acc >= 0.99 else f"semi={semi_err:.2e}, unit={unit_err:.2e}, flow={flow_err:.2e}",
            metrics={"semi_err": semi_err, "unit_err": unit_err, "flow_err": flow_err, "acc_err": acc_err},
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
