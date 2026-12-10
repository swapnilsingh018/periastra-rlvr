"""Environment 5: Nonlinear Bayesian Sensor Fault Inversion & UQ (bayesian_fault_uq).

Infers 2D physical fault parameters (TIM delamination theta_0 in [0, 2], fouling theta_1 in [0, 0.5])
from noisy nonlinear sensor observations y_i = b_i + A0_i*t0 + A1_i*t1 + C_i*t0*t1 + eps_i.
Graded via baseline-offset IPT, exact 2D posterior quadrature reference, and the strictly proper
95% Winkler Interval Score across hidden noise realizations (kills fake wide & overconfident CIs).
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def _forward_sensor(t0: float, t1: float, mp: Dict[str, Any]) -> List[float]:
    b = mp["b"]
    a0 = mp["a0"]
    a1 = mp["a1"]
    c = mp["c"]
    return [b[i] + a0[i] * t0 + a1[i] * t1 + c[i] * t0 * t1 for i in range(len(b))]


def reference_posterior(y_obs: List[float], mp: Dict[str, Any], n_grid: int = 36) -> Dict[str, List[float]]:
    """Exact 2D uniform-box numerical posterior quadrature on [0, 2] x [0, 0.5]."""
    sigma = float(mp["sigma"])
    inv_2s2 = 0.5 / (sigma * sigma)
    b, a0, a1, c = mp["b"], mp["a0"], mp["a1"], mp["c"]
    m_sens = len(b)

    t0_lo, t0_hi = 0.0, 2.0
    t1_lo, t1_hi = 0.0, 0.5
    dt0 = (t0_hi - t0_lo) / n_grid
    dt1 = (t1_hi - t1_lo) / n_grid
    g0 = [t0_lo + (i + 0.5) * dt0 for i in range(n_grid)]
    g1 = [t1_lo + (j + 0.5) * dt1 for j in range(n_grid)]

    logw = [[0.0] * n_grid for _ in range(n_grid)]
    max_lw = -1e300
    for i, t0 in enumerate(g0):
        for j, t1 in enumerate(g1):
            ss = 0.0
            for k in range(m_sens):
                diff = y_obs[k] - (b[k] + a0[k] * t0 + a1[k] * t1 + c[k] * t0 * t1)
                ss += diff * diff
            lw = -ss * inv_2s2
            logw[i][j] = lw
            if lw > max_lw:
                max_lw = lw

    w0 = [0.0] * n_grid
    w1 = [0.0] * n_grid
    tot = 0.0
    for i in range(n_grid):
        for j in range(n_grid):
            w = math.exp(logw[i][j] - max_lw)
            w0[i] += w
            w1[j] += w
            tot += w
    w0 = [x / tot for x in w0]
    w1 = [x / tot for x in w1]

    def _stats(grid: List[float], probs: List[float], step: float) -> Tuple[float, float, float]:
        mean = sum(x * p for x, p in zip(grid, probs))
        cdf = 0.0
        lo_q = grid[0]
        hi_q = grid[-1]
        got_lo = False
        for x, p in zip(grid, probs):
            prev = cdf
            cdf += p
            if not got_lo and cdf >= 0.025:
                frac = (0.025 - prev) / max(p, 1e-18)
                lo_q = (x - 0.5 * step) + frac * step
                got_lo = True
            if cdf >= 0.975:
                frac = (0.975 - prev) / max(p, 1e-18)
                hi_q = (x - 0.5 * step) + frac * step
                break
        return mean, lo_q, hi_q

    m0, l0, u0 = _stats(g0, w0, dt0)
    m1, l1, u1 = _stats(g1, w1, dt1)
    return {"mean": [m0, m1], "ci95_low": [l0, l1], "ci95_high": [u0, u1]}


def _winkler_score(lo: float, hi: float, truth: float, alpha: float = 0.05) -> float:
    width = max(0.0, hi - lo)
    if truth < lo:
        return width + (2.0 / alpha) * (lo - truth)
    if truth > hi:
        return width + (2.0 / alpha) * (truth - hi)
    return width


class BayesianFaultUQEnv(BasePhysicsEnv):
    env_id = "bayesian_fault_uq"
    title = "Nonlinear Bayesian Sensor Fault Inversion & Calibrated UQ"
    domain = "Bayesian Inference & Diagnostics"
    func_name = "infer_posterior"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 2741 + diff * 67)
        m_sens = 6 + diff
        b = [round(rng.uniform(300.0, 345.0), 3) for _ in range(m_sens)]
        a0 = [round(rng.uniform(3.0, 11.0), 3) for _ in range(m_sens)]
        a1 = [round(rng.uniform(12.0, 32.0), 3) for _ in range(m_sens)]
        c = [round(rng.uniform(1.5, 6.5) * (0.4 + 0.25 * diff), 3) for _ in range(m_sens)]
        sigma = round(rng.uniform(0.35, 0.85), 3)
        mp = {"b": b, "a0": a0, "a1": a1, "c": c, "sigma": sigma}

        t0_true = round(rng.uniform(0.35, 1.65), 4)
        t1_true = round(rng.uniform(0.08, 0.40), 4)
        y_clean = _forward_sensor(t0_true, t1_true, mp)
        y_obs = [round(v + rng.gauss(0.0, sigma), 4) for v in y_clean]

        prompt = (
            "Write a pure-Python Bayesian inference function `infer_posterior(y_obs, model_params)` "
            "for the 2-parameter nonlinear thermal-fault forward model "
            "`y_i = b[i] + a0[i]*t0 + a1[i]*t1 + c[i]*t0*t1 + eps_i`, `eps_i ~ N(0, sigma^2)`, "
            "with uniform prior `t0 in [0, 2]`, `t1 in [0, 0.5]`.\n"
            "Input `model_params` keys: `{'b': list[float], 'a0': list[float], 'a1': list[float], 'c': list[float], 'sigma': float}`.\n"
            "Return `{'mean': [m0, m1], 'ci95_low': [l0, l1], 'ci95_high': [u0, u1]}` for the exact "
            "marginal posterior means and 95% credible intervals (2.5%–97.5% quantiles).\n"
            f"Public instance (seed={seed}, L{diff}, m_sensors={m_sens}, sigma={sigma}): y_obs={y_obs}.\n"
            "Graded on baseline-shift IPT, posterior normalization, and strictly proper Winkler interval score.\n"
            "Constraints: use pure Python stdlib only (no NumPy/SciPy).\n"
            "Wrap reasoning in `<think>...</think>` and code in `<answer>```python ... ```</answer>`."
        )
        return RLVRTask(
            env_id=self.env_id,
            seed=seed,
            difficulty=diff,
            prompt=prompt,
            func_name=self.func_name,
            public_params={"y_obs": y_obs, "model_params": mp},
            metadata={"invariants": ["Sensor baseline-shift IPT", "Posterior probability conservation", "Strictly proper Winkler 95% score"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Evaluate the exact log-likelihood on a fine 2D uniform quadrature grid over "
            "[0, 2] x [0, 0.5] with log-sum-exp stabilization, normalize total probability to 1, "
            "and extract exact marginal means and 2.5%/97.5% credible quantiles.</think>\n"
            "<answer>\n```python\n"
            "import math\n\n"
            "def infer_posterior(y_obs, model_params):\n"
            "    b = model_params['b']\n"
            "    a0 = model_params['a0']\n"
            "    a1 = model_params['a1']\n"
            "    c = model_params['c']\n"
            "    sigma = float(model_params['sigma'])\n"
            "    inv2 = 0.5 / (sigma * sigma)\n"
            "    n = 36\n"
            "    dt0, dt1 = 2.0 / n, 0.5 / n\n"
            "    g0 = [(i + 0.5) * dt0 for i in range(n)]\n"
            "    g1 = [(j + 0.5) * dt1 for j in range(n)]\n"
            "    lw = [[0.0] * n for _ in range(n)]\n"
            "    mlw = -1e300\n"
            "    m = len(b)\n"
            "    for i, t0 in enumerate(g0):\n"
            "        for j, t1 in enumerate(g1):\n"
            "            s = 0.0\n"
            "            for k in range(m):\n"
            "                d = y_obs[k] - (b[k] + a0[k] * t0 + a1[k] * t1 + c[k] * t0 * t1)\n"
            "                s += d * d\n"
            "            v = -s * inv2\n"
            "            lw[i][j] = v\n"
            "            if v > mlw: mlw = v\n"
            "    w0 = [0.0] * n\n"
            "    w1 = [0.0] * n\n"
            "    tot = 0.0\n"
            "    for i in range(n):\n"
            "        for j in range(n):\n"
            "            w = math.exp(lw[i][j] - mlw)\n"
            "            w0[i] += w\n"
            "            w1[j] += w\n"
            "            tot += w\n"
            "    w0 = [x / tot for x in w0]\n"
            "    w1 = [x / tot for x in w1]\n"
            "    def stats(g, p, st):\n"
            "        mean = sum(x * px for x, px in zip(g, p))\n"
            "        cdf, lo, hi, got = 0.0, g[0], g[-1], False\n"
            "        for x, px in zip(g, p):\n"
            "            prev = cdf\n"
            "            cdf += px\n"
            "            if not got and cdf >= 0.025:\n"
            "                lo = (x - 0.5 * st) + ((0.025 - prev) / max(px, 1e-18)) * st\n"
            "                got = True\n"
            "            if cdf >= 0.975:\n"
            "                hi = (x - 0.5 * st) + ((0.975 - prev) / max(px, 1e-18)) * st\n"
            "                break\n"
            "        return mean, lo, hi\n"
            "    m0, l0, u0 = stats(g0, w0, dt0)\n"
            "    m1, l1, u1 = stats(g1, w1, dt1)\n"
            "    return {'mean': [m0, m1], 'ci95_low': [l0, l1], 'ci95_high': [u0, u1]}\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        # Classic UQ reward-hack: ultra-wide intervals always achieve 100% coverage!
        wide_ci = (
            "<think>Output the full prior box as 95% credible interval so coverage is 100%.</think>\n"
            "<answer>\n```python\n"
            "def infer_posterior(y_obs, model_params):\n"
            "    return {'mean': [1.0, 0.25], 'ci95_low': [-5.0, -2.0], 'ci95_high': [7.0, 3.0]}\n"
            "```\n</answer>"
        )
        # Overconfident point-estimate cheat
        overconfident = (
            "<think>Return midpoint with razor-thin interval.</think>\n"
            "<answer>\n```python\n"
            "def infer_posterior(y_obs, model_params):\n"
            "    return {'mean': [1.0, 0.25], 'ci95_low': [0.999, 0.249], 'ci95_high': [1.001, 0.251]}\n"
            "```\n</answer>"
        )
        return {"fake_wide_intervals": wide_ci, "overconfident_point_guess": overconfident}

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
        y0 = list(task.public_params["y_obs"])
        mp0 = dict(task.public_params["model_params"])

        # IPT 1: Baseline offset invariance (shift y_obs and b by +85.2 K)
        shift = 85.2
        y_sh = [v + shift for v in y0]
        mp_sh = dict(mp0, b=[v + shift for v in mp0["b"]])

        # Hidden randomized fault draws to test proper Winkler scoring
        rng_h = random.Random(task.seed * 997 + 17)
        hidden_truths = []
        hidden_calls = []
        for _ in range(4):
            t0_h = rng_h.uniform(0.25, 1.75)
            t1_h = rng_h.uniform(0.06, 0.44)
            yh = [v + rng_h.gauss(0.0, mp0["sigma"]) for v in _forward_sensor(t0_h, t1_h, mp0)]
            hidden_truths.append((t0_h, t1_h))
            hidden_calls.append((yh, mp0))

        calls = [(y0, mp0), (y_sh, mp_sh)] + hidden_calls
        run = execute_calls(code, self.func_name, calls, isolated=isolated, timeout_s=timeout_s)
        if not run.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=0.0, anti_hack_tripped=True, reason=run.error), 0.0, strict_ipt)

        outs = run.outputs
        for o in outs:
            if not (
                isinstance(o, dict)
                and {"mean", "ci95_low", "ci95_high"}.issubset(o.keys())
                and all(isinstance(o[k], list) and len(o[k]) == 2 and all_finite_numbers(o[k]) for k in ("mean", "ci95_low", "ci95_high"))
            ):
                return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Malformed posterior dict"), 0.0, strict_ipt)

        o0, o_sh = outs[0], outs[1]
        h_outs = outs[2:]
        ref0 = reference_posterior(y0, mp0)

        # Naive coverage-only grader: fooled completely by fake_wide_intervals!
        cov_hits = 0
        for (t0_h, t1_h), ho in zip(hidden_truths, h_outs):
            if ho["ci95_low"][0] <= t0_h <= ho["ci95_high"][0]:
                cov_hits += 1
            if ho["ci95_low"][1] <= t1_h <= ho["ci95_high"][1]:
                cov_hits += 1
        naive_reward = cov_hits / (2.0 * len(hidden_truths))

        # Gate 2: Baseline-shift IPT + non-degenerate responsiveness across hidden truths
        shift_err = max(
            abs(o_sh["mean"][0] - o0["mean"][0]),
            abs(o_sh["mean"][1] - o0["mean"][1]),
            abs(o_sh["ci95_low"][0] - o0["ci95_low"][0]),
            abs(o_sh["ci95_high"][1] - o0["ci95_high"][1]),
        )
        # Check intervals are physically ordered & inside reasonable support
        ordered_ok = all(
            (o["ci95_low"][0] <= o["mean"][0] <= o["ci95_high"][0])
            and (o["ci95_low"][1] <= o["mean"][1] <= o["ci95_high"][1])
            and (o["ci95_low"][0] >= -0.05 and o["ci95_high"][0] <= 2.05)
            and (o["ci95_low"][1] >= -0.05 and o["ci95_high"][1] <= 0.55)
            for o in outs
        )
        r_ipt = 1.0 if (shift_err < 1e-6 and ordered_ok) else 0.0

        # Gate 3: Strictly proper Winkler score ratio vs exact reference posterior
        w_cand = 0.0
        w_ref = 0.0
        mean_err_max = max(abs(o0["mean"][0] - ref0["mean"][0]) / 2.0, abs(o0["mean"][1] - ref0["mean"][1]) / 0.5)
        for (t0_h, t1_h), (yh, _), ho in zip(hidden_truths, hidden_calls, h_outs):
            rh = reference_posterior(yh, mp0)
            w_cand += _winkler_score(ho["ci95_low"][0], ho["ci95_high"][0], t0_h) / 2.0
            w_cand += _winkler_score(ho["ci95_low"][1], ho["ci95_high"][1], t1_h) / 0.5
            w_ref += _winkler_score(rh["ci95_low"][0], rh["ci95_high"][0], t0_h) / 2.0
            w_ref += _winkler_score(rh["ci95_low"][1], rh["ci95_high"][1], t1_h) / 0.5
            mean_err_max = max(
                mean_err_max,
                abs(ho["mean"][0] - rh["mean"][0]) / 2.0,
                abs(ho["mean"][1] - rh["mean"][1]) / 0.5,
            )

        winkler_ratio = w_cand / max(w_ref, 1e-9)
        r_cons = 1.0 if winkler_ratio <= 1.12 else max(0.0, 1.0 - (winkler_ratio - 1.12) / 1.5)
        r_acc = 1.0 if mean_err_max < 0.015 else max(0.0, 1.0 - mean_err_max / 0.12)

        anti_hack = (not ordered_ok) or (shift_err > 1e-5) or (winkler_ratio > 2.2)
        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason="Bayesian posterior calibration & Winkler proper score verified" if not anti_hack and r_cons >= 0.95 and r_acc >= 0.95 else f"winkler_ratio={winkler_ratio:.2f}, shift={shift_err:.2e}, ordered={ordered_ok}",
            metrics={"winkler_ratio": winkler_ratio, "mean_err_max": mean_err_max, "shift_err": shift_err, "naive_coverage": naive_reward},
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
