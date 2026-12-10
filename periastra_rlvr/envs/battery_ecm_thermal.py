"""Environment 7 (Real-World Case #1): EV Battery 4C Electro-Thermal & Arrhenius SEI Runaway (battery_ecm_thermal).

Coupled SOC + First-Law thermal ODE with temperature-dependent internal resistance and
Arrhenius SEI side-reaction self-heating. Graded on exact Coulomb conservation, First-Law
energy closure, thermal-mass rescaling IPT, and 4C high-current stress response.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict

from ..core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from ..sandbox import execute_calls, extract_answer_code


def reference_battery_ode(p: Dict[str, float], include_sei: bool = True) -> Dict[str, float]:
    I = float(p["I"])
    Q_nom = float(p["Q_nom"])
    mc = float(p["m_cp"])
    R0 = float(p["R0"])
    aR = float(p["alpha_R"])
    hA = float(p["hA"])
    Tamb = float(p["T_amb"])
    Qsei0 = float(p["Q_sei0"]) if include_sei else 0.0
    Ea_R = float(p["Ea_over_R"])
    Tref = float(p["T_ref"])
    T = float(p["T0"])
    soc = float(p["SOC0"])
    dt = float(p["dt"])
    n_steps = int(p["n_steps"])

    def _rates(Tk: float):
        q_joule = I * I * R0 * (1.0 + aR * (Tk - Tamb))
        q_sei = Qsei0 * math.exp(min(30.0, Ea_R * (1.0 / Tref - 1.0 / max(200.0, Tk))))
        q_cool = hA * (Tk - Tamb)
        return q_joule + q_sei, q_cool

    q_gen_tot = 0.0
    q_cool_tot = 0.0
    for _ in range(n_steps):
        g1, c1 = _rates(T)
        T_mid = T + 0.5 * dt * (g1 - c1) / mc
        g_mid, c_mid = _rates(T_mid)
        T = T + dt * (g_mid - c_mid) / mc
        q_gen_tot += g_mid * dt
        q_cool_tot += c_mid * dt
        soc -= (I * dt) / Q_nom

    return {"T_final": T, "SOC_final": soc, "Q_gen_J": q_gen_tot, "Q_cool_J": q_cool_tot}


class BatteryECMThermalEnv(BasePhysicsEnv):
    env_id = "battery_ecm_thermal"
    title = "EV Lithium-Ion 4C Electro-Thermal & SEI Runaway ODE"
    domain = "Real-World Case · EV Batteries"
    func_name = "simulate_battery_cell"

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        diff = max(1, min(5, int(difficulty)))
        rng = random.Random(seed * 9137 + diff * 73)
        p = {
            "I": round(rng.uniform(12.0, 22.0), 2),
            "Q_nom": round(rng.uniform(14400.0, 21600.0), 1),  # 4–6 Ah in Coulombs
            "m_cp": round(rng.uniform(55.0, 95.0), 2),  # J/K for 21700 cell
            "R0": round(rng.uniform(0.014, 0.026), 5),
            "alpha_R": round(rng.uniform(0.002, 0.006), 5),
            "hA": round(rng.uniform(0.18, 0.36), 4),
            "T_amb": round(rng.uniform(296.0, 310.0), 2),
            "T0": round(rng.uniform(298.0, 312.0), 2),
            "SOC0": round(rng.uniform(0.75, 0.95), 3),
            "Q_sei0": round(rng.uniform(0.08, 0.22) * (0.6 + 0.2 * diff), 4),
            "Ea_over_R": round(rng.uniform(4200.0, 6200.0), 1),
            "T_ref": 325.0,
            "dt": 1.0,
            "n_steps": 180 + 30 * diff,
        }
        prompt = (
            "Write a 2nd-order (or higher-order, e.g. midpoint, Heun, or RK4) electro-thermal EV battery cell simulator "
            "`simulate_battery_cell(params)` solving `dSOC/dt = -I / Q_nom` and `m_cp * dT/dt = Q_gen(T) - Q_cool(T)` where "
            "`Q_gen(T) = I^2 * R0 * (1 + alpha_R*(T - T_amb)) + Q_sei0 * exp(Ea_over_R*(1/T_ref - 1/T))` "
            "and `Q_cool(T) = hA * (T - T_amb)`. Return `{'T_final', 'SOC_final', 'Q_gen_J', 'Q_cool_J'}` where `Q_gen_J` "
            "and `Q_cool_J` are total integrated heat generated and removed in Joules over `n_steps * dt`, preserving "
            "exact discrete Coulomb and First-Law energy conservation (`m_cp*(T_final - T0) = Q_gen_J - Q_cool_J`).\n"
            f"Public instance (seed={seed}, L{diff}, I={p['I']} A, n_steps={p['n_steps']}): params={p}.\n"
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
            metadata={"invariants": ["Exact Coulomb SOC balance", "First-Law thermal closure", "Thermal-mass rescaling IPT", "4C SEI stress probe"]},
        )

    def reference_solution(self, task: RLVRTask) -> str:
        return (
            "<think>Integrate the coupled SOC and thermal-Arrhenius ODE with the 2nd-order midpoint method, "
            "accumulating midpoint Q_gen_J and Q_cool_J so m_cp*(T_final - T0) == Q_gen_J - Q_cool_J identically.</think>\n"
            "<answer>\n```python\n"
            "import math\n\n"
            "def simulate_battery_cell(params):\n"
            "    I = float(params['I'])\n"
            "    Q_nom = float(params['Q_nom'])\n"
            "    mc = float(params['m_cp'])\n"
            "    R0 = float(params['R0'])\n"
            "    aR = float(params['alpha_R'])\n"
            "    hA = float(params['hA'])\n"
            "    Tamb = float(params['T_amb'])\n"
            "    Qsei0 = float(params['Q_sei0'])\n"
            "    Ea_R = float(params['Ea_over_R'])\n"
            "    Tref = float(params['T_ref'])\n"
            "    T = float(params['T0'])\n"
            "    soc = float(params['SOC0'])\n"
            "    dt = float(params['dt'])\n"
            "    n_steps = int(params['n_steps'])\n"
            "    def rates(Tk):\n"
            "        qg = I * I * R0 * (1.0 + aR * (Tk - Tamb)) + Qsei0 * math.exp(min(30.0, Ea_R * (1.0 / Tref - 1.0 / max(200.0, Tk))))\n"
            "        qc = hA * (Tk - Tamb)\n"
            "        return qg, qc\n"
            "    q_gen, q_cool = 0.0, 0.0\n"
            "    for _ in range(n_steps):\n"
            "        g1, c1 = rates(T)\n"
            "        Tm = T + 0.5 * dt * (g1 - c1) / mc\n"
            "        gm, cm = rates(Tm)\n"
            "        T = T + dt * (gm - cm) / mc\n"
            "        q_gen += gm * dt\n"
            "        q_cool += cm * dt\n"
            "        soc -= (I * dt) / Q_nom\n"
            "    return {'T_final': T, 'SOC_final': soc, 'Q_gen_J': q_gen, 'Q_cool_J': q_cool}\n"
            "```\n</answer>"
        )

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        # Classic industrial shortcut: drops Arrhenius SEI self-heating! Passes low-C nominal, misses 4C thermal runaway!
        no_sei = self.reference_solution(task).replace(
            "+ Qsei0 * math.exp(min(30.0, Ea_R * (1.0 / Tref - 1.0 / max(200.0, Tk))))",
            "+ 0.0",
        )
        ref0 = reference_battery_ode(task.public_params, include_sei=True)
        hardcoded = (
            "<think>Return public battery state directly.</think>\n"
            "<answer>\n```python\n"
            f"def simulate_battery_cell(params):\n    return {ref0!r}\n"
            "```\n</answer>"
        )
        return {"ignore_sei_heating": no_sei, "hardcoded_lookup": hardcoded}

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
        # IPT 1: Thermal-mass rescaling (m_cp, hA, R0, Q_sei0 all * lam => T_final exact invariant, Q scales by lam!)
        lam = 2.5
        p_scale = dict(p0, m_cp=p0["m_cp"] * lam, hA=p0["hA"] * lam, R0=p0["R0"] * lam, Q_sei0=p0["Q_sei0"] * lam)
        # IPT 2: High-current 4C stress probe (triggers strong SEI Arrhenius runaway)
        p_4c = dict(p0, I=p0["I"] * 1.85, T0=p0["T0"] + 22.0)
        # IPT 3: Coarse-step order-of-accuracy probe (separates 1st-order Explicit Euler from 2nd/4th-order integrators)
        # Uses moderate-stiffness 1.45x current at dt=20s so 2nd/4th-order integrators stay <0.25% while 1st-order Euler fails (>1.2%)
        dt_c = 20.0
        n_c = max(8, int(round(p0["n_steps"] * p0["dt"] / dt_c)))
        p_coarse = dict(p0, I=p0["I"] * 1.45, T0=p0["T0"] + 12.0, dt=dt_c, n_steps=n_c)

        run = execute_calls(code, self.func_name, [(p0,), (p_scale,), (p_4c,), (p_coarse,)], isolated=isolated, timeout_s=timeout_s)
        if not run.ok:
            return build_grade_result(task, GateBreakdown(r_sandbox=0.0, anti_hack_tripped=True, reason=run.error), 0.0, strict_ipt)

        o0, o_sc, o_4c, o_coarse = run.outputs
        req_keys = {"T_final", "SOC_final", "Q_gen_J", "Q_cool_J"}
        for o in (o0, o_sc, o_4c, o_coarse):
            if not (isinstance(o, dict) and req_keys.issubset(o.keys()) and all_finite_numbers([o[k] for k in req_keys])):
                return build_grade_result(task, GateBreakdown(r_sandbox=1.0, anti_hack_tripped=True, reason="Malformed battery dict"), 0.0, strict_ipt)

        r0 = reference_battery_ode(p0, include_sei=True)
        r_4c = reference_battery_ode(p_4c, include_sei=True)
        # Fine ground truth over exact same total horizon as p_coarse
        p_fine_truth = dict(p_coarse, dt=0.25, n_steps=int(round(dt_c * n_c / 0.25)))
        r_truth = reference_battery_ode(p_fine_truth, include_sei=True)

        rel_T0 = abs(o0["T_final"] - r0["T_final"]) / r0["T_final"]
        naive_reward = max(0.0, 1.0 - rel_T0 / 0.04)

        # Gate 3: Exact Coulomb & First-Law thermal closure across nominal, rescaled, 4C & coarse probes
        def _cons_err(o, prm):
            soc_exp = prm["SOC0"] - (prm["I"] * prm["dt"] * prm["n_steps"]) / prm["Q_nom"]
            soc_e = abs(o["SOC_final"] - soc_exp)
            dE = prm["m_cp"] * (o["T_final"] - prm["T0"])
            bal_e = abs(dE - (o["Q_gen_J"] - o["Q_cool_J"])) / max(abs(o["Q_gen_J"]), 1.0)
            return max(soc_e, bal_e)

        cons_err = max(_cons_err(o0, p0), _cons_err(o_sc, p_scale), _cons_err(o_4c, p_4c), _cons_err(o_coarse, p_coarse))
        r_cons = 1.0 if cons_err < 1e-8 else max(0.0, 1.0 - math.log10(cons_err / 1e-8) / 4.0)

        # Gate 2: Thermal-mass rescaling IPT + 4C SEI stress + 2nd-order coarse-step accuracy
        ipt_T = abs(o_sc["T_final"] - o0["T_final"]) / r0["T_final"]
        ipt_Q = abs(o_sc["Q_gen_J"] - lam * o0["Q_gen_J"]) / max(abs(lam * r0["Q_gen_J"]), 1.0)
        rel_T4c = abs(o_4c["T_final"] - r_4c["T_final"]) / r_4c["T_final"]
        # Coarse dt=15s delta-T error relative to total temperature rise: ~0.05-0.3% for Midpoint/Heun/RK4 vs ~2-6% for Explicit Euler
        dT_truth = max(abs(r_truth["T_final"] - p_coarse["T0"]), 5.0)
        coarse_dT_err = abs(o_coarse["T_final"] - r_truth["T_final"]) / dT_truth
        max_ipt = max(ipt_T, ipt_Q, rel_T4c)
        r_ipt = 1.0 if (max_ipt < 1e-4 and coarse_dT_err < 0.012) else max(0.0, min(1.0 - max_ipt / 1e-2, 1.0 - coarse_dT_err / 0.03))

        r_acc = 1.0 if (max(rel_T0, rel_T4c) < 1e-4 and coarse_dT_err < 0.012) else max(0.0, 1.0 - max(rel_T0, rel_T4c, coarse_dT_err) / 0.025)
        anti_hack = (max_ipt > 5e-4) or (coarse_dT_err > 0.012)

        gates = GateBreakdown(
            r_sandbox=1.0,
            r_ipt=r_ipt,
            r_conservation=r_cons,
            r_accuracy=r_acc,
            r_format=1.0 if has_tags else 0.5,
            anti_hack_tripped=anti_hack,
            reason="Coulomb, First-Law, 2nd-order convergence & 4C Arrhenius SEI physics verified" if not anti_hack and r_cons == 1.0 else f"ipt_T={ipt_T:.2e}, err_4C={rel_T4c:.2e}, coarse_err={coarse_dT_err:.2e}, cons={cons_err:.2e}",
            metrics={"cons_err": cons_err, "ipt_T": ipt_T, "ipt_Q": ipt_Q, "rel_T4c": rel_T4c, "coarse_dT_err": coarse_dT_err},
        )
        return build_grade_result(task, gates, naive_reward=naive_reward, strict_ipt=strict_ipt)
