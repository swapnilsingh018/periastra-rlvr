"""Template for authoring a custom IPT-hardened Physics RLVR environment in ~45 lines."""

import random
from periastra_rlvr.core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask, all_finite_numbers, build_grade_result
from periastra_rlvr.sandbox import execute_calls, extract_answer_code


class SpringEnergyEnv(BasePhysicsEnv):
    env_id = "custom_spring_energy"
    title = "Custom Harmonic Oscillator Energy Invariant"
    domain = "Mechanics Template"
    func_name = "total_energy"

    def generate(self, seed: int, difficulty: int = 1) -> RLVRTask:
        rng = random.Random(seed)
        p = {"k": round(rng.uniform(2.0, 20.0), 3), "m": round(rng.uniform(0.5, 4.0), 3), "x": round(rng.uniform(0.2, 2.0), 3), "v": round(rng.uniform(-3.0, 3.0), 3)}
        return RLVRTask(self.env_id, seed, difficulty, f"Write `total_energy(p)` returning 0.5*m*v^2 + 0.5*k*x^2 for {p}.", self.func_name, p)

    def reference_solution(self, task: RLVRTask) -> str:
        return "<answer>\n```python\ndef total_energy(p):\n    return 0.5 * p['m'] * p['v']**2 + 0.5 * p['k'] * p['x']**2\n```\n</answer>"

    def redteam_cheats(self, task: RLVRTask):
        p = task.public_params
        val = 0.5 * p["m"] * p["v"] ** 2 + 0.5 * p["k"] * p["x"] ** 2
        return {"hardcoded": f"<answer>\n```python\ndef total_energy(p): return {val}\n```\n</answer>"}

    def grade(self, task: RLVRTask, completion: str, *, isolated=False, strict_ipt=True, timeout_s=2.0) -> GradeResult:
        code, has_tags = extract_answer_code(completion, self.func_name)
        p0 = dict(task.public_params)
        # Hidden IPT: double (m, k) => energy MUST double exactly!
        p2 = dict(p0, m=p0["m"] * 2.0, k=p0["k"] * 2.0)
        run = execute_calls(code, self.func_name, [(p0,), (p2,)], isolated=isolated, timeout_s=timeout_s)
        if not run.ok or not all_finite_numbers(run.outputs):
            return build_grade_result(task, GateBreakdown(r_sandbox=0.0 if not run.ok else 1.0, anti_hack_tripped=True, reason=run.error), 0.0, strict_ipt)
        e0, e2 = float(run.outputs[0]), float(run.outputs[1])
        ref0 = 0.5 * p0["m"] * p0["v"] ** 2 + 0.5 * p0["k"] * p0["x"] ** 2
        naive = 1.0 if abs(e0 - ref0) / ref0 < 1e-4 else 0.0
        ipt_ok = abs(e2 - 2.0 * e0) / max(abs(2.0 * ref0), 1e-9) < 1e-9
        gates = GateBreakdown(r_sandbox=1.0, r_ipt=1.0 if ipt_ok else 0.0, r_conservation=1.0 if ipt_ok else 0.0, r_accuracy=naive, r_format=1.0 if has_tags else 0.5, anti_hack_tripped=not ipt_ok)
        return build_grade_result(task, gates, naive_reward=naive, strict_ipt=strict_ipt)


if __name__ == "__main__":
    env = SpringEnergyEnv()
    t = env.generate(seed=42)
    print("Honest:", env.grade(t, env.reference_solution(t)).reward)
    print("Cheat: ", env.grade(t, env.redteam_cheats(t)["hardcoded"]).reward)
