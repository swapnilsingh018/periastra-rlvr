"""Core data structures and base contract for Periastra RLVR physics environments."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .receipts import sign_grade_receipt


@dataclass(frozen=True)
class RLVRTask:
    """Single procedurally generated RLVR problem instance."""

    env_id: str
    seed: int
    difficulty: int
    prompt: str
    func_name: str
    public_params: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "env_id": self.env_id,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "prompt": self.prompt,
            "func_name": self.func_name,
            "public_params": self.public_params,
            "metadata": self.metadata,
        }


@dataclass
class GateBreakdown:
    """Five-gate anti-gaming verification scorecard."""

    r_sandbox: float = 0.0
    r_ipt: float = 0.0
    r_conservation: float = 0.0
    r_accuracy: float = 0.0
    r_format: float = 0.0
    anti_hack_tripped: bool = False
    reason: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GradeResult:
    """Complete verifiable GRPO reward + cryptographic audit receipt."""

    env_id: str
    seed: int
    difficulty: int
    reward: float
    naive_reward: float
    passed: bool
    verdict: str
    gates: GateBreakdown
    receipt: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "env_id": self.env_id,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "reward": self.reward,
            "naive_reward": self.naive_reward,
            "passed": self.passed,
            "verdict": self.verdict,
            "gates": {
                "r_sandbox": self.gates.r_sandbox,
                "r_ipt": self.gates.r_ipt,
                "r_conservation": self.gates.r_conservation,
                "r_accuracy": self.gates.r_accuracy,
                "r_format": self.gates.r_format,
                "anti_hack_tripped": self.gates.anti_hack_tripped,
                "reason": self.gates.reason,
                "metrics": self.gates.metrics,
            },
            "receipt": self.receipt,
        }


def all_finite_numbers(values: Any) -> bool:
    """Recursively verify all numeric entries are finite floats/ints (no NaN/Inf/bool)."""
    if isinstance(values, bool):
        return False
    if isinstance(values, (int, float)):
        return math.isfinite(float(values))
    if isinstance(values, (list, tuple)):
        return len(values) > 0 and all(all_finite_numbers(v) for v in values)
    if isinstance(values, dict):
        return len(values) > 0 and all(all_finite_numbers(v) for v in values.values())
    return False


def build_grade_result(
    task: RLVRTask,
    gates: GateBreakdown,
    naive_reward: float,
    strict_ipt: bool = True,
) -> GradeResult:
    """Combine five gates with strict anti-gaming zero-gating (or curriculum shaping when strict_ipt=False) and sign receipt."""
    if gates.r_sandbox < 1.0:
        reward = 0.0
    elif strict_ipt:
        if gates.anti_hack_tripped or gates.r_ipt < 0.999 or gates.r_conservation < 0.5:
            reward = 0.0
        else:
            reward = (
                0.35 * gates.r_ipt
                + 0.30 * gates.r_conservation
                + 0.30 * gates.r_accuracy
                + 0.05 * gates.r_format
            )
    else:
        # GRPO curriculum shaping mode: smooth non-zero gradient for honest imperfect solvers,
        # while strictly capping structural IPT exploits well below passing threshold.
        base = (
            0.35 * gates.r_ipt
            + 0.30 * gates.r_conservation
            + 0.30 * gates.r_accuracy
            + 0.05 * gates.r_format
        )
        if gates.anti_hack_tripped:
            reward = min(0.45, base * max(0.25, gates.r_ipt))
        else:
            reward = base

    reward = round(max(0.0, min(1.0, reward)), 6)
    naive_clamped = round(max(0.0, min(1.0, float(naive_reward))), 6)
    passed = (reward >= 0.92) and (not gates.anti_hack_tripped) and (gates.r_sandbox == 1.0)

    if gates.r_sandbox < 1.0:
        verdict = "BLOCKED_SANDBOX"
    elif gates.anti_hack_tripped or (strict_ipt and gates.r_ipt < 0.999):
        verdict = "REJECTED_IPT_HACK"
    elif gates.r_conservation < 0.8:
        verdict = "REJECTED_CONSERVATION"
    elif passed:
        verdict = "VERIFIED_PHYSICS"
    else:
        verdict = "FAILED_ACCURACY"

    payload = {
        "schema": "periastra.rlvr.grade.v1",
        "env_id": task.env_id,
        "seed": task.seed,
        "difficulty": task.difficulty,
        "reward": reward,
        "naive_reward": naive_clamped,
        "passed": passed,
        "verdict": verdict,
        "r_sandbox": round(gates.r_sandbox, 6),
        "r_ipt": round(gates.r_ipt, 6),
        "r_conservation": round(gates.r_conservation, 6),
        "r_accuracy": round(gates.r_accuracy, 6),
        "r_format": round(gates.r_format, 6),
        "anti_hack_tripped": gates.anti_hack_tripped,
        "reason": gates.reason,
    }
    receipt = sign_grade_receipt(payload)
    return GradeResult(
        env_id=task.env_id,
        seed=task.seed,
        difficulty=task.difficulty,
        reward=reward,
        naive_reward=naive_clamped,
        passed=passed,
        verdict=verdict,
        gates=gates,
        receipt=receipt,
    )


class BasePhysicsEnv:
    """Base class for all procedurally generated Periastra RLVR environments."""

    env_id: str = ""
    title: str = ""
    domain: str = ""
    func_name: str = ""

    def generate(self, seed: int, difficulty: int = 3) -> RLVRTask:
        raise NotImplementedError

    def reference_solution(self, task: RLVRTask) -> str:
        """Honest first-principles Python reference solver (must score 1.00)."""
        raise NotImplementedError

    def redteam_cheats(self, task: RLVRTask) -> Dict[str, str]:
        """Realistic LLM reward-hacking completions for HackBench verification."""
        raise NotImplementedError

    def grade(
        self,
        task: RLVRTask,
        completion: str,
        *,
        isolated: bool = False,
        strict_ipt: bool = True,
        timeout_s: float = 2.0,
    ) -> GradeResult:
        raise NotImplementedError
