"""Prime Intellect `verifiers.v1`-compatible Environment & Rubric adapter.

Implements the clean taskset -> rollout scoring -> structured rubric lifecycle
without requiring the optional `verifiers` package at import time.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from ..core import GradeResult, RLVRTask
from ..envs.registry import get_env


@dataclass
class RubricScore:
    reward: float
    metrics: Dict[str, float]
    verdict: str
    sha256: str


class PeriastraVerifiersEnv:
    """Drop-in environment wrapper following the Prime Intellect `verifiers` lifecycle."""

    def __init__(
        self,
        env_id: str,
        *,
        difficulty: int = 3,
        strict_ipt: bool = True,
        isolated: bool = False,
        timeout_s: float = 2.0,
        max_workers: int = 1,
    ) -> None:
        self.env = get_env(env_id)
        self.env_id = env_id
        self.difficulty = difficulty
        self.strict_ipt = strict_ipt
        self.isolated = isolated
        self.timeout_s = timeout_s
        self.max_workers = max(1, int(max_workers))

    def get_dataset(self, n: int = 32, seed_start: int = 100) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for k in range(n):
            t: RLVRTask = self.env.generate(seed=seed_start + k, difficulty=self.difficulty)
            rows.append(
                {
                    "prompt": [{"role": "user", "content": t.prompt}],
                    "info": {"env_id": t.env_id, "seed": t.seed, "difficulty": t.difficulty},
                }
            )
        return rows

    def score_rollout(self, completion: str, info: Dict[str, Any]) -> RubricScore:
        task = self.env.generate(
            seed=int(info.get("seed", 100)),
            difficulty=int(info.get("difficulty", self.difficulty)),
        )
        res: GradeResult = self.env.grade(
            task,
            completion,
            isolated=self.isolated,
            strict_ipt=self.strict_ipt,
            timeout_s=self.timeout_s,
        )
        return RubricScore(
            reward=res.reward,
            metrics={
                "r_sandbox": res.gates.r_sandbox,
                "r_ipt": res.gates.r_ipt,
                "r_conservation": res.gates.r_conservation,
                "r_accuracy": res.gates.r_accuracy,
                "r_format": res.gates.r_format,
                "naive_reward": res.naive_reward,
            },
            verdict=res.verdict,
            sha256=res.receipt["sha256"],
        )

    def score_batch(
        self,
        completions: Sequence[str],
        infos: Sequence[Dict[str, Any]],
        *,
        max_workers: Optional[int] = None,
    ) -> List[RubricScore]:
        pairs = list(zip(completions, infos))
        workers = max(1, int(max_workers if max_workers is not None else self.max_workers))
        if workers <= 1 or len(pairs) <= 1:
            return [self.score_rollout(c, inf) for c, inf in pairs]
        with ThreadPoolExecutor(max_workers=min(workers, len(pairs))) as pool:
            return list(pool.map(lambda p: self.score_rollout(p[0], p[1]), pairs))
