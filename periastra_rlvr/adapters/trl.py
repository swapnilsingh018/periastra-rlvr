"""Drop-in HuggingFace TRL GRPOTrainer adapter for Periastra RLVR.

Usage:
    from periastra_rlvr.adapters.trl import build_grpo_dataset, make_grpo_reward_func
    rows = build_grpo_dataset(["cht_fvm_1d", "symplectic_orbit_2k"], n_per_env=64, difficulty=3)
    reward_fn = make_grpo_reward_func(strict_ipt=True, isolated=True, max_workers=8)
    # Pass `reward_funcs=reward_fn` directly into `trl.GRPOTrainer(...)`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Sequence, Union

from ..envs.registry import ENV_REGISTRY, get_env


def _normalize_env_ids(env_ids: Sequence[Union[str, Dict[str, Any]]] | None) -> List[str]:
    if not env_ids:
        return list(ENV_REGISTRY.keys())
    out: List[str] = []
    for item in env_ids:
        if isinstance(item, dict) and "env_id" in item:
            out.append(str(item["env_id"]))
        else:
            out.append(str(item))
    return out


def build_grpo_dataset(
    env_ids: Sequence[Union[str, Dict[str, Any]]] | None = None,
    *,
    n_per_env: int = 16,
    difficulty: int = 3,
    seed_offset: int = 1000,
) -> List[Dict[str, Any]]:
    """Generate a list of TRL-compatible prompt rows (`prompt`, `env_id`, `seed`, `difficulty`)."""
    ids = _normalize_env_ids(env_ids)
    rows: List[Dict[str, Any]] = []
    for eid in ids:
        env = get_env(eid)
        for k in range(n_per_env):
            task = env.generate(seed=seed_offset + k, difficulty=difficulty)
            rows.append(
                {
                    "prompt": task.prompt,
                    "env_id": task.env_id,
                    "seed": task.seed,
                    "difficulty": task.difficulty,
                    "func_name": task.func_name,
                }
            )
    return rows


def _extract_completion_text(item: Any) -> str:
    """Handle both plain strings and TRL conversational list-of-dict completions."""
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item:
        last = item[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
    return str(item)


def make_grpo_reward_func(
    env_id: str | None = None,
    *,
    strict_ipt: bool = True,
    isolated: bool = False,
    timeout_s: float = 2.0,
    max_workers: int = 1,
) -> Callable[..., List[float]]:
    """Return a callable matching `trl.GRPOTrainer(reward_funcs=...)`.

    Set `max_workers > 1` (e.g. `max_workers=8`) when using `isolated=True` to parallelize
    isolated subprocess execution across CPU cores with near-linear batch speedup.
    """
    workers = max(1, int(max_workers))

    def _score_one(args: tuple[str, int, int, Any]) -> float:
        eid, sd, df, comp = args
        env = get_env(eid)
        task = env.generate(seed=sd, difficulty=df)
        res = env.grade(
            task,
            _extract_completion_text(comp),
            isolated=isolated,
            strict_ipt=strict_ipt,
            timeout_s=timeout_s,
        )
        return float(res.reward)

    def periastra_physics_reward(
        completions: Sequence[Any],
        env_id_col: Sequence[str] | None = None,
        seed: Sequence[int] | None = None,
        difficulty: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> List[float]:
        eids = env_id_col or kwargs.get("env_id")
        seeds = seed or kwargs.get("seed")
        diffs = difficulty or kwargs.get("difficulty")
        jobs = [
            (
                env_id or (eids[idx] if eids is not None else "cht_fvm_1d"),
                int(seeds[idx]) if seeds is not None else (1000 + idx),
                int(diffs[idx]) if diffs is not None else 3,
                comp,
            )
            for idx, comp in enumerate(completions)
        ]
        if workers <= 1 or len(jobs) <= 1:
            return [_score_one(j) for j in jobs]
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            return list(pool.map(_score_one, jobs))

    periastra_physics_reward.__name__ = f"periastra_rlvr_{env_id or 'multi'}_reward"
    return periastra_physics_reward
