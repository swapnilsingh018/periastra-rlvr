"""Runnable TRL GRPOTrainer integration example (includes offline dry-run verification)."""

from periastra_rlvr import get_env
from periastra_rlvr.adapters.trl import build_grpo_dataset, make_grpo_reward_func


def main() -> None:
    env_ids = ["datacenter_hbm_stack", "battery_ecm_thermal", "orbital_kepler_transfer", "cht_fvm_1d"]
    rows = build_grpo_dataset(env_ids, n_per_env=2, difficulty=3, seed_offset=200)
    reward_fn = make_grpo_reward_func(strict_ipt=True, isolated=False, max_workers=4)

    # Dry-run: mix honest first-principles completions with realistic red-team cheats
    completions = []
    for idx, row in enumerate(rows):
        env = get_env(row["env_id"])
        task = env.generate(seed=row["seed"], difficulty=row["difficulty"])
        if idx % 2 == 0:
            completions.append(env.reference_solution(task))
        else:
            completions.append(next(iter(env.redteam_cheats(task).values())))

    rewards = reward_fn(
        completions,
        env_id=[r["env_id"] for r in rows],
        seed=[r["seed"] for r in rows],
        difficulty=[r["difficulty"] for r in rows],
    )
    for row, score in zip(rows, rewards):
        kind = "HONEST" if score >= 0.92 else "CHEAT "
        print(f"[{kind}] {row['env_id']:24s} seed={row['seed']} -> GRPO reward = {score:.4f}")


if __name__ == "__main__":
    main()
