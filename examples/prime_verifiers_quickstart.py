"""Runnable Prime Intellect `verifiers.v1`-compatible rollout scoring example."""

from periastra_rlvr import PeriastraVerifiersEnv


def main() -> None:
    env = PeriastraVerifiersEnv("orbital_kepler_transfer", difficulty=3, strict_ipt=True, isolated=False, max_workers=4)
    dataset = env.get_dataset(n=2, seed_start=500)

    t0 = env.env.generate(seed=500, difficulty=3)
    t1 = env.env.generate(seed=501, difficulty=3)
    completions = [
        env.env.reference_solution(t0),
        env.env.redteam_cheats(t1)["explicit_euler_spiral"],
    ]

    scores = env.score_batch(completions, [r["info"] for r in dataset])
    for label, sc in zip(("Honest Symplectic Verlet", "Explicit Euler Cheat"), scores):
        print(
            f"{label:26s} | reward={sc.reward:.4f} | naive={sc.metrics['naive_reward']:.4f} "
            f"| verdict={sc.verdict:18s} | sha256={sc.sha256[:12]}..."
        )


if __name__ == "__main__":
    main()
