# Contributing to Periastra RLVR

Contributions of new parametrically infinite physics/engineering environments, stronger Physical Isomorphic Perturbation Tests (IPT), and new red-team exploits for `HackBench` are welcome!

## Adding a New Physics Environment
1. Subclass `BasePhysicsEnv` in `periastra_rlvr/envs/` (see `examples/custom_env_template.py`).
2. Every environment **must** provide:
   - Procedural `generate(seed, difficulty)` supporting `L1`–`L5` curriculum scaling.
   - Exact `reference_solution(task)` that scores `>= 0.99` across `L1`, `L3`, `L5`.
   - At least **2 realistic `redteam_cheats(task)`** that fool naive single-test graders yet score `0.0000` under your 5-gate IPT verifier.
   - Zero external runtime dependencies (pure Python `3.10+` `float64` stdlib).
3. Register the environment in `periastra_rlvr/envs/registry.py` and run:
   ```bash
   python -m unittest discover -s tests -v
   python -m periastra_rlvr.cli hackbench --seeds 5 --iters 20
   ```
