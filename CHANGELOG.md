# Changelog

## [0.3.1] - 2026-12-10
### Security
- Blocked Python 3.10+ structural pattern-matching `ast.MatchClass.kwd_attrs` attribute extraction bypass (e.g. `case ZeroDivisionError(__traceback__=tb):` and `case ...(gi_frame=f):`).

### Fixed
- Increased damped Picard iteration cap from `200` to `400` in `datacenter_hbm_stack` so stiff L5 24-Hi near-runaway stacks converge to `< 1e-13` across `450/450` fuzzed multi-difficulty seeds.

## [0.3.0] - 2026-12-10
### Security
- Hardened AST & subprocess sandboxes against non-underscore Python frame/generator/coroutine/traceback/format escapes (`gi_frame`, `f_back`, `f_globals`, `f_builtins`, `f_code`, `cr_frame`, `ag_frame`, `tb_frame`, `format`, `format_map`).
- Replaced raw stdlib imports with minimal, side-effect-free `SAFE_MODULES` proxies (zero `sys`/`os` attributes exposed on `typing`, `collections`, `functools`, `itertools`, `statistics`, `bisect`, `heapq`).
- Deep-copied call arguments across IPT probes so in-place `params` mutation by candidate code can never corrupt subsequent calls.

### Added
- Parallel multi-core batch grading (`max_workers`) in `make_grpo_reward_func` and `PeriastraVerifiersEnv.score_batch` (`32.1 verif/s` on 8 workers in `isolated=True` subprocess mode vs `7.7 verif/s` single-thread).
- Hardened HTTP worker (`POST /v1/grade-batch`, `timeout_s` support, and `4 MiB` `413 Payload Too Large` guard) plus full HTTP API docs in `README.md`.
- `list_env_ids()` top-level helper and `build_grpo_dataset(list_envs())` dict-list normalization.

### Fixed
- Real-LLM extraction (`extract_answer_code`): strips `<think>...</think>` reasoning traces before selecting the final code fence defining the target function, and preserves helper functions / imports above unfenced definitions.
- Real-LLM stdlib & debug compatibility: safely allows `typing`, `collections`, `functools`, `itertools`, `statistics`, `cmath`, `bisect`, `heapq`, and harmless no-op `print(...)` (no crash or worker stdout corruption).
- Explicit input schemas and pure-Python stdlib constraints added across all 9 environment prompts.
- GRPO curriculum shaping (`strict_ipt=False`): delivers smooth non-zero partial reward for honest imperfect solvers while preserving strict `0.0000` zero-gating (`0/190` HackBench exploits) when `strict_ipt=True`.

## [0.2.0] - 2026-12-10
### Added
- 3 real-world industrial RLVR environments:
  - `datacenter_hbm_stack`: Coupled $K$-tier 3D-HBM4 vertical thermal-refresh solver with JEDEC $2^{\Delta T/10}$ feedback.
  - `battery_ecm_thermal`: EV 21700 4C fast-charge SOC + First-Law thermal + Arrhenius SEI runaway ODE.
  - `orbital_kepler_transfer`: Multi-orbit 2-body symplectic Kepler spacecraft propagator with `SO(2)` rotation and Kepler 3rd-law scaling IPT.
- Zero-dependency standalone packaging (`pyproject.toml`, GitHub Actions CI + PyPI Trusted Publishing, `CITATION.cff`, `SECURITY.md`, runnable `examples/`).

### Changed
- Enforced strict conservation zero-gating (`r_conservation < 0.5 -> reward = 0.0`) so non-conservative finite-difference shortcuts score `0.0000`.
- Evaluated short-horizon naive baseline independently from long-horizon orbital/Hamiltonian rollouts so Explicit Euler shortcuts accurately expose naive grader vulnerability (`114/190` naive fooled vs `0/190` Periastra RLVR).

## [0.1.0] - 2026-12-10
### Added
- Initial 6 parametrically infinite physics RLVR environments (`cht_fvm_1d`, `mac_divfree_2d`, `thermal_runaway_wall`, `symplectic_orbit_2k`, `bayesian_fault_uq`, `asymptotic_rg_law`).
- 5-Gate AST + isolated subprocess sandbox, Physical IPT verifier, canonical SHA-256 receipts, `HackBench`, TRL `GRPOTrainer` & Prime Intellect `verifiers.v1` adapters, CLI, and localhost HTTP worker.
