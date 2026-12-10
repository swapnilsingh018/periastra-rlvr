# Changelog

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
