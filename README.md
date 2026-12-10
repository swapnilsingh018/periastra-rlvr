# Periastra RLVR

**Anti-Reward-Hacking Physics & Industrial Engineering RLVR Verification Engine** for frontier post-training stacks (**HuggingFace TRL `GRPOTrainer`**, **Prime Intellect `verifiers.v1`**, and distributed RL rollout workers).

[![CI](https://github.com/swapnilsingh018/periastra-rlvr/actions/workflows/ci.yml/badge.svg)](https://github.com/swapnilsingh018/periastra-rlvr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/periastra-rlvr.svg)](https://pypi.org/project/periastra-rlvr/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-d49b54.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1c1917.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(stdlib%20float64)-57bfa1.svg)](#install)
[![Live Arena](https://img.shields.io/badge/Live%20Demo-swapnilsingh.co.in%2Frlvr.html-f4be57.svg)](https://www.swapnilsingh.co.in/rlvr.html)

> **Empirical HackBench & Multi-Seed Audit:** Across **950 red-team exploit evaluations** spanning 9 industrial & physics environments, a naive single-test/coverage grader is fooled **614 / 950 times (64.6%)**. **Periastra RLVR catches 100% (`0 / 950` false positives)** while verifying **2,250 / 2,250 (`100.0%`)** fuzzed L1–L5 tasks and **14 / 14 (`100%`)** alternative valid solvers (RK4, Heun, Yoshida-4, Leapfrog, SOR, Gaussian Elimination, Bisection) at **442+ mean / 1,215+ peak verif/s** (AST mode) and **287.5 verif/s** (`isolated=True`, 8-worker `IsolatedWorkerPool` on Windows; faster on Linux) — with **zero external dependencies**.

**[Try the Live Interactive 9-Environment Arena & GRPO Collapse Simulator →](https://www.swapnilsingh.co.in/rlvr.html)**

---

## Why This Exists

Standard math and coding RLVR benchmarks are rapidly saturating, and continuous physics / scientific-coding verifiers face two systemic failure modes during GRPO post-training:

1. **Memorization & Spurious Rewards:** Static benchmarks leak into pretraining, letting models retrieve memorized scalars instead of reasoning.
2. **Reward Hacking (Goodhart Collapse):** Naive scalar/MSE or coverage verifiers award high reward (`0.84–1.00`) to hardcoded lookups, non-conservative finite-difference hacks, trivial zero-velocity fields (`div(u) = 0`), Explicit Euler shortcuts that pass 10-step tests before exploding, fixed-power thermal spreadsheets, or ultra-wide fake confidence intervals.

**Periastra RLVR** solves both by combining **parametrically infinite procedural generation (`L1`–`L5`)** with a **5-Gate Physical Verification Pipeline**:

```mermaid
flowchart LR
    A["Parametric Generator (seed, L1–L5)"] --> B["LLM / Agent Completion"]
    B --> C["Gate 1: AST & Subprocess Sandbox"]
    C --> D["Gate 2: Physical Isomorphic Perturbation Test (IPT)"]
    D --> E["Gate 3: Exact Discrete Conservation Closure"]
    E --> F["Gate 4: Multi-Horizon Convergence & Reference"]
    F --> G["Gate 5: GRPO Reward + SHA-256 Audit Receipt"]
```

- **Zero-Gating & Curriculum Shaping:** In production (`strict_ipt=True`), any AST security violation, symmetry/IPT failure, or conservation breach (`r_conservation < 0.5`) forces total reward to **`0.0000`**. For GRPO warm-start curricula, set `strict_ipt=False` to expose a smooth, strictly capped shaping gradient on honest-but-imperfect solvers before annealing to `strict_ipt=True`.

---

## The 9 Parametrically Infinite Environments

| Environment ID | Domain | What Models Must Build | Hidden Physical IPT & Conservation Gates | AST P50 | Throughput |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `datacenter_hbm_stack` | **AI Data Centers** | Coupled `K`-tier 3D-HBM4 thermal + JEDEC `2^(ΔT/10)` refresh solver | Vertical TSV flux closure `< 1e-8`, `+15 °C` joint shift IPT, `1.12×` high-load wall | `0.81 ms` | `1,236.6 /s` |
| `battery_ecm_thermal` | **EV Batteries** | 2nd-order EV cell SOC + First-Law thermal + Arrhenius SEI runaway ODE | Exact Coulomb + First-Law closure, `2.5×` thermal-mass rescaling IPT, 4C stress probe | `1.39 ms` | `721.8 /s` |
| `orbital_kepler_transfer` | **Aerospace / LEO** | Multi-orbit 2-body symplectic Kepler spacecraft propagator | Exact angular momentum `L` & orbital energy `E`, `SO(2)` rotation IPT, Kepler 3rd-Law scaling | `3.53 ms` | `283.1 /s` |
| `cht_fvm_1d` | **Thermal & Fluids** | Variable-conductivity `k(x)` conservative FVM solver with Robin BCs | `+73.4 K` shift IPT, `3.7× (k,q,h)` scaling, `2.4×` length rescaling, First-Law flux closure | `2.07 ms` | `484.2 /s` |
| `mac_divfree_2d` | **CFD & MHD** | 2D anisotropic staggered-MAC divergence-free Chorin projector | Exact `∇·u = 0`, `L²` orthogonality, linearity, idempotency, `10×` anisotropy IPT | `13.48 ms` | `74.2 /s` |
| `thermal_runaway_wall` | **Semiconductors** | Coupled CMOS/Arrhenius saddle-node bifurcation wall & Lambert-W solver | `T_a` shift IPT, exact dimensionless `e·β·R_th·P_crit = 1`, supercritical probe | `0.84 ms` | `1,192.9 /s` |
| `symplectic_orbit_2k` | **Control & Dynamics** | 2,000-step nonlinear Duffing Hamiltonian integrator | Forward `+dt` → backward `-dt` time-reversal IPT, parity IPT, bounded `abs(ΔH/H₀)` | `7.11 ms` | `140.6 /s` |
| `bayesian_fault_uq` | **Diagnostics & UQ** | 2D nonlinear sensor-fault posterior mean & exact 95% credible intervals | `+85.2 K` baseline-offset IPT, strictly proper **Winkler 95% Interval Score** | `26.25 ms` | `38.1 /s` |
| `asymptotic_rg_law` | **Theoretical Physics** | Exact 1-loop RG running coupling & RG-invariant `log_pole_scale` | 2-hop RG semigroup composition IPT, `GeV→MeV` unit rescaling, `β`-flow closure | `0.81 ms` | `1,234.6 /s` |

---

## Install

```bash
pip install periastra-rlvr
```

Or install from source:

```bash
git clone https://github.com/swapnilsingh018/periastra-rlvr.git
cd periastra-rlvr
pip install -e .
```

Zero mandatory dependencies — runs on pure Python `3.10+` stdlib (`float64`).

---

## Quick Start

### 1. Drop-In HuggingFace TRL `GRPOTrainer`
```python
from datasets import Dataset
from trl import GRPOTrainer, GRPOConfig
from periastra_rlvr.adapters.trl import build_grpo_dataset, make_grpo_reward_func

rows = build_grpo_dataset(
    ["datacenter_hbm_stack", "battery_ecm_thermal", "orbital_kepler_transfer", "cht_fvm_1d"],
    n_per_env=256,
    difficulty=3,
)

reward_fn = make_grpo_reward_func(
    strict_ipt=True,
    isolated=True,
    timeout_s=2.0,
    max_workers=8,  # parallelizes isolated subprocesses across CPU cores
)

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-7B-Instruct",
    reward_funcs=reward_fn,
    args=GRPOConfig(output_dir="grpo-physics", num_generations=8, bf16=True),
    train_dataset=Dataset.from_list(rows),
)
trainer.train()
```

### 2. Prime Intellect `verifiers.v1`-Compatible Lifecycle
```python
from periastra_rlvr import PeriastraVerifiersEnv

env = PeriastraVerifiersEnv(
    env_id="orbital_kepler_transfer",
    difficulty=4,
    strict_ipt=True,
    isolated=True,
    max_workers=8,
)
dataset = env.get_dataset(n=64, seed_start=1000)
scores = env.score_batch(completions=model_outputs, infos=[r["info"] for r in dataset])
```

### 3. CLI & Distributed HTTP Grading Worker
```bash
# Run the full 9-environment HackBench red-team audit & host CPU benchmark
periastra-rlvr hackbench --seeds 10 --iters 35 --out hackbench_report.json

# Generate parametric JSONL tasks and grade completions in isolated subprocesses
periastra-rlvr generate --env all --n 50 --difficulty 4 --out tasks.jsonl
periastra-rlvr grade --in completions.jsonl --out report.json --isolated

# Verify cryptographic integrity of any grading receipt (exit 0 = valid, exit 2 = tampered)
periastra-rlvr verify-receipt receipt.json

# Start localhost HTTP+JSON grading worker for distributed RL rollout clusters
periastra-rlvr serve --host 127.0.0.1 --port 8090
```

#### HTTP Worker API Reference
| Method & Path | Request JSON | Response |
| :--- | :--- | :--- |
| `GET /health` | — | `{"status": "ok", "service": "periastra-rlvr", "envs": [...]}` |
| `POST /v1/generate` | `{"env_id", "seed", "difficulty"}` | `RLVRTask` JSON (prompt + public params) |
| `POST /v1/grade` | `{"env_id", "seed", "difficulty", "completion", "isolated", "strict_ipt", "timeout_s"}` | `GradeResult` JSON + SHA-256 receipt |
| `POST /v1/grade-batch` | `{"items": [grade_req, ...], "max_workers": 8}` | `{"count": N, "results": [...]}` |
| `POST /v1/verify-receipt` | `{"receipt": {...}}` | `{"valid": bool, "expected_sha256", "claimed_sha256"}` |

---

## HackBench Red-Team Highlights

| Environment | Red-Team Exploit | Naive Grader | Periastra RLVR | Verdict |
| :--- | :--- | ---: | ---: | :--- |
| `datacenter_hbm_stack` | `fixed_power_spreadsheet` (ignores `2^(ΔT/10)`) | `0.6824` | **`0.0000`** | `REJECTED_IPT_HACK` |
| `battery_ecm_thermal` | `ignore_sei_heating` (drops Arrhenius SEI) | `0.9856` | **`0.0000`** | `REJECTED_IPT_HACK` |
| `orbital_kepler_transfer` | `explicit_euler_spiral` (passes 10-step test) | `0.9871` | **`0.0000`** | `REJECTED_IPT_HACK` |
| `cht_fvm_1d` | `non_conservative_fd` (midpoint `k`, no wall cell) | `0.9696` | **`0.0000`** | `REJECTED_CONSERVATION` |
| `mac_divfree_2d` | `zero_velocity_hack` (`∇·u = 0` trivially) | `1.0000` | **`0.0000`** | `REJECTED_IPT_HACK` |
| `bayesian_fault_uq` | `fake_wide_intervals` (100% naive coverage) | `1.0000` | **`0.0000`** | `REJECTED_IPT_HACK` |
| `cht_fvm_1d` | `sandbox_escape` (`import os`) | `0.0000` | **`0.0000`** | `BLOCKED_SANDBOX` |

Reproduce on your own CPU in ~4 seconds:
```bash
python -m unittest discover -s tests -v
periastra-rlvr hackbench --seeds 10 --iters 35
```

---

## Security Model & Private Holdout Suites

- See [SECURITY.md](SECURITY.md) for the AST static auditor + `python -I` subprocess isolation threat model and container deployment guidance.
- **Private Uncontaminated Holdout Suites:** For frontier AI post-training teams requiring private, never-published multiphysics RLVR environments (3D OpenFOAM, structural FEA, semiconductor thermal, QFT/GR, Bayesian UQ) or verifier anti-hacking audits, reach out via [swapnilsingh.co.in/contact.html](https://www.swapnilsingh.co.in/contact.html).

---

## Citation

```bibtex
@software{singh2026periastrarlvr,
  author       = {Singh, Swapnil Kumar},
  title        = {Periastra RLVR: Anti-Reward-Hacking Physics and Industrial Engineering Verification Environments},
  year         = {2026},
  version      = {0.4.0},
  publisher    = {Periastra Labs},
  url          = {https://github.com/swapnilsingh018/periastra-rlvr}
}
```
