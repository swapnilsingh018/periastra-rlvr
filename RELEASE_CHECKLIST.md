# Release & Popularity Launch Checklist — `periastra-rlvr` v0.2.0

## 1. Publish Standalone GitHub Repo (2 Minutes)
1. Go to https://github.com/new and create a **public** repository named **`periastra-rlvr`** (leave README/license unchecked — they are already committed locally!).
2. Set repository description:
   > `Anti-reward-hacking Physics & Industrial Engineering RLVR verifiers for TRL GRPO & Prime Intellect (0/190 hack rate, zero deps)`
3. Add GitHub Topics: `rlvr`, `grpo`, `trl`, `physics-ai`, `reward-hacking`, `scientific-computing`, `ai-evals`, `verifiers`.
4. Push from PowerShell:
   ```powershell
   git -C "c:\Users\swapn\OneDrive\Documents\Research Projects\ECTP\Vaccum energy PII\periastra-rlvr" remote add origin https://github.com/swapnilsingh018/periastra-rlvr.git
   git -C "c:\Users\swapn\OneDrive\Documents\Research Projects\ECTP\Vaccum energy PII\periastra-rlvr" push -u origin main
   ```

## 2. Publish to PyPI Automatically via Trusted Publishing (3 Minutes, Zero Tokens)
1. Sign in at https://pypi.org/manage/account/publishing/ → **Add a new pending publisher**:
   - **PyPI Project Name:** `periastra-rlvr`
   - **Owner:** `swapnilsingh018`
   - **Repository name:** `periastra-rlvr`
   - **Workflow name:** `release.yml`
   - **Environment name:** `pypi`
2. On GitHub (`github.com/swapnilsingh018/periastra-rlvr/releases/new`), create Release **`v0.2.0`** targeting `main` and click **Publish release**.
3. GitHub Actions automatically runs tests, builds `dist/*.whl` & `dist/*.tar.gz`, runs `twine check`, and publishes live to `https://pypi.org/project/periastra-rlvr/`!
   *(Alternatively, upload the locally pre-built `dist/*` immediately with `pip install twine && twine upload dist/*`.)*

## 3. Make It Popular — Ready-to-Post Launch Copy

### A. Hacker News (`Show HN` — Best posted Tue–Thu 14:00–16:00 CET)
- **Title:** `Show HN: Periastra RLVR – Anti-reward-hacking Physics verifiers for TRL GRPO (0/190 hacks)`
- **URL:** `https://github.com/swapnilsingh018/periastra-rlvr`
- **First Comment:**
  > Hi HN! I built `periastra-rlvr` (Apache-2.0, zero external dependencies) after watching reasoning models repeatedly game continuous physics & engineering RLVR verifiers.
  >
  > Standard scalar/MSE or coverage verifiers award `0.85–1.00` reward to hardcoded lookups, trivial zero-velocity fields (`div(u)=0`), Explicit Euler shortcuts that pass 10-step tests before spiraling out of orbit, fixed-power 3D-HBM4 spreadsheets, or ultra-wide fake 95% confidence intervals.
  >
  > `periastra-rlvr` ships 9 parametrically infinite industrial & physics environments (3D-HBM4 thermal-refresh stacks, EV 4C SEI runaway, LEO Kepler orbits, CHT FVM, anisotropic MAC MHD, Bayesian UQ, 1-loop RG) guarded by a 5-Gate Physical Isomorphic Perturbation Testing (IPT) + conservation + AST/subprocess sandbox pipeline.
  >
  > Across 190 red-team exploits on HackBench, a naive grader is fooled 114/190 times (60.0%); Periastra RLVR scores 0/190 false positives while verifying 90/90 honest solvers at ~450–1,236 verifications/sec on a single CPU thread.
  >
  > Live interactive browser demo (all 9 solvers run live in Float64 + GRPO Goodhart-collapse simulator): https://www.swapnilsingh.co.in/rlvr.html
  > Would love brutal feedback from anyone running GRPO/RLVR post-training!

### B. LinkedIn & X / Twitter (Attach a 20-sec screen recording of `rlvr.html` Kepler Orbit + GRPO Collapse)
> Reasoning models trained with RLVR love to cheat physics verifiers.
>
> Give an LLM a naive 10-step orbital or thermal test and it learns Explicit Euler (`0.987` naive reward → satellite spirals out of orbit), zero-velocity fields (`1.00` naive div=0), or fixed-power 3D-HBM spreadsheets that miss thermal runaway.
>
> Today I'm open-sourcing **Periastra RLVR** (Apache-2.0, zero dependencies, drop-in for HuggingFace TRL `GRPOTrainer` & Prime Intellect `verifiers`):
> - 9 parametrically infinite industrial & physics environments (3D-HBM4, EV 4C battery, LEO Kepler, CHT FVM, MAC MHD, Bayesian UQ, 1-loop RG)
> - 5-Gate Physical Isomorphic Perturbation Testing (IPT) + discrete conservation + isolated AST sandbox + SHA-256 receipts
> - HackBench result: Naive grader fooled **114 / 190 (60.0%)** → Periastra RLVR **0 / 190 (0.0%)** at **450–1,236 verif/s** on CPU
>
> Live 9-env Float64 demo: https://www.swapnilsingh.co.in/rlvr.html
> GitHub: https://github.com/swapnilsingh018/periastra-rlvr
>
> #RLVR #GRPO #PhysicsAI #SciML #MachineLearning #OpenSource

### C. High-Signal Communities to Share In (Same Day)
1. **r/LocalLLaMA** & **r/MachineLearning** (`[P] Periastra RLVR: 9 anti-reward-hacking Physics & Engineering environments for TRL GRPO — 0/190 hack rate`)
2. **Prime Intellect Discord / Environments Hub** (share `PeriastraVerifiersEnv` compatibility)
3. **HuggingFace TRL GitHub Discussions** (share under GRPO reward functions / scientific reasoning)
