# EA-GiGPO: Entropy- & State-Aware GiGPO with Active Rollout for Multi-Turn Agentic RL

[![Base Framework](https://img.shields.io/badge/Built%20on-verl--agent%20%2F%20GiGPO-blue)](https://github.com/langfengQ/verl-agent)
[![Model](https://img.shields.io/badge/Backbone-Qwen2.5--1.5B--Instruct-emerald)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![Benchmark](https://img.shields.io/badge/Env-ALFWorld%20(ID%20%26%20OOD)-orange)](https://github.com/alfworld/alfworld)
[![Unit Tests](https://img.shields.io/badge/Tests-5%2F5%20Passing-brightgreen)](tests/test_ea_gigpo.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**EA-GiGPO** (*Entropy- & State-Aware Group-in-Group Policy Optimization*) is a principled algorithmic and systems extension of [GiGPO (`verl-agent`)](https://github.com/langfengQ/verl-agent) addressing three empirically diagnosed bottlenecks in multi-turn LLM agent RL:

1. **Step-Level State Aliasing & Small-Group Advantage Spikes** — Raw-observation hashing merges semantically distinct sub-goal states (e.g., visiting the same receptacle *before* vs. *after* picking up or heating an object), while small step groups ($n_g \in \{2, 3\}$) with near-zero within-group variance trigger extreme advantage spikes (observed up to **`-26.15`** in baseline GiGPO).
2. **Uniform Credit Assignment & Premature CoT Collapse** — Vanilla GiGPO weights all steps equally and clips symmetrically (`clip=0.20`), causing token entropy to stagnate (`0.76`) and chain-of-thought (CoT) reasoning length to shrink (`95 → 75` tokens/turn), hurting unseen-room (OOD) generalization.
3. **Wasted Rollout Compute & Unpenalized Stuck Loops** — Synchronous multi-turn vLLM generation keeps forwarding already-terminated trajectories and lets agents loop repetitively for up to 30 turns.

All experiments were run end-to-end on **`2× RTX 4090 (48 GB/GPU)`** (CUDA 12.8, PyTorch 2.8, vLLM 0.11, FlashAttention-2, FSDP + Ray) using `Qwen2.5-1.5B-Instruct` on `ALFWorld` under strictly controlled hyperparameters (`train_batch_size=8`, `group_size=8`, `max_steps=30`, `lr=1e-6`, `seed=0`, 60 RL updates + official 128-game ID & OOD evaluations). Complete raw training and evaluation logs are included in [`results/logs/`](results/logs/).

---

## Key Headline Results (Official 128-Game ALFWorld Eval @ Step 60)

| Metric (128 games per split) | Baseline GiGPO (`exp2`) | **EA-GiGPO (`exp3`, Ours)** | Delta |
|---|---:|---:|---:|
| **ID (`valid_seen`) Success Rate** | `24.2%` | **`25.0%`** | `+0.8%` |
| **ID (`valid_seen`) Mean Score** | `1.329` | **`1.462`** | **`+10.0%`** |
| **OOD (`valid_unseen`) Success Rate** | `16.4%` | **`21.9%`** | **`+5.5%` abs (`+33.5%` rel)** |
| **OOD (`valid_unseen`) Mean Score** | `0.714` | **`1.156`** | **`+61.9%`** |
| **ID → OOD Generalization Drop** | `-7.8%` | **`-3.1%`** | **`-60.3%` smaller drop** |
| **Peak Step-Advantage Spike (`\|A\|max`)** | `26.151` (min `-26.151`) | **`5.000`** (min `-5.000`) | **`-80.9%`** |
| **Actor Gradient Norm (60-step mean)** | `1.895` (max `4.272`) | **`1.140`** (max `1.831`) | **`-39.8%`** |
| **Step-Group Avg Size (`n_g`, De-Aliasing)** | `6.132` | **`3.357`** | **`-45.3%` finer states** |
| **Mean CoT Length (`response_length`)** | `80.5` tok (last-10: `74.9`) | **`106.1` tok** (last-10: `111.1`) | **`+31.7%` (`+48.2%` late)** |
| **Active-Only vLLM Step Call Savings** | `0.0%` | **`10.5%` mean (peak `32.8%`)** | Lossless inference savings |
| **Stuck-Loop Early-Stop Ratio** | N/A | **`65.6%` (Step 1) → `~9%` (Late)** | Loops learned away |

### Per-Task OOD (`valid_unseen`, 128 games) Breakdown

| ALFWorld Sub-Task (OOD) | Baseline GiGPO | **EA-GiGPO (Ours)** | Relative Change |
|---|---:|---:|---:|
| `pick_heat_then_place_in_recep` (multi-stage) | `7.1%` | **`19.2%`** | **`+12.1%` (2.70×)** |
| `look_at_obj_in_light` (multi-stage) | `13.6%` | **`26.5%`** | **`+12.9%` (1.95×)** |
| `pick_clean_then_place_in_recep` (multi-stage) | `17.6%` | **`23.5%`** | **`+5.9%` (+33.5%)** |
| `pick_cool_then_place_in_recep` (multi-stage) | `4.2%` | **`7.1%`** | **`+2.9%` (+69.0%)** |
| `pick_and_place` (single-stage) | **`51.4%`** | `44.3%` | `-7.1%` |
| `pick_two_obj_and_place` (2-object long horizon) | `0.0%` | `0.0%` | `0.0%` (both unsolved @ 60 steps) |

> **Core takeaway:** EA-GiGPO's gains concentrate overwhelmingly on **multi-stage compositional OOD tasks** (`Heat & Place` **2.70×**, `Look in Light` **1.95×**, `Clean & Place` **+33.5%**, `Cool & Place` **+69.0%**), where sub-goal state de-aliasing (M1) and sustained CoT exploration (M2) directly prevent premature shortcut overfitting.

---

## Method Overview: Three Orthogonal Modules

All modifications live cleanly across **9 patched files** (`+364 / -101` lines, see full unified diff in [`patches/ea_gigpo_verl_agent.patch`](patches/ea_gigpo_verl_agent.patch)) with full backward compatibility via Hydra YAML flags (`algorithm.gigpo.*` and `env.rollout.*`).

### Module 1: Progress-Anchor State De-Aliasing & Bayesian Shrinkage
- **Progress-Aware State Key** ([`env_manager.py`](patches/patched_verl_agent/agent_system/environments/env_manager.py)): Augments the raw observation hash with a lightweight, domain-agnostic symbolic sub-goal signature tracking `holding` object class (instance IDs normalized, e.g., `apple 2 → apple`) and completed transformations (`heat`, `cool`, `clean`, `slice`, `lit`).
- **Empirical-Bayes Small-Group Shrinkage + Variance Floor** ([`core_gigpo.py`](patches/patched_verl_agent/gigpo/core_gigpo.py)): Replaces unstable raw within-group z-scores with:
  $$w_g = \frac{n_g - 1}{n_g - 1 + \tau} \quad (\tau = 3.0), \qquad \hat{A}^{\text{step}}_{i,t} = \operatorname{clip}\!\left(w_g \cdot \frac{R^{\text{step}}_{i,t} - \mu_g}{\max(\sigma_g, \sigma_{\min})},\ -c,\ +c\right)$$
  with $\sigma_{\min} = 0.25$ and symmetric bound $c = 5.0$. Singleton groups ($n_g = 1$) smoothly shrink to $w_g = 0$ instead of injecting variance noise.

### Module 2: Trajectory-Relative Mean-Preserving Entropy Gate + Clip-Higher
- **Zero-Overhead Token Entropy Reuse** ([`ray_trainer.py`](patches/patched_verl_agent/verl/trainer/ppo/ray_trainer.py)): Captures per-step mean token entropy immediately before `old_log_prob` pops `entropys` — requiring **zero extra GPU forward passes**.
- **Mean-Preserving Gating** ([`core_gigpo.py`](patches/patched_verl_agent/gigpo/core_gigpo.py)): Within each trajectory $i$, computes relative step uncertainty $z_{i,t} = (H_{i,t} - \bar{H}_i) / (\text{std}(H_i) + \epsilon)$, clamps raw gates $\tilde{g}_{i,t} = \operatorname{clip}(1 + \alpha z_{i,t},\ 0.5,\ 2.0)$ ($\alpha = 0.5$), and re-normalizes $g_{i,t} = \tilde{g}_{i,t} / \operatorname{mean}_t(\tilde{g}_{i,t})$ so $\mathbb{E}_t[g_{i,t}] \equiv 1.0$.
- **Asymmetric Clip-Higher (DAPO-style)**: Sets `clip_ratio_low=0.20`, `clip_ratio_high=0.28` to preserve low-probability exploratory actions.

### Module 3: Active-Only Dynamic Sub-Batching & Train-Only Stuck-Loop Early Stopping
- **Active-Only vLLM Rollout (`active_only=True`)** ([`rollout_loop.py`](patches/patched_verl_agent/agent_system/multi_turn_rollout/rollout_loop.py)): Filters `DataProto` to unfinished environments before every vLLM generation step and scatters outputs back into the full batch — mathematically lossless for both training and evaluation.
- **Train-Only Stuck-Loop Early Stop (`stuck_patience=4`, `stuck_penalty=0.2`)**: Detects 4 consecutive identical `(observation, action)` pairs or no-op observations, terminates the stuck trajectory early with a mild penalty, and is **strictly gated by `is_train=True`** so validation/test evaluation remains 100% unmodified.

---

## Visual Analysis (2× Retina Plots from Full 60-Step Logs)

### 1. Learning Curves & Sample Efficiency
![Learning Curves](assets/figures/fig1_learning_curves.png)
- By **Step 30**, EA-GiGPO reaches **`21.9%`** held-out validation SR (vs. Baseline `6.2%`, **3.5×** faster initial ramp-up) and finishes Step 60 at **`1.329`** held-out val score vs. Baseline `0.876` (**`+51.7%`**).

### 2. Training Dynamics, Stability & Noise Spike Elimination
![Training Dynamics](assets/figures/fig2_training_dynamics.png)
- **M1 Proof**: Baseline GiGPO exhibits recurrent negative advantage spikes down to **`-26.15`**, inflating actor gradient norm (`1.895` mean, `4.272` peak). EA-GiGPO smoothly bounds step advantages within `[-5.0, +5.0]` and cuts mean actor gradient norm by **`39.8%`** (`1.140`, max `1.831`) at **identical KL divergence** (`0.069` vs. `0.069` over steps 51–60).
- **M2 Observation**: Policy entropy stays healthy (`0.976` mean vs. Baseline `0.760`), preventing premature greedy collapse. *(Limitation & next step: entropy reaches `1.25` by Step 60; for >100-step runs, cosine decay of `entropy_gate_alpha` and `clip_ratio_high` is recommended.)*

### 3. Agent Behavior Evolution (CoT Depth & Loop Elimination)
![Agent Behavior](assets/figures/fig3_agent_behavior.png)
- **CoT Reasoning**: Baseline shrinks response length from `95 → 74.9` tokens/turn (late-stage shortcutting), whereas EA-GiGPO sustains rich reasoning (`106.1` mean, `111.1` late-stage, **`+48.2%`** deeper late-stage `<think>`).
- **Loop Elimination**: Stuck-loop early-stop frequency drops organically from **`65.6%`** (Step 1) to **`~9%`** (Steps 25–60) while maintaining `98.8%` valid actions.

### 4. Mechanism Diagnostics (State De-Aliasing & Active-Only Savings)
![Mechanism Diagnostics](assets/figures/fig4_mechanism_efficiency.png)
- **Direct De-Aliasing Proof**: Adding the Progress Anchor splits aliased raw-observation buckets from average group size **`6.13 → 3.36`** (`-45.3%`).
- **Active-Only Compute Cushion**: Saves **`10.5%`** mean (up to **`32.8%`** peak) of vLLM forward calls. Consequently, generating **`+31.7%`** more CoT tokens per turn costs only **`+11.4%`** rollout wall-clock time (`162.6s` vs. `146.0s`) and **`+5.8%`** total step time (`325.3s` vs. `307.5s`), while actor update time stays identical (`100.5s` vs. `101.5s`).

### 5. Official 128-Game ID vs. OOD Generalization Breakdown
![ID vs OOD Breakdown](assets/figures/fig5_id_ood_breakdown.png)

---

## Qualitative Case Studies (Verbatim Step-60 Eval Logs)

### Case A — Grounded Sub-Goal Reasoning vs. Inventory Hallucination (`examine the pillow with the desklamp`)
- **Baseline GiGPO (`exp2`, Step 4, score `0.0`)** — Repeated `examine desk 1` twice, then hallucinated desk contents as its own inventory and issued an invalid action:
  > `<think>` *The current situation is that you are at desk 1 and you have already examined it. You have a list of items that you have already taken: bowl 1, cellphone 1, keychain 2, mug 1, mug 2, and pencil 1. You have not taken the desklamp 1 yet.* `</think>`
  > `<action>take desklamp 1 from desk 1</action>` *(Illegal in ALFWorld; lamp cannot be picked up.)*
- **EA-GiGPO (`exp3`, Step 2)** — Checked `inventory` first, stayed grounded in empty state, decomposed prerequisite sub-goals, and navigated directly to the pillow spawn location:
  > `<think>` *We have already taken the first step of inventory, which has revealed that we do not have any items in our inventory. Since we need to examine the pillow with the desklamp, we must first find and pick up the pillow and the desklamp.* `</think>`
  > `<action>go to bed 1</action>` *(Matches quantitative jump on `look_at_obj_in_light`: `39.3% → 46.4%` ID, `13.6% → 26.5%` OOD.)*

### Case B — Honest Failure Analysis (`find two peppershaker and put them in drawer`, OOD)
- Both models scored **`0.0%`** OOD on `pick_two_obj_and_place` at 60 steps. Baseline hallucinated *"has already taken the first peppershaker from cabinet 1"* on turn 3, whereas EA-GiGPO accurately tracked *"already taken 14 steps and have not yet found the peppershakers"* yet still drifted to `go to drawer 3` instead of inspecting `peppershaker 2`. Solving 2-object long-horizon tasks likely requires >120 RL steps or explicit structured working-memory tags.

---

## Systems Engineering & Infrastructure Highlights

- **Zero-Regression Verification**: Standalone 5-module unit test suite ([`tests/test_ea_gigpo.py`](tests/test_ea_gigpo.py)) covering small-group shrinkage weights, exact mean-preserving entropy gate (`mean == 1.0`), progress-anchor de-aliasing, and train-only stuck early-stop gating (**5/5 PASS**).
- **High-Core Docker `pids.max` Crash Fix**: Diagnosed `RuntimeError: can't start new thread` on a 112-vCPU host with container `pids.max=6656` caused by 96 Ray `AlfworldWorker` processes each spawning OpenBLAS/OMP/Rayon thread pools. Solved cleanly by pinning BLAS/OMP/Rayon/Arrow/gRPC threads to `1`–`4` + `ray_init.num_cpus=16`, stabilizing live PIDs at `4,668 / 6,656`.
- **Batched 128-Game Eval (`VAL_WORKERS=64`)**: Decoupled eval concurrency from dataset size so 128-game ID/OOD sweeps run in 2 batches of 64 workers within `~43.9 GB / 48 GB` peak VRAM per RTX 4090.
- **Automated Cost-Guard Daemon ([`scripts/vast_guard.sh`](scripts/vast_guard.sh))**: Background watchdog monitors training queue liveness, triggers plotting on exit, and stops the cloud instance via API to prevent idle billing.

---

## Repository Structure & Quickstart

```text
EA-GiGPO/
├── README.md
├── LICENSE
├── assets/figures/          # 5 publication-grade 2x Retina PNG figures
├── patches/
│   ├── ea_gigpo_verl_agent.patch  # Full unified git diff (+364 / -101 lines) vs verl-agent
│   ├── apply_patch.sh             # Idempotent patch applier
│   └── patched_verl_agent/        # All 9 modified source files
├── tests/
│   └── test_ea_gigpo.py           # 5-module algorithmic & behavioral unit tests
├── scripts/
│   ├── vast_setup.sh              # CUDA 12.8 + PyTorch 2.8 + vLLM 0.11 + FlashAttn2 + ALFWorld setup
│   ├── run_experiments_cuda.sh    # Launcher for exp1 (GRPO), exp2 (GiGPO), exp3 (EA-GiGPO), exp4/5
│   ├── eval_id_ood_cuda.sh        # Official 128-game ID/OOD evaluator & Active-Only benchmark
│   ├── vast_queue.sh              # Multi-experiment queue with checkpoint cleanup
│   ├── vast_guard.sh              # Cloud watchdog daemon
│   ├── render_charts_part1.py     # Pure-Python SVG generator (Figs 1–2)
│   └── render_charts_part2.py     # Pure-Python SVG + 2x Retina PNG renderer (Figs 3–5)
└── results/
    ├── eval_timings.txt           # Wall-clock benchmark timings
    └── logs/                      # Complete 60-step train + 128-game ID/OOD evaluation logs
```

### Quickstart & Reproduction (CUDA 12.x, 2×48GB or 4×24GB GPUs)
```bash
# 1. Clone upstream verl-agent and apply EA-GiGPO patch
git clone https://github.com/langfengQ/verl-agent.git
bash patches/apply_patch.sh ./verl-agent

# 2. (Optional) Full cloud provisioning (CUDA 12.8, vLLM 0.11, Qwen2.5-1.5B, ALFWorld)
bash scripts/vast_setup.sh

# 3. Train Baseline GiGPO (exp2) and EA-GiGPO (exp3) for 60 steps (resume-safe)
N_GPUS=2 TOTAL_STEPS=60 SAVE_FREQ=10 bash scripts/run_experiments_cuda.sh exp2
N_GPUS=2 TOTAL_STEPS=60 SAVE_FREQ=10 bash scripts/run_experiments_cuda.sh exp3

# 4. Run official 128-game ID (valid_seen) & OOD (valid_unseen) evaluations
N_GPUS=2 bash scripts/eval_id_ood_cuda.sh exp2 60 eval_in_distribution True
N_GPUS=2 bash scripts/eval_id_ood_cuda.sh exp2 60 eval_out_of_distribution True
N_GPUS=2 bash scripts/eval_id_ood_cuda.sh exp3 60 eval_in_distribution True
N_GPUS=2 bash scripts/eval_id_ood_cuda.sh exp3 60 eval_out_of_distribution True

# 5. Re-generate all 5 figures directly from results/logs/
python3 scripts/render_charts_part2.py
```

## Acknowledgments
Built on top of [`verl-agent`](https://github.com/langfengQ/verl-agent) (GiGPO), [`verl`](https://github.com/volcengine/verl), [`vLLM`](https://github.com/vllm-project/vllm), and [`ALFWorld`](https://github.com/alfworld/alfworld).
