# Paper Alignment & Implementation Notes (`arXiv:2612.13474`)

This document maps the claims and experimental protocols in `arXiv:2612.13474` to the exact implementation in this repository, clarifies details abbreviated in the paper prose, and records errata for the frozen PDF.

## 1. Retention Tasks, CallHead Scope & Teacher Skill-Library Provenance (§IV-A, §III-B, §IV-C)

In §IV-A, the paper states that the 4 held-out retention tasks (`OpenCabinet`, `StackBowlsInSink`, `RestockBowls`, `PrepareCoffee`) are excluded from training. Because distinct components were built at different stages of the project, their exact data boundaries are:

- **Student VLA post-training (strictly Gold-8 target tasks, 0 retention tasks):** All student SFT datasets, co-training caches, and corrective trajectories used to train the student VLA in the main RoboCasa365 experiments cover only the 8 target tasks (`Gold-8`) on `split="pretrain"` seeds disjoint from evaluation. Student evaluation always runs standalone (teacher-off, CallHead-off).
- **CallHead failure monitor across rounds (3 bundled ensembles in [`callhead/`](../callhead/README.md)):**
  1. **Round 1 (`v18-grid-t95`, `callhead/weights/v18-grid-small/`):** Trained offline during initial 12-task simulator exploration across 12 target tasks (Gold-8 + the 4 retention tasks) plus 4 auxiliary tasks (`n_tasks=16`, `n_cells=52`). Consequently, its `cell_bias` weights contain non-zero entries for the 4 retention tasks. During Round 1 collection it was invoked only on the 8 target tasks and never used during student training or student evaluation.
  2. **Round 2 (`p4b-l2`, `callhead/p4b_eight/`):** Trained on the 8 target tasks (`Gold-8`: `cbl`, `tom`, `tos`, `csm`, `snack`, `heatmug`, `adjheat`, `ppdc`) only. Its released configuration (`n_tasks=8`, `n_cells=27`, `aux_tasks=[]`) contains no retention-task or auxiliary-task entries; the underlying offline training snapshot is not part of this release.
  3. **H2 Transfer (`b-task-v19`, `callhead/b_task/`):** Trained exclusively on the 4 H2 transfer tasks (`PickPlaceCounterToCabinet`, `CloseFridge`, `KettleBoiling`, `SteamInMicrowave`; `n_tasks=4`, `n_cells=19`).
  4. **Training code:** [`callhead/stagehead/train12.py`](../callhead/stagehead/train12.py) is included and supports `--exclude-tasks oc sbs restock prepcoffee od ppcd ppcm cserve` to train a snapshot12 monitor strictly on Gold-8 without retention or auxiliary tasks.
- **Teacher Skill-Library Provenance (`M_1` in H2 / Table IV):** The frozen initial teacher skill library `M_1` (20 promoted cross-task skills) used to warm-start the H2 transfer arms in Table IV was distilled from the early Round-1 12-task exploration phase (distinct from standalone student SFT training, which excluded the 4 retention tasks). In that Round-1 teacher snapshot, 5/20 skills originated on retention tasks (`PrepareCoffee`, `OpenCabinet`) and 4/20 additional skills recorded retention-task refinements, while having zero task overlap with the 4 H2 transfer tasks. Round-2 main collection likewise carried forward the inner-loop teacher library from Round 1 rather than starting from an empty skill library, while keeping student SFT data restricted to Gold-8. Because `M_1` reflects early 12-task teacher exploration rather than strictly Gold-8-only provenance, it is omitted from this public release bundle.

## 2. CallHead Simulator Features, Per-Task Monitors & H2 Unseen Boundary (§III-B, §IV-C)

Section §III-B summarizes the learned risk predictor as using visual tokens, proprioception, and recent action chunks, and refers to the physical checks as lightweight task-agnostic monitors. In the actual collection-time implementation:

- **Per-operating-point learned risk predictor inputs (`use_priv=true`):**

| Operating point | Visual features | Simulator feature vector (`n_priv`) | `target_dist` role |
| --- | --- | :---: | --- |
| `v18-grid-t95` (Round 1) | `[3, 16, 2048]` spatial grid | `50` (`25` stage/slot + `25` curated raw obs) | Used in step-level rules only (not in neural `priv`) |
| `p4b-l2` (Round 2, Gold-8) | `[3, 2048]` per-camera mean (averaged from grid) | `50` (`25` stage/slot + `25` curated raw obs) | Used in step-level rules only (not in neural `priv`) |
| `b-task-v19` (H2 transfer) | `[3, 16, 2048]` spatial grid | `69` (`50` base + `19` extended kinematics/progress slots) | Included directly in neural `priv` (`meas:target_dist`) |

  In all three bundles, `env_success` is excluded from the learned predictor's explicit feature vector (`deploy12/head.py`, `callhead_p4b/head.py`, `callhead_b_task/head.py`). It participates in collection-time episode/rule gating, while standalone student evaluation uses an independent 15-frame settled-success check.
- **Task-structured stage trackers and live rules:** Online stage tracking (`tasks12.py`, `primitives12.py`, `privileged12.py`) and step-level monitors (`rules_live.py`, `fastdrop_live.py`, `deploy12/config/default.json`, `sudden_four.py`, `adjustheat.py`) use per-task operation graphs, placement predicates, and per-task rule enablement/thresholds.
- **H2 "unseen transfer tasks" boundary:** The four H2 transfer tasks (`PickPlaceCounterToCabinet`, `CloseFridge`, `KettleBoiling`, `SteamInMicrowave`) are unseen with respect to student VLA post-training and the teacher skill library `M_1`. All four compared H2 teacher-evolution arms use the same frozen `b-task-v19` monitor and takeover-policy configuration; initial environment seeds are paired, while realized teacher-invocation subsets vary slightly across live rollouts (`99 / 97 / 95 / 96` invoked episodes).
- **Test-time boundary:** None of these simulator features, stage trackers, or rules are present during student inference or evaluation.

## 3. Selective Supervision & Controller Switch Loss Masking (§III-E)

Two implementation details in [`src/autorescue/sft/sanitizer.py`](../src/autorescue/sft/sanitizer.py) and [`examples/hooks/selective_supervision.py`](../examples/hooks/selective_supervision.py) differ from the concise wording in §III-E:

1. **Controller switch chunk masking:** §III-E states that loss masks truncate action chunks at controller switches. In all paper experiments, [`sanitizer.py`](../src/autorescue/sft/sanitizer.py) instead protects a ±1-step neighborhood around each handover boundary (`truncate_at_controller_switches=False`) so action chunks can learn smooth cross-handover transitions, while truncating abrupt 6D arm reversals *away* from handover boundaries (`raw > 1.5`, `norm > 3.5`). To allow direct ablation of strict switch truncation as written in §III-E, [`SFTConfig.truncate_at_controller_switches`](../src/autorescue/sft/config.py) and the CLI flag `--truncate-at-controller-switches` are provided.
2. **Starting-frame weighting & intermediate handback transitions:** [`examples/hooks/selective_supervision.py`](../examples/hooks/selective_supervision.py) assigns sampling weights to **chunk starting frames** (0% on the pre-failure student prefix and pre-call drift windows `[t_call - 48, t_call)`, 85% across teacher spans, and 15% across the final student continuation plus short transition windows `min(start + 32, end - 48)` after intermediate handbacks). Because each sampled starting frame supervises an `H=50`-step horizon chunk, actions occurring after a sampled frame inside its horizon remain supervised unless masked by the sanitizer's action-discontinuity or switch-truncation mask.

## 4. Null-Space Projection (NSP) & Agentic Fine-Tuning (§III-E, Table 2b)

- **Null-Space Projection (Table 2b, `40.50 / 39.00`):** Implemented in [`src/autorescue/sft/nsp.py`](../src/autorescue/sft/nsp.py) and exposed via `scripts/run_autodagger_sft.py nsp-proj`. It computes per-batch prior Flow-Matching gradients at `G0` on held-out `pretrain` anchor trajectories, extracts top-`k` left/right prior-sensitive subspaces via Gram eigendecomposition, projects Action Expert updates `Delta_W` onto their orthogonal complement `(I - U_k U_k^T) Delta_W (I - V_k V_k^T)`, and applies LoRA `lora_b` scaling (`--variants NSP_r16_g70_L75:16:0.70:0.75`).
- **Agentic Fine-Tuning (§III-E):** Iterative hypothesis diagnosis and hyperparameter/hook exploration was performed offline during research development. This public release ships the resulting verified post-training recipe, selective supervision and modality-specific WiSE-FT hooks, and the standalone training/merging pipeline (`scripts/run_autodagger_sft.py`), rather than an autonomous outer fine-tuning orchestrator.

## 5. Multi-Round Recipe, Success Criteria & Experimental Errata (Tables I–V)

- **Round 1 vs. Round 2 Data Budget:** Each DAgger round collects **30 replay-verified recoveries per target task** across the 8 target tasks (`240` trajectories in Round 1; `480` cumulative trajectories across Round 1 + Round 2). Training always restarts from `G0` (`pi05_pretrain_human300/multitask_learning/75000`) on the cumulative cache (`--cache-index r1/index.json r2/index.json`).
- **Success Criteria by Pipeline:** Different stages of the codebase use distinct simulator success acceptance checks:

| Pipeline stage | Implementation | Success criterion |
| --- | --- | --- |
| Teacher-off student evaluation | [`src/autorescue/sft/rollout_eval.py`](../src/autorescue/sft/rollout_eval.py) | `SETTLED_SUCCESS_STEPS = 15` consecutive verified frames (hardened in this release to align with RoboCasa365 settled success); `any_step_success` is logged separately |
| Live collection student self-success | [`src/autorescue/nodes/call_head.py`](../src/autorescue/nodes/call_head.py) | `15` consecutive verified frames before terminating as student self-success |
| Harness teacher recovery & handback | [`src/autorescue/nodes/rescue_node.py`](../src/autorescue/nodes/rescue_node.py), [`src/autorescue/core/sim_io.py`](../src/autorescue/core/sim_io.py) | Settled post-handback verification hold (up to 8 settled frames) plus mandatory deterministic step-by-step Strict Replay certificate |
| Co-training cache collection | [`src/autorescue/sft/cache_builder.py`](../src/autorescue/sft/cache_builder.py) | Early stop on first verified step followed by terminal `verify()` check |

- **H2 Cross-Task Transfer (Table IV / Teacher Efficiency) Exact Denominators:** Each arm runs `4 tasks x 30 paired seeds = 120` episodes (`480` total, `0` errors). Because `Corr. SR` is defined over episodes where the student failed and invoked the teacher (excluding episodes where `G0` self-succeeded without invoking the teacher), the exact verified/invoked counts across the four arms are:
  - Static Teacher (No Reuse): `75 / 99 = 75.8%` (`21` student self-successes)
  - Warm-Start Frozen (`M_1`): `74 / 97 = 76.3%` (`23` student self-successes)
  - Cold-Start Continual (from 0): `75 / 95 = 78.9%` (`25` student self-successes)
  - Warm-Start Continual (Ours): `76 / 96 = 79.2%` (`24` student self-successes)
  - Across the four independent live-rollout arms, `99`, `97`, `95`, and `96` episodes invoked the teacher respectively (the remaining `21`, `23`, `25`, and `24` episodes were student self-successes), yielding the exact verified/invoked ratios reported in Table IV.
- **Effective Token Accounting & API Pricing:** Worker ([`src/autorescue/nodes/base.py`](../src/autorescue/nodes/base.py)) and coach ([`src/autorescue/outer/wave_coach.py`](../src/autorescue/outer/wave_coach.py)) budget trackers both use `uncached_in + 0.1 * cached_in + 3.0 * out`. Paper USD cost tables bill the exact raw `uncached_input_tokens`, `cached_input_tokens`, and `output_tokens` at official `gpt-6.1-sol` (≤272k) API rates (`$2.00 / $0.10 / $10.00` per 1M tokens).
- **Real-World Table Erratum (Table V):** For `Real: Co-train (w/o DAgger)` on `Drawer Manipulation`, `Place` is `0.0%` (`0` completions), so the subsequent conditional stage `Close | Place` has zero denominator and should be read as `N/A` rather than `0.0%`.

## 6. Repository Scope

This repository implements the RoboCasa365 simulation collection, CallHead monitors, selective SFT, NSP, modality-specific WiSE-FT, and teacher-off evaluation pipeline. It does **not** include:
- Baseline re-implementations (`Pure RFT`, `ASPIRE Full-Takeover`)
- Offline CallHead rollout-labeling / snapshot-generation pipelines or the Round-1 12-task `M_1` skill snapshot
- Real-world hardware controllers or `Real2Worlds2Real` digital-twin pipelines (this repository is a simulation-only research release)
