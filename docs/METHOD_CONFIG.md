# CoEvoDAgger on RoboCasa365

## Tasks and splits

The student starts from [the Human300 checkpoint](../README.md) (`G0`). It predicts a chunk of 50 actions at 20 Hz. A 12-channel action contains the end-effector delta (0–5), gripper (6), base velocity (7–9), padded torso (10) and arm/base switch (11). OpenPI pads each action to 32 channels.

| Task group | RoboCasa365 tasks |
| --- | --- |
| Recovery and co-training | `PickPlaceDrawerToCounter`, `TurnOnMicrowave`, `CoffeeSetupMug`, `TurnOffStove`, `CloseBlenderLid`, `HeatMug`, `SnackSorting`, `AdjustHeat` |
| Retention evaluation | `OpenCabinet`, `StackBowlsInSink`, `RestockBowls`, `PrepareCoffee` |

The [split checks](../src/autorescue/sft/config.py) distinguish the environment split from its seed range.

| Use | Environment split | Seeds |
| --- | --- | --- |
| Training | `pretrain` | 0–29, 100–199 or ≥250 |
| Validation and checkpoint selection | `pretrain` | 30–79 |
| Held-out ID | `pretrain` | 200–249 |
| Held-out OOD | `target` | 0–49 |

Both held-out evaluations require `--allow-hidden-final`. The [walkthrough](../README.md) tries seeds 0–29 for co-training and reserves 100–119 for monitoring anchor loss. Keep those anchor seeds out of both recovery and co-training when expanding the training pool.

## Collection

| Flag | Default | Role |
| :--- | :--- | :--- |
| `--target-clean` | `10` | Target number of verified recoveries per task in one run |
| `--max-trials` | `16` | Maximum number of trials that start the teacher |
| `--candidate-seeds` | `0..29` | Comma-separated list of distinct training seeds |
| `--teacher-model` | `gpt-6.1-sol` | Teacher LLM identifier (API key via `OPENAI_API_KEY`) |
| `--call-head-mode` | `callhead12` | Failure monitor using a bundled `callhead/` ensemble (or `sentinel` for non-privileged fallback) |
| `--callhead12-op` | `v18-grid-t95` | Operating point (not switched automatically across rounds): `v18-grid-t95` (Round 1 12-task bundle), `p4b-l2` (Round 2 strict Gold-8 bundle — pass explicitly), or `b-task-v19` (H2 4 transfer tasks — pass explicitly) |
| `--skill-hub-dir` | `""` | Optional shared SkillHub directory (initialize with `scripts/consolidate_skills.py init`; see [Paper Alignment Notes](PAPER_ALIGNMENT.md) for H2 `M_1` provenance) |
| `--specialist-coach` | Enabled | Enables contrastive skill and rule library updates (`--no-specialist-coach` / `--disable-wave-coach` to disable) |
| `--recall-handoff-ctx-fraction` | `0.55` | Context handoff threshold for multi-call long-horizon episodes |

The paper uses **30 verified recoveries per target task per round**. That gives 240 recoveries after one round and 480 cumulatively after two. To collect them, create one run directory per task and set `--target-clean 30`. Allow for unsuccessful trials by expanding both the budget and candidate pool, for example with `--max-trials 80 --candidate-seeds "$(seq -s, 120 199)"`. Check the verified count for each task.

Pass the eight task banks to `build-cache --bank-dirs`. In subsequent rounds, collect with the previous merged student and pass the cumulative cache indices to `train --cache-index`. Start each training run from `G0`.

The [CallHead ensembles](../callhead/README.md) cover Round 1 (`v18-grid-t95`), strict Gold-8 Round 2 (`p4b-l2`, zero retention tasks), and the four H2 transfer tasks (`b-task-v19`: `CloseFridge`, `PickPlaceCounterToCabinet`, `KettleBoiling`, `SteamInMicrowave`). Round 2 does **not** switch CallHead ensembles automatically — pass `--callhead12-op p4b-l2` explicitly for Round 2 collection, and `--callhead12-op b-task-v19` for H2 transfer collection. Use `--call-head-mode sentinel` for tasks outside these sets.

## Student supervision

[Selective supervision](../examples/hooks/selective_supervision.py) assigns weights within each recovery episode.

- The pre-failure prefix receives zero weight.
- Teacher recovery spans share 85% of the mass equally. Steps at offsets 0 through 32 from a new span or call receive a 1.5× multiplier within their span.
- The final verified student continuation and short transitions after intermediate handbacks share 15%. Intermediate transitions end before `min(start + 32, end - 48)`.
- When only one group has eligible frames, it receives the full mass. The hook normalizes each weighted episode to unit mass.

The [sanitizer](../src/autorescue/sft/sanitizer.py) preserves 20 Hz timing and by default (`truncate_at_controller_switches=False`, matching paper experiments) protects handover neighborhoods so action chunks can cross handovers while truncating abrupt arm reversals away from handovers (`norm > 3.5`, `raw > 1.5`). Pass `--truncate-at-controller-switches` to strictly truncate action chunks at every controller switch boundary as described in §III-E (see [Paper Alignment Notes](PAPER_ALIGNMENT.md)). It masks mobile-base channels 7, 8, 9 and 11 on fixed-base teacher steps. All 32 channels, including zero padding, remain supervised on student, active-base and co-training steps.

## Training

The CLI defaults to the multi-task schedule. The walkthrough sets the single-task step and save counts explicitly.

| Parameter | Multi-Task (Default) | Single-Task | Notes |
| :--- | :---: | :---: | :--- |
| Initialization | Fresh from `G0` | Fresh from `G0` | Restarted from base `pi0.5` each round |
| `--freeze-mode` | `vlm_lora_and_action_expert` | Same | Frozen SigLIP, trainable Gemma-2B LoRA (`r = 16`) + Action Expert |
| `--sample-weight-hook` | `examples/hooks/selective_supervision.py` | Same | Equalized selective supervision (pass `none` to disable) |
| `--cotrain-ratio` | `0.50` (`--cotrain-count 0`) | `0.50` | 1:1 batch mix with target-task co-training cache |
| `--batch-size` / `--grad-accum-steps` | `32` / `16` | `32` / `16` | Microbatch size `2` |
| Optimizer & LR | AdamW, `2.0e-5` cosine to `2.0e-6` | Same | `grad_clip = 1.0`, `adamw_weight_decay = 1e-10` |
| `--l2sp-weight-decay` | `1.0e-4` | `1.0e-4` | Decoupled L2-SP regularization toward `G0` |
| EMA | `--ema-decay 0.99 --ema-warmup` | Same | Optional CPU EMA (`AUTORESCUE_CPU_EMA=1`) |
| Steps & Saves | `--steps 2400 --save-steps 1600,2000,2400` | `--steps 800 --save-steps 600,800` | Cosine-tail checkpoints |

## Checkpoint averaging and interpolation

`soup-ckpts` averages selected checkpoints and uses a reduced QR decomposition and rank-`r` SVD projection for LoRA pairs. For the multi-task schedule, steps 1600 and 2000 are one possible pair.

`wise-bridge` interpolates with `G0`. It keeps `lora_a` fixed and scales `lora_b` by 0.75. The action expert uses 0.30. The image encoder stays frozen. Pass `--alpha-lora 0.75 --alpha-act 0.30 --alpha-img 0.50` or use the [merge hook](../examples/hooks/modality_specific_wise_merge.py).

For the **Null-Space Projection (NSP)** ablation in Table 2b, run `nsp-proj` on a fine-tuned checkpoint and held-out `pretrain` anchor cache:

```bash
"$AUTODAGGER_PI05_PYTHON" scripts/run_autodagger_sft.py nsp-proj \
  --sft-npz runs/sft_round1/step_002400.npz \
  --heldout-anchor-index runs/heldout_anchor_cache/index.json \
  --out-dir runs/sft_round1/nsp \
  --variants NSP_r16_g70_L75:16:0.70:0.75
```
