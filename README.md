# CoEvoDAgger: A Self-Improving Agentic DAgger Framework for Robot Manipulation

[![arXiv](https://img.shields.io/badge/arXiv-2612.13474-b31b1b.svg)](https://arxiv.org/abs/2612.13474)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

CoEvoDAgger trains a robot policy from its own rollouts in RoboCasa365. When the student gets stuck, a teacher explores alternative actions from saved simulator states and can hand control back to the student. The teacher learns reusable skills from successful and failed branches. The student learns from replay-verified recoveries mixed with successful rollouts of the base policy (`G0`).

During collection, [CallHead](callhead/README.md) uses visual tokens, robot state, queued actions, and simulator state features to estimate failure risk, alongside per-step physical and stage rules. Three ensembles are bundled (`v18-grid-t95` for Round 1, strict Gold-8 `p4b-l2` for Round 2, and `b-task-v19` for the four H2 transfer tasks), together with CallHead training code (`train12.py`). During evaluation the student acts on its own, with the teacher and CallHead switched off. See [Paper Alignment & Implementation Notes](docs/PAPER_ALIGNMENT.md) for a detailed section-by-section mapping to `arXiv:2612.13474` and errata.

## Method

| Paper | Component | Entry point |
| --- | --- | --- |
| §III-B | Failure detection | [CallHead integration](src/autorescue/nodes/call_head.py), [CallHead bundles & trainer](callhead/README.md) |
| §III-C | Reversible search and handback | [Exploration tree](src/autorescue/core/rewind_tree.py), [recovery](src/autorescue/nodes/rescue_node.py) |
| §III-D | Teacher skill updates | [Coach](src/autorescue/outer/wave_coach.py), [skill library](src/autorescue/outer/skill_hub.py) |
| §III-E | Student learning | [Selective supervision](examples/hooks/selective_supervision.py), [training](src/autorescue/sft/jax_trainer.py), [NSP](src/autorescue/sft/nsp.py), [WiSE-FT](src/autorescue/sft/wise_ft.py) |

## Setup

Run the commands from the repository root on Linux with Python 3.11. Use separate environments for simulation and OpenPI training.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,sim,student,callhead]"
```

### CPU checks

These checks use synthetic inputs and the bundled CallHead weights. They run without a teacher API key or a student checkpoint.

```bash
python -m pytest -q
ruff check src tests examples scripts
(cd callhead && sha256sum -c SHA256SUMS && PYTHONPATH=".:stagehead:stagegt12:stagegt" python -m pytest -q stagehead/deploy12/test_grid.py)
```

### Simulation and training

1. Install [RoboCasa365](https://github.com/robocasa/robocasa) and robosuite in `.venv` and download the kitchen and object assets.
2. Set up [RoboCasa OpenPI](https://github.com/robocasa-benchmark/openpi/tree/ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8) with its `robocasa_policy` module and GPU dependencies in a second environment. Set `AUTODAGGER_PI05_PYTHON` to its Python executable. See [training dependencies](requirements/posttrain.txt) for the JAX and Flax versions.
3. Download `pi05_pretrain_human300/multitask_learning/75000` from [robocasa365_checkpoints](https://huggingface.co/robocasa/robocasa365_checkpoints/tree/c484448aba1a9b60a04c9b0ca117241518ea69f3) and set `AUTODAGGER_PI05_CKPT_DIR` to the checkpoint directory.
4. For teacher-assisted collection, install the Codex CLI (`codex`) on `PATH` and export `OPENAI_API_KEY`. The paper uses `gpt-6.1-sol`. Select a model available to your account with `--teacher-model`.

Copy the template once and edit the paths in `.env.local`.

```bash
cp -n .env.example .env.local
```

In each terminal, activate the simulation environment and load the settings.

```bash
source .venv/bin/activate
set -a && source .env.local && set +a
```

Install this package in the OpenPI environment as well.

```bash
"$AUTODAGGER_PI05_PYTHON" -m pip install -e .
```

## Example · CloseBlenderLid

This walkthrough uses one task. The [paper configuration](docs/METHOD_CONFIG.md) uses eight target tasks and 30 new verified recoveries per task per round.

### 1. Collect recoveries

In terminal 1, serve `G0` with the visual features needed by CallHead.

```bash
"$AUTODAGGER_PI05_PYTHON" scripts/run_autodagger_sft.py serve-delta \
  --delta-npz G0 \
  --port 8765 \
  --return-siglip-grid
```

In terminal 2, start a round. This calls the teacher API and targets 10 verified recoveries in up to 16 teacher-assisted trials. A run directory stores its round settings for resumption. Use a new directory when changing settings.

```bash
python scripts/run_autorescue_round.py \
  --run-round --task CloseBlenderLid \
  --target-clean 10 --max-trials 16 --parallel-workers 1 \
  --run-dir runs/r1_closeblenderlid
```

### 2. Prepare training data

Keep `G0` running. Collect successful base-policy episodes for co-training and reserve a disjoint set for monitoring anchor loss. `--num-seeds` counts attempts. Check the reported success counts before training.

```bash
python scripts/run_autodagger_sft.py collect-cotrain-cache \
  --tasks CloseBlenderLid --start-seed 0 --num-seeds 30 \
  --out-cache-dir runs/cotrain_cache

python scripts/run_autodagger_sft.py collect-cotrain-cache \
  --tasks CloseBlenderLid --start-seed 100 --num-seeds 20 \
  --out-cache-dir runs/heldout_anchor_cache
```

Stop the server in terminal 1. Replay and tokenize the recoveries from the round.

```bash
python scripts/run_autodagger_sft.py build-cache \
  --bank-dirs runs/r1_closeblenderlid/clean_bank \
  --out-cache-dir runs/sft_cache
```

### 3. Train and merge

Start from `G0` with frozen SigLIP, Gemma LoRA and a trainable action expert. The default batch mixes recovery and co-training data equally. This example uses the 800-step single-task schedule.

```bash
"$AUTODAGGER_PI05_PYTHON" scripts/run_autodagger_sft.py train \
  --cache-index runs/sft_cache/index.json \
  --extra-cotrain-index runs/cotrain_cache/index.json \
  --heldout-anchor-index runs/heldout_anchor_cache/index.json \
  --steps 800 --save-steps 600,800 \
  --out-dir runs/sft_closeblenderlid
```

Average the two checkpoints and interpolate with `G0`. The `a050` output tag comes from the nominal alpha. The explicit overrides set the LoRA coefficient to 0.75 and the action expert coefficient to 0.30.

```bash
"$AUTODAGGER_PI05_PYTHON" scripts/run_autodagger_sft.py soup-ckpts \
  --ckpt-npz runs/sft_closeblenderlid/step_000600.npz runs/sft_closeblenderlid/step_000800.npz \
  --out-npz runs/sft_closeblenderlid/soup_600_800.npz

"$AUTODAGGER_PI05_PYTHON" scripts/run_autodagger_sft.py wise-bridge \
  --sft-npz runs/sft_closeblenderlid/soup_600_800.npz \
  --heldout-anchor-index runs/heldout_anchor_cache/index.json \
  --out-dir runs/sft_closeblenderlid/wise_modspec \
  --source-tag modspec \
  --alphas 0.50 \
  --save-constant-alphas 0.50 \
  --alpha-lora 0.75 \
  --alpha-act 0.30 \
  --alpha-img 0.50
```

### 4. Evaluate the student

`eval-rollout` launches its own servers and evaluates the student and `G0` on the same seeds. Select the checkpoint on validation episodes, then run the two held-out splits.

```bash
# Validation split (pretrain, Dev-Val seeds 30..79)
python scripts/run_autodagger_sft.py eval-rollout \
  --task CloseBlenderLid \
  --split pretrain \
  --start-seed 30 \
  --num-seeds 50 \
  --model CoEvoDAgger=runs/sft_closeblenderlid/wise_modspec/WiSE_modspec_a050/wise_delta.npz \
  --out-dir runs/eval_dev_val/closeblenderlid

# Held-out ID (pretrain, seeds 200..249)
python scripts/run_autodagger_sft.py eval-rollout \
  --task CloseBlenderLid \
  --split pretrain \
  --start-seed 200 \
  --num-seeds 50 \
  --allow-hidden-final \
  --model CoEvoDAgger=runs/sft_closeblenderlid/wise_modspec/WiSE_modspec_a050/wise_delta.npz \
  --out-dir runs/eval_id50/closeblenderlid

# Held-out OOD evaluation (target, seeds 0..49)
python scripts/run_autodagger_sft.py eval-rollout \
  --task CloseBlenderLid \
  --split target \
  --start-seed 0 \
  --num-seeds 50 \
  --allow-hidden-final \
  --model CoEvoDAgger=runs/sft_closeblenderlid/wise_modspec/WiSE_modspec_a050/wise_delta.npz \
  --out-dir runs/eval_ood50/closeblenderlid
```
