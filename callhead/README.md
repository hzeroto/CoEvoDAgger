# CallHead failure monitor

CallHead runs **only during RoboCasa365 trajectory collection** to detect impending student failures and select clean takeover anchors. **During student evaluation, CallHead and all simulator trackers are completely switched off.**

## Bundled Ensembles & Operating Points

This directory ships three 15-member ensembles matching the paper rounds, plus the snapshot12 ensemble trainer:

| Operating point (`--callhead12-op`) | Directory | Visual pooling & sim features | Trained tasks | Retention tasks included? | Paper role |
| --- | --- | --- | --- | :---: | --- |
| `v18-grid-t95` (default) | `weights/v18-grid-small/` | `[3, 16, 2048]` spatial grid, `n_priv=50` | 12 target tasks (Gold-8 + 4 retention) + 4 aux (`52` cells) | Yes (offline monitor pretraining only) | Round 1 collection (early 12-task bundle; invoked only on Gold-8) |
| `p4b-l2` | `p4b_eight/` | `[3, 2048]` mean pooling (averaged from grid), `n_priv=50` | Strictly Gold-8 target tasks (`aux_tasks=[]`, `27` cells) | **No (0 retention tasks)** | Round 2 collection (strict Gold-8 monitor) |
| `b-task-v19` | `b_task/` | `[3, 16, 2048]` spatial grid, `n_priv=69` | 4 H2 transfer tasks (`19` cells) | **No** | H2 cross-task teacher evolution (`PickPlaceCounterToCabinet`, `CloseFridge`, `KettleBoiling`, `SteamInMicrowave`) |

See [`docs/PAPER_ALIGNMENT.md`](../docs/PAPER_ALIGNMENT.md) for full details on retention-task isolation between student training and CallHead pretraining.

## Inputs (Collection-Time Only)

The learned risk predictor (`use_priv=true`) and per-step rule monitors read:

- **Visual features:** Three camera views encoded by frozen SigLIP (`[3, 16, 2048]` 4×4 spatial grids for `v18-grid-t95` and `b-task-v19`; `[3, 2048]` per-camera mean embeddings for `p4b-l2`, automatically averaged by `CallHead12Runtime` from the student server's grid output).
- **Proprioception & action queue:** 16-dimensional robot proprioceptive state and a queue of up to 16 native 12-dimensional actions.
- **Stage/timing & simulator features:** 7 timing features plus simulator-side geometric/predicate features computed by `stagegt12/privileged12.py` (`n_priv=50` for `v18-grid-t95` and `p4b-l2`, where `target_dist` is used only by step-level rules; `n_priv=69` for `b-task-v19`, which adds 19 extra features including `target_dist`, `rel_v`, `co_move`, `tilt`, `press_depth`, `burner_dist`, and `eef_speed`). `env_success` is excluded from the learned predictor's explicit feature vector; it participates in collection-time episode/rule gating, while standalone student evaluation uses an independent 15-frame settled-success check.
- **Step-level physical monitors:** `rules_live.py`, `fastdrop_live.py`, and `deploy12/config/default.json` (plus `sudden_four.py` / `adjustheat.py` in `p4b_eight/` and `b_task/`) implement per-task stage definitions and rule configurations.

## Training Code

[`stagehead/train12.py`](stagehead/train12.py) (alongside `data12.py`, `metrics12.py`, `spec.py`, `spec12.py`, `extract_features.py`, and `model/callhead/encoder.py`) implements the snapshot12 ensemble trainer used to train `v18-grid-t95` and Gold-8-only snapshot12 variants. To train strictly on Gold-8 without the 4 retention tasks *or* the 4 auxiliary tasks (`od`, `ppcd`, `ppcm`, `cserve`), exclude all eight non-Gold-8 short names:

```bash
python callhead/stagehead/train12.py \
  --snapshot /abs/path/to/snapshot \
  --exclude-tasks oc sbs restock prepcoffee od ppcd ppcm cserve \
  --name gold8_only --members 5
```

Path and feature-cache conventions for `train12.py`:

- Pass an absolute path to `--snapshot`, or a snapshot directory name relative to `$CALLHEAD12_TRAIN_ROOT/snapshots/` (default `CALLHEAD12_TRAIN_ROOT=runs/callhead12-training`).
- Each snapshot directory must contain `labels.jsonl` and `table.npz`.
- For visual training (`--vis mean` or `--vis grid`), set `CALLHEAD12_FEATURE_DIRS` to the directory containing `siglip-part-*.npz` caches (generated via `stagehead/extract_features.py`).
- Offline rollout-labeling and snapshot-generation scripts are not bundled in this release; `p4b-l2` (Gold-8 mean-pooled ensemble) and `b-task-v19` (69-feature 4-task transfer ensemble) were trained on their respective task-specific snapshot builds and are shipped here as verified frozen ensembles with full deployment code.

## Verify Bundle Integrity & CPU Tests

From the repository root (with `dev` and `callhead` extras installed):

```bash
cd callhead
sha256sum -c SHA256SUMS
PYTHONPATH=".:stagehead:stagegt12:stagegt" python -m pytest -q stagehead/deploy12/test_grid.py
```

## License

The bundled ensemble checkpoints and code in this directory are released under the **Apache License 2.0** (see root [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE)).
