# CallHead failure monitor

CallHead runs during RoboCasa365 trajectory collection. The 15 models in `weights/v18-grid-small/` score the student every 16 control steps, starting at step 0. The default operating point (`v18-grid-t95`) triggers a takeover at risk ≥0.95. Separate contact and joint rules run at every step.

## Inputs

The learned risk model combines the following inputs on the [12 benchmark tasks](../docs/METHOD_CONFIG.md).

- Three camera views represented by 4×4 pooled SigLIP grids of shape `[3, 16, 2048]`
- A 16-dimensional robot state and a queue of up to 16 native 12-dimensional actions
- Stage and timing information, including 50 simulator features computed by [the tracker](stagegt12/privileged12.py)

Student evaluation runs without CallHead.

## Run the monitor

The [collection runner](../scripts/run_autorescue_round.py) loads the ensemble by default. Start the student server with `--return-siglip-grid` as shown in the [walkthrough](../README.md). Online tracking uses RoboCasa365, robosuite and MuJoCo.

To verify the bundle and run the CPU tests from the repository root, install the `dev` and `callhead` extras, then run

```bash
cd callhead
sha256sum -c SHA256SUMS
PYTHONPATH=".:stagehead:stagegt12:stagegt" python -m pytest -q stagehead/deploy12/test_grid.py
```

## License

The bundled ensemble checkpoints (`weights/v18-grid-small/member-*.pt`) and code in this directory are released under the **Apache License 2.0** (see root [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE)).
