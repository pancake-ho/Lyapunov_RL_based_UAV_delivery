# Battery-Aware Two-Timescale Optimization for UAV-Assisted Video Delivery

Submitted to IEEE ICC 2027. Frame-level PPO proposes joint RSU/UAV user
assignments. DPP completion selects UAV hiring and hovering points. Slot-level
PPO controls video transmission.

## Run the experiments

Use the dependencies in [requirements.txt](requirements.txt). Run these commands
from the repository root. The Proposed commands enter `proposed/` for its imports.

| Workflow | Entry point | Settings and inputs |
| --- | --- | --- |
| Proposed training | `(cd proposed && python -m hppo.train --help)` | `--mode train`, experiment arguments, and a new `--run-name`. Defaults and overrides are defined in [config_hppo.py](proposed/config_hppo.py). |
| Proposed resume | `(cd proposed && python -m hppo.resume --help)` | `--source-run` points to the saved run directory containing `resolved_config.json` and checkpoints. Specify a new `--run-name`. |
| Proposed evaluation | `(cd proposed && python -m hppo.evaluate --help)` | `--train-run` points to the saved run with the paired `frame_latest.pt` and `slot_latest.pt` checkpoints. Specify `--run-name` and the evaluation episode range. |
| NDTVS and HPPO-RSU | `python -m baseline.NDTVS --help` | Use `train` with `--config` or `eval` with `--checkpoint`, plus `--algorithm ndtvs` or `hppo_rsu` and `--out`. See the checked-in [NDTVS config](baseline/NDTVS/configs/ndtvs_V50_seed2026.json). |
| Proposed / NDTVS / HPPO-RSU comparison | `python -m baseline.NDTVS.evaluation.benchmark.cli inspect` | Verify the model paths in the [comparison config](baseline/NDTVS/evaluation/benchmark/config.py) or pass `--settings`. Use `smoke`, `sweep`, and `plot` after inspection. |
| UAVRTV SAC | `python baseline/UAVRTV/main.py --help` | Set the Proposed source run and UAVRTV output paths in [UAVRTV config](baseline/UAVRTV/config.py) or pass `--settings`. See the [UAVRTV guide](baseline/UAVRTV/README.md) for training and the separate common-scenario sweep. |

`proposed/run/hrl_*` contains HPPO job launchers. The `p3_*` scripts belong to a
separate experiment path.

## Reproduce a result

Record the producing commit, `resolved_config.json`, `runtime.json`, checkpoint
filenames and hashes, evaluation settings, and source CSVs together. The paths
in the checked-in comparison and UAVRTV settings are local defaults. The exact
run and checkpoint for each submitted figure still need to be matched to the
original evaluation outputs.

## Audit training logs

Run the tools from the repository root:

```bash
python -m analysis.collect --root . --source-run RUN_NAME --job-id JOB_ID --out followup.zip
python -m analysis.audit training_evidence.zip --out training_audit
```

`analysis.collect` writes a follow-up ZIP with `followup_inventory.json` and
metadata from a Proposed run and its resume descendants. `analysis.audit` reads
the archived cross-method evidence bundle with `evidence_manifest.json` and
writes CSV, JSON, and training curves. The legacy scripts
`collect_training_followup.py` and `analyze_training_evidence.py` accept their
original arguments.
