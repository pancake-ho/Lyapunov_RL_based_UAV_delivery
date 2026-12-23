# Battery-Aware UAV Video Delivery in Vehicular Networks

Research code for *Battery-Aware Two-Timescale Optimization for UAV-Assisted Video Delivery in Vehicular Networks*, submitted to IEEE ICC 2027.

A roadside unit (RSU) has limited capacity to serve moving vehicles. A UAV can help
during congestion, but each flight consumes battery and delays the next recharge.
This simulator measures how those decisions affect playback stalls, video quality,
and UAV hiring cost across a sequence of frames.

## How the controller works

| Decision | Inputs and action | Implementation |
| --- | --- | --- |
| Frame scheduling | A masked PPO policy assigns each vehicle to the RSU, a candidate UAV, or no service. | [Scheduling](proposed/environment/scheduling.py) · [Policy](proposed/models/ppo.py) |
| UAV deployment | For each region, compare staying at the depot with reachable hovering points. Estimate drift-plus-penalty cost by rolling out the slot policy on sampled channels. | [DPP completion](proposed/models/completion.py) |
| Slot transmission | With the frame assignment fixed, select chunk counts, quality levels and UAV power. Apply channel capacity, queue admission and battery limits. | [Episode rollout](proposed/training/rollout.py) · [Simulator](proposed/environment/simulator.py) |

The realized channel trace is independent of the samples used to rank hovering
points. Inspect the [trace verifier](proposed/evaluation/verify.py) for the
queue, energy, power and association checks.

## Run a CPU example

Use Python 3.10 or later on Linux. From the repository root, install the
dependencies and run a small synthetic experiment with two frames per episode.

```bash
python -m pip install -r requirements.txt
python -m proposed.run train --device cpu --num-frames 2 --frame-slots 3 --train-episodes 3 --hidden-dims 16,16 --run-name demo
python -m proposed.run eval --device cpu --train-run proposed/outputs/demo --eval-episodes 2 --run-name demo_eval
python -m proposed.run verify proposed/outputs/demo_eval
```

Look for `failed=0` in the verification summary. The evaluation directory contains
`episode_summary.csv` for aggregate metrics and `trace.jsonl` for frame and slot
decisions. Use fresh run names when repeating the example.

## Compare methods

Each method keeps parameters in `config/`, command-line tools and job launchers
in `run/`, and learning and evaluation code in `training/` and `evaluation/`.

| Method | Configuration | Commands from the repository root |
| --- | --- | --- |
| Proposed · two-timescale PPO with DPP completion | [Scenario](proposed/config/scenario.py) · [Policy](proposed/config/policy.py) | `python -m proposed.run --help` |
| NDTVS · RSU-only PPO and the RSU-only ablation | [Training](baseline/NDTVS/config/settings.py) · [Comparison](baseline/NDTVS/config/benchmark.py) | `python -m baseline.NDTVS.run --help` |
| UAVRTV · SAC adapted to the shared environment | [Settings](baseline/UAVRTV/config/settings.py) · [Method](baseline/UAVRTV/README.md) | `python -m baseline.UAVRTV.run --help` |

**NDTVS.** Supply the [scenario JSON](baseline/NDTVS/config/ndtvs_V50_seed2026.json)
or a compatible resolved configuration. Use `--algorithm hppo_rsu` for the ablation.
The benchmark's `inspect` command lists missing model files before a paired sweep.

```bash
python -m baseline.NDTVS.run train --algorithm ndtvs --config baseline/NDTVS/config/ndtvs_V50_seed2026.json --device cpu --episodes 2 --val-every 1 --val-episodes 1 --out baseline/NDTVS/runs/demo
python -m baseline.NDTVS.run inspect
```

**UAVRTV.** Set `SOURCE_RUN` to a Proposed run containing `resolved_config.json`
and `runtime.json`. Select a device and output directory in the settings file.
Run `python -m baseline.UAVRTV.run inspect` before `smoke`, `train` or `eval`.
UAVRTV runs its own SNR sweep using the validation-selected SAC checkpoint.

**Evaluation.** Match scenario IDs, channel fingerprints, SNR offsets and time
horizons across methods. Compare delivered chunks, buffering, received quality,
hiring and energy using the same measurement window. Each policy uses its own
training objective. The example runs exercise the implementation. Reproducing
the submitted figures requires the original run configurations, checkpoints
and evaluation records, which are stored separately.

## Verify changes

```bash
python -m unittest discover -s proposed/tests
python -m unittest discover -s baseline/NDTVS/tests
python -m unittest discover -s baseline/UAVRTV/tests
python -m baseline.NDTVS.tests.test_eval_benchmark
```

The integration benchmark builds small CPU checkpoints and checks paired
evaluation, interruption recovery, reporting and input integrity.

## Previous experiments

For runs from [the earlier layout](https://github.com/pancake-ho/Lyapunov_RL_based_UAV_delivery/tree/c049f8ee81fb7db3d008cd3b4a9aac3c867f811c),
use the existing run directory, a fresh name and the original device. For a CPU run
with episodes remaining, replace `RUN_DIR` and `NEW_RUN` below.

```bash
python -m proposed.run resume --source-run RUN_DIR --run-name NEW_RUN --device cpu
```

An episode-boundary bundle preserves both optimizers, pending PPO transitions
and random state. A legacy pair of policy files supports a warm start.
The loader checks recorded source manifests before accepting a layout migration.
