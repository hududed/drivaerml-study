# Which car should we simulate next?

A small study on DrivAerML, a public set of car aerodynamics simulations: train
models that predict the air pressure on a car from its shape, then let Bayesian
optimization choose which car to simulate next. It runs on one NVIDIA Jetson AGX
Orin 64 GB.

Status: on the main split, both neural models pass their pressure marks and
neither beats the simple model on drag. The picking game is in
[results/picking_game.md](results/picking_game.md), the full write-up is
[results/WRITEUP.md](results/WRITEUP.md), and the out-of-range split results are
in [results/geometry_split.md](results/geometry_split.md).

## Layout

| Path | What it is |
|---|---|
| `PASS_MARKS.md` | The marks each model must reach, written before any training |
| `results/` | Scores and short write-ups |
| `requirements.txt`, `requirements.lock` | Pinned packages (direct, and everything installed) |
| `scripts/env.sh` | Keeps data, caches and runs inside one folder on the Orin |
| `scripts/setup.sh` | Builds the Python environment there |
| `scripts/sync.sh` | Copies this checkout to the Orin |
| `scripts/fetch_cars.py` | Downloads the thinned surface files, five cars or all 484 |
| `scripts/study.py` | What the scripts share: splits, a car's files, how drag adds up |
| `scripts/simple_model.py` | Gaussian process and random forest on the 16 design numbers |
| `scripts/nets.py` | Transolver and MeshGraphNet, from PhysicsNeMo |
| `scripts/train.py` | Trains one of them; can be stopped and resumed |
| `scripts/train_main.sh` | Trains both on the main split, one after the other |
| `scripts/start_training.sh` | Starts a single run that survives a closed session |
| `scripts/fingerprint.py` | Trains the shape-only encoder and writes 48-number fingerprints |
| `scripts/start_fingerprint.sh` | Starts that run on the Orin and survives a closed session |
| `scripts/picking.py` | Runs the car-picking game on the 400 training cars |
| `scripts/picking_chart.py` | Draws the picking-game chart (Matplotlib) |
| `scripts/judge.py` | The only script that reads the test cars; scores and tabulates |
| `scripts/drag_check.py` | Recomputes drag from the thinned points and compares with the published values |
| `scripts/drag_full_mesh.py` | Same check on one car's original surface, for diagnosis |
| `scripts/gpu_step.py` | Shows both models train on the GPU |

## Run it

The scripts expect the study folder `$STUDY_ROOT` (set `STUDY_ROOT` to
change it), Python 3.12, CUDA 13.2 and [uv](https://docs.astral.sh/uv/). No sudo
and no system packages are needed.

From your own machine, with `ssh user@host` working (or set `REMOTE`):

```sh
scripts/sync.sh
```

On the Orin:

```sh
cd $STUDY_ROOT/code
source scripts/env.sh
python=$STUDY_ROOT/venv/bin/python

# Environment and data
bash scripts/setup.sh                        # about 6 minutes of it compiles torch-scatter
python3 scripts/fetch_cars.py --all          # about 19.5 GB

# The simple model
$python scripts/judge.py simple --split full --on val
$python scripts/judge.py simple --split full --on test

# The two neural models, about 6 hours in all
nohup bash scripts/train_main.sh >> $STUDY_RUNS/main.log 2>&1 &
$python scripts/judge.py net --run-dir $STUDY_RUNS/transolver_full --on test
$python scripts/judge.py net --run-dir $STUDY_RUNS/meshgraphnet_full --on test

# The table
$python scripts/judge.py table --out $STUDY_RUNS/results.md

# The shape fingerprint, about 4 minutes after the first shape cache
bash scripts/start_fingerprint.sh
# After it finishes, write the fingerprints from the saved model:
$python scripts/fingerprint.py --run-dir $STUDY_RUNS/shape_fingerprint --export-only
```

On the Mac, with `DATA` holding `manifest.json`, `geo_parameters_all.csv`,
`force_mom_constref_all.csv` and the exported `fingerprints.csv`:

```sh
python3 scripts/picking.py --data-dir DATA --fingerprint DATA/fingerprints.csv \
    --out results/picking_game.json
python3 scripts/picking_chart.py --results results/picking_game.json \
    --out results/picking_game.png
```

Each model gets **one** test score: the judge refuses a second, both when the
score is in the run folder and when it is already in `results/scores/`.

To stop training, `pkill -TERM -f scripts/train.py`. It saves a checkpoint and
ends the queue; the same start command carries on from there.

`fetch_cars.py --interface NAME` sends the download through one network
interface, if the default route is slow.

## Data and credit

No data and no trained weights are kept in this repository.

- **DrivAerML**, Ashton and others, 2024, CC BY-SA 4.0:
  https://huggingface.co/datasets/neashton/drivaerml
- **Thinned copy** (one surface point in ten) by Emmi AI, CC BY-SA 4.0:
  https://huggingface.co/datasets/mistralai/DrivAerML_subsampled_10x
- **NVIDIA PhysicsNeMo** for the models: https://github.com/NVIDIA/physicsnemo
