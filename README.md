# Which car should we simulate next?

A small study on DrivAerML, a public set of car aerodynamics simulations: train
models that predict the air pressure on a car from its shape, then let Bayesian
optimization choose which car to simulate next. It runs on one NVIDIA Jetson AGX
Orin 64 GB.

Status: setup only. PhysicsNeMo runs on the Orin and five cars are downloaded and
checked. No model has been trained to a result yet. See
[results/day1.md](results/day1.md).

## Layout

| Path | What it is |
|---|---|
| `requirements.txt`, `requirements.lock` | Pinned packages (direct, and everything installed) |
| `scripts/env.sh` | Keeps data, caches and runs inside one folder on the Orin |
| `scripts/setup.sh` | Builds the Python environment there |
| `scripts/sync.sh` | Copies this checkout to the Orin |
| `scripts/fetch_cars.py` | Downloads the surface files of a few cars |
| `scripts/drag_check.py` | Recomputes their drag and compares with the published values |
| `scripts/drag_full_mesh.py` | Same check on one car's original surface, for diagnosis |
| `scripts/gpu_step.py` | Shows both models train on the GPU |
| `scripts/train.py`, `scripts/start_training.sh` | Timed Transolver run that can be stopped and resumed |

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
bash scripts/setup.sh                      # about 6 minutes of it compiles torch-scatter
python3 scripts/fetch_cars.py              # about 200 MB for five cars
$STUDY_ROOT/venv/bin/python scripts/gpu_step.py
$STUDY_ROOT/venv/bin/python scripts/drag_check.py --out $STUDY_RUNS/drag_check.csv
bash scripts/start_training.sh day1 --minutes 5
```

`drag_check.py` exits with an error if any car is more than 2% from its published
drag. On the current five cars one is (see the results).

To stop training early, `kill -TERM "$(cat $STUDY_RUNS/day1/pid)"`. It saves a
checkpoint, and the same start command carries on from there.

## Data and credit

No data and no trained weights are kept in this repository.

- **DrivAerML**, Ashton and others, 2024, CC BY-SA 4.0:
  https://huggingface.co/datasets/neashton/drivaerml
- **Thinned copy** (one surface point in ten) by Emmi AI, CC BY-SA 4.0:
  https://huggingface.co/datasets/mistralai/DrivAerML_subsampled_10x
- **NVIDIA PhysicsNeMo** for the models: https://github.com/NVIDIA/physicsnemo
