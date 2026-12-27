# Which car should we simulate next?

A small study on [DrivAerML](https://huggingface.co/datasets/neashton/drivaerml),
a public set of 484 car aerodynamics simulations. It asks two things:

1. Can a model predict the air pressure and drag of a car from its shape?
2. Can Bayesian optimization choose which car to simulate next, so that a
   low-drag car is found after few simulations?

## The answer

- **Pressure: yes.** Transolver and MeshGraphNet both pass marks written before
  training (7.56% and 13.13% error on 50 test cars). Trained four more times each, they
  pass every time ([results/repeats.md](results/repeats.md)).
- **Drag: the simple model wins against our two networks.** A Gaussian process on the car's 16 design
  numbers has 2.76 drag counts of error (1 count = 0.001 of the drag
  coefficient). Neither of our two neural models gets below that in any of five trainings. Much larger neural networks on a public leaderboard are closer on the same 50 test cars, by about half a drag count, after hundreds of hours of training on graphics cards.
- **Picking: yes, with the design numbers.** In a replay over 400 finished
  simulations, one of the five lowest-drag cars was found after a median of 16
  cars. A learned shape-only fingerprint took 35. Blind random picking averages
  about 67.
- **Unusual shapes:** both neural models get worse; Transolver then misses its
  pressure mark. The Gaussian process stays at about 3 counts.
- **The other six official lists:** the Gaussian process passes its mark on
  three and misses on three ([results/other_lists.md](results/other_lists.md)).
- **Two more datasets:** the close result does not carry over. On AhmedML and
  WindsorML the Gaussian process passes 1 of 16 marks. Picking works on all three
  datasets, with almost any simple model
  ([results/more_models.md](results/more_models.md)).

How this compares with other work is in the write-up's section
[What others have done](results/WRITEUP.md#what-others-have-done-and-what-is-different-here).

![The study in one picture](results/figures/pipeline.png)

The full write-up is [results/WRITEUP.md](results/WRITEUP.md), also as an easy-to-read
PDF in [paper.pdf](paper.pdf). [paper_tmlr.pdf](paper_tmlr.pdf) is the formal version, in
the template of the journal TMLR; it has not been submitted or reviewed. The marks, written
before training, are in [PASS_MARKS.md](PASS_MARKS.md). This is a small study: it replays
finished simulations and runs no new ones.

## Hardware

All training ran on one NVIDIA Jetson AGX Orin 64 GB (Python 3.12, CUDA 13.2).
Main split: Transolver 1.73 h, MeshGraphNet 4.33 h. Out-of-range split: 1.32 h
and 3.32 h. The simple models, the picking game and the figures run on a laptop.

## Rerun it

### Figures only

From the saved scores, no training. The leaderboard comparison chart
(`related_work_drag_error.png`) is a saved picture. The first command draws the eight figures that
need only this repository; with the dataset tables and three cars in `DATA` it
draws all eleven of the others. Needs matplotlib, numpy, scipy, pillow and torch.

```sh
python3 scripts/figures.py
python3 scripts/figures.py --data-dir DATA
```

`DATA` holds `manifest.json` (or `splits/manifest.json`),
`geo_parameters_all.csv`, `force_mom_constref_all.csv`, and the folders
`run_419`, `run_293` and `run_439` from the thinned copy.

To rebuild `paper.pdf` from the write-up (needs Chrome):

```sh
uv run --no-project --with markdown python scripts/paper.py
```

To rebuild `paper_tmlr.pdf` (needs LaTeX with `latexmk`). The first command turns the
saved scores into the tables, the second draws the charts as vector files:

```sh
python3 scripts/summarize.py
python3 scripts/figures.py --data-dir DATA --format pdf --out paper/figures
bash scripts/paper_tmlr.sh
```

To build the Computers & Fluids version, which has two charts of its own (`effects.py` needs the
dataset tables, the rest only this repository):

```sh
STUDY_DATA=DATA python3 scripts/effects.py
python3 scripts/figures_cf.py
bash scripts/paper_cf.sh
```

### The whole study

The scripts keep data and runs in `$STUDY_ROOT` (default `~/drivaerml`). They
need [uv](https://docs.astral.sh/uv/), but no sudo and no system packages. To
copy the code to another machine, set `REMOTE=user@host` and run
`scripts/sync.sh`. On the training machine, from the code folder:

```sh
source scripts/env.sh
python=$STUDY_ROOT/venv/bin/python

# Environment and data
bash scripts/setup.sh                        # about 6 minutes of it compiles torch-scatter
python3 scripts/fetch_cars.py --all          # about 19.5 GB

# The judge never writes a test score twice. To score again, move the
# committed files out of results/scores first.

# The simple model
$python scripts/judge.py simple --split full --on val
$python scripts/judge.py simple --split full --on test
$python scripts/judge.py simple --split geometry --on test

# The other six official lists, seconds each
for list in medium scarce super_scarce high_drag low_drag rear_separation; do
    $python scripts/judge.py baseline --split $list
done

# Main split: the two neural models, about 6 hours
bash scripts/train_main.sh
$python scripts/judge.py net --run-dir $STUDY_RUNS/transolver_full --on test
$python scripts/judge.py net --run-dir $STUDY_RUNS/meshgraphnet_full --on test

# Out-of-range split: about 4.6 hours
bash scripts/train_geometry.sh
$python scripts/judge.py net --run-dir $STUDY_RUNS/transolver_geometry --on test
$python scripts/judge.py net --run-dir $STUDY_RUNS/meshgraphnet_geometry --on test

# Four more trainings of each neural model on the main split, about 26 hours,
# scored as they finish
bash scripts/train_repeats.sh

# Two more datasets and five simple models on every official list, minutes on a laptop
$python scripts/fetch_tables.py --data $STUDY_DATA
for data in drivaerml ahmedml windsorml windsorml-complete; do
    $python scripts/judge.py tables --data $data --on test
done

# The score table
$python scripts/judge.py table --out $STUDY_RUNS/results.md

# The shape fingerprint, about 4 minutes after the first shape cache
bash scripts/start_fingerprint.sh
# After it finishes, write the fingerprints from the saved model:
$python scripts/fingerprint.py --run-dir $STUDY_RUNS/shape_fingerprint --export-only

# Ten variations of the simple model, about 15 minutes on a laptop, then one
# test score for the pick on each of three lists
$python scripts/gp_candidates.py --out results/gp_candidates.json \
    --fingerprint $STUDY_RUNS/shape_fingerprint/fingerprints.csv
for list in full medium scarce; do
    $python scripts/judge.py chosen --split $list
done
```

The picking game, anywhere, with `DATA` as above plus `manifest.json` at its top
level and the exported `fingerprints.csv`:

```sh
python3 scripts/picking.py --data-dir DATA --fingerprint DATA/fingerprints.csv \
    --out results/picking_game.json
python3 scripts/figures.py
```

The larger game, from 200 new starts on three datasets (`fetch_tables.py` adds the
other two to `DATA`):

```sh
STUDY_DATA=DATA python3 scripts/picking_more.py --fingerprint DATA/fingerprints.csv \
    --data drivaerml ahmedml windsorml --out results/picking_more.json
STUDY_DATA=DATA python3 scripts/picking_more.py --data windsorml-complete \
    --out results/picking_more_windsorml.json
```

To stop training, `pkill -TERM -f scripts/train.py`. It saves a checkpoint, and
the same start command carries on from there.

## Layout

| Path | What it is |
|---|---|
| `PASS_MARKS.md` | The marks each model must reach, written before training |
| `results/` | Write-ups, scores, logs and figures |
| `paper/` | LaTeX source of `paper_tmlr.pdf`; its tables and charts are drawn from `results/` |
| `paper/cf/` | LaTeX source of the Computers & Fluids version |
| `requirements.txt`, `requirements.lock` | Pinned packages (direct, and everything installed) |
| `scripts/env.sh`, `setup.sh`, `sync.sh` | Study folder, Python environment, copy to another machine |
| `scripts/fetch_cars.py` | Downloads the thinned surface files |
| `scripts/study.py` | Shared code: splits, a car's files, how drag adds up |
| `scripts/simple_model.py` | Gaussian process and random forest on the 16 design numbers |
| `scripts/simple_models.py` | Five simple models on the lists of three datasets |
| `scripts/few_cars.py` | How much the error swings with the choice of a few training cars |
| `scripts/fetch_tables.py` | Downloads the design numbers and drag of AhmedML and WindsorML |
| `scripts/gp_candidates.py` | Variations of the Gaussian process, scored without the test cars |
| `scripts/nets.py`, `train.py` | Transolver and MeshGraphNet from PhysicsNeMo, and their trainer |
| `scripts/train_main.sh`, `train_geometry.sh`, `train_repeats.sh`, `start_training.sh` | Start training runs |
| `scripts/fingerprint.py`, `start_fingerprint.sh` | The shape-only encoder |
| `scripts/picking.py`, `picking_more.py` | The car-picking game, and the larger one from 200 starts |
| `scripts/judge.py` | The only script that reads test cars; scores once and tabulates |
| `scripts/summarize.py` | Turns the saved scores into tables |
| `scripts/figures.py`, `render.py` | Draw the figures |
| `scripts/effects.py`, `figures_cf.py` | What the simple fits learned, and the two charts of the Computers & Fluids version |
| `scripts/paper.py`, `paper_tmlr.sh`, `paper_cf.sh` | Make the versions of the paper |
| `scripts/drag_check.py`, `drag_full_mesh.py`, `gpu_step.py` | Day-one checks |

## Licences

- **Code** (everything outside `results/` and `paper/`, except `PASS_MARKS.md` and
  the two PDFs): [MIT](LICENSE).
- **The write-up, the two papers, the results and the charts** (`results/`, `paper/`,
  `paper.pdf`, `paper_tmlr.pdf` and `PASS_MARKS.md`): [CC BY 4.0](LICENSE-results),
  except the four pictures below.
- **The Computers & Fluids version** (`paper/cf/`): no licence yet. The journal may need its
  copyright, so please do not reuse it.
- **The TMLR template** (`paper/tmlr.sty`, `paper/tmlr.bst`):
  [Apache 2.0](paper/LICENSE-tmlr-style), from https://github.com/JmlrOrg/tmlr-style-file.
- **Four pictures made from the datasets' own values** (Ashton et al., 2024):
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the licence of
  the data, also where they appear in the two PDFs.

| Picture | In the write-up | What it takes from the data |
|---|---|---|
| `results/figures/surface_pressure.png` | Figure 2 | The surface and pressure of one car, with new colours and viewpoint |
| `results/figures/shape_comparison.png` | Figure 3 | The surfaces of three cars, with new colours and viewpoint |
| `results/figures/split_traps.png` | Figure 6 | The published drag of the training cars and the official lists |
| `results/figures/predicted_drag.png` | not in it; in `results/more_models.md` | The published drag of test cars, also from AhmedML and WindsorML |

The datasets' own values quoted in the result files, such as each car's published
drag, also stay CC BY-SA 4.0. That holds for DrivAerML, AhmedML and WindsorML.

## Data and credit

No simulation data and no trained weights are kept in this repository.

- **DrivAerML**, Ashton and others, 2024, licensed
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/):
  https://huggingface.co/datasets/neashton/drivaerml
  (paper: https://arxiv.org/abs/2408.11969)
- **Thinned copy** (one surface point in ten) by Emmi AI, CC BY-SA 4.0:
  https://huggingface.co/datasets/mistralai/DrivAerML_subsampled_10x
- **AhmedML** and **WindsorML**, Ashton and others, 2024, CC BY-SA 4.0:
  https://huggingface.co/datasets/neashton/ahmedml and
  https://huggingface.co/datasets/neashton/windsorml
- **NVIDIA PhysicsNeMo** for the models: https://github.com/NVIDIA/physicsnemo

The two car pictures (Figures 2 and 3) are drawn from the thinned copy.

## How to cite

GitHub reads [CITATION.cff](CITATION.cff) and shows a "Cite this repository"
button. In text:

> Wahab, H. (2026). *Which car should we simulate next? Surface-pressure models and
> Bayesian car picking on DrivAerML.*

Version 1.1 of the code and results is archived on Zenodo: https://doi.org/10.5281/zenodo.25694754

Please cite the DrivAerML paper as well.
