# Day 1: does it run on the Orin? (23 Dec 2026)

Read time for this part: about 1 minute.

## The answer

**Yes, and it is much faster than planned.** One training run of the main model on
400 cars should take about **2 hours**, against the 12 to 23 hours the plan
guessed. Both planned models run on the Orin. No money spent.

**One check did not pass as written.** Drag added up from the thinned data is
within 2% of the published value for **four cars of five**. The fifth is 2.19%
out.

The cause is the thinned data, not our arithmetic. The thinned copy keeps one
surface point in ten, which blurs each car's drag by about 1.5%. On the full
original surface of that fifth car, the same sum gives the published value
exactly (0.36006).

| What day 1 had to show | Result |
|---|---|
| PhysicsNeMo runs on the Orin | Yes |
| Five cars downloaded | Yes, 198 MB |
| Drag within 2% on all five cars | **No: 4 of 5** (worst 2.19%) |
| A short training run, timed | Yes: 1 minute per pass over 400 cars |

## The one question

**Keep using the thinned data?** Recommended: **yes**. It is free and ready, and
the blur can be cancelled where it matters: when we score a model, compare its
drag with the drag added up from the true pressure *on the same points*, not only
with the published number. The simple model and the car-picking game use the
published numbers directly, so the blur does not touch them.

The other choice is to thin the original files ourselves and keep more points.
That means downloading about 300 GB instead of 20 GB.

---

# Detail

## 1. PhysicsNeMo on the Orin

| Item | Value |
|---|---|
| PhysicsNeMo | 2.3.0 |
| PyTorch | 2.13.0, CUDA 13.2 build, from download.pytorch.org |
| Warp | 1.20.1 |
| PyTorch Geometric, torch-scatter | 2.8.0.post1, 2.1.2 |
| Python | 3.12.3, in a virtual environment inside `$STUDY_ROOT` |

Full record: [day1/gpu_step.json](day1/gpu_step.json). The environment was also
rebuilt from `requirements.lock` into an empty folder and passed again.

| Model | One GPU step | GPU memory |
|---|---|---|
| Transolver, 8 layers, width 256, 16,384 points | runs | 2.6 GB (32-bit), 1.7 GB (16-bit) |
| MeshGraphNet, 10 layers, width 128, 8,192 points, 8 neighbours | runs, 0.18 s per step | 1.7 GB |

Two things to know:

- PyTorch prints a warning that it has no build for this GPU (the Orin is
  "compute capability 8.7"). Everything we ran worked anyway.
- There is no ready-made `torch-scatter` for this machine and no CUDA compiler,
  so it is built from source with processor-only kernels. MeshGraphNet uses its
  sum, which is plain PyTorch and does run on the GPU. The build takes about 6
  minutes.

## 2. The five cars

Thinned surface files, revision `a7c662e0`. They are taken from the official
training cars, spread from lowest to highest drag, so no test car was looked at.
Each car also brings the 100,000 evenly spaced shape points. File by file:
[day1/cars.json](day1/cars.json).

| Car | Size | Surface points |
|---|---|---|
| run_419 | 34.5 MB | 728,410 |
| run_67 | 41.5 MB | 889,384 |
| run_69 | 36.8 MB | 781,987 |
| run_61 | 44.1 MB | 948,143 |
| run_439 | 41.5 MB | 888,797 |
| **Total** | **198.5 MB** | |

## 3. Drag check

Drag coefficient from pressure plus wall friction, speed 38.889 m/s, reference
area 2.17 m2, compared with `force_mom_constref_all.csv`. "Expected blur" is one
standard error for a random tenth of the surface, estimated from the car's own
points. Raw table: [day1/drag_check.csv](day1/drag_check.csv).

| Car | Recomputed | Published | Difference | Expected blur | Within 2% |
|---|---|---|---|---|---|
| run_419 | 0.2046 | 0.2064 | -0.91% | 1.69% | yes |
| run_67 | 0.2525 | 0.2561 | -1.39% | 1.58% | yes |
| run_69 | 0.2721 | 0.2761 | -1.45% | 1.23% | yes |
| run_61 | 0.3048 | 0.3003 | +1.48% | 1.39% | yes |
| run_439 | 0.3522 | 0.3601 | **-2.19%** | 1.27% | **no** |

Why this is blur and not a mistake:

- On run_439's original surface (8.9 million polygons) the same formula gives
  0.36006 against a published 0.36006
  ([day1/drag_full_mesh_439.json](day1/drag_full_mesh_439.json)).
- All five differences are within 1.8 standard errors, with both signs.
- The thinned areas are the native areas times ten (99.99% of run_439's points
  match, and the totals differ by 0.03%), so no extra scaling is applied.

With blur of this size, five cars out of five passing a 2% mark had only about a
40% chance. This is an estimate from the standard errors above. It was not fixed
by choosing other cars or adjusting the sum.

## 4. Training time

Transolver, position and surface direction in, pressure and wall friction out.
One step is one car at 16,384 random points, so one pass over 400 cars is 400
steps. Run for about 6 minutes on the five cars, stopped once on purpose and
resumed from its checkpoint.

| Measured (8 layers, width 256, 16-bit `bf16`) | Value |
|---|---|
| Time per step | 0.156 s (mean over 1,904 steps) |
| Time per pass, 5 cars | 0.78 s |
| Time per pass, 400 cars (projected) | 62.5 s |
| 100 passes, 400 cars (projected) | **1.7 hours** |
| Training error, first and last 20 steps | 1.09 to 0.18 |

The falling error only shows that the model learns. It is measured on the five
training cars and is not a score. Records:
[day1/training_timing.json](day1/training_timing.json),
[day1/train.log](day1/train.log).

Other sizes and number formats, about 1 minute each
([day1/speed_comparisons.json](day1/speed_comparisons.json)):

| Layers x width | Number format | Seconds per step | 100 passes, 400 cars |
|---|---|---|---|
| 8 x 256 | 32-bit | 0.333 | 3.7 h |
| 8 x 256 | `bf16` | 0.157 | 1.7 h |
| 8 x 256 | `fp16` | 0.155 | 1.7 h |
| 8 x 192 | `bf16` | 0.145 | 1.6 h |
| 12 x 256 | `bf16` | 0.219 | 2.4 h |

Projected for the plan's other runs, from the same measurements:

- Transolver on the 339-car split: about 1.5 hours.
- MeshGraphNet on 400 cars: about 2 hours of model computing. This was timed on
  random points and leaves out building each car's neighbour links and reading
  its data. 16 neighbours was not timed.

Not measured: scoring on the validation cars during training, loading 400 cars
(about 14 GB) into memory, and whether the Orin slows from heat over hours. It
was at about 70 C a few minutes into the run.

## 5. What is on the Orin

Everything is in `$STUDY_ROOT`: the code, a 5 GB environment, the five
cars, the run folders, and 0.7 GB of original files for run_439 used only for the
diagnosis (`data/native`, safe to delete). Nothing is left running.
