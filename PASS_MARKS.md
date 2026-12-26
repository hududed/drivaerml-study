# Pass marks

Written on 23 Dec 2026, before any model was trained for a result. They do not
change after the first training run. Results are published whether they pass or
not.

The only training before this file was a six minute speed test on five training
cars. It was not scored.

## The marks

All marks are on the **50 test cars** of the official `full` split, and each
model gets **one** score on them.

| Model | Pressure mark | Drag mark |
|---|---|---|
| Transolver | error 8.0% or less | beats the simple model |
| MeshGraphNet | error under 16.0% | beats the simple model |
| Simple model (16 design numbers) | none, it predicts drag only | none, it is the bar |
| Picking game (later) | - | finds one of the five best cars after 30 cars or fewer (random needs about 67) |

## What the words mean

- **Pressure error:** for each car, the relative L2 error of surface pressure
  over all its thinned points; then the average over the cars.
- **Drag error:** the mean absolute error of a car's drag coefficient, in drag
  counts (0.001 of Cd).
- **Simple model:** a Gaussian process or a random forest from the 16 design
  numbers, fitted on the 400 training cars' published drag. Whichever of the two
  has the lower drag error on the 34 validation cars is "the simple model".
- **Beats the simple model:** the model's drag error against the drag added up
  from the true fields on the same thinned points is strictly lower than the
  simple model's drag error against the published drag.

## Why the drag mark compares those two numbers

The thinned data keeps one surface point in ten, which blurs each car's drag by
about 1.5%. A model that predicts the fields is scored against the same points,
so the blur cancels. The simple model never sees points; it predicts the
published drag, which has no blur. Each is measured against its own clean target,
so neither is helped or hurt by the blur. Both numbers are reported for every
model.

## Rules of the judge

- Only `scripts/judge.py` reads the test cars. Training and tuning use the 400
  training cars and look at the 34 validation cars.
- A model's test score is written once. The judge refuses to write it again, and
  refuses to score a run that has not finished.
- Out-of-range scores (the 97 `geometry_test` cars) come from models trained on
  `geometry_train`. 81 of those 97 cars are in the main training set, so models
  from the main split are never scored on them. No mark is set for this split.

## The out-of-range split (24 Dec 2026, before any training on it)

This section was added before any neural model was trained on `geometry_train`.
It sets the marks for the out-of-range test and replaces the earlier line that
said no mark was set for this split.

- **Training cars:** the 339 `geometry_train` cars in the dataset manifest.
- **Progress-report validation:** the training scripts require a validation
  set, so 34 of those 339 cars are held out for progress reports only. They are
  chosen with seed 0, the trainer's own seed (`torch.manual_seed(0)` in
  `scripts/train.py`), by
  `torch.randperm(339, generator=torch.Generator().manual_seed(0))[:34]` over
  the 339 sorted car numbers: runs 42, 50, 55, 61, 64, 86, 92, 100, 108, 145,
  148, 168, 192, 234, 286, 300, 302, 310, 313, 320, 331, 335, 344, 346, 360,
  394, 401, 405, 414, 432, 448, 471, 483 and 488. The other 305 cars train the
  neural models; the 34 held-out cars are not used for training or the final
  score.
- **Test cars:** the 97 `geometry_test` cars, scored once per model.
- **Simple model and drag bar:** the Gaussian process on the 16 design numbers,
  fitted on the 339 `geometry_train` cars' published drag, as already recorded
  on this split.
- **Pressure marks:** Transolver error 8.0% or less; MeshGraphNet error under
  16.0%, measured the same way as on the main split.
- **Drag mark:** a neural model beats the simple model when its drag error
  against the drag added up from the true fields on the same thinned points is
  strictly lower than the Gaussian process's drag error against the published
  drag on the 97 cars. Both numbers are reported for every model.

Results are reported whatever they are, and no setting is changed after seeing
any score.

## The other six official lists (25 Dec 2026, before any scoring on them)

Added before the simple model was scored on the `medium`, `scarce`,
`super_scarce`, `high_drag`, `low_drag` and `rear_separation` lists. Only the
Gaussian process on the 16 design numbers is scored; no neural model is trained.

- **Model:** the Gaussian process of `scripts/simple_model.py`, with no setting
  changed, fitted on each list's own `_train` cars' published drag.
- **Test:** each list's `_test` cars, scored once.
- **Error:** mean absolute difference from the published drag, in drag counts.
- **Mark:** pass when the error is no more than 0.5 counts above the median
  entry on the same list in the public leaderboard release
  [fluidsbench-dec2026-v2](https://fluidsbench.org/releases/fluidsbench-dec2026-v2/).
  The medians were worked out from each entry's published drag for each test car,
  over every entry on that list.

| List | Training cars | Test cars | Entries | Leaderboard median | Mark: at most |
|---|---|---|---|---|---|
| medium | 133 | 50 | 7 | 3.257 | 3.757 |
| scarce | 67 | 50 | 8 | 3.990 | 4.490 |
| super_scarce | 11 | 50 | 9 | 15.010 | 15.510 |
| high_drag | 339 | 97 | 5 | 5.171 | 5.671 |
| low_drag | 339 | 97 | 5 | 2.460 | 2.960 |
| rear_separation | 339 | 97 | 5 | 2.689 | 3.189 |

Misses are reported the same way as passes.

## Repeat trainings on the main split (26 Dec 2026, before any of them ran)

Each neural model was trained once, so its scores mix skill with luck. Both are
trained four more times on the main split.

- **What changes:** the seed only (1, 2, 3 and 4; the first run is seed 0). It sets
  the starting weights, the order of the cars and the surface points drawn at each
  step. Cars, settings, passes and code stay the same.
- **Test:** each finished run is scored once on the 34 validation cars and once on
  the 50 test cars. Every run is reported. No run is dropped, repeated or stopped
  because of its error.
- **What is reported:** for each model, the mean and the standard deviation
  (dividing by 4) over the five runs, of the pressure error and of both drag errors,
  and how many of the five runs pass each mark.
- **The marks do not change.** The first run's pass or fail stays the recorded
  result, whatever the repeats show.
- **One extra number:** the drag error of the average of the five runs' predictions,
  because leaderboard entries average several networks. Drag adds up linearly from
  the fields, so this is worked out from the saved scores without another look at
  the test cars. No mark is set for it.
- **If training stops early:** the seeds are trained in order, both models for each
  seed. The report then uses the runs that finished and says how many there are.

## Two more datasets, more simple models and more picking starts (26 Dec 2026, before any of these scores)

Added before any model was scored on a test car of AhmedML or WindsorML, before the
new simple models were scored on any test car, and before the larger picking game
was run. The code was tried only on DrivAerML's training and validation cars and on
the first picking game's 20 starts. No setting is changed after seeing a score, each
model is scored once per list, and misses are reported the same way as passes.

### The Gaussian process on two more datasets

[AhmedML](https://huggingface.co/datasets/neashton/ahmedml) has 500 simulations of a
plain car-like block with 8 published design numbers.
[WindsorML](https://huggingface.co/datasets/neashton/windsorml) has 355 of a simplified
car with 7, and 344 in its current official lists. Only their small tables of design
numbers and drag are used.

- **Model:** the Gaussian process of `scripts/simple_model.py`, no setting changed, on
  every design number each dataset publishes.
- **Drag:** the published coefficient with one fixed reference area, as on DrivAerML.
- **Lists:** all eight official lists of each dataset (WindsorML's version 2).
- **A missing row:** AhmedML publishes no design numbers for run_500, so that car is
  left out wherever it appears: from the training cars of five lists and from the test
  cars of `image_wake`. The leaderboard medians below leave it out of the test too.
- **Mark:** the rule already used on DrivAerML's other six lists. Pass when the error
  is no more than 0.5 counts above the median leaderboard entry on the same list.
- **Which true drag:** on WindsorML the leaderboard scores its entries against drag
  added up from the surface data, which differs from the published drag by about 2.5
  counts on average. Entries are compared with the truth they were built for, and the
  Gaussian process with the published drag it learns from. This makes the medians
  lower, so the marks are harder. The Gaussian process's error against the
  leaderboard's truth is reported as well, without a mark.

| Dataset | List | Training cars | Test cars | Entries | Leaderboard median | Mark: at most |
|---|---|---|---|---|---|---|
| AhmedML | full | 399 | 50 | 12 | 8.624 | 9.124 |
| AhmedML | medium | 132 | 50 | 10 | 10.709 | 11.209 |
| AhmedML | scarce | 66 | 50 | 10 | 15.875 | 16.375 |
| AhmedML | super_scarce | 11 | 50 | 10 | 28.412 | 28.912 |
| AhmedML | geometry | 349 | 100 | 6 | 9.836 | 10.336 |
| AhmedML | high_drag | 349 | 100 | 6 | 34.844 | 35.344 |
| AhmedML | low_drag | 350 | 100 | 6 | 7.085 | 7.585 |
| AhmedML | image_wake | 350 | 99 | 6 | 63.422 | 63.922 |
| WindsorML | full | 276 | 35 | 8 | 10.122 | 10.622 |
| WindsorML | medium | 90 | 35 | 7 | 13.123 | 13.623 |
| WindsorML | scarce | 45 | 35 | 7 | 15.431 | 15.931 |
| WindsorML | super_scarce | 7 | 35 | 7 | 42.462 | 42.962 |
| WindsorML | geometry | 239 | 71 | 5 | 19.338 | 19.838 |
| WindsorML | high_drag | 239 | 70 | 5 | 41.792 | 42.292 |
| WindsorML | low_drag | 242 | 67 | 5 | 11.465 | 11.965 |
| WindsorML | image_wake | 239 | 71 | 5 | 12.135 | 12.635 |

The entries' errors are in `results/leaderboard_other_datasets.json`.

### Four more simple models

- **Models:** a straight-line fit (ordinary least squares), a quadratic fit with a ridge
  penalty, k nearest neighbours, and the random forest already used on two lists. The
  code is `scripts/simple_models.py`. The penalty and the number of neighbours are
  chosen by cross-validation on each list's own training cars.
- **Lists:** all eight lists of all three datasets, published drag, one score each.
- **No mark is set.** The question is whether the main result depends on the Gaussian
  process. On DrivAerML's main list the difference between each model and the Gaussian
  process is reported with its 95% range from redrawing the test cars 10,000 times. If
  a range includes zero, the text says that model is level with the Gaussian process.

### The picking game with 200 new starts

- **Starts:** numbers 20 to 219. The first game used 0 to 19. The rules are the same:
  10 random cars, then 5 per round, up to 60, count to the first of the five
  lowest-drag cars in the pool.
- **Pools:** each dataset's official `full` training cars: 400 (DrivAerML), 399
  (AhmedML) and 276 (WindsorML).
- **Pickers:** the first game's picker (a Gaussian process and Expected Improvement) on
  the design numbers; the same Gaussian process taking the five lowest predicted drags;
  a straight-line fit and a random forest doing the same; and, on DrivAerML only, the
  first game's picker on the shape fingerprint. The code is `scripts/picking_more.py`.
- **Mark, for the first game's picker on the design numbers:** a median of 30 cars or
  fewer on DrivAerML and AhmedML, as before, and of 20 or fewer on WindsorML, the same
  share of its smaller pool. The other pickers have no mark.
- **What is reported:** the median with its 95% range from redrawing the starts, and the
  share of starts that find a winner by the mark, beside blind picking worked out
  exactly.
- **Software:** scikit-learn 1.8.0, as pinned in `requirements.txt`. The first game ran
  on 1.4.2. Its code gives the same medians for the design numbers on both versions (16),
  and 31 instead of 35 for the fingerprint on 1.8.0, because the kernel fit stops at
  slightly different points. The recorded result of the first game stays 35.

## A correction for WindsorML (26 Dec 2026, after its first scores, before the second)

The section above promised every design number each dataset publishes. For WindsorML
that was not done. Its paper names seven design parameters, but the dataset's summary
table (`geo_parameters_all.csv`) leaves one out: `ratio_length_front_rear`, a
ratio of front to rear lengths. It is only in each simulation's own small file. The gap
was found after the first scores, while checking why the error was so large.

- **The first scores stay on record** as `results/scores/windsorml_*`: the Gaussian
  process missed its mark on all eight lists and passed the picking mark.
- **What is run again:** all five simple models on the eight WindsorML lists and the
  picking game on its pool, with the missing column added. Nothing else changes: same
  models, settings, lists, starts and marks. Score files are named
  `windsorml-complete_*`.
- **This is a second look** at WindsorML's test cars. It is reported as one, beside the
  first scores, whichever is better.
- **The other datasets are complete.** Every AhmedML simulation's own file was compared
  with its summary table: the same eight columns and the same values. DrivAerML's table
  has all 16 numbers its paper names.
