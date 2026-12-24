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
