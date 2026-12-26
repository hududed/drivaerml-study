# Scores

Written by `scripts/judge.py table` from the files in `scores/`. Drag errors are mean absolute errors in drag counts (0.001 of Cd).

## Main split: 50 test cars

| Model | Pressure error | Drag, same points | Drag, published | Local drag error | Pressure mark | Drag mark |
|---|---|---|---|---|---|---|
| gaussian-process-chosen | - | - | 2.84 | - | - | - |
| gaussian-process | - | 5.23 | 2.76 | - | - | the bar to beat |
| meshgraphnet | 13.13% | 12.55 | 13.09 | 170.1 | < 16.0%: pass | below 2.76: FAIL |
| random-forest | - | 9.49 | 8.40 | - | - | - |
| transolver | 7.56% | 3.65 | 5.05 | 84.9 | <= 8.0%: pass | below 2.76: FAIL |

## Main split: 34 validation cars (used for tuning)

| Model | Pressure error | Drag, same points | Drag, published | Local drag error | Pressure mark | Drag mark |
|---|---|---|---|---|---|---|
| gaussian-process | - | 3.81 | 1.79 | - | - | the bar to beat |
| meshgraphnet | 14.73% | 12.62 | 13.45 | 164.4 | - | - |
| random-forest | - | 7.44 | 5.69 | - | - | - |
| transolver | 8.32% | 4.28 | 5.24 | 82.5 | - | - |

## Out-of-range split: 97 `geometry_test` cars

| Model | Pressure error | Drag, same points | Drag, published | Local drag error | Pressure mark | Drag mark |
|---|---|---|---|---|---|---|
| gaussian-process | - | 4.70 | 2.99 | - | - | the bar to beat |
| meshgraphnet | 15.51% | 17.03 | 17.52 | 200.7 | < 16.0%: pass | below 2.99: FAIL |
| random-forest | - | 13.40 | 13.20 | - | - | - |
| transolver | 9.12% | 6.21 | 6.85 | 106.7 | <= 8.0%: FAIL | below 2.99: FAIL |

## Out-of-range split: 48 `geometry_val` cars (simple model selection only)

| Model | Pressure error | Drag, same points | Drag, published | Local drag error | Pressure mark | Drag mark |
|---|---|---|---|---|---|---|
| gaussian-process | - | 3.99 | 2.27 | - | - | the bar to beat |
| random-forest | - | 8.21 | 6.88 | - | - | - |
