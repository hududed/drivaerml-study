# How good are the two models? (24 Dec 2026)

Read time for this part: about 1 minute.

## The answer

**Both neural models predict the air pressure on a car well enough to pass.
Neither predicts drag as well as the simple model, so both fail the drag mark.**

The scores below are on 50 cars that no model saw during training. Each model was
scored on them once, against marks written down before any training.

| Model | What it reads | Pressure error | Drag error |
|---|---|---|---|
| Simple model | 16 design numbers | does not predict pressure | 2.76 (the bar) |
| Transolver | the car's surface | 7.56%, **pass** (mark: 8% or less) | 3.65, **FAIL** (mark: under 2.76) |
| MeshGraphNet | the car's surface | 13.13%, **pass** (mark: under 16%) | 12.55, **FAIL** (mark: under 2.76) |

Drag errors are in drag counts (0.001 of the drag coefficient). The 50 cars run
from 234 to 346 counts.

## Two things to know

1. **Transolver's drag miss depends partly on the yardstick.** The data keeps one
   surface point in ten, which shifts each car's added-up drag. So Transolver is
   scored against the drag of the points it saw, and the simple model against the
   published drag. Put both on one yardstick and each wins on its own: published
   drag, simple 2.76 against Transolver 5.05; same points, Transolver 3.65
   against simple 5.23. The mark stays a fail.
2. **This does not block the car-picking game.** The game uses published drag and
   the simple model's kind of method.

The two trainings took about 6 hours of the Orin's time in all, far less than
first estimated.

---

# Detail

## 1. All scores

Every split and model, including the simple model on the out-of-range cars:
[results.md](results.md). One file per score, with each car:
[scores/](scores/).

| On the 50 test cars | Simple model | Transolver | MeshGraphNet |
|---|---|---|---|
| Pressure error, mean | - | 7.56% | 13.13% |
| Pressure error, middle car | - | 7.47% | 12.91% |
| Pressure error, worst car | - | 8.58% | 20.90% |
| Wall friction error, mean | - | 13.55% | 18.98% |
| Drag error against same points, mean | 5.23 | 3.65 | 12.55 |
| Drag error against published, mean | 2.76 | 5.05 | 13.09 |
| Local drag error, mean | - | 84.9 | 170.1 |
| Share of local error left in the net drag | - | 4.3% | 7.4% |
| Pairs of cars put in the right order, by published drag | 96.7% | 92.8% | 83.4% |
| Pairs of cars put in the right order, by same-points drag | 93.4% | 95.4% | 84.6% |

Pressure error is the relative L2 error over a car's surface points, averaged over
cars. "Local drag error" adds up the size of the drag error at every point. Most
of it cancels in the net number, so a net drag error can look small for the wrong
reason.

## 2. The drag yardstick

On these 50 cars, drag added up from the **true** pressure and friction on the
thinned points differs from the published drag by 3.91 counts on average. A
perfect pressure model trained on this data would therefore score about 3.91
against published drag, worse than the simple model's 2.76. That is why the field
models' mark uses the same points. Day 1 explains the thinning
([day1.md](day1.md)); the same check on all 434 training and validation cars gave
370 within 2% of published
([drag_check_tuning_cars.csv](drag_check_tuning_cars.csv)).

## 3. Training

Both models use starting settings fixed in advance. No settings were tuned afterwards.

| | Transolver | MeshGraphNet |
|---|---|---|
| Layers x width | 8 x 256 | 10 x 128 |
| Surface points per step | 16,384 | 8,192, each linked to its 16 nearest |
| Passes over the 400 training cars | 100 | 100 |
| Time on the Orin | 1.73 h | 4.33 h |
| Peak GPU memory | 1.95 GB | 3.48 GB |
| Validation pressure error, 34 cars | 8.32% (middle car 7.62%) | 14.73% (middle car 14.27%) |

Logs and the error after every five passes are in [main/](main/). The trainer's
own error figure in those logs looks at four samples of each validation car, not
every point, so it differs a little from the judge's.

## 4. Impossible values in the data

Two cars outside the test set hold pressure values that no flow could produce:
validation car run_228 (2 points, down to -98,195) and training car run_60 (1
point, -15,517). For scale, the dynamic pressure of the oncoming air is 756 in
the same units, and none of the other 432 training and validation cars goes past
10,000. On run_228, 100 points hold 93% of the squared error, and the car scores
30% for Transolver when no other validation car is above 10%. It alone lifts Transolver's validation
mean from about 7.66% to 8.32%.

The error measure was left as committed, with every point counted. The test cars
were not inspected; no test car shows a jump of that size (Transolver's worst is
8.58%).

## 5. Against published work

The AB-UPT paper reports 4.81% pressure error for Transolver and 16.13% for a
graph network (Graph U-Net, not MeshGraphNet) on its own random choice of 400
training cars. It trained 500
passes, with air-volume data too, on a much larger GPU, so this is a reference and
not a like-for-like contest.

## 6. After this score

- Done: the shape fingerprint and the car-picking game, in
  [picking_game.md](picking_game.md), and the study write-up in
  [WRITEUP.md](WRITEUP.md).
- Done later: the two neural models on the out-of-range split
  (`geometry_test`), in [geometry_split.md](geometry_split.md).
