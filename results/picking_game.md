# The car-picking game (24 Dec 2026)

Read time for this part: about 2 minutes.

## The answer

**Knowing the 16 design numbers picks a winner in a median of 16 cars, which
passes the mark of 30 or fewer. A learned shape fingerprint takes a median of 35
cars, which misses the mark but still beats random picking.**

This is a replay over 400 simulations that were already finished. No new
simulations were run, and drag was hidden until a car was picked.

![Cars needed to find one of the five lowest-drag cars](picking_game.png)

The numbers behind the chart are in
[picking_game.json](picking_game.json) and in the table below.

| Method | Median cars | Middle half (IQR) | Range found | Starts finding a winner by 30 | By 60 |
|---|---|---|---|---|---|
| Random, exact theory | 52 | 23 to 97 | 1 to 396 | 32.4% | 55.8% |
| Random, 20 simulated starts | 61 | 41 to 110 | 2 to 201 | 4 of 20 | 10 of 20 |
| Gaussian process, 16 design numbers | 16 | 11 to 16 | 2 to 26 | **20 of 20** | 20 of 20 |
| Gaussian process, shape fingerprint | 35 | 16 to 51 | 2 to 54 | 9 of 20 | 17 of 20 |

Random theory: drawing without replacement from 400 cars with 5 winners gives a
mean of 401 / 6 = 66.8 cars, a median of 52 and an IQR of 23 to 97. The 20
simulated random starts are one small sample: their median is 61 and their IQR
is 41 to 110. Three shape-fingerprint starts found no winner by 60 cars and are
marked with open triangles on the chart; their true count is above 60.

## How the game was played

- **Pool:** the 400 official training cars (`full_train`). Drag is the published
  value; the five lowest-drag cars are the winners.
- **Starts:** each start observes 10 random cars, then 5 cars per round, up to 60
  cars. Every method uses the same 20 random starts (seeds `20261224 + start`).
- **Picks:** a Gaussian process with an ARD Matern 5/2 kernel and white noise,
  fitted on the observed cars' drag. Expected Improvement picks 5 cars per round
  with the constant liar trick: after each pick the model is refitted with that
  car's drag set to the best drag seen so far. All five are revealed together.
- **Count:** the position in the picking order of the first winning car. For
  example, a winner in the first follow-up round at pick 2 counts as 12 cars.
- **No cheating with the small splits:** the official 11, 67 and 133-car training
  sets were selected by looking at drag and lift, so the game never uses them; it
  starts from random cars every time.

## The shape fingerprint

A small graph encoder turns one car's shape into 48 numbers. It reads only the
thinned surface positions and directions, never pressure, friction or drag.

- Each car is sampled to 2,048 surface points. Farthest point sampling picks 64
  patch centres; every point joins its nearest centre. Each patch token holds its
  centre, mean surface direction and spread (7 numbers).
- A 3-layer graph network runs over the 64 patches. During training 16 of the 64
  patches are hidden from the encoder, and a decoder recovers each hidden
  patch's mean direction and spread from its location and the encoder output.
- Training used the shapes of the 400 training and 34 validation cars only, 100
  passes, 2.2 s per pass on the Orin, about 4 minutes in all. On the 34
  validation shapes the decoder reached a mean direction cosine of 0.87 and a
  spread error of 0.029 m.
- Before the game the 48 numbers were standardised and reduced by PCA to 16
  components fitted on the 400 shapes (99.38% of the variance), so the Gaussian
  process had the same number of input dimensions as the design-number model.

The fingerprint was chosen and fixed before the game ran; the game settings were
not tuned on the winners.

## Where the numbers came from

The fingerprints were trained on the Orin with
`scripts/start_fingerprint.sh` and exported to a file outside the repository
(no weights or derived data are committed). The game on this Mac was:

```sh
python3 scripts/picking.py --data-dir DATA --fingerprint fingerprints.csv --out results/picking_game.json
python3 scripts/picking_chart.py --results results/picking_game.json --out results/picking_game.png
```

`DATA` holds `manifest.json`, `geo_parameters_all.csv` and
`force_mom_constref_all.csv` from the dataset. The five lowest-drag training runs
are 419, 483, 62, 269 and 131.
