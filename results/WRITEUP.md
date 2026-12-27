# Which car should we simulate next? (25 Dec 2026, later checks added 26 Dec)

Read time for the plain part: about 18 minutes. The full detail follows it.

## The answer in plain words

**Two neural models predict surface air pressure on a car well enough to pass their marks. Neither of our two neural models predicts drag (the air resistance pushing the car back) as well as a simple Gaussian process that sees only the car's 16 design numbers. In a replay over 400 finished simulations, picking with a Gaussian process on those 16 numbers found one of the five lowest-drag cars after a median of 16 cars; a learned shape fingerprint took 35; the yardstick, blind picking with no model (random names drawn from a hat), averages about 67.**

Much larger neural networks on a public leaderboard are closer on the same 50 test cars, by about half a drag count, after hundreds of hours of training on graphics cards. On six further official lists, the Gaussian process passes its mark on three and misses on three. Its strength is cost: it trains in 16 seconds on a laptop, against hundreds of graphics-card hours for the most accurate network. A still simpler model, a quadratic fit, does equally well (2.75 counts) in about 0.01 seconds. With only 67 training cars it placed 2nd of 9 (6th of 8 with 133, and it failed badly with 11).

**Later checks set limits to this.** On two more public datasets with simpler car shapes, the same Gaussian process passes its mark on only 1 of 16 lists. Picking still works on all three datasets, from 200 new starts on each, and a straight-line fit picks about as well. See [Later checks](#later-checks-two-more-datasets-more-simple-models-more-starts).

On unusual shapes held out of training, both neural models got worse and the Gaussian process stayed at about 3 drag counts.

No new fluid simulations were run: the picking game replays finished ones, with drag hidden until a car is picked.

![The whole study in one picture](figures/pipeline.png)

*Figure 1. The study end to end, with the main-split results. The two neural models are scored on test cars; the two Gaussian-process inputs also play the picking game.*

## Primers

### What is a car aerodynamics simulation (CFD), and why is each one expensive?

A CFD (computational fluid dynamics) simulation solves how air flows around one car shape. Each shape needs its own run: DrivAerML's meshes have about 160 million cells, and its paper reports a typical simulation took around 40 hours on 1,536 computing cores. Because runs are expensive, choosing the most promising next shape matters. This study ran no new simulations; it used the 484 finished ones.

### Drag, the drag coefficient (Cd), and drag counts

Drag is the backward force of air on a moving car. The drag coefficient Cd divides out air density, speed squared and frontal area so shapes can be compared; lower is better. One drag count is 0.001 of Cd, so 10 counts = 0.010 Cd. The DrivAerML paper says car makers want a design change's drag predicted to 1 to 2 counts, and itself aimed for ±1.5 counts. The 50 test cars run from 234 to 346 counts (Cd 0.234 to 0.346).

### Surface pressure and wall friction

Pressure pushes straight against each bit of surface: high at the front where air slows, low (suction) over the windscreen and roof where it speeds up. Wall friction rubs along the surface. Drag is the sum of both, and pressure is the larger part here. The picture colours one training car (run_419) by pressure coefficient Cp: pressure relative to the oncoming air divided by ½ x air density x speed squared, with no units. On this car pressure gives 181.0 drag counts and friction 23.6, total 204.6 on the thinned points (published 206.4).

![Surface pressure on one real DrivAerML car](figures/surface_pressure.png)

*Figure 2. Surface pressure coefficient on training car run_419. Colours are clipped to -1.2 and +1.0; the full range on this car is -2.96 to +1.21. The thinned data has points but no mesh, so the picture draws each point as a small disc on the surface. Adapted from DrivAerML ([Ashton et al., 2024](https://arxiv.org/abs/2408.11969)), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

### The 16 design numbers

All DrivAerML cars morph one baseline notchback using 16 numbers. Values are changes from the baseline; ranges are from the dataset paper (mm, except pitch in degrees).

| Design number | What it changes | Range |
|---|---|---|
| Vehicle_Length | Overall length | -150 to +200 mm |
| Vehicle_Width | Overall width | -100 to +100 mm |
| Vehicle_Height | Overall height | -100 to +100 mm |
| Front_Overhang | Body ahead of the front axle | -150 to +100 mm |
| Front_Planview | Front outline seen from above | -75 to +75 mm |
| Hood_Angle | Bonnet slope | -50 to +50 mm |
| Approach_Angle | Underside angle at the front | -40 to +30 mm |
| Windscreen_Angle | Windscreen slope | -150 to +150 mm |
| Greenhouse_Tapering | How much the cabin tapers | -100 to +100 mm |
| Backlight_Angle | Rear window slope | -100 to +200 mm |
| Decklid_Height | Boot lid height | -50 to +50 mm |
| Rearend_tapering | How much the rear narrows | -90 to +70 mm |
| Rear_Overhang | Body behind the rear axle | -150 to +100 mm |
| Rear_Diffusor_Angle | Rear diffuser angle | -50 to +50 mm |
| Vehicle_Ride_Height | Body height above the road | -50 to +50 mm |
| Vehicle_Pitch | Nose-up or nose-down tilt | -1 to +1 degree |

![Three training cars that differ a lot](figures/shape_comparison.png)

*Figure 3. Three training cars at the same scale: lowest drag (run_419), middle (run_293) and highest drag (run_439), with their main changes from the baseline. Adapted from DrivAerML ([Ashton et al., 2024](https://arxiv.org/abs/2408.11969)), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

### The four models in two or three sentences each

- **Gaussian process (the simple model).** A smooth guesser: predicts a new car's drag by blending known cars, and says how unsure it is. It reads only the 16 design numbers; its test error is 2.76 counts in published drag, the bar to beat.
- **Transolver.** A neural network: reads surface positions and directions, predicts pressure and wall friction at each point, and sums them to drag. Pressure passes (7.56%, mark 8.0% or less); drag fails (3.65 counts on the same points, 5.05 on published drag, bar 2.76).
- **MeshGraphNet.** A graph neural network: links each sampled surface point to its 16 nearest neighbours, then predicts pressure and friction there. Pressure passes (13.13%, mark under 16.0%); drag fails (12.55 on the same points, 13.09 published).
- **Shape fingerprint.** Trained on shapes only, never drag or pressure: splits a car's surface into 64 patches, learns to fill in 16 hidden patches, and squeezes the shape into 48 numbers, reduced to 16 for the Gaussian process. It is the fallback when only a shape is known; picking with it took a median of 35 cars.

### The picking game, step by step

The game replays the 400 training cars with published drag hidden; the five lowest-drag cars are winners. Each start reveals 10 random cars, then the picker names 5 cars to "simulate", the replay reveals their real drag, and counting stops at the first winner (at most 60 cars; 20 starts shared by every method). Blind picking with no model, like names drawn from a hat, means drawing without replacement from 400 cars with 5 winners; it is the yardstick and needs 401 / 6 = 66.8 cars on average (median 52). It is not the random forest, which appears only once, as the simple model's losing alternative (5.69 against 1.79 counts on the 34 validation cars). In the replay, 16 design numbers took a median of 16 cars (all 20 starts by 30, the pass mark of 30 or fewer); the shape fingerprint took 35 (9 of 20 by 30); simulated blind starts took 61.

![How one start of the picking game works](figures/picking_game_steps.png)

*Figure 4. One start of the picking game.*

### What was tuned, and what was fixed in advance

Sizes, learning rates and passes were fixed in advance; nothing changed after a score. For the models in this table the 34 validation cars were used for one choice only: Gaussian process (1.79 counts) against 5.69 for the other simple-model candidate. They were used once more, later, in the section "Can the simple model do better?" below. Early timing runs tried other sizes, for speed, not accuracy.

| Model | Settings | How it was chosen |
|---|---|---|
| Transolver | 8 layers x 256; 16,384 surface points per step; 100 passes; peak learning rate 0.001; AdamW weight decay 0.05; 5% warmup then cosine to 1%; gradient clip 1.0; 16-bit (bfloat16) | Fixed in advance (starting settings) |
| MeshGraphNet | 10 layers x 128; 8,192 points per step, each linked to its 16 nearest (edge scale 0.1 m); 100 passes; same learning rate and optimizer as Transolver | Fixed in advance (8 neighbours were timed early on, for speed only) |
| Gaussian process | 16 standardized design numbers; constant x Matern 5/2 (one length scale per input) + white noise; target normalized; 4 kernel restarts; seed 0 | Model class chosen on 34 validation cars (Gaussian process 1.79 against 5.69 counts for the other candidate); rest fixed in advance |
| Field models (data) | One surface point in ten, as supplied (~880,000 per car) | Fixed by the dataset, not tuned |
| Shape fingerprint | 2,048 points -> 64 patches (7 numbers each, 8 nearest linked); 3 graph layers, width 96; 48 numbers -> 16 by PCA (99.38% of variance); 16 of 64 patches hidden; decoder recovers hidden direction and spread | Fixed before the game |
| Shape fingerprint training | 400 training + 34 validation shapes only; 100 passes; batch 8; peak 0.001; AdamW weight decay 0.0001; 5% warmup, cosine to 10%; clip 1.0; 16-bit; about 4 minutes on the Orin | Fixed before the game; validation shapes reported only (direction cosine 0.87, spread error 0.029 m) |
| Picking game | 20 starts; 10 random cars then 5 per round; up to 60 cars; picker Gaussian process: Matern 5/2 + white noise, Expected Improvement, constant liar, no restarts | Fixed before the game, not tuned on winners |
| All models | Any setting not listed above | Left at the published default (PhysicsNeMo 2.3.0, scikit-learn) |

Nothing was tuned on the test cars: the test cars of each split were read once per model after the marks were written in `PASS_MARKS.md`; the 34 validation cars were used only for the simple-model choice, progress reports and the later search for a better simple model; the fingerprint and game settings were fixed before the game.

## Unusual shapes: the out-of-range split

The dataset also has a harder split: 97 `geometry_test` cars picked as unusual
shapes, with models trained only on the 339 `geometry_train` cars. The marks and
the training cars were written into [PASS_MARKS.md](../PASS_MARKS.md) before any
training. The neural models trained on 305 of the 339 cars (34 held out for
progress reports); the Gaussian process was fitted on all 339. No setting was
changed, and each model was scored once.

**Transolver misses its pressure mark here and MeshGraphNet passes it. Neither
beats the Gaussian process on drag.**

![Main split against the out-of-range split](figures/geometry_split.png)

*Figure 5. Errors on the main split and the out-of-range split; lower is better.
The Gaussian process is scored against published drag and the neural models
against the drag of their own thinned points. Its error is the bar they must
beat: 2.76 counts on the main split, 2.99 out of range.*

| Model | Pressure error, main / out-of-range | Drag error, same points | Drag error, published |
|---|---|---|---|
| Gaussian process | - | 5.23 / 4.70 | 2.76 / 2.99 |
| Transolver | 7.56% / 9.12% | 3.65 / 6.21 | 5.05 / 6.85 |
| MeshGraphNet | 13.13% / 15.51% | 12.55 / 17.03 | 13.09 / 17.52 |

"Out-of-range" is the dataset's name for the split. In design numbers the cars
are not far out: 75 of the 97 lie inside all 16 ranges of the 339 training cars,
21 are outside one range and 1 is outside two. Run details are in
[geometry_split.md](geometry_split.md).

## Two traps in the official split

The smaller official training sets (11, 67 and 133 cars) are not random: they were chosen to spread across drag, lift and geometry numbers (the 67-car set holds 2 of the 5 lowest-drag cars), so the game starts from random cars among all 400 training cars instead. Also, 81 of the 97 out-of-range `geometry_test` cars are already in `full_train`, so a fair out-of-range score needs models trained separately on the 339 `geometry_train` cars, as in the section above.

![Two traps in the official split](figures/split_traps.png)

*Figure 6. A: published drag of the cars in each official training set; the smaller sets were chosen to cover both extremes. B: overlap between the out-of-range test cars and the main training set. From DrivAerML ([Ashton et al., 2024](https://arxiv.org/abs/2408.11969)), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

## What others have done, and what is different here

**Most recent studies train large neural networks to predict the air flow over a car, then add up the drag from it. On the same 50 test cars, the best of them is about half a drag count closer than the Gaussian process used here, which reads only 16 design numbers. The two small neural models trained in this study are well behind both. On six further official lists the Gaussian process is mixed: it passes its mark on three and misses on three. We found no earlier study on this dataset that reports so plain a baseline, or that tests how much a drag model helps to choose the next car to simulate.**

### A shared test

[DrivAerML](https://arxiv.org/abs/2408.11969) holds 484 finished simulations of one car model reshaped with 16 design numbers, and its data page gives official lists of training and test cars. [FluidsBench](https://fluidsbench.org/releases/fluidsbench-dec2026-v2/), a public leaderboard, uses the same lists and publishes every entry's drag for every test car. So entries can be compared directly with this study: same 400 training cars, same 50 test cars, same published drag. We calculated the errors below from those files. The entrants ran their own models; the leaderboard did not re-run them.

| Method | Learns from | Predicts | Drag error (counts) |
|---|---|---|---|
| Transolver, 5 large networks averaged (FluidsBench) | 400 cars, surface data | pressure, friction | 2.19 |
| GeoTransolver, 10 large networks averaged (FluidsBench) | 400 cars, surface data | pressure, friction | 2.29 |
| **Gaussian process (this study)** | 400 cars, 16 design numbers | drag only | **2.76** |
| Stochos DIM-GP (FluidsBench) | 400 cars, 16 design numbers, surface and air data | pressure, friction, air flow | 2.80 |
| GeoTransolver, drag directly ([Jia et al.](https://arxiv.org/abs/2607.17297)) | 400 cars, 8,192 surface points each | drag only | 4.97 |
| **Transolver, 1 small network (this study)** | 400 cars, one surface point in ten | pressure, friction | **5.05** |
| **MeshGraphNet, 1 small network (this study)** | 400 cars, one surface point in ten | pressure, friction | **13.09** |
| [AB-UPT](https://arxiv.org/abs/2502.09692) | 400 cars, its own random choice | pressure, friction, air flow | other test cars, R² 0.963 |
| [Transolver-3](https://arxiv.org/abs/2602.04940) | 400 cars, its own random choice | pressure, friction, air flow | other test cars, R² 0.972 |

*Drag error is the mean over the 50 shared test cars. The last two rows used other test cars, so they cannot be compared; R² scores how closely predictions follow the truth, and 1 is perfect.*

![Mean drag error of eleven models on the same 50 test cars](figures/related_work_drag_error.png)

*Figure 7. Every full-training-set entry in the leaderboard's December 2026 release, beside this study's three models. Training hours are the entrants' own figures, for the networks that predict the surface, on different graphics cards, so they show scale only.*

### Accuracy beside training cost

Three of the thirteen models are on the best-for-its-cost line: a quadratic fit
(2.75 counts, 0.01 seconds), PhysicsX (2.29, 323 hours) and the five large
Transolver networks (2.19, 359 hours). The quadratic fit was added on 26 December
as a check. It uses the 16 design numbers, their squares and their pairwise
products. The Gaussian process (2.76, 16 seconds) sits 0.01 counts above the line,
which is too small a gap to call either one better. The same goes for Stochos
DIM-GP (2.80), the only leaderboard entry that trains in under one hour.

The simple model sits about half a count behind the best entry (2.76 against
2.19) and trains in 16 seconds on a laptop, against hundreds of graphics-card
hours for each of the five entries with the lowest error. It is not the only
cheap entry: two leaderboard entries reach a similar error, 2.75 after 7 hours
and 2.80 after 0.4 hours. The small neural models of this study are both slower
to train and less accurate than the simple model. We do not divide error by time:
such a ratio rewards a model for being fast even when it is wrong.

With fewer training cars the picture is mixed. With 67 training cars the simple
model placed 2nd of 9; with 133 it placed 6th of 8; with 11 it failed badly
(35.91 counts against a leaderboard median of 15.01).

All nine leaderboard entries on this list publish their training time: the eight
in the December 2026 release and [NVIDIA CANTO](https://github.com/FluidsBench/fluidsbench-submission/tree/main/submissions/drivaerml/nvidia-canto-drivaerml-full-v1),
added to the leaderboard's repository and not in that release. For the
Transolver, GeoTransolver and GLOBE entries the hours count only the networks
that predict the car's surface, which is where drag comes from; with their air
volume networks they are 1,084, 1,231 and 1,424 hours. One paper entry is left
out because it publishes no training time:
[Jia et al.](https://arxiv.org/abs/2607.17297) (4.97 counts). One more is not
plotted because it gives a percentage and not counts:
[Jing et al.](https://arxiv.org/abs/2612.23272) report 1.01% drag error after 17
graphics-card hours with 399 training cars, where the simple model has 0.94%.
Studies scored on other test cars are not plotted.

![Drag error against training time](figures/training_cost.png)

*Figure 8. Mean drag error on the 50 shared test cars against training time, on a
log scale: all thirteen models (A) and a zoom on the ten between 2 and 3 counts
(B). The orange line is the best for its cost (the Pareto front): no model
that trains as fast or faster is more accurate. The quadratic fit is the cheapest
model on that line, and the Gaussian process is level with it.
The numbers for each point are in [training_cost.csv](training_cost.csv), with
their sources.*

### Can the simple model do better?

**Not with the changes tried here. The best of ten variations, picked without the
test cars, has 2.84 counts of error on those 50 cars, against 2.76 for the current model. The
headline and Figure 8 stay as they were.**

Figure 8 raises the question: could a better Gaussian process reach the error of the
large networks (2.19 to 2.29 counts) and still train in minutes on a laptop? We wrote
down ten variations and a rule for picking one before scoring any of them. Each was
scored on 434 cars it had not been fitted on: the 400 training cars by 10-fold
cross-validation (fit on nine tenths, predict the last tenth, ten times over) and the
34 validation cars. The lowest mean error wins; within 0.02 counts, the simpler one
wins.

| Model | Cross-validation, 400 cars | Validation, 34 cars | Score, all 434 |
|---|---|---|---|
| Current model (Matern 5/2 kernel) | 2.273 | 1.795 | 2.236 |
| RBF kernel, which assumes a smoother drag | 2.386 | 1.913 | 2.349 |
| Straight-line fit, then Matern on what is left | 2.243 | 1.957 | 2.220 |
| Straight-line fit, then RBF on what is left | 2.267 | 2.034 | 2.248 |
| Drag and lift learned together, Matern | 2.458 | 1.869 | 2.412 |
| Drag and lift learned together, RBF | 2.469 | 2.037 | 2.435 |
| Average of the first four | 2.249 | 1.884 | 2.220 |
| **Bag of ten, Matern (the pick)** | 2.225 | 1.866 | **2.197** |
| Bag of ten, RBF | 2.338 | 1.895 | 2.303 |
| Design numbers and shape fingerprint, one shared length for the fingerprint | 2.261 | 1.795 | 2.224 |
| Design numbers and shape fingerprint, one length per number | 2.337 | 1.874 | 2.300 |

*Mean drag error in counts, lower is better. No test car is used in this table.*

The pick is a bag: ten copies of the current model, each fitted on a random 80% of
the cars, with their predictions averaged. It was scored once on the 50 test cars and
came out 0.08 counts worse than the current model, after 27 seconds of training.
Redrawing the 50 cars at random puts that gap between -0.04 and +0.21 counts, so the
two are level and nothing was gained. On the smaller lists, also scored once, the
pick has 3.33 counts against 3.37 with 133 training cars, and 3.97 against 3.63 with
67. Neither gap is clear of chance.

All eleven models score between 2.197 and 2.435, so changing the form of the Gaussian
process moves the error very little. The half count to the best networks may need
more information about each car, or more simulated cars; we did not test either. The
search began after the current model's 2.76 was known, but no test score was used in
it. The list, the rule and the results are in [gp_candidates.md](gp_candidates.md).

### The other six official lists

The dataset has eight official lists. The two above are the ones this study first
used; the Gaussian process was then scored once on each of the other six, with
marks written first: no more than 0.5 counts above the middle (median)
leaderboard entry on the same list. No neural model was trained for these.

| List | Training cars | Test cars | Gaussian process | Leaderboard median | Mark: at most | Result | Place |
|---|---|---|---|---|---|---|---|
| medium | 133 | 50 | 3.37 | 3.26 | 3.76 | pass | 6th of 8 |
| scarce | 67 | 50 | 3.63 | 3.99 | 4.49 | pass | 2nd of 9 |
| super_scarce | 11 | 50 | 35.91 | 15.01 | 15.51 | **miss** | 8th of 10 |
| high_drag | 339 | 97 | 4.19 | 5.17 | 5.67 | pass | 3rd of 6 |
| low_drag | 339 | 97 | 3.33 | 2.46 | 2.96 | **miss** | 6th of 6 |
| rear_separation | 339 | 97 | 3.51 | 2.69 | 3.19 | **miss** | 5th of 6 |

*Drag error in counts, lower is better. Place counts the Gaussian process among
the leaderboard's entries on that list.*

It passes on the medium, scarce and high-drag lists, and on the scarce list only
one entry is closer. It misses on three. With 11 training cars for 16 design
numbers it fails outright (35.91 counts). On the low-drag list every entry is
closer. On the rear-separation list it is 0.82 counts above the median. So the
close result on the main split does not carry over to every way of choosing the
training cars. Details are in [other_lists.md](other_lists.md).

### Later checks: two more datasets, more simple models, more starts

**The close result does not carry over to two simpler car shapes. Picking does.**
The rules and marks for these checks were committed first, and every score is in
[more_models.md](more_models.md).

- **Two more datasets.** [AhmedML](https://arxiv.org/abs/2407.20801) reshapes a
  plain block, [WindsorML](https://arxiv.org/abs/2407.19320) a simplified car. With
  the same kind of mark, the Gaussian process passes on 1 of 8 AhmedML lists and
  none of 8 WindsorML lists.
- **Why.** On DrivAerML a plain straight-line fit already explains 96% of the
  differences in drag between test cars. On AhmedML it explains 76%, and on
  WindsorML 32%. The less simply drag follows the design numbers, the further the
  simple model falls behind the networks.
- **Other simple models.** On DrivAerML's main list a quadratic fit is level with the
  Gaussian process (2.75 against 2.76 counts).
- **Very few cars.** On the official list with 11 training cars a straight-line fit has
  14.19 counts against 35.91. That says little about the models, because the result
  depends on which 11 cars are used. Over 100 random draws of 11 training cars the two
  are equally good, and the Gaussian process swings from 9 to 32 counts
  ([few_cars.json](few_cars.json)).
- **Picking from 200 new starts.** The Gaussian process finds one of the five
  lowest-drag cars after a median of 14 cars on DrivAerML, 16 on AhmedML and 19 on
  WindsorML. Blind picking needs 52, 52 and 36. A straight-line fit needs 12, 11 and
  19, so the picking does not depend on the Gaussian process.
- **Five trainings of each neural model.** The results hold, and the first training was
  a lucky one. Over five trainings Transolver has a pressure error of 7.58% (spread
  0.02) and a drag error of 4.25 counts on the same points (spread 0.46), and
  MeshGraphNet has 13.11% (0.08) and 13.16 counts (0.67). Every training passes the
  pressure mark and none passes the drag mark. The 3.65 and 12.55 counts used in the
  rest of this write-up are from the first training, the best of the five for both
  ([repeats.md](repeats.md)).
- **One correction.** WindsorML's summary table leaves out one of its design numbers.
  We found this after the first scores, added the number and scored again. The result
  is no pass either way.

![The Gaussian process on 24 lists beside the leaderboard](figures/lists_overview.png)

*Figure 9. The Gaussian process on all official lists of three datasets, beside every
leaderboard entry on the same list. Lower is better.*

![Share of 200 starts that have found a winner](figures/picking_more.png)

*Figure 10. The picking game from 200 new starts: the share of starts that have found
one of the five lowest-drag cars, against the number of cars picked.*

### Networks that predict the flow

[Transolver](https://arxiv.org/abs/2402.02366) groups points that behave alike, so a network can handle a large surface. [GeoTransolver](https://arxiv.org/abs/2512.20399) also feeds the car's shape into every layer. AB-UPT and Transolver-3 are built to predict all of the simulation's millions of cells. [MeshGraphNet](https://arxiv.org/abs/2010.03409) passes messages between neighbouring points.

The best entry leads the Gaussian process by 0.57 counts. Redrawing the 50 cars at random many times puts that lead between 0.02 and 1.20 counts, so it is small and only just clear of zero. For the next four entries the range includes zero. On the 97 unusual cars of the out-of-range split, the four best entries score 2.88 to 3.11 counts and the Gaussian process 2.99, which is level.

Our small networks do not show the limits of neural models. The same Transolver design, made larger, trained on full surface data and averaged over five trainings, has less than half the error of ours.

### Simple models on design numbers

Fitting a Gaussian process (also called Kriging) to design numbers is common practice in the car industry, and how it compares with neural networks depends on the test. [Jacob et al.](https://arxiv.org/abs/2108.05798) found networks similar or worse when both learned from one family of shapes, and better once the networks learned from two. In [Benjamin and Iaccarino](https://arxiv.org/abs/2408.07318) networks clearly won: 95% of their errors were under 24 counts, against 58 for the Gaussian process. The closest case on DrivAerML is the Stochos entry above: a Gaussian process model reads the same 16 numbers and steers a network that draws the flow. Its 2.80 counts nearly match our 2.76.

### Choosing the next simulation

Letting a model propose the next design, simulating it, and repeating is called Bayesian optimization. [Janczuk et al.](https://doi.org/10.1017/jfm.2026.11244) used it with a Gaussian process to cut a simplified vehicle's drag by 6.5% in 60 new simulations. [Durasov et al.](https://arxiv.org/abs/2403.16732) picked from a pool of 1,500 generated car shapes, where their graph network beat a Gaussian process. Our picking game replays finished, far more detailed simulations.

### Learning from shapes alone

Two 2026 studies, [AREALS](https://arxiv.org/abs/2611.02066) and [GMP](https://arxiv.org/abs/2610.03363), first train a network on shapes without any simulations, then on DrivAerML flow data; both then reach the same accuracy with about half as many simulations. Our shape fingerprint is a far smaller version of that idea, and feeds a Gaussian process.

### What this study does differently

It puts the plainest baseline, a Gaussian process on 16 design numbers, beside neural models on two official DrivAerML splits and scores it on the other six, with pass marks written in advance and one scoring per model. On the main split that baseline comes within about 0.6 counts of networks that took hundreds of graphics-card hours, and needs no graphics card. It then asks whether the accuracy is useful: picking with it finds one of the five lowest-drag cars after a median of 16 cars, against 52 for blind picking. When only the shape is known, the fingerprint takes 35. The study also reports that 81 of the 97 out-of-range test cars sit in the main training list, a warning we did not find elsewhere. The limits are equally plain: the Gaussian process works only where every car comes from one template with known design numbers, and it gives no picture of the pressure.

---

## Full detail

Read time for this part: about 4 minutes.

### The data and the split

DrivAerML is a public set of 484 car aerodynamics simulations. We use the thinned surface copy from Emmi AI: about 880,000 surface points per car with position, surface direction, area, pressure and wall friction. The original dataset also gives 16 design numbers per car, published drag and lift, and the official split. The `full` split has 400 training, 34 validation and 50 test cars. Test cars were scored once per model.

Two traps were avoided. The official 11, 67 and 133-car training sets were selected by looking at drag and lift, so the picking game starts from random cars and never uses them. Also, 81 of the 97 out-of-range `geometry_test` cars are in `full_train`, so the out-of-range scores above come from models trained separately on the 339 `geometry_train` cars.

### How good are the two neural models?

Pass marks were written in `PASS_MARKS.md` before training. Errors are on the 50 test cars; drag errors are mean absolute errors in drag counts (0.001 of Cd).

| Model | Reads | Pressure error | Drag error, published | Drag, same points | Mark |
|---|---|---|---|---|---|
| Simple Gaussian process | 16 design numbers | does not predict pressure | 2.76 | 5.23 | the bar |
| Transolver | surface position and direction | 7.56% | 5.05 | 3.65 | pressure pass, drag fail |
| MeshGraphNet | surface points joined to 16 nearest | 13.13% | 13.09 | 12.55 | pressure pass, drag fail |

Pressure marks were 8.0% or less for Transolver and under 16.0% for MeshGraphNet, so both pass. The drag mark was to beat the simple model's 2.76 counts, and both fail. **The simple model wins on drag against these two networks.** Transolver's 3.65 is closer, but it misses the fixed mark.

Part of the gap is the yardstick. Keeping one surface point in ten shifts drag added up from points by 3.91 counts on these cars, so field models are scored against their same points while the simple model uses published drag. On published drag the simple model wins 2.76 against Transolver's 5.05; on the same points Transolver wins 3.65 against 5.23. The mark stays a fail. Most local drag error cancels in the net number: Transolver's local sum is 84.9 counts and only 4.3% is left in the net; MeshGraphNet's is 170.1 and 7.4% is left.

For reference, the AB-UPT paper reports 4.81% pressure error for Transolver and 16.13% for a graph network on its own random choice of 400 training cars, with 500 passes, air-volume data and a much larger GPU. That is a reference, not a like-for-like contest. Another paper reports 0.116 for Transolver with a different setup; one number is not "the" state of the art.

### The picking game and the shape fingerprint

The game uses the 400 training cars, with published drag hidden. Winners are the five lowest-drag cars. Each of 20 random starts observes 10 random cars, then picks 5 per round by Expected Improvement on a Gaussian process with the constant liar trick, up to 60 cars. Every method uses the same 20 starts.

| Method | Median cars | Middle half (IQR) | Found by 30 | Found by 60 |
|---|---|---|---|---|
| Blind random, exact theory | 52 | 23 to 97 | 32.4% | 55.8% |
| Blind random, 20 simulated starts | 61 | 41 to 110 | 4 of 20 | 10 of 20 |
| Gaussian process, 16 design numbers | **16** | 11 to 16 | **20 of 20** | 20 of 20 |
| Gaussian process, shape fingerprint | 35 | 16 to 51 | 9 of 20 | 17 of 20 |

The blind random rows are the yardstick: no model, like drawing names from a hat. Drawing without replacement from 400 cars with 5 winners gives a mean of 401 / 6 = 66.8 cars, a median of 52 and an IQR of 23 to 97. The 16-number method passes the mark of 30 or fewer: median 16, all 20 starts by 30. The shape fingerprint misses that mark, with median 35 and 9 of 20 by 30, though it beats blind random picking; 3 of its 20 starts found no winner by 60.

The shape fingerprint is a small graph encoder that turns a car's shape into 48 numbers. It reads only thinned surface positions and directions, never drag, pressure or friction and never the test cars. Each car is sampled to 2,048 points, split into 64 local patches, and described by each patch's centre, mean direction and spread. In training, 16 patches are hidden from the encoder and a decoder recovers their direction and spread. On 34 validation shapes it reached a mean direction cosine of 0.87 and a spread error of 0.029 m. Training took about 4 minutes on the Jetson AGX Orin; the 48 numbers were reduced by PCA to 16 components on the 400 shapes.

![Cars needed to find one of the five lowest-drag cars](figures/picking_game.png)

*Figure 11. Cars picked before the first winner, one dot per start. Bar: median; box: middle half of starts; open triangles: no winner by 60 cars. Blind picking is simulated over the whole pool; its exact median is 52.*

The numbers behind the chart are in [picking_game.md](picking_game.md) and [picking_game.json](picking_game.json).

### What would come next

1. Close the drag gap of the neural models, on both splits. The marks already set would still apply.
2. Improve the shape fingerprint. It matters when a shape arrives without its 16 design numbers. A larger encoder, longer shape-only training, or a Gaussian process using all 48 numbers may close the gap. Compare on the same 20 starts and the same mark.
3. A real design loop would run new simulations on chosen cars. This study only replays finished simulations.

### Sources

- DrivAerML paper, 2024: https://arxiv.org/abs/2408.11969
- DrivAerML data card and splits: https://huggingface.co/datasets/neashton/drivaerml
- Emmi AI thinned copy: https://huggingface.co/datasets/mistralai/DrivAerML_subsampled_10x
- AhmedML paper, 2024: https://arxiv.org/abs/2407.20801
- WindsorML paper, 2024: https://arxiv.org/abs/2407.19320
- PhysicsNeMo: https://github.com/NVIDIA/physicsnemo
- Transolver: https://arxiv.org/abs/2402.02366
- MeshGraphNet: https://arxiv.org/abs/2010.03409
- AB-UPT, Table 4 pressure errors: https://arxiv.org/abs/2502.09692
- RETO, Transolver at 0.116: https://arxiv.org/abs/2605.00062
- AeroPartBench, cancelling drag errors: https://arxiv.org/abs/2612.04313
- FluidsBench (2026), *FluidsBench submission results, release fluidsbench-dec2026-v2*: https://fluidsbench.org/releases/fluidsbench-dec2026-v2/
- Jia and others (2026), *Multi-Granularity Conformal Prediction for Reliable Neural-Operator Automotive Aerodynamic Surrogates*: https://arxiv.org/abs/2607.17297
- Zhou and others (2026), *Transolver-3: Scaling Up Transformer Solvers to Industrial-Scale Geometries*: https://arxiv.org/abs/2602.04940
- Adams and others (2025), *GeoTransolver: Learning Physics on Irregular Domains Using Multi-scale Geometry Aware Physics Attention Transformer*: https://arxiv.org/abs/2512.20399
- Jacob and others (2022), *Deep Learning for Real-Time Aerodynamic Evaluations of Arbitrary Vehicle Shapes*: https://arxiv.org/abs/2108.05798
- Benjamin and others (2024), *A systematic dataset generation technique applied to data-driven automotive aerodynamics*: https://arxiv.org/abs/2408.07318
- Durasov and others (2024), *Enabling Uncertainty Estimation in Iterative Neural Networks*: https://arxiv.org/abs/2403.16732
- Chlon and others (2026), *Large Geometry Models Are Priors For Fast Physics Pretraining*: https://arxiv.org/abs/2611.02066
- Medrano-Navarro and others (2026), *Geometry Meets Physics: Data-Efficient Pre-Training for Unstructured Neural PDE Solvers*: https://arxiv.org/abs/2610.03363
- Jing and others (2026), *Faster or Better? What a Fixed Geometry Input Buys Neural Surrogates*: https://arxiv.org/abs/2612.23272
- Janczuk and others (2026), *Bayesian optimisation of a roof extension/spoiler on a simplified vehicle, employing wall-resolved large eddy simulation*: https://doi.org/10.1017/jfm.2026.11244

### Licences

The text, results and charts of this study are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and its code MIT. Figures 2, 3 and 6 are made from the DrivAerML data (Ashton et al., 2024) and keep the data's licence, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). DrivAerML's own values quoted here keep it too.
