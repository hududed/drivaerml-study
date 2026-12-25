# Which car should we simulate next? (25 Dec 2026)

Read time for the plain part: about 6 minutes. The full detail follows it.

## The answer in plain words

**Two neural models predict surface air pressure on a car well enough to pass their marks. Neither predicts drag (the air resistance pushing the car back) as well as a simple Gaussian process that sees only the car's 16 design numbers. In a replay over 400 finished simulations, picking with a Gaussian process on those 16 numbers found one of the five lowest-drag cars after a median of 16 cars; a learned shape fingerprint took 35; the yardstick, blind picking with no model (random names drawn from a hat), averages about 67.**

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

*Figure 2. Surface pressure coefficient on training car run_419. Colours are clipped to -1.2 and +1.0; the full range on this car is -2.96 to +1.21. The thinned data has points but no mesh, so the picture draws each point as a small disc on the surface.*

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

*Figure 3. Three training cars at the same scale: lowest drag (run_419), middle (run_293) and highest drag (run_439), with their main changes from the baseline.*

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

Sizes, learning rates and passes were fixed in advance; nothing changed after a score. The 34 validation cars were used for one choice only: Gaussian process (1.79 counts) against 5.69 for the other simple-model candidate. Day 1 timed other sizes for speed, not accuracy.

| Model | Settings | How it was chosen |
|---|---|---|
| Transolver | 8 layers x 256; 16,384 surface points per step; 100 passes; peak learning rate 0.001; AdamW weight decay 0.05; 5% warmup then cosine to 1%; gradient clip 1.0; 16-bit (bfloat16) | Fixed in advance (plan's starting settings) |
| MeshGraphNet | 10 layers x 128; 8,192 points per step, each linked to its 16 nearest (edge scale 0.1 m); 100 passes; same learning rate and optimizer as Transolver | Fixed in advance (day 1 timed 8 neighbours for speed only) |
| Gaussian process | 16 standardized design numbers; constant x Matern 5/2 (one length scale per input) + white noise; target normalized; 4 kernel restarts; seed 0 | Model class chosen on 34 validation cars (Gaussian process 1.79 against 5.69 counts for the other candidate); rest fixed in advance |
| Field models (data) | One surface point in ten, as supplied (~880,000 per car) | Fixed by the dataset, not tuned |
| Shape fingerprint | 2,048 points -> 64 patches (7 numbers each, 8 nearest linked); 3 graph layers, width 96; 48 numbers -> 16 by PCA (99.38% of variance); 16 of 64 patches hidden; decoder recovers hidden direction and spread | Fixed before the game |
| Shape fingerprint training | 400 training + 34 validation shapes only; 100 passes; batch 8; peak 0.001; AdamW weight decay 0.0001; 5% warmup, cosine to 10%; clip 1.0; 16-bit; about 4 minutes on the Orin | Fixed before the game; validation shapes reported only (direction cosine 0.87, spread error 0.029 m) |
| Picking game | 20 starts; 10 random cars then 5 per round; up to 60 cars; picker Gaussian process: Matern 5/2 + white noise, Expected Improvement, constant liar, no restarts | Fixed before the game, not tuned on winners |
| All models | Any setting not listed above | Left at the published default (PhysicsNeMo 2.3.0, scikit-learn) |

Nothing was tuned on the test cars: the test cars of each split were read once per model after the marks were written in `PASS_MARKS.md`; the 34 validation cars were used only for the simple-model choice and progress reports; the fingerprint and game settings were fixed before the game.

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

*Figure 6. A: published drag of the cars in each official training set; the smaller sets were chosen to cover both extremes. B: overlap between the out-of-range test cars and the main training set.*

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

Pressure marks were 8.0% or less for Transolver and under 16.0% for MeshGraphNet, so both pass. The drag mark was to beat the simple model's 2.76 counts, and both fail. **The simple model wins on drag.** Transolver's 3.65 is closer, but it misses the fixed mark.

Part of the gap is the yardstick. Keeping one surface point in ten shifts drag added up from points by 3.91 counts on these cars, so field models are scored against their same points while the simple model uses published drag. On published drag the simple model wins 2.76 against Transolver's 5.05; on the same points Transolver wins 3.65 against 5.23. The mark stays a fail. Most local drag error cancels in the net number: Transolver's local sum is 84.9 counts and only 4.3% is left in the net; MeshGraphNet's is 170.1 and 7.4% is left.

For reference, the AB-UPT paper reports 4.81% pressure error for Transolver and 16.13% for a graph network on this split, with 500 passes, air-volume data and a much larger GPU. That is a reference, not a like-for-like contest. Another paper reports 0.116 for Transolver with a different setup; one number is not "the" state of the art.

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

*Figure 7. Cars picked before the first winner, one dot per start. Bar: median; box: middle half of starts; open triangles: no winner by 60 cars. Blind picking is simulated over the whole pool; its exact median is 52.*

The numbers behind the chart are in [picking_game.md](picking_game.md) and [picking_game.json](picking_game.json).

### What would come next

1. Close the drag gap of the neural models, on both splits. The marks already set would still apply.
2. Improve the shape fingerprint. It matters when a shape arrives without its 16 design numbers. A larger encoder, longer shape-only training, or a Gaussian process using all 48 numbers may close the gap. Compare on the same 20 starts and the same mark.
3. A real design loop would run new simulations on chosen cars. This study only replays finished simulations.

### Sources

- DrivAerML paper, 2024: https://arxiv.org/abs/2408.11969
- DrivAerML data card and splits: https://huggingface.co/datasets/neashton/drivaerml
- Emmi AI thinned copy: https://huggingface.co/datasets/mistralai/DrivAerML_subsampled_10x
- PhysicsNeMo: https://github.com/NVIDIA/physicsnemo
- Transolver: https://arxiv.org/abs/2402.02366
- MeshGraphNet: https://arxiv.org/abs/2010.03409
- AB-UPT, Table 4 pressure errors: https://arxiv.org/abs/2502.09692
- RETO, Transolver at 0.116: https://arxiv.org/abs/2605.00062
- AeroPartBench, cancelling drag errors: https://arxiv.org/abs/2612.04313

The DrivAerML data is licensed CC BY-SA 4.0.
