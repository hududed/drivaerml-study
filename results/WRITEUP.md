# Which car should we simulate next? (24 Dec 2026)

Read time for this part: about 4 minutes.

## The answer

**Two neural models predict surface air pressure on a car well enough to pass
their marks. Neither predicts drag as well as a simple Gaussian process that
sees only the car's 16 design numbers. In a replay over 400 finished
simulations, picking with a Gaussian process on those 16 numbers found one of
the five lowest-drag cars after a median of 16 cars; a learned shape fingerprint
took 35; random picking averages about 67.**

No new fluid simulations were run: the picking game replays finished ones, with
drag hidden until a car is picked. The out-of-range models were not trained.

## The data and the split

DrivAerML is a public set of 484 car aerodynamics simulations. We use the
thinned surface copy from Emmi AI: about 880,000 surface points per car with
position, surface direction, area, pressure and wall friction. The original
dataset also gives 16 design numbers per car, published drag and lift, and the
official split. The `full` split has 400 training, 34 validation and 50 test
cars. Test cars were scored once per model.

Two traps were avoided. The official 11, 67 and 133-car training sets were
selected by looking at drag and lift, so the picking game starts from random cars
and never uses them. Also, 81 of the 97 out-of-range `geometry_test` cars are in
`full_train`, so an out-of-range score needs models trained separately on the
339 `geometry_train` cars; those were not trained here.

## How good are the two neural models?

Pass marks were written in `PASS_MARKS.md` before training. Errors are on the 50
test cars; drag errors are mean absolute errors in drag counts (0.001 of Cd).

| Model | Reads | Pressure error | Drag error, published | Drag, same points | Mark |
|---|---|---|---|---|---|
| Simple Gaussian process | 16 design numbers | does not predict pressure | 2.76 | 5.23 | the bar |
| Transolver | surface position and direction | 7.56% | 5.05 | 3.65 | pressure pass, drag fail |
| MeshGraphNet | surface points joined to 16 nearest | 13.13% | 13.09 | 12.55 | pressure pass, drag fail |

Pressure marks were 8.0% or less for Transolver and under 16.0% for
MeshGraphNet, so both pass. The drag mark was to beat the simple model's 2.76
counts, and both fail. **The simple model wins on drag.** Transolver's 3.65 is
closer, but it misses the fixed mark.

Part of the gap is the yardstick. Keeping one surface point in ten shifts drag
added up from points by 3.91 counts on these cars, so field models are scored
against their same points while the simple model uses published drag. On
published drag the simple model wins 2.76 against Transolver's 5.05; on the same
points Transolver wins 3.65 against 5.23. The mark stays a fail. Most local drag
error cancels in the net number: Transolver's local sum is 84.9 counts and only
4.3% is left in the net; MeshGraphNet's is 170.1 and 7.4% is left.

For reference, the AB-UPT paper reports 4.81% pressure error for Transolver and
16.13% for a graph network on this split, with 500 passes, air-volume data and a
much larger GPU. That is a reference, not a like-for-like contest. Another paper
reports 0.116 for Transolver with a different setup; one number is not "the"
state of the art.

## The picking game and the shape fingerprint

The game uses the 400 training cars, with published drag hidden. Winners are the
five lowest-drag cars. Each of 20 random starts observes 10 random cars, then
picks 5 per round by Expected Improvement on a Gaussian process with the
constant liar trick, up to 60 cars. Every method uses the same 20 starts.

| Method | Median cars | Middle half (IQR) | Found by 30 | Found by 60 |
|---|---|---|---|---|
| Random, exact theory | 52 | 23 to 97 | 32.4% | 55.8% |
| Random, 20 simulated starts | 61 | 41 to 110 | 4 of 20 | 10 of 20 |
| Gaussian process, 16 design numbers | **16** | 11 to 16 | **20 of 20** | 20 of 20 |
| Gaussian process, shape fingerprint | 35 | 16 to 51 | 9 of 20 | 17 of 20 |

Random draws without replacement from 400 cars with 5 winners have a mean of
401 / 6 = 66.8 cars, a median of 52 and an IQR of 23 to 97. The 16-number method
passes the mark of 30 or fewer: median 16, all 20 starts by 30. The shape
fingerprint misses that mark, with median 35 and 9 of 20 by 30, though it beats
random; 3 of its 20 starts found no winner by 60.

The shape fingerprint is a small graph encoder that turns a car's shape into 48
numbers. It reads only thinned surface positions and directions, never drag,
pressure or friction and never the test cars. Each car is sampled to 2,048
points, split into 64 local patches, and described by each patch's centre, mean
direction and spread. In training, 16 patches are hidden from the encoder and a
decoder recovers their direction and spread. On 34 validation shapes it reached
a mean direction cosine of 0.87 and a spread error of 0.029 m. Training took
about 4 minutes on the Jetson AGX Orin; the 48 numbers were reduced by PCA to 16
components on the 400 shapes.

![Cars needed to find one of the five lowest-drag cars](picking_game.png)

The numbers behind the chart are in [picking_game.md](picking_game.md) and
[picking_game.json](picking_game.json).

## What would come next

1. Train the two neural models on the 339 `geometry_train` cars and score them
   once on the 97 `geometry_test` cars. That out-of-range result is missing.
2. Improve the shape fingerprint. It matters for a customer who supplies a shape
   but no 16 design numbers. A larger encoder, longer shape-only training, or a
   Gaussian process using all 48 numbers may close the gap. Compare on the same
   20 starts and the same mark.
3. A real design loop would run new simulations on chosen cars. This study only
   replays finished simulations.

## Sources

- DrivAerML paper, Ashton et al., 2024: https://arxiv.org/abs/2408.11969
- DrivAerML data card and splits: https://huggingface.co/datasets/neashton/drivaerml
- Emmi AI thinned copy: https://huggingface.co/datasets/mistralai/DrivAerML_subsampled_10x
- PhysicsNeMo: https://github.com/NVIDIA/physicsnemo
- Transolver: https://arxiv.org/abs/2402.02366
- MeshGraphNet: https://arxiv.org/abs/2010.03409
- AB-UPT, Table 4 pressure errors: https://arxiv.org/abs/2502.09692
- RETO, Transolver at 0.116: https://arxiv.org/abs/2605.00062
- AeroPartBench, cancelling drag errors: https://arxiv.org/abs/2612.04313

The DrivAerML data is licensed CC BY-SA 4.0.
