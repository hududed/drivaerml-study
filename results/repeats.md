# Each neural model trained five times (26 Dec 2026)

Read time: about 1 minute.

## The answer

**Over five trainings that differ only in their random seed, Transolver has a pressure error of 7.58% (spread 0.02) and a drag error of 4.25 counts (spread 0.46) on the same points; MeshGraphNet has a pressure error of 13.11% (spread 0.08) and a drag error of 13.16 counts (spread 0.67) on the same points. No run of either network passes its drag mark, the Gaussian process's 2.76 counts.**

The spread is the standard deviation over the runs. The rule was committed in [PASS_MARKS.md](../PASS_MARKS.md) before the first repeat ran. The recorded pass or fail of the first run (seed 0) does not change.

**The first run was a lucky one.** For both networks it has the lowest drag error on the same points of all the runs, so one training alone made them look slightly better than they are.

## Transolver

| Seed | Pressure error | Wall friction error | Drag error, same points | Drag error, published |
|---|---|---|---|---|
| 0 | 7.56% | 13.55% | 3.65 | 5.05 |
| 1 | 7.58% | 13.53% | 4.89 | 5.54 |
| 2 | 7.61% | 13.55% | 4.28 | 5.05 |
| 3 | 7.59% | 13.58% | 4.40 | 5.34 |
| 4 | 7.57% | 13.52% | 4.00 | 5.09 |
| **mean** | **7.58%** | **13.55%** | **4.25** | **5.22** |
| spread | 0.02 | 0.02 | 0.46 | 0.22 |
| average of the runs' predictions | - | - | 4.04 | 5.01 |

5 of 5 runs pass the pressure mark; 0 of 5 pass the drag mark (under 2.76).

## MeshGraphNet

| Seed | Pressure error | Wall friction error | Drag error, same points | Drag error, published |
|---|---|---|---|---|
| 0 | 13.13% | 18.98% | 12.55 | 13.09 |
| 1 | 13.18% | 18.98% | 13.26 | 13.62 |
| 2 | 13.04% | 18.92% | 14.26 | 14.31 |
| 3 | 13.18% | 18.93% | 12.99 | 13.67 |
| 4 | 13.01% | 18.86% | 12.73 | 13.52 |
| **mean** | **13.11%** | **18.93%** | **13.16** | **13.64** |
| spread | 0.08 | 0.05 | 0.67 | 0.44 |
| average of the runs' predictions | - | - | 12.93 | 13.56 |

5 of 5 runs pass the pressure mark; 0 of 5 pass the drag mark (under 2.76).
