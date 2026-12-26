# Two more datasets, more simple models, more picking starts (26 Dec 2026)

Read time for the first part: about 2 minutes.

## The answer

**The simple model's close result on DrivAerML does not carry over to two simpler car shapes. It passes its mark on 1 of 8 lists of AhmedML and 0 of 8 lists of WindsorML. Picking the next car still works on all three datasets, and almost any simple model does it.**

- **On DrivAerML the Gaussian process is not special.** A quadratic fit, which trains in about 0.01 seconds, has 2.75 counts of error on the 50 test cars against 2.76.
- **Why the datasets differ.** On DrivAerML a plain straight-line fit already explains 96% of the differences in drag between test cars. On AhmedML it explains 76% and on WindsorML 32%. The less drag follows the design numbers in a straight line, the further the simple model falls behind the networks, which learn from the whole surface.
- **Picking.** From 200 new random starts, one of the five lowest-drag cars is found after a median of 14, 16 and 19 cars on the three datasets, against 52, 52 and 36 for blind picking. All three pass. The median of a straight-line fit is as low or lower, though on WindsorML it takes longer from the harder starts (143 of 200 done by 30 cars, against 167).

![Predicted against published drag on three datasets](figures/predicted_drag.png)

*Every car of each main test list. The closer to the black line, the better. Published drag is from DrivAerML, AhmedML and WindsorML (Ashton and others, 2024), and this chart keeps their licence, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

The rules and marks were committed in [PASS_MARKS.md](../PASS_MARKS.md) before any of these scores.

**One correction.** WindsorML was scored twice. Its summary table leaves out one of the seven design numbers, which we found after the first scores. Both sets are below; the simple model misses all eight marks either way.

---

## The Gaussian process on 24 lists

Mean absolute drag error in counts (0.001 of Cd), lower is better. The mark is 0.5 counts above the median leaderboard entry. No mark was set on DrivAerML's `full` and `geometry` lists. Place counts the Gaussian process among the entries.

| Dataset | List | Training cars | Test cars | Gaussian process | Leaderboard median | Mark: at most | Result | Place |
|---|---|---|---|---|---|---|---|---|
| DrivAerML | full | 400 | 50 | 2.76 | 2.30 | - | - | 7 of 9 |
| DrivAerML | medium | 133 | 50 | 3.37 | 3.26 | 3.76 | pass | 6 of 8 |
| DrivAerML | scarce | 67 | 50 | 3.63 | 3.99 | 4.49 | pass | 2 of 9 |
| DrivAerML | super_scarce | 11 | 50 | 35.91 | 15.01 | 15.51 | **miss** | 8 of 10 |
| DrivAerML | geometry | 339 | 97 | 2.99 | 3.03 | - | - | 3 of 6 |
| DrivAerML | high_drag | 339 | 97 | 4.19 | 5.17 | 5.67 | pass | 3 of 6 |
| DrivAerML | low_drag | 339 | 97 | 3.33 | 2.46 | 2.96 | **miss** | 6 of 6 |
| DrivAerML | rear_separation | 339 | 97 | 3.51 | 2.69 | 3.19 | **miss** | 5 of 6 |
| AhmedML | full | 399 | 50 | 9.54 | 8.62 | 9.12 | **miss** | 10 of 13 |
| AhmedML | medium | 132 | 50 | 11.20 | 10.71 | 11.21 | pass | 8 of 11 |
| AhmedML | scarce | 66 | 50 | 26.48 | 15.88 | 16.38 | **miss** | 11 of 11 |
| AhmedML | super_scarce | 11 | 50 | 93.97 | 28.41 | 28.91 | **miss** | 11 of 11 |
| AhmedML | geometry | 349 | 100 | 16.45 | 9.84 | 10.34 | **miss** | 7 of 7 |
| AhmedML | high_drag | 349 | 100 | 40.67 | 34.84 | 35.34 | **miss** | 6 of 7 |
| AhmedML | low_drag | 350 | 100 | 16.30 | 7.08 | 7.58 | **miss** | 7 of 7 |
| AhmedML | image_wake | 350 | 99 | 64.98 | 63.42 | 63.92 | **miss** | 6 of 7 |
| WindsorML | full | 276 | 35 | 14.46 (first score 18.09) | 10.12 | 10.62 | **miss** | 8 of 9 |
| WindsorML | medium | 90 | 35 | 18.86 (first score 25.28) | 13.12 | 13.62 | **miss** | 8 of 8 |
| WindsorML | scarce | 45 | 35 | 25.23 (first score 28.42) | 15.43 | 15.93 | **miss** | 8 of 8 |
| WindsorML | super_scarce | 7 | 35 | 52.91 (first score 47.74) | 42.46 | 42.96 | **miss** | 5 of 8 |
| WindsorML | geometry | 239 | 71 | 22.89 (first score 24.55) | 19.34 | 19.84 | **miss** | 6 of 6 |
| WindsorML | high_drag | 239 | 70 | 45.54 (first score 49.18) | 41.79 | 42.29 | **miss** | 6 of 6 |
| WindsorML | low_drag | 242 | 67 | 34.88 (first score 40.89) | 11.46 | 11.96 | **miss** | 6 of 6 |
| WindsorML | image_wake | 239 | 71 | 18.52 (first score 23.50) | 12.13 | 12.63 | **miss** | 6 of 6 |

On WindsorML the leaderboard scores its entries against drag added up from the surface data, not the published drag. Against that drag the Gaussian process has 13.44 (full), 18.39 (medium), 24.69 (scarce), 52.64 (super_scarce), 22.85 (geometry), 43.49 (high_drag), 35.82 (low_drag), 18.80 (image_wake) counts, which changes no result.

## Five simple models on every list

| Dataset | List | Gaussian process | Quadratic fit | Straight-line fit | Random forest | Nearest neighbours |
|---|---|---|---|---|---|---|
| DrivAerML | full | 2.76 | **2.75** | 4.70 | 8.40 | 15.52 |
| DrivAerML | medium | **3.37** | 12.61 | 5.13 | 12.76 | 15.38 |
| DrivAerML | scarce | **3.63** | 16.05 | 5.05 | 12.98 | 13.71 |
| DrivAerML | super_scarce | 35.91 | 32.81 | **14.19** | 24.15 | 25.27 |
| DrivAerML | geometry | **2.99** | 4.19 | 6.27 | 13.20 | 21.62 |
| DrivAerML | high_drag | 4.19 | **4.02** | 8.68 | 21.56 | 29.86 |
| DrivAerML | low_drag | 3.33 | **3.22** | 6.12 | 21.71 | 27.23 |
| DrivAerML | rear_separation | **3.51** | 3.60 | 6.73 | 6.79 | 13.30 |
| AhmedML | full | **9.54** | 17.64 | 18.22 | 15.72 | 22.72 |
| AhmedML | medium | **11.20** | 20.75 | 19.84 | 21.92 | 28.03 |
| AhmedML | scarce | 26.48 | 31.07 | **23.79** | 28.82 | 28.00 |
| AhmedML | super_scarce | 93.97 | **45.09** | 59.80 | 45.85 | 50.93 |
| AhmedML | geometry | **16.45** | 24.88 | 26.22 | 21.17 | 32.99 |
| AhmedML | high_drag | **40.67** | 52.15 | 55.72 | 66.22 | 76.38 |
| AhmedML | low_drag | **16.30** | 26.77 | 26.93 | 46.52 | 54.00 |
| AhmedML | image_wake | **64.98** | 76.76 | 75.33 | 74.08 | 74.21 |
| WindsorML | full | **14.46** | 21.12 | 21.80 | 17.32 | 18.87 |
| WindsorML | medium | **18.86** | 25.69 | 28.17 | 25.32 | 28.47 |
| WindsorML | scarce | **25.23** | 29.90 | 27.82 | 32.33 | 29.21 |
| WindsorML | super_scarce | 52.91 | **51.89** | 153.30 | 62.31 | 63.38 |
| WindsorML | geometry | **22.89** | 25.29 | 26.69 | 32.21 | 25.50 |
| WindsorML | high_drag | **45.54** | 48.89 | 50.71 | 50.13 | 52.85 |
| WindsorML | low_drag | **34.88** | 46.42 | 47.85 | 39.98 | 47.96 |
| WindsorML | image_wake | 18.52 | 26.85 | 28.92 | 24.98 | **15.13** |

The lowest error in each row is bold. WindsorML's first scores, without the missing column, are in `scores/windsorml_*`.

On DrivAerML's main list, each model's error minus the Gaussian process's, with the 95% range from redrawing the 50 test cars 10,000 times:

- Quadratic fit: -0.01 (from -0.39 to +0.38), level
- Straight-line fit: +1.94 (from +1.12 to +2.78), clearly worse
- Random forest: +5.64 (from +4.00 to +7.48), clearly worse
- Nearest neighbours: +12.76 (from +9.86 to +15.73), clearly worse

The `super_scarce` rows say little about the models, because the result depends on which few cars are used. Over 100 random draws of 11 of DrivAerML's 400 training cars, scored on the training cars left over, the Gaussian process has a median of 17.0 counts (middle 90%: 9.2 to 31.6) and the straight-line fit 17.3 (11.9 to 21.8). This check was not planned in advance ([few_cars.json](few_cars.json)).

The best leaderboard entry (five large Transolvers, 2.19 counts) leads the Gaussian process by 0.57 counts, with a range from 0.02 to 1.20.

## The picking game from 200 new starts

Cars picked before the first of the five lowest-drag cars is found. The range is the median's, from redrawing the 200 starts. Blind picking is worked out exactly.

| Pool | Picker | Median cars | 95% range | Mark | Starts that find one by the mark |
|---|---|---|---|---|---|
| DrivAerML, 400 cars | Gaussian process, Expected Improvement | 14 | 12 to 16 | 30 | 199 of 200 |
| DrivAerML, 400 cars | Gaussian process, lowest predicted | 14 | 12 to 16 | 30 | 199 of 200 |
| DrivAerML, 400 cars | Straight-line fit, lowest predicted | 12 | 11 to 12 | 30 | 200 of 200 |
| DrivAerML, 400 cars | Random forest, lowest predicted | 15 | 14 to 16 | 30 | 189 of 200 |
| DrivAerML, 400 cars | Gaussian process on the shape fingerprint | 24 | 22 to 27 | 30 | 122 of 200 |
| DrivAerML, 400 cars | Blind picking | 52 | - | 30 | 32 in 100 |
| AhmedML, 399 cars | Gaussian process, Expected Improvement | 16 | 14 to 16 | 30 | 194 of 200 |
| AhmedML, 399 cars | Gaussian process, lowest predicted | 16 | 15 to 17 | 30 | 190 of 200 |
| AhmedML, 399 cars | Straight-line fit, lowest predicted | 11 | 11 to 12 | 30 | 200 of 200 |
| AhmedML, 399 cars | Random forest, lowest predicted | 16 | 15 to 17 | 30 | 192 of 200 |
| AhmedML, 399 cars | Blind picking | 52 | - | 30 | 32 in 100 |
| WindsorML, 276 cars | Gaussian process, Expected Improvement | 19 | 17 to 21 | 20 | 109 of 200 |
| WindsorML, 276 cars | Gaussian process, lowest predicted | 19 | 17 to 21 | 20 | 103 of 200 |
| WindsorML, 276 cars | Straight-line fit, lowest predicted | 19 | 17 to 21 | 20 | 111 of 200 |
| WindsorML, 276 cars | Random forest, lowest predicted | 18 | 16 to 20 | 20 | 118 of 200 |
| WindsorML, 276 cars | Blind picking | 36 | - | 20 | 32 in 100 |
| WindsorML, first run, a design number missing | Gaussian process, Expected Improvement | 19 | 16 to 21 | 20 | 113 of 200 |
| WindsorML, first run, a design number missing | Gaussian process, lowest predicted | 21 | 19 to 23 | 20 | 94 of 200 |
| WindsorML, first run, a design number missing | Straight-line fit, lowest predicted | 20 | 19 to 23 | 20 | 100 of 200 |
| WindsorML, first run, a design number missing | Random forest, lowest predicted | 18 | 16 to 21 | 20 | 107 of 200 |
| WindsorML, first run, a design number missing | Blind picking | 36 | - | 20 | 32 in 100 |

Only the first picker has a mark, and it passes on all three datasets. On WindsorML the range of its median reaches past the mark of 20, so that pass is narrow. The shape fingerprint's median here is 24; its recorded result in the first game, from 20 starts, stays 35.
