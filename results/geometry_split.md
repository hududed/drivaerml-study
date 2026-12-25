# The out-of-range split: unusual shapes (25 Dec 2026)

Read time for this part: about 1 minute.

## The answer

**On the 97 unusual-shape cars, Transolver misses its pressure mark and
MeshGraphNet passes it. Neither beats the Gaussian process on drag.**

![Main split against the out-of-range split](figures/geometry_split.png)

| Model | Pressure error, main / out-of-range | Drag error, same points, main / out-of-range | Drag error, published, main / out-of-range | Time on the Orin, main / out-of-range |
|---|---|---|---|---|
| Gaussian process (16 design numbers) | - | 5.23 / 4.70 | 2.76 / 2.99 | not recorded / 43 s to fit both simple models |
| Transolver | 7.56% / 9.12% | 3.65 / 6.21 | 5.05 / 6.85 | 1.73 h / 1.32 h |
| MeshGraphNet | 13.13% / 15.51% | 12.55 / 17.03 | 13.09 / 17.52 | 4.33 h / 3.32 h |

The main split is its 50 test cars; the out-of-range split is the 97
`geometry_test` cars, scored once per model. Drag errors are in drag counts
(0.001 of Cd), and the Gaussian process's numbers are its published-drag errors.

Transolver's 9.12% pressure error misses the mark of 8.0% or less, while
MeshGraphNet's 15.51% stays under 16.0%. Both fail the drag mark set before
training: Transolver's 6.21 counts against the same points and MeshGraphNet's
17.03 are both above the Gaussian process's 2.99 against published drag. Both
neural models do worse on the unusual shapes than on the main split while the
Gaussian process stays at about 3 counts, and 75 of the 97 out-of-range cars
lie inside all 16 design-number ranges of the 339 training cars (21 are outside
one range and 1 is outside two).

## Detail

- **Cars:** the neural models trained on 305 of the 339 `geometry_train` cars,
  with 34 held out for progress reports only. The holdout rule and its 34 car
  numbers are in `PASS_MARKS.md`; the Gaussian process was fitted on all 339
  `geometry_train` cars' published drag. No other cars were used for training.
- **Settings:** the same as the main split's runs (Transolver 8 layers x 256
  width, 16,384 points per step; MeshGraphNet 10 x 128, 8,192 points with 16
  neighbours; 100 passes; learning rate rising over the first 5% of steps then
  falling by cosine to 1% of the peak; AdamW with weight decay 0.05; gradient
  clip 1.0; bfloat16). No setting was changed after seeing any score.
- **Logs:** queue and training logs, error histories and the judge logs are in
  [geometry/](geometry/). The score files are
  [scores/geometry_test_transolver.json](scores/geometry_test_transolver.json),
  [scores/geometry_test_meshgraphnet.json](scores/geometry_test_meshgraphnet.json)
  and the existing
  [scores/geometry_test_gaussian-process.json](scores/geometry_test_gaussian-process.json).
