# Can the simple model do better? (25 Dec 2026)

Read time: about 3 minutes.

## The answer

**No. The best of ten variations of the Gaussian process, picked without the test
cars, has 2.84 counts of drag error on the 50 test cars. The current model has 2.76.
The headline and Figure 8 stay as they were.** (On 26 December a quadratic fit was added to
Figure 8 as a separate check: [more_models.md](more_models.md).)

The rest of this page is in the order it was written: the list and the rule, then
the scores and the pick, then the one test. Each part was committed before the next
was run.

**The question.** The Gaussian process on the 16 design numbers has 2.76 counts of
drag error on the 50 test cars after 16 seconds of training. The most accurate
large networks have 2.19 to 2.29 counts after hundreds of hours. Can a better
Gaussian process come closer and still train in minutes on a laptop?

**This list and this rule were committed before any candidate was scored.**

## The candidates

All of them are fitted on the 400 training cars' published drag, with inputs and
outputs standardized (shifted and scaled to mean 0 and spread 1 on the cars the
model is fitted on). The list runs from the simplest to the most involved.

| # | Name in the code | What it is |
|---|---|---|
| 1 | `matern` | The current model: Matern 5/2 kernel, one length per design number |
| 2 | `rbf` | RBF kernel (assumes a smoother drag), one length per design number |
| 3 | `matern-linear` | A straight-line fit first, then model 1 on what is left over |
| 4 | `rbf-linear` | A straight-line fit first, then model 2 on what is left over |
| 5 | `matern-lift` | Drag, front lift and rear lift learned together, Matern 5/2 |
| 6 | `rbf-lift` | Drag, front lift and rear lift learned together, RBF |
| 7 | `average-4` | The average of models 1 to 4 |
| 8 | `matern-bag` | The average of ten of model 1, each fitted on a random 80% of the cars |
| 9 | `rbf-bag` | The average of ten of model 2, each fitted on a random 80% of the cars |
| 10 | `matern-shape-shared` | The design numbers plus the 48-number shape fingerprint, with one shared length for the fingerprint |
| 11 | `matern-shape` | The design numbers plus the fingerprint, with one length for each of the 64 numbers |

## The rule

1. **Score.** Each candidate predicts 434 cars it was not fitted on: the 400
   training cars by 10-fold cross-validation (same folds for all), and the 34
   validation cars by the model fitted on all 400. Its score is the mean absolute
   drag error over those 434 cars.
2. **Pick.** The lowest score wins. Candidates within 0.02 counts of the lowest
   count as tied, and the one earliest in the list is taken.
3. **Cost.** A candidate that takes more than 10 minutes to fit on one laptop is
   out.
4. **One test.** The pick is committed, then scored once on the 50 test cars. If
   the pick is the current model, no new test score is made.
5. **Report.** The result is reported whether it is better or worse than 2.76.
   The headline and Figure 8 change only if it is lower. The range of the
   difference (95%, from redrawing the 50 cars at random) is reported too; if that
   range includes zero, the text says the gain is not clear.
6. **Smaller lists.** The same pick, unchanged, is scored once on the 67-car and
   133-car lists and reported beside the current model's 3.63 and 3.37 counts.

The code is [gp_candidates.py](../scripts/gp_candidates.py). It cannot read a test
car: only `scripts/judge.py` can.

## The scores and the pick (committed before the test)

Errors are in drag counts, lower is better. "Against the current model" is the mean
difference over the same 434 cars, with its standard error (the size of difference
that chance alone often gives).

| # | Candidate | Cross-validation, 400 cars | Validation, 34 cars | **Score, all 434** | Against the current model |
|---|---|---|---|---|---|
| 1 | `matern` (current model) | 2.273 | 1.795 | **2.236** | - |
| 2 | `rbf` | 2.386 | 1.913 | **2.349** | +0.113 ± 0.030 |
| 3 | `matern-linear` | 2.243 | 1.957 | **2.220** | -0.015 ± 0.041 |
| 4 | `rbf-linear` | 2.267 | 2.034 | **2.248** | +0.013 ± 0.041 |
| 5 | `matern-lift` | 2.458 | 1.869 | **2.412** | +0.176 ± 0.060 |
| 6 | `rbf-lift` | 2.469 | 2.037 | **2.435** | +0.200 ± 0.059 |
| 7 | `average-4` | 2.249 | 1.884 | **2.220** | -0.015 ± 0.019 |
| 8 | `matern-bag` (**the pick**) | 2.225 | 1.866 | **2.197** | -0.039 ± 0.021 |
| 9 | `rbf-bag` | 2.338 | 1.895 | **2.303** | +0.068 ± 0.034 |
| 10 | `matern-shape-shared` | 2.261 | 1.795 | **2.224** | -0.011 ± 0.009 |
| 11 | `matern-shape` | 2.337 | 1.874 | **2.300** | +0.065 ± 0.029 |

**The pick is number 8, the bag of ten Matern 5/2 Gaussian processes.** It has the
lowest score, and no earlier candidate is within 0.02 counts of it. Every candidate
fitted in under 5 minutes on one core of a busy laptop, so none is out on cost.

The expected gain is small: 0.04 counts over the 434 cars, and on the 34 validation
cars alone the pick is 0.07 counts worse than the current model. The full numbers are
in [gp_candidates.json](gp_candidates.json).

## The one test

The pick was scored once on each list, with nothing changed. The ranges come from
redrawing the 50 test cars at random 10,000 times.

| List | Training cars | Current model | The pick | Difference | 95% range | Pick closer on |
|---|---|---|---|---|---|---|
| full (the main split) | 400 | **2.76** | 2.84 | +0.08 | -0.04 to +0.21 | 24 of 50 cars |
| medium | 133 | 3.37 | **3.33** | -0.04 | -0.30 to +0.21 | 28 of 50 cars |
| scarce | 67 | **3.63** | 3.97 | +0.33 | -0.33 to +1.01 | 22 of 50 cars |

**The pick is not better.** It is slightly worse on the main split and on the 67-car
list, and slightly better on the 133-car list. All three ranges include zero, so
none of these gaps is clear of chance. Fitting the pick took 27 seconds on the
laptop, against 16 for the current model.

Two things to keep in mind:

- The search began after the current model's 2.76 was known. No test score was used
  to write the list or to pick from it.
- The shape fingerprint was trained on the shapes, never the drag, of the same 434
  cars. If that affects candidates 10 and 11 at all, it flatters them, and neither
  was picked.

The score files are `scores/<list>_test_gaussian-process-chosen.json`, written by
`scripts/judge.py chosen`.
