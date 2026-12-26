# Can the simple model do better? The candidates and the rule (25 Dec 2026)

Read time: about 2 minutes.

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
