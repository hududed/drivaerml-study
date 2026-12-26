# The other six official lists (25 Dec 2026)

Read time: about 1 minute.

## The answer

**The Gaussian process on the 16 design numbers passes its mark on three of the
six lists and misses on three.** It misses badly with 11 training cars, is last
of six on the low-drag list, and misses on the rear-separation list.

| List | Training cars | Test cars | Gaussian process | Leaderboard median | Mark: at most | Result | Place |
|---|---|---|---|---|---|---|---|
| medium | 133 | 50 | 3.37 | 3.26 | 3.76 | pass | 6th of 8 |
| scarce | 67 | 50 | 3.63 | 3.99 | 4.49 | pass | 2nd of 9 |
| super_scarce | 11 | 50 | 35.91 | 15.01 | 15.51 | **miss** | 8th of 10 |
| high_drag | 339 | 97 | 4.19 | 5.17 | 5.67 | pass | 3rd of 6 |
| low_drag | 339 | 97 | 3.33 | 2.46 | 2.96 | **miss** | 6th of 6 |
| rear_separation | 339 | 97 | 3.51 | 2.69 | 3.19 | **miss** | 5th of 6 |

Errors are mean absolute drag errors against the published drag, in drag counts
(0.001 of Cd). The leaderboard median is over every entry on that list in the
release [fluidsbench-dec2026-v2](https://fluidsbench.org/releases/fluidsbench-dec2026-v2/),
worked out from each entry's published drag for each test car; the entrants ran
their own models. Place counts the Gaussian process among those entries.

The marks were committed in [PASS_MARKS.md](../PASS_MARKS.md) before any scoring
on these lists. No setting was changed, each list was scored once, and no neural
model was trained. Score files are `scores/<list>_test_gaussian-process.json`,
written by `scripts/judge.py baseline`.
