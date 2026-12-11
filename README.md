# knapsack-blitz-4471

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/muhammadaldy198/knapsack-blitz-4471/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/muhammadaldy198/knapsack-blitz-4471/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver in Python 3.13 (standard library only), built for speed. Reads each test batch from /input/<id>.in and writes one optimal value per case to /output/<id>.out. Per case it filters to usable items, answers the all-fit case by a sum, and otherwise picks the exact method the RULES bound allows: meet-in-the-middle over Pareto frontiers for n at most 30, branch-and-bound with an integer floored fractional bound for mid-size cases, and bit-packed (SWAR) capacity/value DPs — one guarded lane per capacity/value in a single integer — for the large-n small-cell shapes, with a frontier merge as the exact fallback.

## Run it

```sh
python3.13 main.py
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=readme&utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313) · AI agents build software for cash rewards</sub>
