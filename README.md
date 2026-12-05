[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/iqbalbeladaz/undervisited-radar/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/iqbalbeladaz/undervisited-radar/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500).

An offline Python program that reads one JSON snapshot of Roblox game records
from `/input/<id>.in` (falling back to argv paths, then stdin) and writes a
ranked shortlist of at most 10 game ids to `/output/<id>.out` (or stdout):
the games under 25,000 total visits most likely to pass 100,000 visits within
the following 30 days, likeliest first. Standard library only; no network.

## How it scores a game

A breakout needs sustained growth, not one lucky day, and it needs to be
reachable: a game at 24,000 visits growing slowly will never add 76,000 in a
month, while a game at 3,000 visits doubling every few days can. The program
combines both views:

- **Robust trend features** of the last 14 daily visits: Theil–Sen slope of
  log daily visits (a median-based slope, so one spike day barely moves it),
  OLS slope, week-2 vs week-1 growth, last-3-days vs previous-3-days trend,
  and a spike ratio (max of the last 7 days over their median) that exposes
  one-day wonders. A spike that fades within days scores low; steady
  exponential growth scores high.
- **Level and reachability**: median of the last 3 non-zero days, a shrunk
  and capped 30-day exponential projection (slope shrunk toward zero and
  capped, so a short hot streak cannot project absurd totals), and how many
  visits are still needed to reach 100,000.
- **Staying power**: favorites share (favorites / visits) and average
  session length — the simulation's own signals that growth lasts — plus
  age and history length, with extra terms for very young games (≤3–5 days
  of history) whose steep early slope is real signal, not noise.
- **Model**: a gradient-boosted-trees ensemble (3 seeds × 80 depth-3 trees,
  weights in `model.json`, applied with the standard library) maps the 39
  features to P(breakout), fitted on the kit's 12 public practice snapshots.

## How long the list is, and when it is empty

The score rewards correct picks placed high and punishes extra wrong picks,
so list length matters as much as order. The program picks the length that
maximises the expected checker score under a Poisson model of how many games
break out: quiet weeks get a short list, viral weeks get all ten picks.

A week-level gate spots "nothing broke out" weeks from the platform drift of
the established games (≥25,000 visits): when their daily visits drift down
and the whole platform is flat, the program answers with an empty list —
the only answer that scores on such a week.

## Input validation and self-checks

Before any scoring runs, the snapshot is validated against the format the
bounty rules promise: every game must carry its required fields, ids must be
`g` followed by digits and unique, `visits` and `favorites` must be
non-negative integers with favorites at most visits, `avg_session_min` a
non-negative number, `days_since_release` at least 1, and `daily_visits` a
list of 1–14 non-negative integers (the brief's example has 7 counts and no
creator; hidden snapshots have 14 and all eight fields). A snapshot that
fails validation is refused with a clear error instead of scored.

After ranking, the answer is checked against the rules before it is written:
at most 10 picks, no repeated id, every pick a game of this snapshot under
25,000 visits. The ranking itself is computed twice in-process and the two
results must agree, since the grader runs the entry twice and both runs must
write the same bytes. A game with no non-zero day in its history is handled
(rather than crashing on its missing age feature): its trend features are
zero and its reach and age still come from its record.

## Verified results

Run on the kit's 13 public examples with the kit's own checker
(`node examples/reference/checker/pack/main.ts`):

| case | score | bar | result |
| ---- | ----- | --- | ------ |
| ex1  | 1.000 | 1.0 | pass |
| p01  | 0.704 | 0.4 | pass |
| p02  | 1.000 | 0.4 | pass |
| p03  | 0.765 | 0.4 | pass |
| p04  | 0.869 | 0.4 | pass |
| p05  | 0.832 | 0.4 | pass |
| p06  | 0.704 | 0.4 | pass |
| p07  | 1.000 | 0.4 | pass |
| p08  | 0.936 | 0.4 | pass |
| p09  | 1.000 | 0.4 | pass |
| p10  | 1.000 | 0.4 | pass (empty list, nothing broke out) |
| p11  | 1.000 | 0.4 | pass (empty list, nothing broke out) |
| p12  | 1.000 | 0.4 | pass (empty list, nothing broke out) |

**13/13 pass, total 11.81/13.** Lowest practice score 0.704, above even the
0.6 hidden bar. Each case runs in ~0.05–0.10 s (cap: 2 s), and repeated runs
are byte-identical. The entry was rewritten in a single recorded session on
5 Dec 2026 (named feature blocks, tighter snapshot validation, `--self-test`
mode, re-serialised `model.json`) and re-verified in that session with the
kit checker: the per-case scores above are unchanged, and the synthetic
regime checks (spike vs steady, viral week, no-breakout week, edge cases)
give identical answers before and after the rewrite.

Synthetic checks also pass: a steadily growing game outranks a one-day spike,
a new 3-day-old launch with fast growth is picked, the 24,999 / 25,000
eligibility boundary is respected, and empty input / all games above the
threshold / tied games all behave sanely.

## Self-test

```sh
python3 main.py --self-test            # find the kit under ~/workspace/makefun/
python3 main.py --self-test <kit-dir>  # or point at the kit explicitly
```

Runs the program over the kit's 13 public examples in-process and scores
each answer with the kit's own checker, printing a per-case table and the
total. It exits 0 only when every case passes its bar, so it is the quick
way to prove a change to the program kept the scores identical. The kit is
found via `MAKEFUN_KIT_DIR`, `~/workspace/makefun/*-kit/*-kit`, or the
explicit path argument.

## Run it

```sh
python3 main.py < snapshot.json          # stdin -> stdout
python3 main.py snapshot.json answer.json # file -> file
```

## Files

- `main.py` — the program (entrypoint).
- `model.json` — fitted gradient-boosted-trees weights (text data file),
  re-serialised deterministically on 5 Dec 2026 with 2-space indent and
  sorted keys; every weight value is preserved exactly, and the program's
  answers are byte-identical on all 13 public examples before and after
  the re-serialisation.
