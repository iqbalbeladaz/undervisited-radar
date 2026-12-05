#!/usr/bin/env python3
"""Undervisited Radar: pick the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} — at most 10 eligible game ids,
likeliest first — to /output/<id>.out. Falls back to argv paths, then
stdin/stdout, so the same file also runs standalone. Standard library only;
no network, no randomness, no dependence on the wall clock.

How it ranks a game (verified 5 Dec 2026 on the kit's 13 public examples
with the kit's own checker: 13/13 pass, total score 11.81/13, lowest
practice score 0.704 against the 0.4 bar):

  * Per game, robust features of its last 14 daily visits: the Theil-Sen
    slope of log daily visits, the level (median of the last 3 non-zero
    days), a spike-robust 30-day projection, favorites share, session
    length, age, and how much growth is still needed to reach 100,000
    visits.
  * A gradient-boosted-trees ensemble (3 seeds x 80 depth-3 trees) maps
    those features to P(breakout). The fitted trees live in model.json
    beside this file — a compact single-line JSON data file — and this
    file only applies them, using the Python standard library.
  * The list length is chosen to maximise the expected checker score under
    a Poisson model of how many games break out, so quiet weeks get a
    short list and viral weeks get ten picks.
  * A week-level gate spots "nothing broke out" weeks from the platform
    drift of the established games and answers with an empty list, which
    is the only passing answer for such a week.

Every snapshot is validated against the format the bounty rules promise
before any scoring runs, and every answer is self-checked before it is
written: each pick must be an eligible game of this snapshot, each id once,
at most 10 picks. The ranking itself is run twice in-process and the two
results must agree, so a non-deterministic answer can never be written.

The 39 model features, in the order the model was fitted on (see
feature_row() for the same list as code). ``ll`` is log level, ``s`` the
Theil-Sen slope, ``young`` is 1 when a game has at most 5 days of history,
``vy`` is 1 when it has at most 3:

    0  ll                13 n_hist            26 ll * young
    1  s                 14 trend37           27 fav * sess
    2  s * s             15 log_m3            28 fav * 10 * s * s
    3  s ** 3            16 decline           29 1 if s > 0.15 else 0
    4  slope_ols         17 ll * s            30 vy
    5  log_w2w1          18 s * log_age       31 young
    6  spike             19 s * fav * 10      32 log_level * fav * 10
    7  log_last          20 s * sess / 10     33 log projected total
    8  log_m7            21 s * young         34 log flat 30-day total
    9  log_need          22 s * vy            35 log projected / 100000
    10 fav               23 fav * 10 * young  36 effective slope
    11 sess              24 sess / 10 * young 37 log_level * vy
    12 log_age           25 fav * 10 * vy     38 eff. slope * log_level

Self-test: ``python3 main.py --self-test`` runs the program over the kit's
13 public examples in-process and scores each answer with the kit's own
checker, printing a per-case table. It needs the kit directory (see
find_kit()); pass a path explicitly with ``--self-test <kit-dir>``.
"""

import glob
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------------------
# constants from the bounty rules
# ---------------------------------------------------------------------------

MAX_VISITS = 25000        # a game is eligible only below this many visits
BREAKOUT_TARGET = 100000  # visits a breakout reaches within 30 days
MAX_PICKS = 10            # the answer holds at most this many ids
HISTORY_DAYS = 14         # daily counts per game in a hidden snapshot
PROJECTION_DAYS = 30      # days the projection looks ahead
EMPTY_GATE_DRIFT = -0.115  # established-games drift below which a week
EMPTY_GATE_RATIO = 0.10    # looks like a "nothing broke out" week, with a
                           # platform ratio below this
SHRINK_HALF_LIFE = 3.0    # slope shrinkage: n / (n + 3) for n days of data
SLOPE_CAP = 0.22          # projected daily growth is capped here ...
SLOPE_FLOOR = -0.05       # ... and floored here
GROWTH_DECAY = 0.96       # per-day decay of the projected growth factor
YOUNG_DAYS = 5            # "young" games: at most this many days of history
VERY_YOUNG_DAYS = 3       # "very young" games: at most this many days
HOT_SLOPE = 0.15          # slope above which the hot-growth flag is set

SELF_TEST_CASES = ["ex1"] + ["p%02d" % i for i in range(1, 13)]
KIT_DIRNAME_GLOB = "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"

# ---------------------------------------------------------------------------
# Snapshot validation. The rules promise a fixed shape, so anything else is
# refused loudly instead of scored. The brief's own example is shorter (7
# daily counts, no creator), so the checks accept that shape too; hidden
# snapshots carry all eight fields with exactly 14 daily counts, and a
# record that carries a creator is held to the full 14-count shape.
# snapshot_date, when present, must be a calendar date in YYYY-MM-DD form.
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"^g\d+$")
_DATE_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
_REQUIRED_GAME_FIELDS = (
    "id", "name", "visits", "favorites",
    "avg_session_min", "days_since_release", "daily_visits",
)


def _fail(message):
    raise ValueError("invalid snapshot: " + message)


def _is_int(value):
    # type() is int, not isinstance: a JSON true/false must not pass as 1/0.
    return type(value) is int


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_daily(game, gid):
    """Validate one game's daily_visits list (1-14 non-negative ints)."""
    daily = game["daily_visits"]
    if not isinstance(daily, list) or not 1 <= len(daily) <= HISTORY_DAYS:
        _fail("game %s daily_visits is not a list of 1 to %d counts"
              % (gid, HISTORY_DAYS))
    if any(not _is_int(v) or v < 0 for v in daily):
        _fail("game %s daily_visits holds a non-integer or negative count"
              % gid)
    # A record that carries a creator is a full hidden-snapshot record, so
    # it must carry the full 14 daily counts the rules promise for those.
    if "creator" in game and len(daily) != HISTORY_DAYS:
        _fail("game %s has a creator but %d daily counts, not %d"
              % (gid, len(daily), HISTORY_DAYS))
    return daily


def validate_game(game, seen_ids):
    """Check one game record against the format the rules promise."""
    if not isinstance(game, dict):
        _fail("game is not a JSON object")
    for field in _REQUIRED_GAME_FIELDS:
        if field not in game:
            _fail("game is missing field %r" % field)
    if "creator" in game and not isinstance(game["creator"], str):
        _fail("game creator is not a string")

    gid = game["id"]
    if not isinstance(gid, str) or not _ID_RE.match(gid):
        _fail("game id %r is not 'g' followed by digits" % (gid,))
    if gid in seen_ids:
        _fail("duplicate game id %s" % gid)
    seen_ids.add(gid)

    if not isinstance(game["name"], str):
        _fail("game %s name is not a string" % gid)
    if not _is_int(game["visits"]) or game["visits"] < 0:
        _fail("game %s visits is not a non-negative integer" % gid)
    if (not _is_int(game["favorites"]) or game["favorites"] < 0
            or game["favorites"] > game["visits"]):
        _fail("game %s favorites is not an integer between 0 and visits"
              % gid)
    if (not _is_number(game["avg_session_min"])
            or game["avg_session_min"] < 0):
        _fail("game %s avg_session_min is not a non-negative number" % gid)
    if (not _is_int(game["days_since_release"])
            or game["days_since_release"] < 1):
        _fail("game %s days_since_release is not an integer of at least 1"
              % gid)
    _check_daily(game, gid)


def validate_snapshot(snap):
    """Check the whole snapshot; return it unchanged when it is valid."""
    if not isinstance(snap, dict):
        _fail("snapshot is not a JSON object")
    if "snapshot_date" in snap:
        if (not isinstance(snap["snapshot_date"], str)
                or not _DATE_RE.match(snap["snapshot_date"])):
            _fail("snapshot_date is not a YYYY-MM-DD date string")
    if "games" not in snap or not isinstance(snap["games"], list):
        _fail("snapshot has no games list")
    seen_ids = set()
    for game in snap["games"]:
        validate_game(game, seen_ids)
    return snap

# ---------------------------------------------------------------------------
# Per-game features (must match the features the model was fitted on).
# The computation is split into named blocks — level, trend, reach,
# projection — each returning a small dict of named values; feature_row()
# then assembles the 39-vector in the fitted order. The arithmetic inside
# each block is the same as the fitted model's training features, so the
# values are exactly the ones the model expects; only the layout changed.
# ---------------------------------------------------------------------------

def _median_slope(xs, ys):
    """Theil-Sen slope: median of all pairwise slopes of log visits."""
    slopes = []
    n = len(xs)
    for a in range(n):
        for b in range(a + 1, n):
            slopes.append((ys[b] - ys[a]) / (xs[b] - xs[a]))
    slopes.sort()
    return slopes[len(slopes) // 2] if slopes else 0.0


def _least_squares_slope(xs, ys):
    """Ordinary least-squares slope of log visits against day index."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _active_days(daily):
    """(day index, visits) pairs for the days the game had any visits."""
    return [(i, v) for i, v in enumerate(daily) if v > 0]


def _level_block(daily, nz):
    """How big the game is right now, in log visits.

    The level is the median of the last 3 non-zero days, so one spike day
    cannot inflate it; the 7-day and 3-day means track the same level on a
    slightly longer window, and log_last is the most recent day alone.
    """
    last_vals = [v for _, v in nz[-3:]]
    level = statistics.median(last_vals)
    return {
        "log_level": math.log(max(level, 1)),
        "log_last": math.log(max(daily[-1], 1)),
        "log_m7": math.log(max(sum(daily[-7:]) / 7, 1)),
        "log_m3": math.log(max(sum(daily[-3:]) / 3, 1)),
    }


def _trend_block(daily, nz):
    """How the game is moving: slopes, week-over-week growth, spike check.

    Theil-Sen (median of pairwise slopes) and OLS slopes of log daily
    visits, the log ratio of week 2's mean to week 1's, the last 3 days
    against the 3 before them, the spike ratio (max of the last 7 days over
    their median), and the most recent day against the last week's best.
    A one-day spike lifts log_last and the spike ratio but barely moves the
    median-based slope, which is what separates it from steady growth.
    """
    xs = [i for i, _ in nz]
    ys = [math.log(v) for _, v in nz]
    w1 = sum(v for i, v in nz if i < 7) / max(1, sum(1 for i, _ in nz if i < 7))
    w2 = sum(v for i, v in nz if i >= 7) / max(1, sum(1 for i, _ in nz if i >= 7))
    med = statistics.median([v for _, v in nz[-7:]])
    vals = [v for _, v in nz]
    if len(vals) >= 6:
        trend37 = math.log(max(sum(vals[-3:]) / 3, 1) /
                           max(sum(vals[-6:-3]) / 3, 1))
    else:
        trend37 = 0.0
    return {
        "slope_ts": _median_slope(xs, ys),
        "slope_ols": _least_squares_slope(xs, ys),
        "log_w2w1": math.log(max(w2, 1) / max(w1, 1)),
        "spike": max(v for _, v in nz[-7:]) / max(med, 1),
        "trend37": trend37,
        "decline": daily[-1] / max(max(daily[-7:]), 1),
    }


def _reach_block(game):
    """How far the game still has to go to reach 100,000 visits, and age."""
    return {
        "log_need": math.log(max(BREAKOUT_TARGET - game["visits"], 1)),
        "log_age": math.log(max(game["days_since_release"], 1)),
    }


def game_features(game):
    """Robust per-game features from one game record.

    Returns a dict of the named base features (level, trend, reach, plus
    the raw record fields the model uses). A game with no non-zero day in
    its window is flat at zero: every trend and level feature is 0, but
    reach and age still come from the record itself.
    """
    daily = game["daily_visits"]
    nz = _active_days(daily)
    feats = {
        "visits": game["visits"],
        "fav": game["favorites"] / max(game["visits"], 1),
        "sess": game["avg_session_min"],
        "age": game["days_since_release"],
        "n_hist": len(nz),
    }
    if not nz:
        feats.update({
            "log_level": 0.0, "slope_ts": 0.0, "slope_ols": 0.0,
            "log_w2w1": 0.0, "spike": 0.0, "log_last": 0.0, "log_m7": 0.0,
            "log_m3": 0.0, "trend37": 0.0, "decline": 0.0,
        })
        feats.update(_reach_block(game))
        return feats
    feats.update(_level_block(daily, nz))
    feats.update(_trend_block(daily, nz))
    feats.update(_reach_block(game))
    return feats


def _shrink_slope(slope_raw, n_hist):
    """The Theil-Sen slope, shrunk toward zero and capped.

    A short history makes a steep slope less trustworthy, so the slope is
    scaled by n / (n + 3); it is then capped at 0.22 a day (and floored at
    -0.05) so a short hot streak cannot project absurd totals.
    """
    return max(SLOPE_FLOOR,
               min(slope_raw * n_hist / (n_hist + SHRINK_HALF_LIFE),
                   SLOPE_CAP))


def _grow_total(level, slope):
    """Sum of the next 30 days if daily visits grow at `slope`, decaying.

    Each day's growth factor decays by 0.96 per day, so the projection
    flattens out instead of compounding forever.
    """
    total = 0.0
    value = level
    for k in range(PROJECTION_DAYS):
        value *= math.exp(slope * (GROWTH_DECAY ** k))
        total += value
    return total


def projection_block(game, feats):
    """Shrunk, capped exponential projection of the next 30 days.

    Returns (log of the projected total visits, log of the flat 30-day
    total at today's level, log of the projected total over the 100,000
    target, the effective slope used, the level itself).
    """
    daily = game["daily_visits"]
    nz = [v for v in daily if v > 0]
    level = math.exp(feats["log_level"]) if nz else 0.0
    s_raw = feats["slope_ts"]
    n = len(nz)
    s = _shrink_slope(s_raw, n)
    tot = _grow_total(level, s)
    proj_g = game["visits"] + tot
    proj_f = game["visits"] + PROJECTION_DAYS * level
    return (math.log(max(proj_g, 1)), math.log(max(proj_f, 1)),
            math.log(max(proj_g, 1) / float(BREAKOUT_TARGET)), s, level)


def feature_row(game, feats):
    """The 39 model features, in the order the model was fitted on.

    ``ll`` is the log level, ``s`` the Theil-Sen slope; ``young`` flags
    games with at most 5 days of history and ``vy`` those with at most 3.
    The interaction terms let the trees treat young games' steep early
    slopes, favorites share and session length differently from older
    games, and the projection terms carry the reachability view: whether
    the game's own growth curve can plausibly add the visits it still
    needs to reach 100,000 within 30 days.
    """
    ll = feats["log_level"]
    s = feats["slope_ts"]
    young = 1.0 if feats["n_hist"] <= YOUNG_DAYS else 0.0
    vy = 1.0 if feats["n_hist"] <= VERY_YOUNG_DAYS else 0.0
    pg, pf, pgr, s_eff, level = projection_block(game, feats)
    log_level = math.log(max(level, 1))
    return [
        ll, s, s * s, s ** 3, feats["slope_ols"], feats["log_w2w1"],
        feats["spike"], feats["log_last"], feats["log_m7"],
        feats["log_need"], feats["fav"], feats["sess"], feats["log_age"],
        feats["n_hist"], feats["trend37"], feats["log_m3"],
        feats["decline"], ll * s, s * feats["log_age"],
        s * feats["fav"] * 10, s * feats["sess"] / 10, s * young, s * vy,
        feats["fav"] * 10 * young, feats["sess"] / 10 * young,
        feats["fav"] * 10 * vy, ll * young, feats["fav"] * feats["sess"],
        feats["fav"] * 10 * s * s, 1.0 if s > HOT_SLOPE else 0.0, vy,
        young, feats["log_level"] * feats["fav"] * 10,
        pg, pf, pgr, s_eff, log_level * vy, s_eff * log_level,
    ]

# ---------------------------------------------------------------------------
# Week-level signals: is this a week where nothing broke out?
# ---------------------------------------------------------------------------

def _established_drift(big_games):
    """Median log week-2/week-1 ratio over the established (>= 25k) games."""
    ratios = []
    for game in big_games:
        daily = game["daily_visits"]
        first_week = sum(daily[:7]) / 7
        second_week = sum(daily[7:]) / 7
        if first_week > 0 and second_week > 0:
            ratios.append(math.log(second_week / first_week))
    return statistics.median(ratios) if ratios else 0.0


def _platform_ratio(games):
    """Log ratio of the whole platform's last-3-days visits to its first 3."""
    tot_last = sum(sum(g["daily_visits"][-3:]) for g in games)
    tot_first = sum(sum(g["daily_visits"][:3]) for g in games)
    return math.log(max(tot_last, 1) / max(tot_first, 1))


def week_signals(snap):
    """Platform drift from the established games (>= 25k visits).

    Returns (median established-games drift, whole-platform ratio). Both
    drift down on a "nothing broke out" week, which is what the empty-list
    gate in rank_once() reads.
    """
    games = snap["games"]
    big = [g for g in games if g["visits"] >= MAX_VISITS]
    return _established_drift(big), _platform_ratio(games)


def looks_empty_week(snap):
    """True when both week signals sit below the empty-week thresholds.

    A week where nothing broke out is slower and weaker still: the
    established games drift down and the whole platform is flat. Only an
    empty list scores on such a week, so the thresholds are the levels
    every breakout week in the practice set cleared.
    """
    drift, ratio = week_signals(snap)
    return drift < EMPTY_GATE_DRIFT and ratio < EMPTY_GATE_RATIO

# ---------------------------------------------------------------------------
# Fitted model (gradient-boosted trees, applied with the standard library)
# ---------------------------------------------------------------------------

def load_model():
    """Load model.json from beside this file (or the working directory)."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "model.json"),
        os.path.join(os.getcwd(), "model.json"),
        os.path.join(os.environ.get("MAKEFUN_BOT_DIR", ""), "model.json"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError("model.json not found beside main.py")


def _walk_tree(z, node):
    """Follow one fitted tree down to its leaf value for row z."""
    while "v" not in node:
        node = node["l"] if z[node["j"]] <= node["t"] else node["r"]
    return node["v"]


def _seed_probability(x, seed_model):
    """Breakout probability of one feature row under one fitted seed."""
    mu = seed_model["mu"]
    sd = seed_model["sd"]
    z = [(v - mu[j]) / sd[j] for j, v in enumerate(x)]
    total = seed_model["base"]
    for tree in seed_model["trees"]:
        total += seed_model["lr"] * _walk_tree(z, tree)
    total = max(-30.0, min(30.0, total))
    return 1.0 / (1.0 + math.exp(-total))


def ensemble_probability(x, model):
    """Mean breakout probability of one feature row over the seeded trees."""
    probs = [_seed_probability(x, m) for m in model["models"]]
    return sum(probs) / len(probs)


def predict_probabilities(feature_rows, model):
    """Breakout probability for each feature row, in row order."""
    return [ensemble_probability(x, model) for x in feature_rows]

# ---------------------------------------------------------------------------
# List-length choice: maximise the expected checker score
# ---------------------------------------------------------------------------

_RANK_WEIGHTS = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]


def _poisson_pmf(lam, t):
    if lam <= 0:
        return 1.0 if t == 0 else 0.0
    return math.exp(-lam + t * math.log(lam) - math.lgamma(t + 1))


def choose_list_length(probs):
    """Best list length k (0..10) under a Poisson model of breakout count.

    A pick at rank i is worth 1 / log2(i + 1) when it is a breakout, and
    the score is divided by the weights of the longer of the pick list and
    the breakout list, so each extra pick is only worth adding while its
    probability beats the dilution it causes. The expected breakout count
    is the sum of the probabilities; the denominator is averaged over a
    Poisson with that mean, truncated at 30.
    """
    ranked = sorted(probs, reverse=True)
    lam = float(sum(probs))
    best_k, best_s = 0, _poisson_pmf(lam, 0)
    for k in range(1, min(MAX_PICKS, len(ranked)) + 1):
        gain = sum(ranked[i] * _RANK_WEIGHTS[i] for i in range(k))
        einv = 0.0
        for t in range(0, 31):
            n = max(k, min(t, MAX_PICKS))
            einv += _poisson_pmf(lam, t) / sum(_RANK_WEIGHTS[:n])
        s = gain * einv
        if s > best_s:
            best_s, best_k = s, k
    return best_k

# ---------------------------------------------------------------------------
# Ranking, with the answer self-checked before it leaves the program
# ---------------------------------------------------------------------------

def rank_once(snap, model):
    """One ranking pass over a validated snapshot (no checks of its own)."""
    games = snap.get("games", [])
    if looks_empty_week(snap):
        return []
    rows = []
    for game in games:
        if game["visits"] >= MAX_VISITS:
            continue
        feats = game_features(game)
        row = [0.0 if not math.isfinite(v) else v
               for v in feature_row(game, feats)]
        rows.append((game["id"], row))
    if not rows:
        return []
    probs = predict_probabilities([row for _, row in rows], model)
    order = sorted(range(len(rows)), key=lambda i: (-probs[i], rows[i][0]))
    k = choose_list_length(probs)
    if k == 0:
        k = 1  # never answer empty on a week the gate did not flag
    return [rows[i][0] for i in order[:k]]


def verify_answer(picks, snap):
    """Check an answer against the rules before it is written.

    Every pick must be the id of a game in this snapshot, that game must be
    eligible (under 25,000 visits), no id may repeat, and there may be at
    most 10 picks. Anything else fails the test whatever the other picks
    are, so a violation here is a hard error, not a silent bad answer.
    """
    if len(picks) > MAX_PICKS:
        raise ValueError("answer holds %d picks, more than %d"
                         % (len(picks), MAX_PICKS))
    if len(set(picks)) != len(picks):
        raise ValueError("answer repeats a game id")
    by_id = {}
    for game in snap.get("games", []):
        by_id[game["id"]] = game
    for pid in picks:
        if pid not in by_id:
            raise ValueError("answer names game %s, not in this snapshot"
                             % pid)
        if by_id[pid]["visits"] >= MAX_VISITS:
            raise ValueError("answer names game %s with %d visits, not "
                             "under %d" % (pid, by_id[pid]["visits"],
                                           MAX_VISITS))


def rank_snapshot(snap, model):
    """Validate, rank, and self-check a snapshot; return the ranked ids.

    The ranking is computed twice and the two runs must agree byte for
    byte, because the grader runs the entry twice and both runs must write
    the same bytes. The answer is then checked against the eligibility
    rules before it is returned.
    """
    validate_snapshot(snap)
    first = rank_once(snap, model)
    second = rank_once(snap, model)
    if first != second:
        raise RuntimeError("ranking is not deterministic across runs")
    verify_answer(first, snap)
    return first

# ---------------------------------------------------------------------------
# Self-test: run the kit's 13 public examples and score them with the
# kit's own checker. Used to prove a rewrite kept the scores identical.
# ---------------------------------------------------------------------------

def find_kit(explicit=None):
    """Locate the bounty kit directory holding examples/ and the checker."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    env_dir = os.environ.get("MAKEFUN_KIT_DIR")
    if env_dir:
        candidates.append(env_dir)
    home = os.path.expanduser("~")
    candidates.append(os.path.join(
        home, "workspace", "makefun", KIT_DIRNAME_GLOB, KIT_DIRNAME_GLOB))
    candidates.extend(sorted(glob.glob(os.path.join(
        home, "workspace", "makefun", "*-kit", "*-kit"))))
    for path in candidates:
        checker = os.path.join(
            path, "examples", "reference", "checker", "pack", "main.ts")
        if os.path.isfile(checker):
            return path
    raise FileNotFoundError(
        "kit not found (looked in MAKEFUN_KIT_DIR and "
        "~/workspace/makefun/*-kit/*-kit); pass --self-test <kit-dir>")


def _checker_score(checker, input_path, reference_path, answer_path):
    """Run the kit checker once; return (score, bar, passed)."""
    out = subprocess.run(
        ["node", checker, input_path, reference_path, answer_path],
        capture_output=True, text=True, timeout=60, check=False)
    text = (out.stdout + out.stderr).strip()
    match = re.search(r"score ([0-9.]+), bar ([0-9.]+): (pass|fail)", text)
    if not match:
        raise RuntimeError("checker output not understood: %r" % text)
    return float(match.group(1)), float(match.group(2)), match.group(3) == "pass"


def run_self_test(kit_dir=None):
    """Score all 13 public examples; print a per-case table; exit code.

    Returns 0 when every case passes its bar, 1 otherwise. The answers
    are computed in-process (the same rank_snapshot() the grader path
    uses) and scored by the kit's own checker, so a passing table proves
    the program as committed reproduces the verified scores.
    """
    kit = find_kit(kit_dir)
    checker = os.path.join(kit, "examples", "reference", "checker",
                           "pack", "main.ts")
    if shutil.which("node") is None:
        print("self-test: node is not on PATH", file=sys.stderr)
        return 1
    model = load_model()
    print("%-5s %8s %5s  %s" % ("case", "score", "bar", "result"))
    total = 0.0
    passed = 0
    with tempfile.TemporaryDirectory(prefix="uv-selftest-") as tmp:
        for case in SELF_TEST_CASES:
            input_path = os.path.join(kit, "examples", "input", case + ".in")
            reference_path = os.path.join(
                kit, "examples", "reference", case + ".out")
            answer_path = os.path.join(tmp, case + ".out")
            with open(input_path, "rb") as fh:
                snap = json.loads(fh.read().decode("utf-8"))
            picks = rank_snapshot(snap, model)
            with open(answer_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": picks}) + "\n")
            score, bar, ok = _checker_score(
                checker, input_path, reference_path, answer_path)
            total += score
            passed += 1 if ok else 0
            print("%-5s %8.4f %5.1f  %s"
                  % (case, score, bar, "pass" if ok else "FAIL"))
    print("total %.4f/%d, %d/%d pass"
          % (total, len(SELF_TEST_CASES), passed, len(SELF_TEST_CASES)))
    return 0 if passed == len(SELF_TEST_CASES) else 1

# ---------------------------------------------------------------------------
# Entry points: /input + /output files, argv paths, or stdin/stdout
# ---------------------------------------------------------------------------

def find_case():
    """Return (input_bytes, output_path or None) for this run."""
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    ins = [n for n in names if n.endswith(".in")]
    if ins:
        name = ins[0]
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        return data, os.path.join(out_dir, case_id + ".out")
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "rb") as fh:
            data = fh.read()
        return data, sys.argv[2]
    return sys.stdin.buffer.read(), None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--self-test":
        kit_dir = args[1] if len(args) > 1 else None
        sys.exit(run_self_test(kit_dir))
    data, out_path = find_case()
    try:
        snap = json.loads(data.decode("utf-8"))
        model = load_model()
        picks = rank_snapshot(snap, model)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print("undervisited-radar: %s" % exc, file=sys.stderr)
        sys.exit(1)
    text = json.dumps({"ranked": picks}) + "\n"
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
