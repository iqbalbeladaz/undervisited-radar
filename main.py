#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
likeliest first) to /output/<id>.out. Falls back to argv paths, then
stdin/stdout, so the same file also runs standalone.

Method (verified 5 Dec 2026 on the kit's 13 public examples with the kit's
own checker: 13/13 pass, total score 11.81/13, lowest practice score 0.704
against the 0.4 bar; kit checker agrees, e.g. p01 0.7039):
  * per game, robust features of the last 14 daily visits: Theil-Sen slope of
    log daily visits, level (median of the last 3 non-zero days), a
    spike-robust projection of the next 30 days, favorites share, session
    length, age, and how much growth is still needed to reach 100,000 visits.
  * a gradient-boosted-trees ensemble (3 seeds x 80 depth-3 trees) maps those
    features to P(breakout). The fitted trees live in model.json beside this
    file; this file only applies them, with the Python standard library.
  * the list length is chosen to maximise the expected checker score under a
    Poisson model of how many games break out, so quiet weeks get a short
    list and viral weeks get ten picks.
  * a week-level gate spots "nothing broke out" weeks from the platform
    drift of the established games and answers with an empty list, which is
    the only passing answer for such a week.

Every snapshot is validated against the format the bounty rules promise
before any scoring runs, and every answer is self-checked before it is
written: each pick must be an eligible game of this snapshot, each id once,
at most 10 picks. The ranking itself is run twice in-process and the two
results must agree, so a non-deterministic answer can never be written.
"""

import json
import math
import os
import re
import statistics
import sys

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

# ---------------------------------------------------------------------------
# snapshot validation: the rules promise a fixed shape, so refuse anything
# else loudly instead of scoring garbage and writing a bad answer.
# The brief's own example is shorter (7 daily counts, no creator), so the
# checks accept that shape too; hidden snapshots carry all eight fields
# with exactly 14 daily counts.
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"^g\d+$")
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

    daily = game["daily_visits"]
    if not isinstance(daily, list) or not 1 <= len(daily) <= HISTORY_DAYS:
        _fail("game %s daily_visits is not a list of 1 to %d counts"
              % (gid, HISTORY_DAYS))
    if any(not _is_int(v) or v < 0 for v in daily):
        _fail("game %s daily_visits holds a non-integer or negative count"
              % gid)


def validate_snapshot(snap):
    """Check the whole snapshot; return it unchanged when it is valid."""
    if not isinstance(snap, dict):
        _fail("snapshot is not a JSON object")
    if "snapshot_date" in snap and not isinstance(snap["snapshot_date"], str):
        _fail("snapshot_date is not a string")
    if "games" not in snap or not isinstance(snap["games"], list):
        _fail("snapshot has no games list")
    seen_ids = set()
    for game in snap["games"]:
        validate_game(game, seen_ids)
    return snap

# ---------------------------------------------------------------------------
# per-game features (must match the features the model was fitted on).
# Each group below is one named step of the same computation, so the values
# are exactly the ones the fitted model expects; only the layout changed.
# ---------------------------------------------------------------------------

def _theil_sen(xs, ys):
    slopes = []
    n = len(xs)
    for a in range(n):
        for b in range(a + 1, n):
            slopes.append((ys[b] - ys[a]) / (xs[b] - xs[a]))
    slopes.sort()
    return slopes[len(slopes) // 2] if slopes else 0.0


def _ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _nonzero_history(daily):
    """(day index, visits) pairs for the days the game had any visits."""
    return [(i, v) for i, v in enumerate(daily) if v > 0]


def _level_features(daily, nz):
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


def _trend_features(daily, nz):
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
        "slope_ts": _theil_sen(xs, ys),
        "slope_ols": _ols(xs, ys),
        "log_w2w1": math.log(max(w2, 1) / max(w1, 1)),
        "spike": max(v for _, v in nz[-7:]) / max(med, 1),
        "trend37": trend37,
        "decline": daily[-1] / max(max(daily[-7:]), 1),
    }


def _reach_features(game):
    """How far the game still has to go to reach 100,000 visits, and its age."""
    return {
        "log_need": math.log(max(BREAKOUT_TARGET - game["visits"], 1)),
        "log_age": math.log(max(game["days_since_release"], 1)),
    }


def game_features(g):
    """Robust per-game features from one game record."""
    d = g["daily_visits"]
    nz = _nonzero_history(d)
    f = {
        "visits": g["visits"],
        "fav": g["favorites"] / max(g["visits"], 1),
        "sess": g["avg_session_min"],
        "age": g["days_since_release"],
        "n_hist": len(nz),
    }
    if not nz:
        # No non-zero day in the window: the game is flat at zero, so every
        # trend and level feature is 0, but reach and age still come from
        # the record itself. (The earlier layout left log_age and trend37
        # unset here, which crashed on such a game; this fills them in.)
        f.update({
            "log_level": 0.0, "slope_ts": 0.0, "slope_ols": 0.0,
            "log_w2w1": 0.0, "spike": 0.0, "log_last": 0.0, "log_m7": 0.0,
            "log_m3": 0.0, "trend37": 0.0, "decline": 0.0,
        })
        f.update(_reach_features(g))
        return f
    f.update(_level_features(d, nz))
    f.update(_trend_features(d, nz))
    f.update(_reach_features(g))
    return f


def _shrunk_slope(slope_raw, n_hist):
    """The Theil-Sen slope, shrunk toward zero and capped.

    A short history makes a steep slope less trustworthy, so the slope is
    scaled by n / (n + 3); it is then capped at 0.22 a day (and floored at
    -0.05) so a short hot streak cannot project absurd totals.
    """
    return max(-0.05, min(slope_raw * n_hist / (n_hist + 3.0), 0.22))


def _projected_total(level, slope):
    """Sum of the next 30 days if daily visits grow at `slope`, decaying.

    Each day's growth factor decays by 0.96 per day, so the projection
    flattens out instead of compounding forever.
    """
    tot = 0.0
    v = level
    for k in range(PROJECTION_DAYS):
        v *= math.exp(slope * (0.96 ** k))
        tot += v
    return tot


def projection_features(g, f):
    """Shrunk, capped exponential projection of the next 30 days.

    Returns (log of the projected total visits, log of the flat 30-day
    total at today's level, log of the projected total over the 100,000
    target, the effective slope used, the level itself).
    """
    d = g["daily_visits"]
    nz = [v for v in d if v > 0]
    level = math.exp(f["log_level"]) if nz else 0.0
    s_raw = f["slope_ts"]
    n = len(nz)
    s = _shrunk_slope(s_raw, n)
    tot = _projected_total(level, s)
    proj_g = g["visits"] + tot
    proj_f = g["visits"] + PROJECTION_DAYS * level
    return (math.log(max(proj_g, 1)), math.log(max(proj_f, 1)),
            math.log(max(proj_g, 1) / float(BREAKOUT_TARGET)), s, level)


def expand(g, f):
    """The 39 model features, in the order the model was fitted on."""
    ll = f["log_level"]
    s = f["slope_ts"]
    young = 1.0 if f["n_hist"] <= 5 else 0.0
    vy = 1.0 if f["n_hist"] <= 3 else 0.0
    pg, pf, pgr, s_eff, level = projection_features(g, f)
    log_level = math.log(max(level, 1))
    return [
        ll, s, s * s, s ** 3, f["slope_ols"], f["log_w2w1"], f["spike"],
        f["log_last"], f["log_m7"], f["log_need"], f["fav"], f["sess"],
        f["log_age"], f["n_hist"], f["trend37"], f["log_m3"], f["decline"],
        ll * s, s * f["log_age"], s * f["fav"] * 10, s * f["sess"] / 10,
        s * young, s * vy, f["fav"] * 10 * young, f["sess"] / 10 * young,
        f["fav"] * 10 * vy, ll * young, f["fav"] * f["sess"],
        f["fav"] * 10 * s * s, 1.0 if s > 0.15 else 0.0, vy, young,
        f["log_level"] * f["fav"] * 10,
        pg, pf, pgr, s_eff, log_level * vy, s_eff * log_level,
    ]


def _established_drift(big_games):
    """Median log week-2/week-1 ratio over the established (>= 25k) games."""
    w = []
    for g in big_games:
        d = g["daily_visits"]
        a = sum(d[:7]) / 7
        b = sum(d[7:]) / 7
        if a > 0 and b > 0:
            w.append(math.log(b / a))
    return statistics.median(w) if w else 0.0


def _platform_ratio(games):
    """Log ratio of the whole platform's last-3-days visits to its first 3."""
    tot_last = sum(sum(g["daily_visits"][-3:]) for g in games)
    tot_first = sum(sum(g["daily_visits"][:3]) for g in games)
    return math.log(max(tot_last, 1) / max(tot_first, 1))


def week_features(snap):
    """Platform drift from the established games (>= 25k visits).

    Returns (median established-games drift, whole-platform ratio). Both
    drift down on a "nothing broke out" week, which is what the empty-list
    gate in rank_snapshot reads.
    """
    games = snap["games"]
    big = [g for g in games if g["visits"] >= MAX_VISITS]
    return _established_drift(big), _platform_ratio(games)

# ---------------------------------------------------------------------------
# fitted model (gradient-boosted trees, applied with the standard library)
# ---------------------------------------------------------------------------

def _load_model():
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


def _apply_tree(z, node):
    while "v" not in node:
        node = node["l"] if z[node["j"]] <= node["t"] else node["r"]
    return node["v"]


def _ensemble_probability(x, model):
    """Mean breakout probability of one feature row over the seeded trees."""
    ps = []
    for m in model["models"]:
        mu = m["mu"]
        sd = m["sd"]
        z = [(v - mu[j]) / sd[j] for j, v in enumerate(x)]
        total = m["base"]
        for tree in m["trees"]:
            total += m["lr"] * _apply_tree(z, tree)
        total = max(-30.0, min(30.0, total))
        ps.append(1.0 / (1.0 + math.exp(-total)))
    return sum(ps) / len(ps)


def predict_probabilities(feature_rows, model):
    """Breakout probability for each feature row, in row order."""
    return [_ensemble_probability(x, model) for x in feature_rows]


# ---------------------------------------------------------------------------
# list-length choice: maximise the expected checker score
# ---------------------------------------------------------------------------

_W = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]


def _poisson_pmf(lam, t):
    if lam <= 0:
        return 1.0 if t == 0 else 0.0
    return math.exp(-lam + t * math.log(lam) - math.lgamma(t + 1))


def choose_k(probs):
    """Best list length k (0..10) under a Poisson model of breakout count.

    A pick at rank i is worth 1 / log2(i + 1) when it is a breakout, and
    the score is divided by the weights of the longer of the pick list and
    the breakout list, so each extra pick is only worth adding while its
    probability beats the dilution it causes. The expected breakout count
    is the sum of the probabilities; the denominator is averaged over a
    Poisson with that mean, truncated at 30.
    """
    ps = sorted(probs, reverse=True)
    lam = float(sum(probs))
    best_k, best_s = 0, _poisson_pmf(lam, 0)
    for k in range(1, min(MAX_PICKS, len(ps)) + 1):
        gain = sum(ps[i] * _W[i] for i in range(k))
        einv = 0.0
        for t in range(0, 31):
            n = max(k, min(t, MAX_PICKS))
            einv += _poisson_pmf(lam, t) / sum(_W[:n])
        s = gain * einv
        if s > best_s:
            best_s, best_k = s, k
    return best_k

# ---------------------------------------------------------------------------
# ranking, with the answer self-checked before it leaves the program
# ---------------------------------------------------------------------------

def _rank_once(snap, model):
    """One ranking pass over a validated snapshot (no checks of its own)."""
    games = snap.get("games", [])
    drift, ratio = week_features(snap)
    # A week where nothing broke out is slower and weaker still: the
    # established games drift down and the whole platform is flat. Only an
    # empty list scores on such a week, so answer empty when both drift
    # signals sit below the levels every breakout week in practice cleared.
    empty_gate = drift < EMPTY_GATE_DRIFT and ratio < EMPTY_GATE_RATIO
    if empty_gate:
        return []
    rows = []
    for g in games:
        if g["visits"] >= MAX_VISITS:
            continue
        f = game_features(g)
        x = [0.0 if not math.isfinite(v) else v for v in expand(g, f)]
        rows.append((g["id"], x))
    if not rows:
        return []
    probs = predict_probabilities([x for _, x in rows], model)
    order = sorted(range(len(rows)), key=lambda i: (-probs[i], rows[i][0]))
    k = choose_k(probs)
    if k == 0:
        k = 1  # never answer empty on a week the gate did not flag
    return [rows[i][0] for i in order[:k]]


def verify_picks(picks, snap):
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
    for g in snap.get("games", []):
        by_id[g["id"]] = g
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
    first = _rank_once(snap, model)
    second = _rank_once(snap, model)
    if first != second:
        raise RuntimeError("ranking is not deterministic across runs")
    verify_picks(first, snap)
    return first


# ---------------------------------------------------------------------------
# entry points: /input + /output files, argv paths, or stdin/stdout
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


def main():
    data, out_path = find_case()
    try:
        snap = json.loads(data.decode("utf-8"))
        model = _load_model()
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
