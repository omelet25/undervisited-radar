"""Undervisited Radar: rank the games most likely to break out.

Reads one snapshot of game records per input file and writes, for each,
a ranked list of at most 10 game ids: the games under 25,000 total
visits judged likeliest to pass 100,000 visits within 30 days.

Design notes (calibrated on the public practice snapshots):
- A breakout needs roughly 75,000+ further visits in 30 days, so it is
  never reached by holding the current level: it needs compounding
  growth.  What the snapshot can show is a *sustained level* plus a
  trajectory that is still rising at the end of the window, plus signs
  that the growth will keep compounding (engagement quality, youth).
- The level terms are the mean and, more heavily, the minimum of the
  last 3 days (the floor a game actually held), with smaller anchors
  on the 7-day mean and median.
- Trajectory terms: the slope of the last 3 days and the slope across
  the active window (last active days vs first active days).  Games
  whose launch spike is already decaying sink here, however large
  their level is.
- A one-off spike is handled by a hinge penalty: when the largest of
  the last 3 days is more than about e^2 times the game's established
  baseline (its active days before those 3), the excess is penalised
  hard.  In the practice data no game past that hinge ever broke out,
  while fast risers below it broke out often, so the hinge starts
  only there.  A spike with no baseline behind it (a brand-new game)
  is not penalised.
- The 7-day growth ratio is a gate, not a driver: below 0.8 a game is
  dropped (no such game broke out in practice).  A bonus applies in
  the 1.5-3 and 3-8 bands, where breakouts concentrate.
- Favorites share and session length are weak but real signs of
  staying power; youth helps; the remaining distance to 100,000
  visits is a small penalty; a small bonus covers brand-new launches
  (age <= 2 days) with a strong last day.
- The week itself matters: when the established games (25,000+
  visits) are drifting down as a whole, those weak weeks produce no
  breakouts at all and the only correct answer is an empty list.
  The drift of established games separates those weeks cleanly in
  the practice data (<= 0.88 vs >= 0.98).  With no established games
  the empty-list rule never fires.
- List length follows the week: quiet weeks get 5 picks, normal 6,
  viral 10 (in a viral week the score denominator is capped at 10
  picks anyway, so a full list costs nothing).

The program is deterministic: fixed weights, no randomness, no clock,
ties broken by game id.  It never raises: any malformed input still
produces an (empty) answer file.
"""

import json
import math
import os
import sys

# ------------------------------------------------------------------
# Weights and thresholds (kept coarse on purpose; see design notes).
# ------------------------------------------------------------------
W_LEVEL = 0.35       # log of the mean of the last 3 days
W_FLOOR = 1.0        # log of the minimum of the last 3 days
W_LEVEL7 = 0.1       # log of the mean of the last 7 days
W_MED7 = 0.1         # log of the median of the last 7 days
W_GROWTH = 0.15      # log of the 7d/7d growth ratio (capped)
W_BAND_HI = 0.25     # bonus when the growth ratio is in [3, 8]
W_BAND_MID = 0.5     # bonus when the growth ratio is in [1.5, 3]
W_ACCEL = 0.2        # log of last-3-days vs the 4 days before them
W_SLOPE3 = 0.8       # log of last day vs the day 2 before it
W_SLOPE_ACT = 1.15   # log slope across the active window
W_LAUNCH = 0.3       # log of last day, only for age <= 2 days
W_FAV = 7.5          # favorites / visits ratio
W_SESSION = 0.02     # average session length in minutes
W_YOUTH = 0.35       # -log(days since release)
W_NEED = 0.1         # -log(visits still needed to reach 100,000)
W_POSITIVE = 0.25    # share of day-to-day steps that are positive
W_SPIKE = 2.5        # hinge penalty on a spike past its baseline

GATE_RATIO = 0.8     # growth ratio below this: never breaks out
SPIKE_HINGE = 2.0    # hinge point of the spike penalty (log scale)
DRIFT_NONE = 0.92    # established-games drift at/below this: empty list
DRIFT_VIRAL = 1.20   # drift at/above this: viral week, list 10
DRIFT_NORMAL = 1.10  # drift at/above this: normal week, list 6
PICKS_QUIET = 5      # otherwise a quiet week: list 5
PICKS_NORMAL = 6
PICKS_VIRAL = 10
PICKS_NO_ESTABLISHED = 7  # no established games: drift is undefined

VISITS_CAP = 25000   # only games under this many visits are eligible
TARGET = 100000      # breakout threshold


def _num(value, default=None):
    """Coerce a JSON value to a finite float, else return default."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else default
    return default


def _daily(game):
    """Return the daily visit counts as a list of floats (>= 0)."""
    raw = game.get("daily_visits")
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        v = _num(item, 0.0)
        out.append(v if v > 0.0 else 0.0)
    return out


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _features(game):
    """Compute the breakout score for one eligible game.

    Returns None when the game shows no recent activity at all or is
    fading (growth ratio under the gate).
    """
    daily = _daily(game)
    visits = _num(game.get("visits"), 0.0)
    favorites = _num(game.get("favorites"), 0.0)
    session = _num(game.get("avg_session_min"), 0.0)
    age = _num(game.get("days_since_release"), 0.0)

    last3 = daily[-3:]
    mean3 = sum(last3) / len(last3) if last3 else 0.0
    min3 = min(last3) if last3 else 0.0
    last7 = daily[-7:]
    mean7 = sum(last7) / len(last7) if last7 else 0.0
    med7 = sorted(last7)[len(last7) // 2] if last7 else 0.0

    recent7_sum = sum(last7)
    if recent7_sum <= 0.0:
        return None
    if len(daily) >= 14:
        early7_sum = sum(daily[:7])
    elif len(daily) > 7:
        early7_sum = sum(daily[: len(daily) - 7])
    else:
        early7_sum = 0.0
    # Smoothed ratio: a brand-new game has an empty early window and
    # counts as fast-growing; a fading game falls under the gate.
    ratio = (recent7_sum + 1.0) / (early7_sum + 1.0)
    if ratio < GATE_RATIO:
        return None

    # Acceleration inside the last week: last 3 days vs the 4 before.
    if len(daily) >= 7:
        prev4 = daily[-7:-3]
        accel = (mean3 + 1.0) / (sum(prev4) / len(prev4) + 1.0)
    else:
        accel = 1.0

    # End-of-window direction: last day vs the day two before it.
    if len(daily) >= 3:
        slope3 = math.log((daily[-1] + 1.0) / (daily[-3] + 1.0))
    else:
        slope3 = 0.0

    # Slope across the active window: the game's own launch ramp is
    # compared with its latest active days, ignoring the zero days
    # before release.
    active = [x for x in daily if x > 0.0]
    if len(active) >= 2:
        head = active[:3]
        tail = active[-3:]
        slope_act = math.log(
            (sum(tail) / len(tail) + 1.0) / (sum(head) / len(head) + 1.0)
        )
    else:
        slope_act = 0.0

    # Spike hinge: the largest of the last 3 days against the game's
    # established baseline (its active days before those 3).  Only
    # the excess past the hinge is penalised, and a game without a
    # baseline (fewer than 4 earlier active days) is never penalised.
    spike_hinge = 0.0
    base_active = [x for x in daily[:-3] if x > 0.0]
    if len(base_active) >= 4 and last3:
        baseline = sum(base_active) / len(base_active)
        spike = math.log((max(last3) + 1.0) / (baseline + 1.0))
        spike_hinge = max(0.0, min(spike, 3.4) - SPIKE_HINGE)

    # Share of day-to-day steps that go up (consistency of growth).
    steps = 0
    ups = 0
    for a, b in zip(daily, daily[1:]):
        steps += 1
        if b > a:
            ups += 1
    pos_frac = ups / steps if steps else 0.0

    fav_ratio = favorites / visits if visits > 0.0 else 0.0
    if fav_ratio > 1.0:
        fav_ratio = 1.0
    need = TARGET - visits
    if need < 1.0:
        need = 1.0
    launch = math.log1p(daily[-1]) if daily and age <= 2.0 else 0.0

    score = (
        W_LEVEL * math.log1p(mean3)
        + W_FLOOR * math.log1p(min3)
        + W_LEVEL7 * math.log1p(mean7)
        + W_MED7 * math.log1p(med7)
        + W_GROWTH * math.log(min(max(ratio, GATE_RATIO), 8.0))
        + W_ACCEL * math.log(_clamp(accel, 0.5, 4.0))
        + W_SLOPE3 * _clamp(slope3, -2.0, 2.0)
        + W_SLOPE_ACT * _clamp(slope_act, -2.0, 2.0)
        + W_LAUNCH * launch
        + W_FAV * fav_ratio
        + W_SESSION * session
        - W_YOUTH * math.log(age if age > 1.0 else 1.0)
        - W_NEED * math.log(need)
        + W_POSITIVE * pos_frac
        - W_SPIKE * spike_hinge
    )
    if 3.0 <= ratio <= 8.0:
        score += W_BAND_HI
    elif 1.5 <= ratio < 3.0:
        score += W_BAND_MID
    return score


def _established_drift(games):
    """Drift of established games: last-3-days vs first-3-days totals.

    Returns None when there are no established games (or no early
    window to compare against), in which case the none-week rule
    must not fire.
    """
    num = 0.0
    den = 0.0
    for game in games:
        visits = _num(game.get("visits"))
        if visits is None or visits < VISITS_CAP:
            continue
        daily = _daily(game)
        if len(daily) < 6:
            continue
        num += sum(daily[-3:]) / 3.0
        den += sum(daily[:3]) / 3.0
    if den <= 0.0:
        return None
    return num / den


def rank_snapshot(data):
    """Return the ranked list of game ids for one parsed snapshot."""
    if not isinstance(data, dict):
        return []
    games = data.get("games")
    if not isinstance(games, list):
        return []
    games = [g for g in games if isinstance(g, dict)]

    drift = _established_drift(games)
    if drift is not None and drift <= DRIFT_NONE:
        return []  # a week where nothing breaks out

    scored = []
    for game in games:
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        visits = _num(game.get("visits"))
        if visits is None or visits >= VISITS_CAP:
            continue
        score = _features(game)
        if score is None:
            continue
        scored.append((score, gid))
    # Highest score first; ties broken by id so the order is stable.
    scored.sort(key=lambda item: (-item[0], item[1]))

    if drift is None:
        limit = PICKS_NO_ESTABLISHED
    elif drift >= DRIFT_VIRAL:
        limit = PICKS_VIRAL
    elif drift >= DRIFT_NORMAL:
        limit = PICKS_NORMAL
    else:
        limit = PICKS_QUIET
    return [gid for _, gid in scored[:limit]]


def answer_for_file(path):
    """Compute the answer for one input file; never raises."""
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        picks = rank_snapshot(data)
    except Exception:
        picks = []
    return json.dumps({"ranked": picks}) + "\n"


def main(argv):
    if len(argv) >= 3:
        # Explicit input/output file pair.
        text = answer_for_file(argv[1])
        with open(argv[2], "w", encoding="utf-8") as fh:
            fh.write(text)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        text = answer_for_file(os.path.join(in_dir, name))
        out_path = os.path.join(out_dir, name[: -len(".in")] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
