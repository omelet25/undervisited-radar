# Undervisited Radar

A small, deterministic Python program for the make.fun bounty
"Undervisited Radar: Rank the Next Roblox Breakout".

For each snapshot file in the input directory it writes a ranked list
of at most 10 game ids — the games under 25,000 total visits judged
likeliest to pass 100,000 visits within the next 30 days.

## How it works

- The main signal is a *sustained level*: the mean and, more heavily,
  the minimum of a game's last 3 days of visits (the floor it held),
  with smaller anchors on the 7-day mean and median.
- Trajectory matters as much as level: the slope of the last 3 days
  and the slope across the game's active window reward games still
  rising at the end of the window and sink launch spikes that are
  already decaying.
- A spike far above the game's own established baseline (more than
  about e^2 times it) is penalised through a hinge; a spike with no
  baseline behind it (a brand-new game) is not.
- The 7-day growth ratio acts as a gate (below 0.8 a game is dropped)
  plus a bonus in the bands where breakouts concentrate.
- Favorites share, session length and youth add small bonuses; the
  remaining distance to 100,000 visits is a small penalty.
- If the established games (25,000+ visits) are drifting down as a
  whole, the week is judged a no-breakout week and the answer is an
  empty list.

## Running

    MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py

or with an explicit pair: `python3 main.py <input.in> <output.out>`.
Standard library only; no randomness, no clock, byte-identical output
for identical input.
