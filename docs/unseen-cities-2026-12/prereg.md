# Pre-registration: do our fixes hold in cities no choice was made on?

Version 2, after critiques by Fable and Neon (both refused to sign version 1; changes listed at the end). Two locks: this plan is committed
first; a later commit fills in "Locked choices" (arm, gate rule), and `train.py --split final` refuses any arm not named there.

## What is sealed
Six cities (4 US, 2 outside; the 4/2 split was fixed before the draw), 14,852 labels, drawn at random (seed 20261224) from 16 cities with
at least 10 labels of each class in three or more types, using class counts only. sha256 of the JSON list:
`9c32bf6e361468428ea99da957772f67e6e99e81644fa5b391a9700c1dff35a5`. Seattle, Chicago, Amsterdam and the three cities earlier rounds held out were not
eligible. No model of this study trained on or scored the six.
Limits: two development cities are in the same country as the sealed non-US ones, so nothing here speaks for a **new country**. The served
models trained on all six, so "today" means today's recipe retrained without them. Vote statistics (not model output) of all cities
were seen before the arms were designed. Humans may have seen an old AI vote before voting; AI votes themselves never count.

## Reference
**`r`: the expert's vote where one exists, otherwise the training verdict.** Secondary: the training verdict alone; experts alone.
Rows are never dropped from scoring; n is printed with every number.

## Arms
Candidates, fixed: `base`, `bal`, `joint`, `anchor`, `dinov3` (that is also the tie-break order). Every table an arm uses is fitted on its own
training rows. The expert gold set is never trained on. Development: seed 42, plus 43 for `base`; five city folds. Final: seeds 42, 43, 44, logits averaged.

## Choosing `best` on development
Highest mean over the five types of the city-mean within-city AUC on unseen rows. It must (a) beat `base` by at least 0.005 and by more than the
difference between `base` seeds 42 and 43 on the same statistic, (b) lose no more than 0.010 on any type, on all rows and on rows with 3 or more votes, and
(c) not lose on the mean against experts alone. If none passes, the final reads `base` alone, for the gate.

## Primary read (one)
Mean over types of the city-mean within-city AUC on sealed rows, `best` minus `base`. Cells need 10 labels of each class (Crosswalk 4 cities,
CurbRamp 5, the other three 6). Interval: 95%, 2,000 draws of the six cities (one draw shared by all types), then panorama groups (200 draws
per city, reused). A type with fewer than 3 eligible cities would be dropped; none is.
- **Works:** interval above 0, AND exact sign-flip one-sided p <= 0.05 (each city's differences for all its types
  flip together; 64 patterns of the same statistic), AND point estimate at
  least +0.005, AND no type's point estimate below -0.010.
- **Fails:** point estimate at or below 0. Otherwise **undecided**, reported as such and not re-read.

## Gate read (one): what may the AI vote on in a new city, in a country it already knows
Agree only, bar 0.92. Model: `best` if the primary Works, otherwise `base`; seed 42 alone, as production serves one model. Map: isotonic, fitted on the
model's own familiar validation panoramas (a tenth of the training groups, 3 m merged) under the type's production prior, on training verdicts
as in serving; `r` is used only to score. In each sealed city rows are
reweighted to that city's own share of incorrect labels (labels with 2 or more human votes, shrunk with 20
pseudo-labels toward the type). Cities need 20 labels of each class.
Pooled precision = sum over cities of weighted right over weighted voted, each city weighted by its label count.
A type **passes the crowd gate (provisional)** only if at least 5 cities have 50 or more AI Agree votes, both lower bounds (two-sided 95%: pooled bootstrap; t-interval over
city precisions) are at least 0.92, and none of those cities is below 0.90. Fewer cities: **not assessable** (certain for Crosswalk, which has
too few; CurbRamp needs all 5 of its cities). Otherwise:
**not shown to clear 0.92**, reported with its measured precision and interval.
No outcome here switches votes off (amendment of 2026-12-24, below).
The sealed verdicts are mostly crowd votes, some cast after an old AI vote was visible, so a pass certifies no type for unattended use.
It needs expert agreement as well: existing expert votes where they exist, else a new check (highest risk: Obstacle, SurfaceProblem).
The precision is on labels that got a verdict; ambiguous labels in real traffic are not covered.

## Amendment, 2026-12-24, before any sealed read
Version 2 said a type that misses the bar abstains until a local check passes. Jon decided that narrowly missing 0.92 is no reason to stop votes
("I don't want to stop AI obstacle Agrees just because at 91%"). The statistics, cities and thresholds above are unchanged; only the consequence
is: the gate read now describes, and any hold is a separate policy choice. The two critics have not seen this change.

## Outcome, 2026-12-24: the sealed cities were NOT read
No arm met the choice rule (best: `joint`, +0.0028 of the needed +0.005, and -0.028 on Obstacle rows with 3 or more votes). The plan would then
read `base` alone for the gate. We chose not to: no choice of arm needs confirming, 14 to 16 development cities already give the same number out of city, no decision
depends on it since the amendment, and these are the only untouched cities. Fable reviewed this and recommended it. They stay sealed for a
later model that earns a comparison. The choices below stay unfilled, so `train.py --split final` still refuses to run.

## Locked choices (second commit)
_Not yet filled. It will hold the lines `FROZEN ARMS: base, <best>` and `FROZEN GATE RULE: today` or `local`, which the code reads._

## What the critiques changed
- Fable: reference `r` (the pooled verdict punished an arm that learns the experts' answer); sign-flip test (a percentile interval over six cities
  is too narrow); one committed final script with a dry run; the lock in the trainer; a floor on both classes in the gate.
- Neon: effect floor and per-type guard; gate on `best` only if the primary Works; single-seed gate as served; 20 labels per class; both
  poolings; cities under 50 votes count as missing evidence, not as passing; the claim limited to known countries.
- Round 2. Fable: single-seed gate, map on training verdicts and the locks were in the text but not in the code; now they are. Neon: "safe from
  day one" renamed; sign-flip and interval levels spelled out.
- Not taken from Neon: a one-stage city bootstrap (the two-stage one is wider, so the cautious choice); a crowd-only reference (it rewards copying the crowd's error, Fable's first objection), and a new blinded expert audit
  of 150 votes per type (no rater is available today; the text says what this leaves open instead).
