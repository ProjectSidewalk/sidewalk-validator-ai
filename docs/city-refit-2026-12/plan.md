# Plan: does refitting the confidence map to a city's own share of wrong labels work as it would really be used?

Development cities only. The sealed cities stay unread. This plan is frozen (sha256 in REPORT.md) before any number below is computed. What we already know, and
so cannot claim as new: with the share taken from ALL of a city's votes, evaluation labels included, Obstacle coverage rose from 30% to 51% and SurfaceProblem
from 53% to 65% at about equal precision. This test removes that leak. The same development cities and the same scores are reused, so a pass is a reason to
build a fresh test, not proof.

## Data
- Scores: the `base` city-fold models, seed 42. No score comes from a model that saw the city.
- Votes: human Agree/Disagree votes with times, first vote per person and label, AI votes removed. 38 of the 44 development cities have times.
- Cells (type, city) for the test: the city has at least 100 timed votes on the type; EVERY label touched by those first 100 votes is removed; at least 20 labels of each
  class and 50 later labels with a majority of 2+ votes remain. For the vote curve the same with 400, so that all K share one set of labels.
  Cities without times: a separate table, labels in random order (20 draws averaged), called optimistic; no claim rests on it.
- Reference on evaluation labels: expert vote where there is one, else the training verdict (as before).
- Evaluation weights: each cell is reweighted to its share of wrong labels among later labels with 2+ human votes and a majority, not shrunk. No rule ever sees it.
- The AI can Agree only when its verdict is "correct" (p(wrong) under 0.5), as in the API. The earlier report did not require this.

## Estimating the share from the first K votes, K = 25, 50, 100, 200, 400
Take the first K votes on the type in time order. Each label in them counts once, wrong if its votes so far lean Disagree, right if they lean Agree, dropped if tied.
k wrong of n. (The truth uses labels with 2+ votes, so single-vote noise is part of the error we measure.) The all-city share q is computed without the city.
- **today:** the map fitted at q. No local votes.
- **raw:** k/n (at least half a label of each kind).
- **shrunk:** (k + 20q) / (n + 20).
- **cautious (the rule under test):** the 80th percentile of Beta(k + 20q, n - k + 20(1 - q)). A higher share of wrong labels means fewer AI votes.
- **bar moved:** today's map with the bar at 0.90, 0.88, 0.85, and the bar that matches the cautious rule's pooled coverage on the same labels.
The map is the same isotonic fit on the model's own familiar validation labels; only the share changes. The bar is 0.92 unless said otherwise. Agree votes only.

## Outcomes, per type
Precision (cells pooled by their label counts) and coverage; 95% intervals from 2,000 draws of cities, then panorama groups and the truth share; the number of cells whose
precision is under 0.92, over one fixed set for all rules: cells with 20 or more scored Agree votes under today's map or the cautious rule; differences from today on the same draws.

## Pass (one test: cautious, K = 100)
1. coverage up by at least 10 points on Obstacle or on SurfaceProblem, with the interval of the change above 0;
2. no type's lower precision bound under 0.92. If a type is already under 0.92 with today's map, the clause fails all the same and we say so; and
3. no more cells under 0.92 than today, summed over types.
A pass alone is not a recommendation: on the type that gains, precision must also be higher than with the bar moved to the same coverage (interval of the paired difference above 0).
Otherwise the simpler bar change does the same work and the refit is not worth building. Other K and rules are descriptive, and none may replace the tested one afterwards.

## Selection
1. Error of the share: estimate from the first K votes minus the share in the later votes, per cell: median error, median size of error, and how many cells are
   understated by a third or more (the unsafe direction: more AI votes than deserved).
2. People choose what to vote on: reweight the later votes to the city's whole label mix by the AI's stored verdict (Agree, Unsure, Disagree), and score the rules
   again with that share as the truth.
3. The AI's own Agree hides labels from review. Measure how much less often a label gets a human vote after an AI Agree than after an AI Unsure. Then give the cautious rule
   the share that would be seen if AI Agree labels were reviewed that much less, and if they were never reviewed.
4. Votes after the switch: the share must be estimated from labels chosen without regard to the AI's vote. If 3 shows damage, the design needs a random check sample.

## The served format
Repeat today and cautious (K = 100) with scores rounded to float32 and read through the served grid (steps of 0.000001 at the top), to see what is lost when the map is
stored as it is now.

## Limits known in advance
Crosswalk has 4 cells with enough votes; its interval still counts in clause 2. Evaluation labels are ones that got a clear verdict, so real precision is lower. Votes are crowd votes, and
experts overturn some kinds of crowd rejection. Three of the types can only fail this test, not pass it.

## Critiques before freezing (2026-12-24)
Both refused the first version. Taken: truth share unshrunk, with a minimum count and its own uncertainty (both); the test on all labels after the first 100 votes (Neon);
one fixed set of cells for the count under 0.92 (both); the unsafe direction of the review simulation, id check, float32 constant (Fable); the bar change as a condition for
recommending (Neon). Not taken: replacing clause 2 by "not worse than today" (Neon). The coordinator set that clause; we report today's bound beside it. A cities-only
bootstrap (Neon): the two-stage one is wider, so the cautious choice.
