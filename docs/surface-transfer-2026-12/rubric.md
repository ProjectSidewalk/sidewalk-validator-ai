# Rubric for the blind SurfaceProblem read (frozen 2026-12-23, before any crop was opened)

The reader is a language model (Claude Opus 5.6). Its readings are **a model's opinion, never ground truth, never
training data and never gold**. They exist to say where the crowd verdict and the validator part ways.

The wording follows Project Sidewalk's own labeling guide
(`SidewalkWebpage/app/views/labelingGuide/labelingGuideSurfaceProblems.scala.html`, `develop`, read 2026-12-23):
"a problem that would cause a bumpy or otherwise uncomfortable experience for someone using a wheelchair or other
assistive devices".

## What the reader sees

One image per item: left, the label-centred view (about 4x the crop), right, the crop the validator scores. A small
open ring marks the label point. Not shown: item id, deployment, labeler, tags, severity, votes, model score, stratum.
The image content can still give the region away.

## Two verdicts per item

**`guide`**: would the guide place a Surface Problem label at the ring?

- `correct`: at the ring (or touching it, within about the ring's width) the **pedestrian route** has one of: cracks,
  broken or missing paving; a height step, heave or sunken slab; grass or weeds growing over or between slabs beyond a
  trace; gravel, sand, dirt or mud as the surface or spread over it; **brick, cobblestone, setts or other rough unit
  paving, even when intact** (the guide says to label them); a grate, gap or uneven cover that could catch a caster; a
  steep side slope such as a driveway cut; a long stretch under 3 ft wide; heavy leaves or debris; tram or rail tracks
  crossing the route. Low severity still counts. Avoidable still counts. An unmarked crossing between curb ramps is
  on the route.
- `incorrect`: the surface at the ring is smooth and even (ordinary slab joints, stains, patches flush with the slab,
  smooth flush covers); or the ring is not on a pedestrian route (carriageway, lawn, private drive interior, wall); or
  the thing marked is another type (an obstacle, a missing curb ramp, no sidewalk at all).
- `cant_tell`: hidden, too far or too blurred, or the reader is close to 50:50.

**`functional`**: the same question with intact unit paving taken out. Smooth, level brick or pavers are `incorrect`;
rough cobbles, or brick that is heaved, missing or widely jointed, are `correct`. On every other surface it equals
`guide`. The difference between the two verdicts is the part that is a matter of policy and not of perception.

## Cause (one code)

- For `correct`: `crack`, `height`, `veg`, `loose`, `brick_intact`, `brick_rough`, `cover`, `slope`, `narrow`,
  `debris`, `rail`.
- For `incorrect`: `intact`, `trace` (a hairline or a speck below the bar), `off_route`, `wrong_type`,
  `near_miss` (a real problem is visible but clearly not at the ring).
- For `cant_tell`: `occluded`, `far_blur`, `borderline`.

Confidence: `h` or `l`.

## Analysis fixed in advance

1. First: agreement with the expert votes on the anchor items and repeat consistency, `cant_tell` reported apart.
2. The reader counts as usable evidence on a question only if agreement with the experts on decided anchors is at
   least 70% **and** its Wilson lower bound is above 50%. Otherwise the split below is reported as unusable.
3. Each held-out disagreement between crowd and model is assigned: crowd wrong (reader sides with the model), model
   wrong (reader sides with the crowd), ambiguous (`cant_tell`). Weights are cell size over cell draws; intervals are a
   stratified bootstrap within cells.
4. The validator's within-city AUC is recomputed against the reader's verdicts, for the held-out deployments and for a
   matched sample of the familiar `test` share, with `cant_tell` (a) dropped, (b) counted as the crowd's verdict,
   (c) counted wrong for the model. Gap closed = 1 - (gap under the reader) / (gap under the crowd, same items).
5. Main verdict: `guide`. `functional` is the registered second reading.
