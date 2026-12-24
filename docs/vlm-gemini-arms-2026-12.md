# Gemini few-shot, two-scale context and rewritten-definition arms (2026-12)

Issue [#47](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/47). This document was committed in two
steps: the **pre-registration** below was committed and pushed before the first scored request of any leg, and the
results, deviations and cost table were added after the legs ended. `git log -p` on this file shows both.

See also [`vlm-gemini-neon-2026-12.md`](vlm-gemini-neon-2026-12.md): `gemini-4-neon` on all 7,572 crops, with few-shot,
rewritten definitions and a replicate.

**The rewritten definitions and the two-scale sentence were written for this run and were not reviewed by the PI
before it.** One wording per type and one context sentence were fixed in advance; nothing was selected on held-out
data.

## Pre-registration (committed before any scored call)

### Question

PR #105 scored 7,572 held-out crops (public deployments, `test` + `test_heldout`, five types) with `gemini-3.8-flash`,
zero-shot, thinking `low`: macro-AUC 0.821 [0.810, 0.830] against 0.921 for the round-3 classifier on the same crops.
How much of that gap does a tuned prompt close: few-shot examples, a wider second image, or rewritten definitions?
And where does a frontier model (`gemini-4-neon`) sit, zero-shot? No deployment decision hangs on the answer.

### Legs

All legs: Vertex AI, global endpoint, temperature 0, thinking `low`, the #105 JSON answer and elicited confidence
(`analysis/vlm_gemini.py`), public deployments only (the #105 cities list, sha256 over sorted ids
`d830aa39...5fd5a`), request labels `experiment=gemini-arms-2026-12` and `leg=<leg>`.

| Leg | Directory (`--name`, leg name) | What | Crops | Cap $ |
|---|---|---|---|---|
| Z | `gemini-3.8-flash-z2` | zero-shot, a second run of the 11-12 leg's exact settings (same query texts, pinned in a test) | 7,572 | 22 |
| R | `gemini-3.8-flash-rewrite` | `--definitions-file docs/vlm-gemini-arms-2026-12/definitions.json` | 7,572 | 22 |
| F | `gemini-3.8-flash-fewshot4` | `--fewshot 4`, seed 20261021 (`vlm_baseline.FEWSHOT_SEED`, the existing rule) | 7,572 | 65 |
| F2 | `gemini-3.8-flash-s2-fewshot4` | `--fewshot 4 --fewshot-seed 20261207` | wave 1 only | 22 |
| C | `gemini-3.8-flash-twoscale` | `--context-root`: the tight crop, then the 4x wide crop of #14; NoCurbRamp, Obstacle, SurfaceProblem | 6,083 | 35 |
| N | `gemini-4-neon` | `gemini-4-neon`, zero-shot | wave 1 only | 60 |

Every leg carries `--stop-after 2026-12-07T05:00-08:00` and `--max-cost-usd <cap>`; the caps sum to $226, under the
$250 limit for the whole experiment.

**Rewritten definitions** ([`definitions.json`](vlm-gemini-arms-2026-12/definitions.json), sha256 of its canonical
JSON `26b3bf9b...7e3d`): one fixed three-sentence template per type: what the label marks, when it is correct, when it
is wrong. They replace `vlm_baseline.DEFINITIONS`; the centre sentence, the question and the JSON sentence stay.

**Two-scale sentence** (`vlm_gemini.CONTEXT_SENTENCE`), sent before the definition, with the tight crop first and the
wide crop second in the same user turn:

> Two images of the same place follow: the first is a close-up crop around the labelled point, the second a wider
> crop of the same view, centred on the same point, showing its surroundings.

The wide crop is `context_crops.py`'s 4x crop (`<Type>/context/wide/`), capped at the whole view; the share capped
is read from its `index.csv` (`wide_clipped`).

**Exemplars.** `--fewshot 4` is two correct and two incorrect `train` crops of public deployments, the first of each
class in the seeded pool order that are not on the query's panorama, interleaved correct/incorrect (so the last
example is always a "No"), each answered with the unchanged question and `Yes`/`No`. For both seeds no held-out crop
shares a panorama with a shared example, so every query of a type sees the same four. The example ids are pinned by
sha256 in [`fewshot_examples.json`](vlm-gemini-arms-2026-12/fewshot_examples.json); the images are not committed (the
#105 rule) and are kept on durable storage with the run (below).

**Waves.** Every leg first scores a seeded, class-stratified sample (`vlm_gemini.wave_sample`, seed 20261206): 600
crops per type and all 290 Crosswalk crops, 2,690 in all (1,800 for leg C). The counts and the sha256 of each type's
sorted `label_uid` list are in [`wave1_sample.json`](vlm-gemini-arms-2026-12/wave1_sample.json); the lists are on
durable storage. Wave 2 is the remainder, by resume. Legs F2 and N stop after wave 1. No new wave starts after 22:00
PST on 2026-12-06.

**Neon** has not run in this harness. It gets a 20-crop smoke test first (finish reasons, answer format, thinking
tokens per call). If its cost per crop would put wave 1 over its $60 cap, the wave-1 sample shrinks per type, to the
first crops of the same seeded order, before launch, and this document says so.

### Reading the result

- **Primary endpoint:** macro-AUC over the label types, arm minus zero-shot, on the crops both finished (the
  largest completed wave). Zero-shot is the per-crop mean score of the two zero-shot runs (11-12 and Z).
- **Test:** a bootstrap that resamples whole deployments, one draw for all types. An arm "moves" macro-AUC only if
  the 95% interval excludes 0 and the difference has the same sign against each zero-shot run alone.
- **Exploratory, reported only:** per-type AUC, the crop-level bootstrap, recall at 0.92 and 0.95 precision,
  balanced accuracy, cost per 1,000 labels, leg C split by whether the wide crop was clipped to the whole view, F
  against F2.
- Reference rows on the same crops: round 3, previous production, Gemma 4 31B 8-shot.
- Stated limits: F is one exemplar draw per seed and its examples always end on a "No"; R is one wording; the score
  is self-reported; `test_heldout` has only 542 public crops and is not read on its own.

### Inputs

| Input | sha256 |
|---|---|
| cities list `public_cities_2026-11-12.txt` (file bytes) | `9a1f932ca30eb4eb972bbbbcb4bf55be237c36e08ccc5c758392ff9f0c5998ec` |
| `round3/CurbRamp/split.csv` | `f2ec89f8032c9b6b7c1533bea7ac82d82b7c139847b14286dd53d932a2195610` |
| `round3/NoCurbRamp/split.csv` | `fbb1e53bd121bdd5eaca8b12d8fcf5a6ec3f6102920f1f68735eb78c9703ce33` |
| `round3/Obstacle/split.csv` | `d41e865f45b5f0b91d3bc81c1a60dae5e3effea2d30dd92c7883207feb87e8aa` |
| `round3/SurfaceProblem/split.csv` | `c48cac6c889b1df2c125238401f8f886904ae2a28c8e43628f5e2e799abd8fdd` |
| `round3/Crosswalk/split.csv` | `91001f64b778ec3d59b381d50911c6bd8ea35449052574d97eb4c9380d37f00f` |
| `wide_crops.tar` (index files and the 6,083 listed held-out wide crops) | `32bf6d88cfaad51009c7d991bda6ab5bb0b74344f154682d48b2b7568fad2cdf` |
| `exemplar_crops.tar` (the 40 `train` crops of both seeds) | `46145dbf570e3921ac969d6f4875bcbec51a66e6efc36befa58fe6f44271322d` |

Prices (`vlm_gemini.PRICES_USD_PER_MTOK`, read from the Vertex price page on 2026-12-06, standard tier, global):
`gemini-3.8-flash` $0.75 / $3.75 per million input / output tokens (introductory through 2026-12-31),
`gemini-4-neon` $3.00 / $15.00. Thinking tokens bill as output.

### Deviations recorded before the run

- **2026-12-06. The wave-1 sample and the exemplar ids are committed as sha256 values, not as id lists.** The plan
  says they are committed; #105 keeps per-crop ids out of the repository, so the lists stay on durable storage and
  the hashes pin them exactly (`vlm_gemini.py sample` regenerates the lists from `split.csv`, the cities list and the
  seed).
- **2026-12-06. Few-shot with the wide crop is refused** (`--context-root` with `--fewshot`): not a designed arm.

## Results (run 2026-12-06)

The pre-registration (commit `9229f4f`) was pushed at 08:40:43 PST. The first pilot request started at 08:41:57 and the
first scored request of a leg at 08:43:54. Every leg finished with no unscored or failed crop, and none reached its
cost cap or the stop time.

### Key takeaways

1. **No prompt change to Gemini 3.8 Flash raised macro-AUC.** Against each single zero-shot run:
   - rewritten definitions (R) are 0.008 to 0.015 lower (R − Z −0.008 [−0.016, −0.002], R − 11-12 −0.015
     [−0.022, −0.008]). That is one to two replicate gaps (takeaway 3), so read R as no better, not as a 0.026 loss;
   - the two-scale context (C) is 0.040 to 0.049 lower, several replicate gaps;
   - four exemplars (F) are unchanged: F − Z +0.002 [−0.011, +0.009] and F − 11-12 −0.005 [−0.014, −0.0004]. The
     second interval excludes 0 by 0.0004, but −0.005 is inside the replicate gap of 0.007.
2. **`gemini-4-neon`, zero-shot, is the one arm that moves up**: +0.069 [+0.052, +0.089] on the 2,690 wave-1 crops,
   and +0.081 and +0.086 against each single zero-shot run. That closes about two thirds of the gap to round 3 on
   those crops (macro-AUC 0.890 against 0.922). It equals round 3 on CurbRamp (0.971 both) and is still 0.07 below
   it on NoCurbRamp. It costs $8.54 per 1,000 labels against $2.27 for Flash zero-shot.
3. **The two zero-shot runs differ.** Z, a second run of the 11-12 settings, is 0.007 [0.0002, 0.011] below the
   11-12 run. The deployment bootstrap resamples deployments, not runs, so none of its intervals includes this
   run-to-run variation. The two runs' per-crop mean also scores higher than either run alone (0.832 against 0.813
   and 0.821 on all 7,572 crops), so "arm minus the mean" is biased against any single-run arm by about 0.01 to 0.02.
   The same-sign clause guards against this only in part (see F2 below). For these reasons the table below leads
   with the single-run differences.

![Each arm minus the two-run zero-shot mean, macro-AUC, 95% interval resampling deployments](vlm-gemini-arms-2026-12/primary.png)

*The figure shows each arm against the two-run zero-shot mean: the pre-registered rule's comparison, which carries
the ensemble bias of takeaway 3 (R's −0.026 is the clearest case). The Z row is Z − 11-12. The differences against
each single run are in the table below.*

### Primary reading

Macro-AUC on the crops both the arm and the Z run finished ([`coverage.csv`](vlm-gemini-arms-2026-12/coverage.csv)).
Intervals are 2,000 deployment-resampling draws, seed 47 ([`primary.csv`](vlm-gemini-arms-2026-12/primary.csv)).

Read the single-run columns first; the last two columns are the pre-registered rule.

| Arm | Crops | Deployments | Macro-AUC | − 11-12 run [95%] | − Z run [95%] | − two-run mean [95%] (rule) | Moves (rule) |
|---|---|---|---|---|---|---|---|
| Z (replicate, Z − 11-12) | 7,572 | 40 | 0.813 | −0.007 [−0.011, −0.0002] | | | |
| R rewritten definitions | 7,572 | 40 | 0.806 | −0.015 [−0.022, −0.008] | −0.008 [−0.016, −0.002] | −0.026 [−0.033, −0.020] | yes, down |
| F 4-shot, seed 1 | 7,572 | 40 | 0.815 | −0.005 [−0.014, −0.0004] | +0.002 [−0.011, +0.009] | −0.016 [−0.027, −0.009] | no |
| F2 4-shot, seed 2 | 2,690 | 37 | 0.799 | −0.010 [−0.026, +0.007] | −0.005 [−0.019, +0.012] | −0.022 [−0.037, −0.004] | yes, down |
| C two-scale (3 types) | 6,083 | 39 | 0.704 | −0.049 [−0.071, −0.027] | −0.040 [−0.065, −0.021] | −0.061 [−0.084, −0.039] | yes, down |
| N `gemini-4-neon` | 2,690 | 37 | 0.890 | +0.081 [+0.066, +0.102] | +0.086 [+0.068, +0.110] | +0.069 [+0.052, +0.089] | **yes, up** |

The zero-shot mean's macro-AUC is 0.832 on all 7,572 crops, 0.821 on the 2,690 wave-1 crops and 0.765 on C's 6,083.
Two bounds sit close to 0 and are printed to four decimals: Z − 11-12 (upper bound −0.000171) and F − 11-12 (upper
bound −0.000377). A reviewer's rerun with another seed and 6,000 draws kept both below 0 (−0.000060 and −0.000710),
and no verdict depends on either.

**R is no better than zero-shot, and its size is uncertain.** Its loss against each single run (−0.008 and −0.015) is
one to two times the replicate gap (−0.007). Against the two-run mean it is −0.026, which adds the ensemble bias of
takeaway 3. The direction holds against both runs; the magnitude does not.

**Wave 1 covers 37 of the 40 deployments.** The three it misses have 6, 1 and 1 listed held-out crops (8 of 7,572),
and the seeded per-type sample drew none of them. So F2 and N are read on 37 deployments. The plan expected that a leg
cut short would still cover every deployment; that does not hold for this sample, though no leg was cut short.

**F2 meets the rule but is not a robust decrease.** Its interval against the mean excludes 0 and both single-run
differences are negative, so it "moves" as pre-registered. Neither single-run interval excludes 0, though, and F2 −
F on the same 2,690 crops is −0.008 [−0.024, +0.014]
([`f_vs_f2.csv`](vlm-gemini-arms-2026-12/f_vs_f2.csv)). Read it as two exemplar draws that agree within noise and do
not help. R and C fall below each single run with intervals that exclude 0; N rises above each.

The crop-level bootstrap agrees in sign for every arm (`crop_diff_lo`, `crop_diff_hi` in `primary.csv`).

### Per type, beside the references

![Per-type AUC of each arm, the zero-shot mean and round 3, on each arm's crops](vlm-gemini-arms-2026-12/per_type.png)

Per-type AUC, the two zero-shot runs and the reference rows on each arm's crops are in
[`per_type.csv`](vlm-gemini-arms-2026-12/per_type.csv). Macro-AUC of the references, the mean of their per-type
AUCs there:

| Crop set | Round 3 | Previous production | Gemma 4 31B 8-shot | Zero-shot mean | Best arm |
|---|---|---|---|---|---|
| All 7,572 (Z, R, F) | 0.921 | 0.919 | 0.786 | 0.832 | F 0.815 |
| Wave 1, 2,690 (F2, N) | 0.922 | 0.919 | 0.780 | 0.821 | N 0.890 |
| C's 6,083 (three types) | 0.885 | 0.887 | 0.702 | 0.765 | C 0.704 |

- **F** helps NoCurbRamp a little (0.789 against 0.765 and 0.781 for the two runs) and costs on Obstacle (0.698
  against 0.707 and 0.713). Across the five types it is a wash.
- **N** gains on every type but Crosswalk, where the zero-shot runs were already at 0.96 to 0.97: CurbRamp 0.971
  (round 3 0.971), NoCurbRamp 0.864 (0.936), Obstacle 0.826 (0.874), SurfaceProblem 0.822 (0.849).
- **C** is below the zero-shot mean on all three types whether or not the wide crop was clipped to the whole view
  ([`twoscale_by_clipping.csv`](vlm-gemini-arms-2026-12/twoscale_by_clipping.csv)). Five of the six crop-level
  intervals exclude 0 and the sixth (NoCurbRamp, not clipped) reaches 0, so the drop does not come from the clipped
  crops.

### Operating points (exploratory)

[`operating_points.csv`](vlm-gemini-arms-2026-12/operating_points.csv) has balanced accuracy and the recall of
incorrect labels at 0.92 and 0.95 precision, for each arm and the zero-shot mean on its crops. Only N changes the
picture at 0.92 precision. It reaches a recall of 0.921 on CurbRamp (zero-shot 0.186) and 0.236 on Obstacle (0.007).
On NoCurbRamp and SurfaceProblem no Gemini score reaches 0.92 precision at any useful recall.

### Cost and time

Estimated from the ledger's token counts at the prices above. Flash is billed at its introductory rate; at the list
rate ($1.50 / $7.50) the Flash rows would double. Times are wall clock on 2026-12-06, PST, first to last ledger row
of the leg. `scoring_hours` in [`cost.csv`](vlm-gemini-arms-2026-12/cost.csv) sums the per-type runs.

| Leg | Crops scored | Est. cost | $ per 1,000 labels | Ran (PST) | Status |
|---|---|---|---|---|---|
| Z `gemini-3.8-flash-z2` | 7,572 | $17.19 | 2.27 | 08:44–10:53 | done, both waves |
| R `gemini-3.8-flash-rewrite` | 7,572 | $18.55 | 2.45 | 08:44–11:02 | done, both waves |
| F `gemini-3.8-flash-fewshot4` | 7,572 | $39.58 | 5.23 | 08:44–10:33 | done, both waves |
| F2 `gemini-3.8-flash-s2-fewshot4` | 2,690 | $13.96 | 5.19 | 08:44–09:22 | done, wave 1 (as planned) |
| C `gemini-3.8-flash-twoscale` | 6,083 | $18.40 | 3.03 | 08:44–10:32 | done, both waves |
| N `gemini-4-neon` | 2,690 | $22.98 | 8.54 | 08:44–10:23 | done, wave 1 (as planned); 5 timeouts, retried |
| Pilots and the Neon smoke test | 250 | $1.04 | | 08:42–08:43 | done ([`cost_pilot.csv`](vlm-gemini-arms-2026-12/cost_pilot.csv)) |
| **Total** | | **$131.70** | | | |

## Deviations recorded after the run

All dated 2026-12-06.

- **The six legs ran concurrently, not one after another.** They started within 21 seconds of each other at 08:44,
  Z first. Each had its own cost cap and none was reached, so the planned order (Z, then N, R, F, F2, C) would have
  changed nothing about which legs ran.
- **The wide crops were 1.15 GB**, not the planned ~750 MB, copied once from klone.
- **A chunk's `wall_s` in the ledger is cumulative** since its type's run began, not that chunk's own time.
  `cost.csv` takes the largest value per run and type.
- **Costs are estimates, and the billing reconcile is still open** (see "Open: billing reconcile" below).
- **Neon: 5 requests timed out at 300 s** and were retried; every crop was scored. The price page says that, from
  2026-11-13, a Gemini 4 completion longer than 32K tokens is charged even if the request fails on a timeout. The 5
  timed-out requests are not in the ledger, and whether any was charged is not known.
- **Durable copies are on klone's `/gscratch/makelab`, which is not backed up.**
- **The zero-shot reference is an ensemble of two runs** (takeaway 3). This was not foreseen in the plan. The reading
  above follows the pre-registered rule and adds the single-run intervals beside it; no rule was changed.

## Open: billing reconcile

The plan's step 6 asked for two checks against billed usage. Neither is done, and this report reads no billing data
beyond the 2026-12-06 check that found the export empty from 2026-12-05 on.

1. **Per leg.** Once the billing export covers 2026-12-06, sum the billed Vertex cost of requests labelled
   `experiment=gemini-arms-2026-12`, grouped by the `leg` label (and `gemini-arms-2026-12-pilot` for the pilots).
   Compare each leg with `est_cost_usd` in `cost.csv` and `cost_pilot.csv`. The labels make this possible even
   though other runs billed to the same project on that day.
2. **Calibration.** Compare the billed cost of the 11-12 leg with its ledger estimate ($16.43 in `cost.csv`). Its
   requests carry no labels, so this needs the day's `gemini-3.8-flash` usage and the assurance that no other Flash
   run shared it.

Until then $131.70 is an estimate from token counts at the listed rates. It may undercount N: any of the 5 timed-out
Neon requests that ran past 32K completion tokens would be billed but is not in the ledger. The billed N cost minus
its ledger estimate bounds that amount.

## Replication

Interpreters: scoring used `D:/Git/RampNet/.venv` (Python 3.12.10, `google-genai` 2.14.0); tables, figures and the
tests used a venv with the CI dependencies (Python 3.12.10, pandas 2.3.1, scikit-learn 1.9.1, matplotlib 3.11.2,
NumPy 2.5.5). CI runs the tests on Linux with pandas 2.3.1 and 3.1.1.

Inputs: the round-3 held-out crops and `split.csv` files (hashes above), the cities list, and the two crop tars on
durable storage. The run's outputs (score CSVs and metas, raw replies, pilot outputs, logs, wave-1 lists, the ledger,
the two launch scripts and the price page as read) are `gemini-arms-2026-12-results.tar`, sha256
`99b05dcf04328255c9b01b7c6948b8636746c45ae8a252142970701a2a2e64c2`. All three tars, the file lists and `SHA256SUMS`
are in `/gscratch/makelab/jfroehli/vlm-gemini-arms-2026-12-keep/` on klone.

```bash
D=/path/to/sidewalk-validator-ai-vlm-gemini     # holds round3/, public_cities_2026-11-12.txt, staging/
A=$D/arms-2026-12
export GOOGLE_GENAI_USE_VERTEXAI=true GOOGLE_CLOUD_PROJECT=<project> GOOGLE_CLOUD_LOCATION=global
COMMON="--data-root $D/round3 --cities-file $D/public_cities_2026-11-12.txt --thinking-level low \
  --stop-after 2026-12-07T05:00-08:00"
OUT="--out-dir $A/scores --usage-log $A/ledger.jsonl --raw-dir $A/raw --experiment gemini-arms-2026-12"

# Wave-1 sample and the few-shot examples (lists to $A; the committed JSON pins their sha256)
python analysis/vlm_gemini.py sample --data-root $D/round3 --cities-file $D/public_cities_2026-11-12.txt \
  --sample-per-type 600 --out $A/wave1_sample --summary docs/vlm-gemini-arms-2026-12/wave1_sample.json
for s in 20261021 20261207; do
  python analysis/vlm_gemini.py examples --data-root $D/round3 --cities-file $D/public_cities_2026-11-12.txt \
    --fewshot 4 --fewshot-seed $s --out $A/lists/examples_seed$s.txt
done

# One leg, e.g. R: wave 1, then wave 2 (the remainder) by resume. The launcher relaunches on exit 2.
ARGS="--model gemini-3.8-flash --name gemini-3.8-flash-rewrite \
  --definitions-file docs/vlm-gemini-arms-2026-12/definitions.json --max-cost-usd 22"
python analysis/vlm_gemini_launch.py --log $A/logs/R_wave1.log --watch-dir $A/scores/gemini-3.8-flash-rewrite \
  --stop-after 2026-12-07T05:00-08:00 -- python analysis/vlm_gemini.py score $ARGS $COMMON $OUT --sample-per-type 600
python analysis/vlm_gemini_launch.py --log $A/logs/R_wave2.log --watch-dir $A/scores/gemini-3.8-flash-rewrite \
  --stop-after 2026-12-07T05:00-08:00 -- python analysis/vlm_gemini.py score $ARGS $COMMON $OUT
# Other legs' ARGS:
#   Z  --model gemini-3.8-flash --name gemini-3.8-flash-z2 --max-cost-usd 22
#   F  --model gemini-3.8-flash --fewshot 4 --max-cost-usd 65
#   F2 --model gemini-3.8-flash --name gemini-3.8-flash-s2 --fewshot 4 --fewshot-seed 20261207 --max-cost-usd 22  (wave 1 only)
#   C  --model gemini-3.8-flash --name gemini-3.8-flash-twoscale --context-root $A/context \
#        --label-types NoCurbRamp,Obstacle,SurfaceProblem --max-cost-usd 35
#   N  --model gemini-4-neon --max-cost-usd 60  (wave 1 only)
# Pilots: the same ARGS with --limit 10, --out-dir $A/pilot/scores, --raw-dir $A/pilot/raw,
#   --experiment gemini-arms-2026-12-pilot.

# Tables (from score files and ledgers only), then figures (from the committed CSVs only)
python analysis/vlm_gemini_arms.py tables --arms-dir $A/scores --staging-dir $D/staging/scores \
  --data-root $D/round3 --cities-file $D/public_cities_2026-11-12.txt --sample-dir $A/wave1_sample \
  --context-root $A/context --ledger $A/ledger.jsonl --ledger-1112 $D/vlm-gemini-usage.jsonl \
  --out docs/vlm-gemini-arms-2026-12
python analysis/vlm_gemini_arms.py figures --out docs/vlm-gemini-arms-2026-12
```

`$D/staging/scores` holds the 11-12 leg (`gemini-3.8-flash`) and the reference legs; `$D/vlm-gemini-usage.jsonl` is
its ledger. Rerunning `tables` on the same inputs rewrites the CSVs byte for byte. `figures` rewrites the PNGs byte for
byte and writes the SVGs with LF line ends on every OS (`.gitattributes` also pins `*.svg eol=lf`). The tests run
`tables` on a synthetic tree with every arm and compare the result with a committed fixture
(`tests/fixtures/vlm_gemini_arms/`).

## Changes after review 1 (2026-12-06)

Review 1 of the PR re-derived every number above. In response, the wording of the R result and the primary table were
changed to lead with the single-run differences; the billing reconcile was restated as open; two reference cells
were corrected (production 0.920 → 0.919 on all crops, 0.888 → 0.887 on C's); the two bounds near 0 are printed to
four decimals in this document, and the Z row's also in `primary.png`/`.svg` (the figure's other rows are against
the two-run mean, so F − 11-12 is not in it); and the 37-of-40 deployments of wave 1 are explained. No
CSV, rule or computed value changed.

## Changes after review 2 (2026-12-06)

The figure's title and axis label now say the differences are against the two-run zero-shot mean, and a caption
under it says so too; only those labels changed in `primary.png`/`.svg`. Takeaway 1 gives both single-run
differences for F. No CSV, rule or computed value changed.

## Where each number lives

| Number | File | Columns |
|---|---|---|
| Arm − zero-shot, intervals, single-run differences, "moves" | `primary.csv` | `diff*`, `diff_vs_1112*`, `diff_vs_z*`, `moves` |
| Crop-level intervals | `primary.csv` | `crop_diff_lo`, `crop_diff_hi` |
| Crop set and wave per arm | `coverage.csv` | `wave`, `n_set`, `n_compared` |
| Per-type AUC, the two runs, reference rows | `per_type.csv` | `auc_*`, `n_*` |
| Reference macro-AUCs in the table above | `per_type.csv` | mean of `auc_round3` etc. over an arm's rows |
| Recall at 0.92 / 0.95 precision, balanced accuracy | `operating_points.csv` | |
| F against F2 | `f_vs_f2.csv` | |
| C by clipping | `twoscale_by_clipping.csv` | |
| Tokens, cost, $ per 1,000 labels, hours | `cost.csv`, `cost_pilot.csv` | |
| Start and end times, timeouts, ledger total | `ledger.jsonl` in the results tar | `timestamp`, `n_timeouts`, `est_cost_usd` |
| Figures | `primary.png`/`.svg`, `per_type.png`/`.svg` | drawn from `primary.csv` and `per_type.csv` |
