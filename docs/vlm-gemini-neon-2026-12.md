# Gemini 4 Neon on the full held-out set, with few-shot, rewritten definitions and a replicate (2026-12)

Issue [#47](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/47), a follow-up to
[`vlm-gemini-arms-2026-12.md`](vlm-gemini-arms-2026-12.md) (PR #139). This document is committed in two steps: the
**pre-registration** below is committed and pushed before the first scored request of any leg, and the results,
deviations and cost table are added after the legs end. `git log -p` on this file shows both.

## Pre-registration (committed before any scored call)

### Question

In #139, `gemini-4-neon` zero-shot was the one arm that moved macro-AUC: 0.890 on the 2,690 wave-1 crops against
0.922 for the round-3 classifier, and about 0.08 above Gemini 3.8 Flash zero-shot. It ran on wave 1 only. Two
questions follow:

- **A.** Where does Neon sit on all 7,572 held-out crops, against round 3 on the same crops?
- **B.** Do the prompt changes that did nothing for Flash (four exemplars, rewritten definitions) help Neon? And how
  large is Neon's own run-to-run gap, so that an arm difference can be read against it?

No deployment decision hangs on either answer.

### Legs

All legs: Vertex AI, global endpoint, temperature 0, thinking `low`, the #105 JSON answer and elicited confidence
(`analysis/vlm_gemini.py` at 99310d8), public deployments only (the #105 cities list), `--stop-after
2026-12-07T05:00-08:00`, `--concurrency 6`, request labels `experiment=gemini-neon-2026-12` and `leg=<leg>` (pilots:
`gemini-neon-2026-12-pilot`), and a new ledger, so each cap counts only this addendum's spend.

| Leg | Directory (leg name) | What | Crops | Cap $ |
|---|---|---|---|---|
| A | `gemini-4-neon` | #139's leg N, resumed with no sample flag: wave 2 is the 4,882 listed crops N did not score | 7,572 (4,882 new) | 45 |
| NR | `gemini-4-neon-rewrite` | `--definitions-file docs/vlm-gemini-arms-2026-12/definitions.json` (#139's file) | 2,690 (wave 1) | 50 |
| NF | `gemini-4-neon-fewshot4` | `--fewshot 4`, seed 20261021: the same four exemplars per type as #139's leg F | 4n + 290 | 50 |
| N2 | `gemini-4-neon-z2` | a second zero-shot run of N's exact settings | 1,490 (n = 300) | 16 |
| pilots | `gemini-4-neon-fewshot4`, `gemini-4-neon-rewrite` | `--limit 10` (five crops per class per type), separate out-dir | 50 each | 3 in all |

**Leg A resumes a copy.** #139's `gemini-4-neon` directory (five CSVs and metas, sha256 of each listed in
`lists/n_copy_source.sha256` with the run data) is copied into this addendum's score tree and resumed there, so #139's
run data is not appended to. The binding check of `vlm_gemini.py` compares the copy's settings with this run's and
refuses any difference.

**Samples.** NR, NF and N2 score `vlm_gemini.wave_sample(n)` per type (seed 20261206) and all 290 Crosswalk crops.
For n = 300 to 500 the sample is a subset of the next larger one and of #139's wave 1 (n = 600), checked on the real
listing; the per-type sha256 of each sample is in [`samples.json`](vlm-gemini-neon-2026-12/samples.json), and #139's
[`wave1_sample.json`](vlm-gemini-arms-2026-12/wave1_sample.json) pins n = 600.

**NF's size rule, fixed before its pilot.** The NF and NR pilots run first. NF's projected cost at n is the sum over
types of that type's pilot cost per scored crop (ledger `est_cost_usd` / `n_scored`) times the type's sample count at
n. NF runs at the largest n in 600, 500, 450, 400, 300 whose projection is at most $45 (90% of its cap). If n = 300
also exceeds it, NF does not run. The n chosen, and the projection, are committed and pushed before NF's first scored
call.

**Exemplars and definitions** are #139's, unchanged: [`fewshot_examples.json`](vlm-gemini-arms-2026-12/fewshot_examples.json)
(seed 20261021) and [`definitions.json`](vlm-gemini-arms-2026-12/definitions.json), canonical-JSON sha256
`26b3bf9b2010abbb1a2b33e4e5ee5d370dca5bf4b9050a08a8e6b3fb5f277e3d`.

**Order.** Push this pre-registration; start A and N2; run the two pilots; commit NF's n; start NR and NF. At about
23:00 PST, if A's projected end is past 04:30, NR, NF and N2 drop to concurrency 3 and A keeps 6 (concurrency is not
part of a leg's binding).

### Reading the result

Every interval is a bootstrap over whole deployments, 2,000 draws, seed 47, one draw for all types (#139's
`deployment_bootstrap`). No reading uses the mean of two runs.

- **A (primary).** N's macro-AUC on all 7,572 crops, and N minus round 3 on the same crops: **above**, **level** or
  **below** as the 95% interval lies above 0, contains 0, or lies below 0. N minus each Flash zero-shot run (11-12 and
  #139's Z) is reported beside it. Wave 1 was already seen in #139, so wave 2 alone (4,882 crops) is also reported,
  macro and per type, with the same comparison.
- **B (primary).** NF minus N and NR minus N, on the arm's crops. An arm **moves** only if all three hold:
  1. the 95% interval excludes 0;
  2. on the N2 crops, arm minus N and arm minus N2 both have the interval's sign (point values);
  3. the arm's point difference (arm minus N, on its crops) is larger in absolute value than |N2 minus N| on the N2
     crops.

  If (1) holds but (2) or (3) fails, the arm is **inside run-to-run noise**. If (1) fails: **no difference**. If the
  arm or N2 did not score every crop of its sample: **not read**. Two comparisons, no multiplicity adjustment.
- **Exploratory, reported only.** Per-type AUC; recall of incorrect labels at 0.92 and 0.95 precision and balanced
  accuracy; NF minus NR on NF's crops; N2 minus N with its interval; cost, time and timeouts per leg.
- **Partial legs** (cost cap or stop time): per-type rows for the types that finished; no macro row and no verdict.
- **Stated limits.** NF is one exemplar draw and its examples always end on a "No"; NR is one wording; the replicate
  is one pair of runs, so the gap is a scale, not a distribution, and NF and NR are assumed to have N's run noise; the
  score is self-reported; no billing data is read.

### Inputs

As in #139: the cities list `public_cities_2026-11-12.txt` (sha256
`9a1f932ca30eb4eb972bbbbcb4bf55be237c36e08ccc5c758392ff9f0c5998ec`, ids sha256 `d830aa39...5fd5a`) and the five
round-3 `split.csv` files, with the hashes listed in [`vlm-gemini-arms-2026-12.md`](vlm-gemini-arms-2026-12.md#inputs).
Prices (`vlm_gemini.PRICES_USD_PER_MTOK`, read 2026-12-06): `gemini-4-neon` $3.00 / $15.00 per million input / output
tokens; thinking tokens bill as output.

### Projected cost

From #139's ledger (Neon wave-1 cost per crop by type): A $43.3, NR $24.8, N2 $12.5, pilots $1.7. NF is $0.023 to
$0.025 per crop (Flash's 4-shot calls carried 4.6 times its zero-shot input tokens), so about $35 at n = 300 and $45 at
n = 400. Total about $117 to $129; the caps sum to $164, under the addendum's $200 limit.

### NF's size, recorded before NF's first scored call

The NF pilot (50 crops, $1.12) cost $0.0218 to $0.0240 per crop by type
(`python analysis/vlm_gemini_neon.py nf-size`). Projections: n = 600 $60.36, 500 $51.36, 450 $46.86, **400 $42.35**,
300 $33.35. NF runs at **n = 400** (1,890 crops), the largest n at or under $45.

### Settled for this run (provisional, Jon's to revisit)

Jon chose to run both A and B. The rest are the plan's defaults: NF shrinks by the rule above; A's cap stays at $45;
N2 runs on 1,490 crops; the $200 limit is this addendum's own total; clause (3) is adopted as pre-registered.

## Results (run 2026-12-06)

The pre-registration (commit `e7d5803`) was pushed at 21:15:56 PST. The first scored requests (legs A and N2, and the
NF pilot) started at 21:16:28. NF's size (commit `1eb6ce5`) was pushed at 21:27:14, and NF's first scored request
started at 21:27:25. Every leg scored every crop of its set. None reached its cost cap or the stop time.

### Key takeaways

1. **On all 7,572 held-out crops, `gemini-4-neon` zero-shot is below round 3.** Its macro-AUC is 0.894 against 0.921,
   a difference of −0.026 [−0.049, −0.012]: "below" under the rule. On wave 2 alone (the 4,882 crops #139 did not
   score) it is 0.876 against 0.904, −0.028 [−0.054, −0.010]. #139's wave-1 reading (0.890 against 0.922) holds on
   the rest of the set.
2. **Neon stays well above Gemini 3.8 Flash on every crop**: +0.074 [+0.064, +0.090] against the 11-12 run and
   +0.081 [+0.071, +0.093] against #139's Z run, on all 7,572 crops.
3. **Neither prompt change moves Neon under the rule.** Four exemplars (NF) are +0.008 [−0.0003, +0.013] against N on
   1,890 crops; rewritten definitions (NR) are −0.001 [−0.010, +0.004] on 2,690. Both read "no difference". NF
   meets clauses (2) and (3) and misses clause (1) by 0.0003, so a small gain is not ruled out; it is not shown either.
4. **Neon's own run-to-run gap is 0.003**: N2 minus N is −0.003 [−0.010, +0.001] on 1,490 crops, half the 0.007 that
   #139 measured between two Flash runs.

![NF and NR minus N, macro-AUC, with the replicate N2 minus N and its gap shaded](vlm-gemini-neon-2026-12/arms.png)

*Each arm minus N on the arm's crops, with a 95% interval that resamples deployments. The grey band is |N2 minus N| on
the N2 crops, the replicate gap that clause (3) uses. A filled marker would mean "moves"; neither arm moves.*

### Primary reading, A

From [`primary_a.csv`](vlm-gemini-neon-2026-12/primary_a.csv), 2,000 deployment-resampling draws, seed 47.

| Crops | n | Deployments | Neon | Round 3 | Neon − round 3 [95%] | Verdict | Neon − Flash 11-12 [95%] | Neon − Flash Z [95%] |
|---|---|---|---|---|---|---|---|---|
| All | 7,572 | 40 | 0.894 | 0.921 | −0.026 [−0.049, −0.012] | **below** | +0.074 [+0.064, +0.090] | +0.081 [+0.071, +0.093] |
| Wave 2 only | 4,882 | 39 | 0.876 | 0.904 | −0.028 [−0.054, −0.010] | below | +0.086 [+0.077, +0.100] | +0.096 [+0.083, +0.109] |

![Per-type AUC of gemini-4-neon on all held-out crops beside round 3 and the two Flash zero-shot runs](vlm-gemini-neon-2026-12/per_type.png)

Per type on all crops ([`per_type.csv`](vlm-gemini-neon-2026-12/per_type.csv), rows `N`), with round 3 in brackets:
CurbRamp 0.958 (0.967), NoCurbRamp 0.883 (0.934), Obstacle 0.823 (0.867), SurfaceProblem 0.839 (0.854), Crosswalk
0.968 (0.981). Neon is below round 3 on every type. The largest gap is NoCurbRamp, 0.05. On wave 1, #139 found Neon
equal to round 3 on CurbRamp (0.971 both). Wave 2's CurbRamp crops do not repeat that (0.947 against 0.964), so the
all-crop CurbRamp gap is 0.009.

**Operating points (exploratory,** [`operating_points.csv`](vlm-gemini-neon-2026-12/operating_points.csv)**).** At
0.92 precision, Neon's recall of incorrect labels is 0.889 on CurbRamp (round 3 0.910) and 0.958 on Crosswalk
(0.979). On NoCurbRamp, Obstacle and SurfaceProblem it reaches 0.92 precision at no recall. Round 3 does so on
NoCurbRamp (0.632).

### Primary reading, B

From [`primary_b.csv`](vlm-gemini-neon-2026-12/primary_b.csv) and [`replicate.csv`](vlm-gemini-neon-2026-12/replicate.csv).

| Arm | Crops | Deployments | Arm | N | Arm − N [95%] | (2) on N2 crops: − N, − N2 | (3) \|diff\| > gap 0.0035 | Outcome |
|---|---|---|---|---|---|---|---|---|
| NF, 4-shot | 1,890 | 32 | 0.898 | 0.890 | +0.008 [−0.0003, +0.013] | +0.008, +0.011 | yes | no difference |
| NR, rewritten definitions | 2,690 | 37 | 0.889 | 0.890 | −0.001 [−0.010, +0.004] | −0.003, +0.001 | no | no difference |
| N2 − N (replicate) | 1,490 | 32 | 0.882 | 0.885 | −0.003 [−0.010, +0.001] | | | |

NF's interval reaches 0 by 0.0003 (the lower bound is −0.000285). Its two signs on the N2 crops agree and its
difference is more than twice the replicate gap, so clause (1) alone keeps it from "moves". Per type, NF's gain is
largest on NoCurbRamp (0.866 against 0.844) and Obstacle (0.840 against 0.828), and it is slightly below N on
CurbRamp (0.977 against 0.982). NR's per-type differences are all within 0.009 of N.

**Exploratory.** NF minus NR on NF's 1,890 crops is +0.010 [+0.002, +0.019]
([`nf_vs_nr.csv`](vlm-gemini-neon-2026-12/nf_vs_nr.csv)). That interval excludes 0, but it was not a pre-registered
comparison and it is mostly NR's small loss added to NF's small gain.

### Cost and time

Estimated from the ledger's token counts at the prices above ([`cost.csv`](vlm-gemini-neon-2026-12/cost.csv),
[`cost_pilot.csv`](vlm-gemini-neon-2026-12/cost_pilot.csv)). Times are PST, from the leg's launch to its exit.
"Retries" are the requests the logs show retried: 504 `DEADLINE_EXCEEDED`, counted as timeouts in the ledger, and
429 `RESOURCE_EXHAUSTED`. Every retry succeeded.

| Leg | Crops scored | Est. cost | Cap | $ per 1,000 labels | Ran (PST) | Retries | Status |
|---|---|---|---|---|---|---|---|
| A `gemini-4-neon` (wave 2) | 4,882 | $43.10 | $45 | 8.83 | 21:16–23:41 | none | done |
| N2 `gemini-4-neon-z2` | 1,490 | $12.53 | $16 | 8.41 | 21:16–22:07 | none | done |
| NF `gemini-4-neon-fewshot4` | 1,890 | $41.58 | $50 | 22.00 | 21:27–22:41 | two 504s, one 429 | done |
| NR `gemini-4-neon-rewrite` | 2,690 | $23.71 | $50 | 8.81 | 21:28–22:51 | one 504 | done |
| Pilots NF and NR | 100 | $1.57 | $3 | | 21:16–21:28 | one 504 (NF) | done |
| **Total** | 11,052 | **$122.48** | | | | | |

The projections were A $43.3, N2 $12.5, NR $24.8, NF $42.4 and pilots $1.7. A finished $1.90 under its cap.

## Deviations recorded after the run

All dated 2026-12-06.

- **None from the pre-registered rules.** Every leg ran as registered, and the contention rule was not needed: at
  23:00 only A was running, and its projected end was 23:38.
- **Retried requests are not in the ledger.** Four requests ended in a 504 after the server's deadline and were
  retried. As in #139, whether a failed Gemini 4 request was charged is not known, so the total may undercount by
  those requests.
- **Costs are estimates.** No billing data was read for this addendum.
- **The run data is on this machine only** (`D:/Data/sidewalk-validator-ai-vlm-gemini/neon-2026-12/` and the tar
  below). It has not yet been copied to lab storage.

## Replication

Interpreters: scoring used `D:/Git/RampNet/.venv` (Python 3.12.10, `google-genai` 2.14.0); tables, figures and the
tests used a venv with the CI dependencies (Python 3.12.10, pandas 2.3.1, scikit-learn 1.9.1, matplotlib 3.11.2,
NumPy 2.5.5).

Inputs: as in #139 (cities list, `split.csv` files and crops, `exemplar_crops.tar`), plus #139's `gemini-4-neon`
leg directory and its `staging/scores` (the 11-12 Flash leg and round 3) and `arms-2026-12/scores` (Flash Z). The
run's outputs (score CSVs and metas, raw replies, pilot outputs, logs, the ledger, the NF size printout, the sha256 of
the copied N files and the launch scripts) are `gemini-neon-2026-12-results.tar` (8.7 MB), sha256
`d1cb55fbf78b9e3307e0fe23cabf30e08d2326af5985e4050a3d016366ee6885`.

```bash
D=/path/to/sidewalk-validator-ai-vlm-gemini     # holds round3/, public_cities_2026-11-12.txt, staging/, arms-2026-12/
B=$D/neon-2026-12
export GOOGLE_GENAI_USE_VERTEXAI=true GOOGLE_CLOUD_PROJECT=<project> GOOGLE_CLOUD_LOCATION=global
COMMON="--data-root $D/round3 --cities-file $D/public_cities_2026-11-12.txt --thinking-level low \
  --stop-after 2026-12-07T05:00-08:00 --concurrency 6"
OUT="--out-dir $B/scores --usage-log $B/ledger.jsonl --raw-dir $B/raw --experiment gemini-neon-2026-12"
DEFS=docs/vlm-gemini-arms-2026-12/definitions.json

# Leg A resumes a copy of #139's leg N
cp -rp $D/arms-2026-12/scores/gemini-4-neon $B/scores/
run() { python analysis/vlm_gemini_launch.py --log $B/logs/$1.log --watch-dir $B/scores/$2 \
          --stop-after 2026-12-07T05:00-08:00 -- python analysis/vlm_gemini.py score "${@:3}" $COMMON; }
run A  gemini-4-neon           --model gemini-4-neon --max-cost-usd 45 $OUT
run N2 gemini-4-neon-z2        --model gemini-4-neon --name gemini-4-neon-z2 --sample-per-type 300 --max-cost-usd 16 $OUT

# Pilots (separate out-dir and experiment label), then NF's size by the rule, then NF and NR
P="--out-dir $B/pilot/scores --usage-log $B/ledger.jsonl --raw-dir $B/pilot/raw --experiment gemini-neon-2026-12-pilot"
python analysis/vlm_gemini.py score --model gemini-4-neon --fewshot 4 --limit 10 --max-cost-usd 2 $P $COMMON
python analysis/vlm_gemini.py score --model gemini-4-neon --name gemini-4-neon-rewrite --definitions-file $DEFS \
  --limit 10 --max-cost-usd 1 $P $COMMON
python analysis/vlm_gemini_neon.py nf-size --ledger $B/ledger.jsonl --data-root $D/round3 \
  --cities-file $D/public_cities_2026-11-12.txt                       # printed n = 400
run NF gemini-4-neon-fewshot4  --model gemini-4-neon --fewshot 4 --sample-per-type 400 --max-cost-usd 50 $OUT
run NR gemini-4-neon-rewrite   --model gemini-4-neon --name gemini-4-neon-rewrite --definitions-file $DEFS \
  --sample-per-type 600 --max-cost-usd 50 $OUT

# Tables (from score files and the ledger only), then figures (from the committed CSVs only)
python analysis/vlm_gemini_neon.py tables --scores-dir $B/scores --arms-dir $D/arms-2026-12/scores \
  --staging-dir $D/staging/scores --data-root $D/round3 --cities-file $D/public_cities_2026-11-12.txt \
  --ledger $B/ledger.jsonl --nf-n 400 --out docs/vlm-gemini-neon-2026-12
python analysis/vlm_gemini_neon.py figures --out docs/vlm-gemini-neon-2026-12
```

Checks made on this run: the copied N files match #139's by sha256; N's macro-AUC on the 2,690 wave-1 crops is
0.890158, #139's value (`macro_auc_n` of the NR row in `primary_b.csv`); a second `tables` run rewrote every CSV
byte for byte, and a second `figures` run every PNG and SVG. The tests run `tables` on a synthetic tree and compare it
with a committed fixture (`tests/fixtures/vlm_gemini_neon/`).

## Where each number lives

| Number | File | Columns |
|---|---|---|
| Neon on all crops and on wave 2, against round 3 and each Flash run, verdict | `primary_a.csv` | `macro_auc_*`, `diff*`, `verdict` |
| NF and NR minus N, clauses (2) and (3), outcome | `primary_b.csv` | `diff*`, `diff_vs_n_on_n2`, `diff_vs_n2_on_n2`, `gap_n2`, `outcome` |
| N2 minus N | `replicate.csv` | `diff`, `diff_lo`, `diff_hi` |
| NF minus NR | `nf_vs_nr.csv` | |
| Per-type AUC of each leg, N, round 3 and both Flash runs on the same crops | `per_type.csv` | `auc_*` (rows `N` = all crops, `N-wave2`, `NF`, `NR`, `N2`) |
| Recall at 0.92 / 0.95 precision, balanced accuracy | `operating_points.csv` | |
| Crops expected and written per leg | `coverage.csv` | |
| Tokens, cost, $ per 1,000 labels, hours | `cost.csv`, `cost_pilot.csv` | |
| Start and end times, retries | the logs in the results tar | |
| NF's size | `lists/nf_size.txt` in the results tar; the section above | |
| Figures | `arms.png`/`.svg`, `per_type.png`/`.svg` | drawn from `primary_b.csv`, `replicate.csv`, `per_type.csv` |
