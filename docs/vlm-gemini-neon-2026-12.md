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
