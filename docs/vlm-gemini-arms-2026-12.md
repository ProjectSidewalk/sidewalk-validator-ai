# Gemini few-shot, two-scale context and rewritten-definition arms (2026-12)

Issue [#47](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/47). This document was committed in two
steps: the **pre-registration** below was committed and pushed before the first scored request of any leg, and the
results, deviations and cost table were added after the legs ended. `git log -p` on this file shows both.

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
