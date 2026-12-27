# Crop-constant sweep: 4000 / 6100 / 8000 (November 2026)

Issue: [#21](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/21). Earlier steps:
[#51](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/51) (depth-sized against fixed-size crops) and
[`depth-ablation-2026-11.md`](depth-ablation-2026-11.md) (depth at the label; rules R0 to R3 in its section 7).
Code: [`analysis/crop_constant_sweep.py`](../analysis/crop_constant_sweep.py),
[`analysis/crop_constant_recrop.slurm`](../analysis/crop_constant_recrop.slurm),
[`analysis/crop_constant_submit.sh`](../analysis/crop_constant_submit.sh).

**Status: stage 1 run 2026-11-28 to 11-29; outcome `no_change`: 6100 stays** (section 8). Neither 4000 nor 8000
passes for either type, so stage 2 is not triggered. Jon's decisions of 2026-11-25 are in section 7; the design
sections below are the registration, unchanged. **The sweep cannot be re-run as registered** (2026-12-24, #144):
section 8.1 says why.

## 1. The question

Every crop is `int(C / depth_m)` px on each side of the label, with `C = 6100` inherited from the first version and
never tuned. The depth study found that, against a flat-ground reference, the served depth reads about 2.66× long, so
the crop is about 4.5 m wide at the label rather than the 11.9 m the formula suggests (depth doc, section 4). Whether
that size is the best one for validation was never measured. This sweep trains the validator on crops cut at
`C = 4000` (smaller crops), `6100` and `8000` (larger crops), on the same labels, and reads a pre-registered rule.

Two of the issue's boxes need no experiment: clipping at the view edge (38 of 64,465 round-3 crops at 6100, 34 at
4000, 54 at 8000; depth doc, section 5) and the publish-guard backstop (merged in
[#101](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/101); this PR adds the record check below).

## 2. Design

**Arms.** One re-cut pass renders each label's view once, exactly as round 3 did (`read_store_panorama` with its
8192 × 4096 resize, `crop_pose.pose_for_row(row, 0.95)` and `crop_pose.rig_y_norm`, the torch renderer), and cuts
three crops from that one view:

| arm | half-width | sized from |
|---|---|---|
| `c4000` | `int(4000 / depth_m)` | the **recorded** `depth_m`, through `depth_sized_crop(view, depth_m, constant=4000)` |
| `c6100` (baseline) | the **recorded** `crop_half_px` | through `centre_crop`; 17 round-3 rows differ from `int(6100 / depth_m)` by 1 px |
| `c8000` | `int(8000 / depth_m)` | the recorded `depth_m`, `constant=8000` |

No depth model runs and `depth_m` is never rewritten, so the arms differ in the constant only. Each arm directory
(`c4000/`, `c6100/`, `c8000/`) holds, per type, the crops, round 3's `split.csv` (same rows, same order, same
`split`; only `crop_half_px` and `clipped` replaced), a `manifest.csv` and a `generation_run.json` that copies round
3's record and adds `crop_depth_constant`, `derived_from` (the source split's sha256) and a `recrop` provenance
block. The deviation from the depth doc's section 9: no `sizing_depth_m` column, since it would equal `depth_m`.

**The baseline is regenerated.** c6100 is trained beside the arms on every seed, from the same re-cut, job file and
environment, so an arm is never compared with a run from another pipeline. Round 3's stored 6100 predictions are a
negative control that decides nothing (section 5).

**Training.** Round 3's recipe (hard target, 25 epochs) through `analysis/confident_learning.slurm`, unchanged:
`VARIANT=baseline DATA=$W/<arm> RUNS=$W/runs/<arm> SEED=<s> TAG=s<s> KEEP_CKPT=0`. One `RUNS` directory per arm, so
two arms at one seed never share a run directory. Checkpoints are deleted after evaluation; the GPU model of each
run is read from its log.

**Rows.** A row lost in the re-cut (missing panorama, a native size other than the recorded `pano_native_w/h`, a
Panoramax skip, an error) is removed from every arm.

**Seeds.** 42 to 46, each arm paired with c6100 at the same seed (decision 2, decided 2026-11-25). **The registration is committed**: `REGISTERED_SEEDS` in `analysis/crop_constant_sweep.py`. The submit
script trains exactly those seeds (it refuses a `SEEDS` setting) and `compare` reads exactly those (it has no seed
option), so changing `k` is a commit made before the first training job, and every run records that commit. A cell
is unestimable when a seed is missing on either side, or when predictions or a run record exist for a seed outside
the registration, so a reading on a subset of the trained seeds cannot be produced.

**Types, staged.** Stage 1 is CurbRamp and SurfaceProblem. Stage 2 (NoCurbRamp, Obstacle, Crosswalk) runs only if
exactly one arm passes for both stage-1 types, and it trains that arm and c6100. Because the default changes only if
one arm passes for every swept type, a stage-1 failure settles "6100 stays", and stopping early cannot raise the
chance of a false change.

## 3. Gates before any training (stop on failure)

`gates` writes the arm directories only when every gate passes, so a failure leaves the trainings nothing to read
(and `--kill-on-invalid-dep` cancels them).

| gate | rule |
|---|---|
| G0 inputs | Round 3's `split.csv` and rawLabels pins match (section 9); `sidewalk-panorama-tools` equals round 3's commit; the versions of torch, torchvision, transformers, opencv and pillow are recorded. Checked by `preflight`, which also requires every store's marker and stops early if the panoramas missing from all stores would already break G2 (or, for a type the shared store covers, if any is missing; section 7, decision 3). |
| G2 row loss | Per type, at most 0.5 % of rows lost, and at most 1 % of its `test` rows and of its `test_heldout` rows. A row never attempted fails the gate. |
| G3 re-cut parity | Per type, the c6100 re-cut against round 3's stored crop after the same WebP q95 encode and decode: per-row mean absolute difference at most 3.0 grey levels on at least 99.5 % of rows, and no row above 12. A missing stored crop or a different size counts as above 12. Reported per source store too. |

G3's basis: the segmentation-prior study measured 1.33 (max 2.47) on 800 rows; a 1 px shift gives 4.7 at the
median; the context-arms verify step fails above 12. G3 guards against a restage that delivers different files or a
drifted renderer; it does not decide which baseline is used. The bounds are exact fractions, so a share exactly on a
bound passes.

## 4. Decision rule (R3 as amended; fixed before any arm exists)

Written on 2026-11-23, before any arm was cut or trained. Known at the time: #51's result (+0.014 AUC in the training
deployments), sections 4 and 5 of the depth doc, the stored baselines' seed spread (SurfaceProblem test AUC 0.896 /
0.910 / 0.893), and the crop-size distribution at each constant. The amendments to R3 as registered on 2026-11-12
are logged, dated, in the depth doc's section 7.

- **Statistic**, per swept type and arm: the mean over the `k` seed pairs of the paired ΔAUC (arm minus c6100) on
  `test`.
- **Both intervals above 0** on `test`, at level `1 − 0.05 / m` with **m = 2 for every type**, whatever stage 2
  trains (97.5 %; lower bound at the 1.25th percentile):
  - the registered interval: 2,000 resamples of whole panoramas;
  - a hierarchical interval from the same replicates that also resamples the seed pairs with replacement.
  - In each replicate one panorama draw is shared by every drawn seed and by both models.
  - A lower bound of exactly 0 does not pass.
- **Seed guard on `test`**, by the registered seed count: with three seeds all three pairs ahead (Δ > 0); with five
  or more, at least `k − 1` of `k`. Both intervals already control the false-change rate, so the guard is not made
  stricter as seeds are added.
- **Held-out deployments:** the mean over seed pairs of the within-city ΔAUC on `test_heldout` is at least 0 (per
  deployment AUCs weighted by n_incorrect × n_correct, deployments with at least 10 rows and both classes).
- **Across types:** the default changes only if one arm passes for every swept type (a conjunction, so no further
  adjustment).
- **Both arms pass:** nothing changes, stage 2 is not triggered, and the result does not read as a constant effect.
  (R3 as registered would have taken the larger summed ΔAUC; this is stricter.)
- **A stage-1 pass with stage 2 not run** is a candidate only; the default does not change.
- **Unestimable is never a pass**: fewer runs than the registered seeds on either side, or a run or predictions for a
  seed outside them (no reading on a subset); a `test` or `test_heldout` row with no prediction; fewer than 10
  `test` rows of a class; a run that records no `crop_depth_constant`, or another arm's; or a family whose runs
  differ in `versions` or `git_commit`, record `git_dirty` other than false, or record `git_state_at_finish` (the
  checkout moved during a run). The family check is per label type: pairing is within a type, and stage 2, trained
  later, is its own family. The cause is named by seed, count, arm and split, never by row.
- **An unestimable cell withholds the whole read-out.** If any cell of the family is unestimable, the outcome is
  `unestimable`, not `no_change` or a pass for another arm: nothing changes and stage 2 is not triggered until the
  cause is fixed and the whole family re-read. This holds even when another arm clearly fails.
- An arm whose two upper bounds are both below 0 is reported as **worse**; it does not "pass" by excluding zero.
- **R1 or R2 arms added later** re-read the whole family with the new m, and nothing changes until the family is
  complete.

The read-out also prints, per type and arm, the **lower half-width** (the Δ that both lower bounds would have needed
to clear 0 at the same widths; called "MDD" until 2026-12-02, but a true effect of that size clears 0 only about half
the time, and it is not an 80 %-power minimum detectable difference, see "Corrections after review" in section 8) and
the few-seeds caveat: with three seeds, (1/3)³ = 3.7 % of hierarchical replicates draw one given seed only (for
example the worst), so the hierarchical level is nominal; with five, (1/5)⁵ = 0.032 %.

`rule_readout` implements this and is tested at every boundary named above (`tests/test_crop_constant_sweep.py`).

**Downstream if an arm passes** (out of scope here): retrain all five types and refit the calibration maps; change
`int(inv_depth * 6100)` in sidewalk-ai-api and its tests in the same release; change `SERVED_CROP_DEPTH_CONSTANT`
and the default here in one reviewed PR (with a CLI flag if one is wanted). It lands with a round.

## 5. Reported, not deciding

- Held-out deployments: pooled and within-city ΔAUC with both intervals, and leave-one-deployment-out (three held-out
  deployments). Non-public deployments are never named (`non-public deployment A`, `B`). `report` refuses to write
  `tables.md` if its text holds a non-public deployment id (as a whole token) or anything shaped like a label id
  (`<city>:<digits>`), whatever the code that built it, and refuses a `compare.json` that records no `cities` to
  check against. `compare.json` lists every deployment id, so `compare` refuses an `--out` inside the repository and
  `.gitignore` lists `docs/crop-constant-2026-11/compare.json`.
- Slices, per the standing rule: type × severity and type × tag, seed-mean Δ beside the baseline AUC, with training
  counts and the thin-slice flag (`train_n < 100`).
- Mechanism slices: the baseline `crop_half_px` quartile and the capture-year band.
- Recall at precision 0.92 per class, and the sensitivity curve (Δ at each constant).
- Negative control: stored round-3 6100 predictions against c6100 at seeds 42 to 44. The stored seed-42 run came
  from `fine_tune.slurm` (4 workers) and seeds 43 and 44 from `confident_learning.slurm` (7 workers), so a seed-42
  outlier there is not a pipeline effect.
- #51's fixed 238 px CurbRamp run as a context row (a different pipeline; context only). Not reported for stage 1:
  `compare` ran without `--fixed238`, so `tables.md` has no such row ("Corrections after review" in section 8).

## 6. Cost (klone `ckpt-all`, free)

| item | stage 1 (CurbRamp + SurfaceProblem) | stage 2 (other three types, only if triggered) |
|---|---|---|
| restage of panoramas | about 215 to 260 GB, about 22,500 panoramas, without the shared store; with it (decision 3), at most CurbRamp's 9,343 (about 107 GB at 11.4 MB each) plus any SurfaceProblem panorama the shared store lacks | at most about 370 GB more (`stage-list --exclude-store` against the stage-1 store gives the real figure) |
| re-cut | 26,289 labels; 6 to 26 h of job time | 38,176 labels; 8 to 37 h |
| training, 3 seeds | 18 runs, about 32 GPU-h | 18 runs, about 32 GPU-h |
| training, 5 seeds | 30 runs, about 53 GPU-h | 30 runs, about 53 GPU-h |

- Training uses the 10-28 baseline runs' wall-clock: about 1.25 h for CurbRamp and 2.25 h for SurfaceProblem.
  Stage-2 times are scaled by train rows and unverified.
- The re-cut rate is 0.8 s per label (round 3's generation) to 3.5 s (the segmentation-prior job, decode-bound).
  `SMOKE=1` measures it first. The array is chunked so that chunk labels × 3.5 s × 1.5 fits inside `--time` (8 h by
  default: at most 5,485 labels a chunk), so a slow node does not time out in a requeue loop.
- Scrubbed storage: the restage plus about 6 GB of crops (78,867 files) for stage 1, and no kept checkpoints.
  Scrubbed purges after 21 days and was 98 % full on 11-03, so a real write test comes first: the submit script
  writes 8 MiB under the working directory before it submits anything, and the recrop job does again on its node.
  The stage job (the largest writer) and the trainings do no write test of their own. Training must follow the
  re-cut within the window.
- The stage job (`analysis/ai_labels_stage.slurm`, reused unchanged) opens one ssh connection per 1,000-file batch,
  sequentially (about 23 for stage 1, minutes apart), and stops without retrying on any rsync error other than 23
  (missing files). Its own default destination is the lab's durable store, which cannot take this volume, so the
  submit script always passes `DEST` and refuses one outside the working directory.
- Preconditions, met before the run: klone reached the panorama store (the stage job, klone job 43577058 on
  2026-11-27, pulled all 7,776 listed CurbRamp panoramas, 74 GB, in 8 sequential batches with no rsync error), and the
  go was given once klone was free (decision 4).

## 7. Decisions (Jon, 2026-11-25)

1. **Scope** (decided 2026-11-25). Stage 1 only: CurbRamp and SurfaceProblem (`TYPES`, default
   `CurbRamp SurfaceProblem`). Stage 2 (NoCurbRamp, Obstacle, Crosswalk) runs only if the staging rule triggers it:
   exactly one arm passes for both stage-1 types (section 2).
2. **Seeds** (decided 2026-11-25). Five, 42 to 46, as registered; `REGISTERED_SEEDS` is unchanged. The seed guard is
   four of five.
3. **The restage** (decided 2026-11-25). Reuse the SurfaceProblem panoramas already on klone from the context-arms
   restage (issue #14), in the store `/gscratch/scrubbed/$USER/pano-stage/context-arms`, and restage only CurbRamp,
   into this study's own working directory (`$W/store`). That store was staged on 2026-11-23 and is purged around
   **2026-12-14** (21 days). The trainings read the arm directories (`$W/c<C>`), not the store, so it is the
   **re-cut** that must finish before then. Another study owns the store: this one reads it in place and never
   writes into it.

   **The launch** (supported since 2026-11-26; review fixes 2026-11-27):
   `RESTAGE=1 SHARED_STORE=/gscratch/scrubbed/$USER/pano-stage/context-arms R3=$R3 analysis/crop_constant_submit.sh`,
   with `DEST` left at `$W/store` and `SHARED_TYPES` at its default, `SurfaceProblem`. Run it with `DRY_RUN=1` first.
   What happens, in order, before anything is submitted:
   - Trailing slashes on `SHARED_STORE` and `DEST` are dropped. The submit script refuses a `SHARED_STORE` that is
     relative or holds `:`, `..`, `,` or a space; a `DEST` that is a symlink; a `DEST` that is the shared store or
     lies inside it, or a shared store inside `DEST`, compared **after resolving every symlink** and klone's
     `/mmfs1` prefix (so `$W/store` linked into the shared store, `/mmfs1/gscratch/...` or a doubled slash cannot
     get past it); and a `PANO_STORE` (when set by hand) that does not list the shared store.
   - `shared-store-check` (on the login node, also under `DRY_RUN=1`, read-only) refuses the launch when:
     - the shared store has no `.pano-store` marker (it is absent while a pull into that store runs);
     - its age plus **2 days** (`CHAIN_DAYS`: the stage job's 24 h, the preflight's 2 h, the recrop's 8 h and
       about 14 h of queue and requeue) is more than **20 days**, i.e. it is older than 18 days at submission. For
       the store staged on 2026-11-23 the last submission day is 2026-12-11;
     - **any SurfaceProblem panorama is in neither `DEST` nor the shared store**, with `RESTAGE=1` as well. The
       context-arms pull already asked makelab2 for every SurfaceProblem panorama, so one the shared store lacks
       is most likely missing on makelab2 too; pulling CurbRamp's ~107 GB first would only end in preflight's
       refusal. The list is in `$W/shared_store_missing.txt`. To proceed, someone checks those files on makelab2
       by hand and stages them into `$W/store` (never into the shared store), or Jon decides to drop their rows.
     The stage date is the earliest change time (`st_ctime`) of the marker and of the panoramas this run needs from
     the store: the stage job copies with `rsync -a`, which keeps the lab store's modification times, so
     `st_mtime` would date the source, not the copy. It prints, per type, how many panoramas the shared store
     holds, and `stage_date=` (passed to the jobs as `SHARED_STAGED`); the record is `$W/shared_store_check.json`,
     the store named by its last path component only.
   - With `RESTAGE=1`, `stage-list --skip-store "$SHARED_STORE"` leaves out every file the shared store holds, so
     the stage job pulls into `$W/store` only CurbRamp's panoramas that the shared store lacks (at most CurbRamp's
     9,343). `stage_files.json` records `panoramas`, `in_shared_store`, `listed` and `to_transfer`.
     `--exclude-store "$DEST"` still only counts what `DEST` already holds, exactly as before.
   - With `RESTAGE=0`, nothing is pulled, and the same completeness rule applies.

   Then, in the jobs: `PANO_STORE` defaults to `$W/store:$SHARED_STORE` (a colon passes through `sbatch --export`, a
   comma does not). `preflight`, `recrop` and `SMOKE=1` read each panorama from the first store that holds its file
   (a `bad_pano` there does not fall back to another store's copy). A panorama in no store is `no_pano` once every
   store's marker is confirmed present; a vanished marker stops the run, and so does any stat error other than a
   missing file (a permission error, a dropped mount): `PanoStoreUnavailable`, never `no_pano`. `preflight` checks
   every store's marker, records `read_from` (panoramas per store) and writes `preflight_missing.txt`; with
   `COMPLETE_TYPES=SurfaceProblem` it fails if **any** SurfaceProblem panorama is in no store (CurbRamp keeps the G2
   allowance). **`preflight` and every recrop task check the shared store again when they start** (marker present,
   at most 20 days old from the earlier of `SHARED_STAGED` and its stage date now) and stop with
   `PanoStoreUnavailable` otherwise, and a recrop task that meets a `no_pano` for a SurfaceProblem row stops the
   same way instead of recording a final row that a resume would never retry. Each recrop row records the store it
   was read from (`read_store`), and G3 is also reported per store read (`by_read_store` in `gates.json`). A chunk
   file written by #127's code (another header) is refused: remove `$W/smoke` and `$W/recrop` from any earlier run.

   Without `SHARED_STORE`, every command the submit script prints is unchanged, and so is `RESTAGE=1`. When this
   section was written, three things were not verified from the Mac: the marker's contents and change time on the
   context-arms store, which clock scrubbed's purge uses, and how many of the needed panoramas the store holds. The
   plan was to read `stat -c '%n %x %y %z'` on klone for the marker and two SurfaceProblem panoramas before the real
   submission. That reading was not recorded before the run. What the kept records show (section 9): the launch's
   own check (`submit_20261127.log`, `shared_store_check.json`) read the store as staged on 2026-11-23, holding all
   13,630 SurfaceProblem panoramas and 1,567 of CurbRamp's 9,343; `stage_files.json` lists 7,776 to transfer; and
   preflight and the gates passed, with G3 holding for the rows read from both stores (section 8.1). On 2026-12-02 a
   read on klone gave the marker a change time of 2026-11-23 and a modification time of 2026-10-05, as assumed. Which
   clock the purge itself uses is still not known.
4. **The go** (decided 2026-11-25). Given. The run starts after issue #3's Stage 0 (PR #126, merged) has run and
   klone is free. The session that launches it tells Jon before submitting anything.
5. **The issue's two boxes** (decided 2026-11-25). Jon agreed that the clipping item and the publish-guard backstop
   are answered. That is recorded on issue #21, not in this PR.

Made under the standing statistics delegation, listed for visibility: the three R3 amendments, the seed guard by seed
count, m = 2, the staging rule, sizing from the recorded depth, the G2 and G3 thresholds, no manifest column and no
CLI flag, deleting checkpoints after evaluation.

## 8. Results

Stage 1 (CurbRamp, SurfaceProblem), seeds 42 to 46, all 30 trainings at code `999e15b` (klone jobs 43595783 to
43595817, not contiguous; `crop_constant_jobs.txt`). Read-out: klone job 43614392, a CPU job that ran `compare`, then
`report` (section 9, step 5). Full generated tables:
[`crop-constant-2026-11/tables.md`](crop-constant-2026-11/tables.md), the sensitivity curve
[`crop_constant.png`](crop-constant-2026-11/crop_constant.png), and
[`provenance.json`](crop-constant-2026-11/provenance.json).

**Regenerated 2026-12-02** at master `f5c8a78` (clean tree): klone CPU job 43734921 (`ckpt-all`, 8 CPUs, 2 min 32 s,
exit 0) ran `compare` on the kept records (section 9) with `--control-root` at round 3's root and `--logs-dir` at the
kept `training_logs/`, then `report` with the same saved listing (`cities_20261129.json`). The new `compare.json` read
the same 72 inputs (every sha256 equal to the stage-1 record's) and only adds `test_within` per cell and
`max_city_share` per slice. `tables.md` gains the within-city `test` Δ column and the `max city share` column, and
calls the old `MDD` column "lower half-width"; every Δ, interval, verdict and the outcome are unchanged. Its header
names the commit that ran `compare`, so it moved from `999e15b` to `f5c8a78`; the trainings are still those at
`999e15b`. The figure is byte-identical. `provenance.json` records the new `compare.json` and `tables.md` hashes and
the date.

`crop_constant_jobs.txt` records three submission chains. The first launch (2026-11-27: stage 43577058, then
preflight 43577059) staged CurbRamp's panoramas and never trained: preflight failed on an inherited `CONDA_PREFIX`
under `set -e`. The second (2026-11-28, preflight 43595364) failed on a rawLabels default (`$R3/rawlabels`) that does
not exist on klone. Each failure cancelled the rest of its chain. The third (preflight 43595783, recrop 43595784,
gates 43595785, trainings 43595786 to 43595817) is the run reported here. Both bugs were fixed before any re-cut
or training ran (`02a956c`, `999e15b`), and the third chain was submitted with `RESTAGE=0`, reusing the 75 GB already
staged, with the trainings at `--nice=50`. No kept record shows the third launch's command line (the kept
`submit_20261127.log` is the first launch's): `RESTAGE=0` agrees with that chain having no stage job in
`crop_constant_jobs.txt`, and `--nice=50` is from the launching session's notes. The third chain was submitted from
the clone `/gscratch/scrubbed/$USER/sva-crop-constant`, whose `logs/` holds its 30 training logs.

### 8.1 Gates (G0, G2, G3)

All passed. **G0**: the split and rawLabels pins match section 9, and `sidewalk-panorama-tools` is round 3's commit.
**G2**: no row lost (CurbRamp 0 of 10,437; SurfaceProblem 0 of 15,852; none unattempted). **G3**: the c6100 re-cut
equals round 3's stored crops on every row (mean absolute difference 0.0 grey levels, maximum 0.0, on all 26,289
rows and from both stores read), so the regenerated baseline is round 3's crops exactly.

**Added 2026-12-24 (#144); no number above changes.** 310 of those rows (CurbRamp 104 of 10,437, SurfaceProblem 206
of 15,852) were cut from a store file that is not the whole panorama, the same rows in every arm. `recrop` now refuses
such a row as `size_mismatch`, which G2 counts as lost: 1.00 % and 1.30 % of all rows (limit 0.5 %), and 1.08 % (16
of 1,479) and 1.46 % (33 of 2,255) of `test` (limit 1 %). So **this sweep cannot be run again as registered**, and
the submit script now stops before any job, as does `preflight` before the re-cut. There is no way yet to drop the
rows from every arm, and replacing the store files does not help by itself: a repaired file no longer has the size
round 3 recorded, so the row is lost as `native_mismatch`. It needs a new round's `split.csv`. An old work directory
is not re-checked: its `ok` rows are final, so `recrop` keeps them.

### 8.2 Rule read-out

**Outcome: `no_change`.** No arm passes for every swept type; no arm passes for any type.

| type | arm | Δ test AUC (seed mean) | registered interval (97.5%) | hierarchical interval | seeds ahead | held-out within-city Δ | verdict | lower half-width (`tables.md` before 2026-12-02: MDD) |
|---|---|---|---|---|---|---|---|---|
| CurbRamp | c4000 | −0.0044 | [−0.0103, +0.0011] | [−0.0112, +0.0021] | 0 of 5 | −0.0095 | fail | 0.0068 |
| CurbRamp | c8000 | −0.0001 | [−0.0045, +0.0039] | [−0.0064, +0.0060] | 3 of 5 | −0.0134 | fail | 0.0063 |
| SurfaceProblem | c4000 | −0.0007 | [−0.0084, +0.0066] | [−0.0110, +0.0089] | 2 of 5 | −0.0089 | fail | 0.0103 |
| SurfaceProblem | c8000 | −0.0041 | [−0.0097, +0.0018] | [−0.0113, +0.0036] | 0 of 5 | −0.0040 | fail | 0.0073 |

Every pooled point estimate is at or below zero on `test`, and every held-out within-city Δ is negative. The upper ends of
the 97.5 % intervals bound the gain: on `test`, the data rule out gains above about +0.006 AUC for CurbRamp
(hierarchical upper end at c8000, +0.0060) and +0.009 for SurfaceProblem (hierarchical upper end at c4000,
+0.0089). The registered intervals' upper ends are lower still (+0.0011 to +0.0066). The lower half-width (0.006 to
0.010; `tables.md` called it MDD before the 2026-12-02 regeneration) is not a detection threshold: it is the interval's lower half-width, so a true gain of that size would clear 0 only
about half the time ("Corrections after review" below). A smaller crop (c4000) is behind for CurbRamp on all five
seeds, and a larger one (c8000) for SurfaceProblem on all five. **6100 is at or near the best of the three constants for both types.**

### 8.3 Held-out deployments

Reported, not deciding (`tables.md`, "Held-out deployments"). Within-city Δ is negative for both arms and both types,
every interval spanning zero. One pooled reading leans the other way: SurfaceProblem at c4000 gains +0.017 pooled on
held-out [−0.001, +0.037], but its within-city Δ is −0.009, so the pooled gain is a between-deployment offset (the
city–class confound the within-city endpoint exists for), not a better ranking inside a city.

### 8.4 Slices

Every type × severity and type × tag slice is in `tables.md`, with training counts and the thin flag. Uncorrected and
deciding nothing; no slice reverses the read-out. Descriptively, CurbRamp's missing-tactile-warning slice on
held-out gains +0.011 at c4000 (141 rows), though the same slice on `test` loses −0.0099 at c4000 (303 rows).
Recall at precision 0.92 for SurfaceProblem's Disagree side is higher at c4000 (0.27) and c8000 (0.18) than at
c6100 (0.10), a seed-mean of a threshold statistic on a thin tail that the AUCs do not support.

### 8.5 Negative control

Round 3's stored 6100 predictions against the regenerated c6100, seeds 42 to 44: CurbRamp +0.0004 [−0.0028, +0.0039],
SurfaceProblem +0.0003 [−0.0041, +0.0048]. The regenerated baseline reproduces round 3, as G3's identical crops imply.

### 8.6 Limits (added 2026-11-29, after review)

- **The primary `test` statistic is pooled AUC, not within-city AUC.** Per-deployment class rates vary widely
  (the unseen deployments' incorrect share runs from 15 % to 97 %; [`retrain-2026-10.md`](retrain-2026-10.md),
  "The city–class confound"), so a pooled Δ can mix a better ranking inside each city with a shift between cities.
  Held-out SurfaceProblem at c4000 shows the effect: +0.0169 pooled against −0.0089 within-city (section 8.3). It
  caused no false positive here, since no pooled `test` point estimate is above zero and every held-out within-city
  Δ is negative. Future sweeps should report the within-city `test` ΔAUC beside the pooled one. Since 2026-12-02
  `compare` records it (`test_within`) and `report` adds the column; the regenerated `tables.md` (2026-12-02) shows
  it. Computed from the kept predictions (section 9), stage 1's within-city `test` Δs are:
  CurbRamp c4000 −0.0040 and c8000 −0.0016; SurfaceProblem c4000 +0.0066 and c8000 −0.0051. They are seed means with
  no interval and decide nothing. SurfaceProblem at c4000 is the one above zero, where the pooled Δ is −0.0007 and the
  held-out within-city Δ −0.0089; it does not change the read-out, which needs both intervals' lower bounds above
  zero on the pooled statistic.
- **The slice tables lacked `max_city_share`**, the largest one-deployment share of each slice, which
  [`decisions.md`](decisions.md) asks every slice table to report. `compare` now records it and `report` adds the
  column when it is present (see "Corrections after review" below). The regenerated `tables.md` (2026-12-02) has
  it.
- **GPU models differed across arms.** `ckpt-all` placed the 30 trainings on A40, L40, L40S and A100 nodes
  (`tables.md`, "GPU per run"). For example, SurfaceProblem's c6100 ran four seeds on A40 and one on L40, and its
  c4000 two on A100, two on L40S and one on A40. So a seed pair was not trained on one GPU model, which adds training
  noise to each paired Δ. The negative control (section 8.5) showed no directional bias: +0.0004 and +0.0003, both
  intervals spanning zero.
- **The held-out intervals resample panoramas within the three held-out deployments**, not the deployments
  themselves, so they leave out the variation between deployments. Leave-one-deployment-out (section 8.3) shows
  part of it.
- **The hierarchical interval resamples only five seed pairs**, with replacement and percentile tails, so it
  understates the seed component of the variance (a bootstrap of a mean over k values has (k − 1)/k of the usual
  variance, 0.8 at k = 5), and the hierarchical level is nominal, as the few-seeds caveat says.

### Corrections after review (2026-11-29)

From a second-opinion review of PR #134. None of these changes the outcome: stage 1 reads `no_change`, 6100 stays,
and stage 2 is not run. No committed output was regenerated or edited.

- **MDD.** `mdd = point − min(reg_lo, hier_lo)` is the distance from the point estimate down to the lower of the
  two lower bounds, a lower half-width. A true effect of that size clears 0 only about half the time, so the MDD is not an 80 %-power minimum detectable difference, and
  section 8.2's "could have seen a gain of about 0.01" overstated what the sweep could detect. Section 8.2 now
  cites the upper ends of the 97.5 % intervals in `tables.md`'s rule read-out instead: gains above +0.0060
  (CurbRamp) and +0.0089 (SurfaceProblem) on `test` are ruled out. The held-out within-city intervals are wider,
  with hierarchical upper ends of +0.0214 to +0.0309 (`tables.md`, "Held-out deployments"), so a held-out gain of
  that size is not ruled out. The `MDD` column and its footnote in `tables.md` were generated and left unchanged until
  the 2026-12-02 regeneration renamed them (section 8); the
  code's docstring now says what the number is (and, since 2026-12-02, so do `report` and `compare`; next section).
- **#51's fixed-238 context row.** Section 5 listed it as reported, but `compare` ran without `--fixed238`, so
  `tables.md` has no such row. Section 5 now says so.
- **Section 8.4** quoted CurbRamp's missing-tactile-warning gain on held-out (+0.0108 at c4000) without the same
  slice on `test`, −0.0099 at c4000 (`tables.md`, "Slices"). It now gives both.
- **Section 7's pre-launch paragraph** described a `stat` check to run before submission. It is now in the past
  tense, and says the check was not recorded.
- **Code fixes after review that change no committed output:** a recrop chunk file with an older header is refused
  even when every row is already final (before, the early return skipped the check); `preflight` records a pano
  store outage (`PanoStoreUnavailable`) in `preflight.json` and still exits non-zero, instead of a traceback before
  the record is written; the submit script resolves `DEST`'s symlinks with or without `SHARED_STORE`, and refuses
  a `DEST` holding `,` or a space; and the module docstring's `compare` example no longer passes `--seeds`. Tests
  were added for these fixes and for the two launch fixes (`02a956c`, `999e15b`).
- **`max_city_share` (forward fix).** `compare` now records each slice's largest one-deployment share, and
  `report` adds a `max city share` column only when `compare.json` has it, so the stage-1 `compare.json` renders
  the same `tables.md`. The fix touches no Δ, interval, verdict or outcome. The 2026-12-02 regeneration added the
  field and the column, with the other changes listed under "Regenerated" in section 8.

### Follow-ups after the post-merge review (2026-12-02)

A post-merge review of PR #134, with a second opinion, found no blocking problem; the result stands. Its fixes went
into a follow-up PR. None changes any number above. When written, `tables.md`, the figure and `provenance.json`
were as the read-out wrote them; `tables.md` and `provenance.json` were regenerated on 2026-12-02 (next bullets).

- **The generator's labels.** `report` now calls the old `MDD` column "lower half-width", with a footnote that says it
  is not a minimum detectable difference, and `compare` prints both intervals with their upper ends instead of the
  bare MDD. `compare.json` keeps the key `mdd`, so stage 1's record still renders.
- **The within-city `test` ΔAUC** is now recorded by `compare` (`test_within`, reported beside the pooled Δ, deciding
  nothing) and shown by `report` when present.
- **One regeneration** on klone from the kept predictions (section 9), to add the within-city `test` Δ and
  `max_city_share` and rename the column. Done 2026-12-02 (job 43734921, master `f5c8a78`); section 8 lists what
  changed.
- **The evidence was preserved** before the scrubbed purge could reach it (about 2026-12-19): section 9 lists the
  kept records.
- **Code hardening**, none of which the stage-1 run met: the shared-store check's record now agrees with its exit
  status under `--require-complete`; an unmarked shared store is not searched; a gone shared marker is
  `PanoStoreUnavailable` in every recrop task; a stat error while dating the store is an outage; `preflight` refuses a
  complete type outside its types and, on a store outage, records the missing counts as unknown (null) rather than 0;
  the submit script refuses a `,` in `TYPES` or `SHARED_TYPES`, a relative `R3` or `RAWLABELS`, a `,` or a space in
  `R3`, `RAWLABELS` or `PANO_STORE`, and `SHARED_STORE=/`, and drops trailing slashes from each `PANO_STORE` entry.
  Seven new tests cover command-line wiring that a refactor could otherwise drop with a green suite. After a second
  review: whitespace of any kind (tab and newline too) is refused in every path that goes through `sbatch --export`,
  a `PANO_STORE` that lists no store or a relative one is refused, a `SHARED_STORE` that resolves to `/` is refused,
  every unmarked store in the search path is skipped, and a test pins the sign of the held-out within-city Δ (an R3
  input).

## 9. Reproduce

**The sweep cannot be re-run as registered** (2026-12-24, #144). The re-cut now refuses 310 of its rows, which breaks
G2 (section 8.1). The read-out can still be regenerated from the kept records (recipe, step 5). What follows is the
record of how stage 1 ran.

**Inputs** (`preflight` refuses any mismatch; the same pins as the depth doc's section 12):

| file | sha256 |
|---|---|
| `CurbRamp/split.csv` | `f2ec89f8032c9b6b7c1533bea7ac82d82b7c139847b14286dd53d932a2195610` |
| `SurfaceProblem/split.csv` | `c48cac6c889b1df2c125238401f8f886904ae2a28c8e43628f5e2e799abd8fdd` |
| `NoCurbRamp/split.csv` (stage 2) | `fbb1e53bd121bdd5eaca8b12d8fcf5a6ec3f6102920f1f68735eb78c9703ce33` |
| `Obstacle/split.csv` (stage 2) | `d41e865f45b5f0b91d3bc81c1a60dae5e3effea2d30dd92c7883207feb87e8aa` |
| `Crosswalk/split.csv` (stage 2) | `91001f64b778ec3d59b381d50911c6bd8ea35449052574d97eb4c9380d37f00f` |
| `rawlabels/*.csv` (`cd rawlabels && shasum -a 256 *.csv \| shasum -a 256`) | `42c0dcfab78943d3e329b21c3d86322a0894469d4fd11eb5ea2f576d5dd6999a` |
| `sidewalk-panorama-tools` | `7ce25ffbddae23d85f9976ec0a925707a0d64a89` (round 3's `package_source`) |

Every later record pins what it read: `stage_files.json` (the list's sha256 and the split pins), `preflight.json`
(pins, package source, versions, git commit), `gates.json` (G0 to G3, the sha256 of `recrop_parity.csv`), each arm's
`generation_run.json` (`derived_from`, `recrop`), each run's `training_run.json` (commit, versions,
`crop_depth_constant`), `compare.json` (the sha256 of every split, prediction and run record it read, and of the
stored control predictions) and `provenance.json` (`tables.md`, the figure, the public listing). Recorded after the
run (2026-11-29):

| record | sha256 |
|---|---|
| `compare.json`, stage 1 (kept off the repo, like every record in this table; see "Kept records") | `92e28a9cc509a8af2beba0baf1658abc0545a44133ff6692e095ad6fdb5da365` |
| `compare.json` regenerated 2026-12-02 at `f5c8a78` (job 43734921; same 72 input sha256s; not yet in the kept records, see below) | `32b149940e7d9a6df342ce17048c1787007d0c013e6cac9a743aeb70f9901ca0` |
| `gates.json` | `a19dd54920ac4acccd41a73be1254844ae70b97ac01848bde52c91c2d626ad2e` |
| `preflight.json` | `681eb0ff5c5390ed2fe049b1a134ff7371468a3e63cfcded9724e20dc7cfb1c8` |
| `recrop_parity.csv` (per label, off the repo) | `a293a0a414e888aa938d270b92f70655ab88814a2194fc40b546f425dc6121e8` |
| public city listing used by `report` (47 public; `cities_20261129.json`, fetched 2026-11-29) | `4d9be911e61f3ed012b6abd272b8a9df0258e91387ec79df14803afe6832337c` |
| `crop_constant_jobs.txt` (the three submission chains, section 8) | `11e9d5e8837c3b4e7dd4e47e391ea3e051fd14b59594cc3d8f088736f166b005` |
| `shared_store_check.json` (the launch's check of the shared store) | `34c9c377046112ae1dbec449ef23b7d278185b72ced39f571cda59035c74243a` |
| `stage_files.json` (`to_transfer` 7,776) | `c77dca462d443bc9ff8498550730cf766f7b40fd0b1d3f0fd86d707ed0d02b9b` |
| `readout/readout.slurm` (the read-out job, 43614392) | `c036c8dce5f1da09f829dec24e5006bcb95579b905d46ebc0bff37ae9672e428` |

The regenerated `compare.json` was written to scrubbed, which purges after 21 days. A copy outside temporary storage
was checked against the sha256 above on 2026-12-13; the maintainer still has to copy it into the kept records. A
rebuild from the kept records can reproduce the results but not this sha256, because the record carries its run date.

`recrop_parity.csv` is per label and stays off the repo. `provenance.json` records the listing as
`"from": "cities_json", "fetched_on": null`: `report` writes that field, and it knows the date only when it fetches
the listing itself. The listing was fetched on 2026-11-29 (its file name); `provenance.json` is generated output and
is left as written.

**Kept records** (copied 2026-12-02, before the scrubbed purge could reach the working directory, about 2026-12-19).
On klone, `/gscratch/makelab/$USER/crop-constant-2026-11-keep`; a copy, with a `SHA256SUMS` manifest (sha256
`0acc1c4aecc8bd8b7d8218a2b2137dafdb5cec8e6deeff79f026f84d1ce712a9`), is in `~/Data/crop-constant-2026-11-keep` on the
Mac. 130 files, about 62 MB:

- the records above: `compare.json`, `gates.json`, `preflight.json` and `preflight_missing.txt` (empty),
  `recrop_parity.csv`, `shared_store_check.json` and `shared_store_missing.txt` (empty), `stage_files.json` and
  `stage_files.txt`, `crop_constant_jobs.txt`, the first launch's output `submit_20261127.log`, and the listing
  `cities_20261129.json`;
- for each arm (`c4000`, `c6100`, `c8000`) and type: `split.csv`, `generation_run.json` and `predictions_s42.csv` to
  `predictions_s46.csv`;
- `runs/c<C>/<type>/s<seed>/training_run.json`, all 30;
- `logs/`: the job logs of the stage, the three preflights, the five recrop tasks and the gates;
- `training_logs/`: the 30 training logs, which `compare --logs-dir` reads for the "GPU per run" table;
- `readout/`: `readout.slurm`, its log, its `compare.json` and `report/` (`tables.md`, `crop_constant.png`,
  `provenance.json`), all stage 1's. The figure is byte-identical to the committed one; `tables.md` and
  `provenance.json` are the versions committed at `f5c8a78`, before the regeneration.

Not kept: the re-cut crops (`c<C>/<type>/` images, about 6 GB, regenerated by `recrop` at G3 parity), the staged
panoramas, and the `recrop/` chunk files that `recrop_parity.csv` concatenates.

### klone recipe (Jon or the parent session; needs a live klone master and Jon's go)

**Steps 1 to 4 cannot be re-run on round 3's splits** (section 8.1). The submit script refuses; a stage by hand
(step 2) would not, so don't start one.

Everything is written under `W=/gscratch/scrubbed/$USER/crop-constant-2026-11`; the recrop job refuses any other
working directory, and the submit script refuses a stage destination outside it. Round 3's data root and the conda
env are only read.

1. **Login node:** a real write test (`dd` 8 MiB into `$W`, then remove it) and `hyakstorage /gscratch/scrubbed`.
   Clone this branch on scrubbed (stage 1 used `/gscratch/scrubbed/$USER/sva-crop-constant`; no submodule is
   needed) and `mkdir -p $W/logs`. Submit from that clone: the trainings write their logs to its `logs/`. Confirm with
   one connection that klone can reach the panorama store.
2. **Stage** (decision 3: SurfaceProblem from the shared store, the rest into `$W/store`). Set
   `S=/gscratch/scrubbed/$USER/pano-stage/context-arms`. Either let step 4 stage (`RESTAGE=1`, the default), or by
   hand from the clone: `python analysis/crop_constant_sweep.py shared-store-check --root $R3 --shared-store $S
   --search-store $W/store:$S --require-complete --missing-out $W/shared_store_missing.txt`, then `python analysis/crop_constant_sweep.py stage-list --root $R3
   --types CurbRamp,SurfaceProblem --out $W/stage_files.txt --skip-store $S`, then `sbatch --chdir=$W
   --time=24:00:00 --export=ALL,RUN=$W,DEST=$W/store analysis/ai_labels_stage.slurm`. On a timeout or any rsync
   error other than 23, stop and do not resubmit.
3. **Smoke** (after the stage): `cd $W && SMOKE=1 REPO=$W/sidewalk-validator-ai R3=$R3 PANO_STORE=$W/store:$S
   sbatch --array=0 $W/sidewalk-validator-ai/analysis/crop_constant_recrop.slurm`. It cuts 20 labels into
   `$W/smoke/` and prints the seconds per label; if that is above 3.5 s, raise `RECROP_TIME` before step 4.
4. **Submit** from the clone: `DRY_RUN=1 SHARED_STORE=$S R3=$R3 analysis/crop_constant_submit.sh` to read the
   shared-store check and the commands, then the same without `DRY_RUN`. With `RESTAGE=1` (the default) it puts the
   stage job in front; after a hand stage (step 2) pass `RESTAGE=0`. It chains preflight → recrop (array) → gates →
   the trainings. Job ids go to `$W/crop_constant_jobs.txt`. The launch refuses a shared store that would be more than
   20 days old by the end of the re-cut, counting 2 days of jobs (section 7, decision 3).
5. **Read-out.** Stage 1's ran on klone as a CPU job (`readout/readout.slurm`, job 43614392, `ckpt-all`, 8 CPUs,
   48 GB, the conda env, the clone at `999e15b`), not on the Mac:
   `compare --work $W --control-root $R3 --logs-dir <the clone>/logs --out $W/readout/compare.json`, then
   `report --compare $W/readout/compare.json --cities-json $W/cities_20261129.json --out-dir $W/readout/report`,
   with the listing saved from `/v3/api/cities` the same day. The three files in `readout/report/` were copied into
   `docs/crop-constant-2026-11/`; `tables.md` and `provenance.json` were replaced on 2026-12-02 by the regeneration
   at `f5c8a78` (job 43734921, section 8), which ran these two commands on the kept records. The training logs are in the clone's `logs/`, where the trainings write. The same
   two commands run anywhere from a copy of the kept records: point `--work` at the copy and `--logs-dir` at its
   `training_logs/` (the registered seeds come from the code; copy every seed's files, since a seed left behind reads
   as missing; `--fixed238 <#51's CurbRamp predictions>` adds the context row). **The negative control (section 8.5)
   needs round 3's root on klone** (`--control-root /gscratch/makelab/$USER/sidewalk-validator-ai/retrain-2026-10`,
   durable storage, not purged): it reads round 3's six stored prediction files, `CurbRamp/predictions.csv`,
   `CurbRamp/predictions_baseline-s43.csv`, `CurbRamp/predictions_baseline-s44.csv` and the same three under
   `SurfaceProblem/`. They are not in the kept records; their sha256 are in `compare.json` at
   `types.<type>.negative_control.inputs_sha256`. Without `--control-root` the two negative-control rows drop out of
   `tables.md`. Paste section 8 and pin the hashes above. Keep `compare.json` out of the repo (compare refuses a path inside it). If `report`
   refuses for a non-public id, it gives a count, never the id: to find it, build the text in a local Python session
   (`report_tables(json.load(open("compare.json")), public)`) and search it for the ids in `compare.json`'s `cities`.

A run whose `git status` timed out records `git_dirty: null`, which makes its whole family unestimable; the only
remedy is to retrain that run, so check that the clone on klone is clean and its file system responsive before step 4.
