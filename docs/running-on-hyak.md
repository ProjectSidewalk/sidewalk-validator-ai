# Setup and running the pipeline on Hyak

How to set up a checkout and run the three SLURM jobs that produce a retrain: dataset generation, fine-tuning and
evaluation with calibration. The pipeline itself is described in the [README](../README.md#how-it-works); the data
rules are in [`training-data.md`](training-data.md); publishing the result is in [`publishing.md`](publishing.md).

## Setup

Clone with the Depth Anything V2 submodule (`Depth-Anything-V2/`, pinned to the commit `sidewalk-ai-api` serves
with):

```bash
git clone --recurse-submodules https://github.com/ProjectSidewalk/sidewalk-validator-ai
# or, in a clone made without --recurse-submodules:
git submodule update --init
```

Without it `Depth-Anything-V2/` is an empty directory and `data_generation.py` cannot import the depth model.
`data_generation.slurm` initialises the submodule itself and stops with a message if it is not checked out at the
pinned commit. Clones that want to skip the 45 MB of history from the old vendored copy can use
`--filter=blob:none` ([`repo-hygiene.md`](repo-hygiene.md)).

> [!IMPORTANT]
> A checkout from before `Depth-Anything-V2/` became a submodule (it was a vendored copy) needs a one-time
> migration. Wait until no job is running from that checkout, then:
>
> ```bash
> git checkout -- Depth-Anything-V2   # discard the .pyc files every run rewrites, or the pull refuses (don't git stash)
> git pull
> rm -rf Depth-Anything-V2            # ignored __pycache__/ leftovers block the submodule clone
> git submodule update --init
> ```

Create the conda environment (Linux with an NVIDIA GPU; the file is a frozen export of the Hyak environment):

```bash
conda env create -f environment.yml
conda activate sidewalk-validator-ai
```

Download the depth checkpoint into the repo root (ViT-B, the one the API serves; the Large one only for
`--depth-encoder vitl`):

```bash
# pinned to the same repo commit as sidewalk-ai-api's download_models.sh
wget https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Base/resolve/e96fd0c8cedf1825a55b9c61309f754982948df0/depth_anything_v2_metric_vkitti_vitb.pth
```

Activate the conda environment before submitting any SLURM job or running any script; the job files do not activate
it for you. Unit tests for the metric and calibration code run on a CPU: `pip install -r requirements.txt` (or just
the CPU subset in `.github/workflows/tests.yml`), then `pytest -q`.

## The three jobs

Each job file processes all five label types. They are written for the `makelab` account on klone's `gpu-l40s`
partition (one GPU, 100 GB); edit the `#SBATCH` lines for anything else.

### 1. Generate datasets

Hours to days; reads every panorama from the pano store.

```bash
PANO_STORE=/path/to/Panoramas sbatch data_generation.slurm
```

`PANO_STORE` (passed as `--pano-store`) is required. It points either at the lab's pano store itself or at a
staged copy of it on the cluster that keeps the store's layout, `<city_id>/<pano_id[:2]>/<pano_id>.jpg` with the
city_ids `/v3/api/cities` uses (the layout sidewalk-ai-api reads through `SIDEWALK_SCRAPES_DIR`). The root must hold a
`.pano-store` marker file (any contents; its first line is recorded in `generation_run.json`); a staged copy
writes its own only after a verified pull. The staging step itself is not in this repo yet. Each panorama is read
with `cv2.imread` and resized to 8192×4096 (`INTER_LINEAR`), the same method as the API's cache path; identical
pixels also need the same opencv build (see [`serving-parity-2026-10.md`](serving-parity-2026-10.md)). Nothing is
downloaded. The job and the script check at startup that the store and its marker exist, and the script, once
labels are selected, that every city with a selected label has a directory (`--allow-missing-cities` to run
without some; a listed city with no selected label needs none). A missing
file is believed only while the marker and the city directory are still there, and any other I/O error stops the
run, so a dropped mount cannot turn into silent `no_pano` rows.

**Outputs.** Per label type: `<label_type>/{correct,incorrect}/<city>_<label_id>.webp`, `<label_type>/manifest.csv`
(one row per attempted label: `label_uid` = `<city>:<label_id>`, class, `class_source`, author, human votes, the
provider (`pano_source`), the store file read (`pano_path`, absolute) and its size before the resize
(`pano_native_w`/`pano_native_h`), the stored pose, `tilt_applied`, `tilt_beta`, `pose_source`, the pose in the
geometry package's sign (`pose_pitch`/`pose_roll`), `click_lat_offset_deg`, `depth_m`, `crop_half_px`, `clipped`, `crop_path`, `status`)
and `generation_run.json` (settings, the store path, and a hash of the selection), plus the shared
`deployment_priors.json` in the output root. Views are rendered on the GPU with the geometry package's torch recipe
and depth runs on the same device; the script stops if there is no CUDA device (`--allow-cpu` is for smoke tests).

**Resuming.** The manifest is written row by row, so a killed job can simply be resubmitted: labels already `ok`,
still selected and with the same class are skipped. If the selection itself changed (new votes since the first run,
a different city list, a different `EXPERTS`, or toggling `--include-ai-labels`), the job stops and says how many
rows are stale; `--force-reselect` drops them and carries on. `ok` rows without a `pano_path` (made before the pano
store) are stale and redone, and the summary says how many. Moving the store does not invalidate a resume: its path
is recorded for provenance, not compared.

**The rawLabels cache.** The job pulls `rawLabels` once into `rawlabels/` and reuses it on resubmission
(`FRESH=1 sbatch data_generation.slurm` re-pulls), so a resumed run sees the same selection. The pull first saves
the `/v3/api/cities` listing as `rawlabels/cities.json` and then fetches one `<city_id>.csv` per public deployment
in it. The five label-type processes read that file, so the city list is fixed by the pull too, and nothing calls
the API after it. A cache made before city discovery has no `cities.json`; the job stops on one rather than mix
the old 19-city cache with the new list. Re-pull with `FRESH=1`, or resume such a run with `--cities` and its old
list ([`training-data.md`](training-data.md#cities)). Even after a re-pull the selection moves little: the kept
`correct` labels are the lowest by a seeded hash of `label_uid`, so one label entering or leaving the pool changes
at most one kept label in and one out.

**Stopping rather than shrinking.** A run stops after 50 panoramas in a row missing or unusable (usually a wrong
`PANO_STORE` or city directory names that are not the city_ids), after 50 consecutive per-label errors, or at the
end if more than 20% of attempted labels ended `no_pano`/`bad_pano`/`size_mismatch` (`--max-missing-frac`). A panorama not in the
store is `no_pano`; a file that cannot be decoded, or is not 2:1, is `bad_pano`, never a stretched crop; one that is
not the whole panorama (its size doesn't fit the label's recorded one) is `size_mismatch`, and the run ends by
counting those per city. No stop is per city, so read that line: a city can lose far more than the run does. A Panoramax
label whose pose has both angles non-zero and is past 45° of tilt is `panoramax_over_tilt`, and a pitch-only Panoramax click past a pole is
`panoramax_pitch_offset_past_pole`; both are skips, decided before the panorama is read, and count toward none of
these three stops.

**The split.** The job then runs `split_data.py`, which writes `<label_type>/split.csv` (the `ok` manifest rows
plus `hard`, joined by `label_uid` from `--hard-examples`, and `split` ∈ `train`/`val`/`test`/`test_heldout`),
grouped by panorama so no panorama appears in two splits, and leaves every image where it is. A new hard-example
list only needs this step re-run. Panorama grouping alone still let the same curb ramp or obstacle, labelled from an
adjacent panorama or by another user, land on both sides: on the 19 original training cities 3.4% of CurbRamp, 8.2%
of NoCurbRamp and 2.3% of Obstacle test labels had a same-type train label within 2 m
([#27](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/27)). So the split step also merges
panorama groups whose labels are within `MERGE_RADIUS_M` metres (default 3; `MERGE_RADIUS_M=0 sbatch
data_generation.slurm` turns it off), reading label coordinates from the `rawlabels/` cache, and prints the share
of val/test labels with a train label within 2, 5 and 10 m either way. With merging on, it stops if one group holds
more than 5% (and more than 50) of a type's train/val/test rows (`--max-group-share`) or more than 1% of labels
have no coordinates, and it warns when the achieved shares drift more than 3 points from 70 / 15 / 15. The 3 m
radius assumes label coordinates are accurate to about a metre, which they are not always (a label's position is
estimated from the panorama), so read the 5 m column after a real run before calling this leak fixed. Set `HOLDOUT`
in the job file to send whole cities to `test_heldout`. Progress is in the SLURM log; the first lines report the
deployment prior and how many labels were selected per class.

### 2. Train

Several hours per label type; three run concurrently, then two.

```bash
sbatch fine_tune.slurm
```

Trains on the `train` rows of `split.csv` and selects on `val` (lr 1e-5, batch 8 × 4 accumulation, `--epochs 25`,
warm-up 10%, `--seed`, best checkpoint by macro-F1 or `--best-metric loss`, `--num-workers`; a resubmitted job
resumes from its last checkpoint). Writes `<label_type>/dinov2/checkpoint-*/`; `save_total_limit = 2` keeps the
best and the latest. The best is named in the latest checkpoint's
`trainer_state.json` under `best_model_checkpoint` and in `training_run.json`, which sits next to copies of
`split.csv` and `deployment_priors.json` in `<label_type>/dinov2/`. Training targets other than the default hard
labels (`--target soft|weighted`) write to `<label_type>/dinov2-<target>` instead
([`training-data.md`](training-data.md#training-targets)).

`--backbone <key>` (registry in [`backbones.py`](../backbones.py)) and `--learning-rate` train another backbone or
rate and require `--output-dir`; the default run is unchanged. The comparison's own chain and its overlay env are in
[`backbone-2026-11.md`](backbone-2026-11.md#how-to-run).

### 3. Evaluate and calibrate

```bash
sbatch get_stats.slurm
```

Writes, per label type:

| file | contents |
|---|---|
| `predictions.csv` | `label_uid,split,true,p_correct,p_incorrect` for every `val`, `test` and `test_heldout` row |
| `metrics.json`, `report.txt` | accuracy, balanced accuracy, AUC, per-class precision/recall/F1 and recall at 90–99% precision, for `test`, `test_heldout` and the `hard` slice (small: e.g. 15 of 132 CurbRamp test rows, so read its numbers with wide error bars) |
| `pvr.png`, `report.png` | precision–recall curve per class on the test split, and the curve with the text report |
| `per_city.md` | with `--per-city` only: the same metrics per city of `test` and `test_heldout` (cities with at least `--min-city-n` rows, default 50), also under `per_city` in `metrics.json`. With `--vote-weights` too, a second table per split for the gold slice per city: metrics where a city's gold rows reach the same minimum, and every other city listed with its gold count, 0 included (`per_city.<split>.gold`; [#41](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/41)) |

The same job then fits the map the API serves, on the val split reweighted to the deployment class prior in
`deployment_priors.json`; for one label type:

```bash
python -m calibration.calibrate --predictions CurbRamp/predictions.csv --priors deployment_priors.json \
    --label-type CurbRamp --out CurbRamp/calibration/curbramp.json
```

This writes the map (drop-in for `sidewalk-ai-api/accuracy_mappings/`; a grid from 0.5 to 1.0 at 0.0025, plus 1e-6
steps from 0.99998 to 1.0), `calibration_report.json` (ECE, coverage and precision at the 0.92 gate on the test
split) and `reliability.png`. `--hold-back incorrect
--hold-back-reason "..."` (either verdict or both; the reason is required and goes on the model card) caps that
verdict's map at 0.9199, the same hold-back `calibrate_from_production.py` applies to a class whose gate precision
is not established: thresholds above the cap serve 0.9199, so the verdict never clears the gate and never becomes a
vote. The report records the held-back verdicts, the reason and what the uncapped map would have done at the gate.
The October 2026 ship held `incorrect` back for every type
([#56](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/56),
[#57](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/57)).

## Outside SLURM, and smoke tests

To run a single label type: `python data_generation.py --label_type CurbRamp`, then `split_data.py` (label
coordinates from `<out>/rawlabels/`, or `--rawlabels DIR`, or `--merge-radius-m 0` without them),
`fine_tune_classifier.py` and `evaluate.py` with the same flag (the split's group-size guard needs a group of more
than 50 rows, so it never trips on a smoke test). For a smoke test add `--limit 20 --out /some/scratch/dir
--allow-cpu`; `--select-only` stops after selection and the priors (no GPU needed), and `--rawlabels-cache DIR`
reads saved `<city_id>.csv` exports and the `cities.json` listing instead of the API (a missing listing is fetched
once and saved there). Runs with `--limit` or `--cities` write `deployment_priors.partial.json`, never the real
`deployment_priors.json`.

### Experiments on an existing dataset: a shadow data directory

`evaluate.py`, `context_model.py predict` and the context backfill write their outputs next to the split they read
(`<data>/<Type>/predictions_<tag>.csv`, `metrics_<tag>.json`, `context/`). For an experiment on the round-3 dataset,
point them at a **shadow** on scratch instead of the round-3 directory: `python analysis/context_arms.py shadow
--src <round-3 dir> --dest <scratch>/data --types ...` symlinks the crops, copies `split.csv` (byte-identical, so the
split hash in `run_key.json` matches the baseline's), `manifest.csv`, `generation_run.json` and the baseline's
outputs, and records their sha256 in `shadow_run.json`. Nothing is written into the round-3 directory, and
`/gscratch/makelab`'s file count does not move. `analysis/context_submit.sh` refuses a `DATA` without
`shadow_run.json` ([`context-arms-2026-11.md`](context-arms-2026-11.md)).

**Never import torch or transformers on a login node.** On 2026-11-19 importing torch from the project env on a
klone login node did not finish in 7 minutes (two sessions). Login-node helpers (`shadow`, `preflight`) import
pandas only and read package versions with `importlib.metadata`; anything that needs torch goes through `sbatch`
(a 1-CPU `ckpt` job is fine for a small step). If even pandas stalls, run the helper in such a job.

## Held-out-city benchmark

The test split is drawn from the same cities the model trains on, so it says nothing about a city the model has
never seen ([#15](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/15)). The steps above support
leave-one-city-out: `split_data.py --holdout-cities` sends every row of a city (and any panorama group that touches
it) to `test_heldout`, training never reads `test_heldout`, and `evaluate.py --per-city` reports each city of
`test` and `test_heldout` separately. The round-3 retrain held three deployments out this way
([`retrain-2026-10.md`](retrain-2026-10.md)). Give each held-out city its own run root so the main `split.csv` and
checkpoints are untouched; the crops are linked, not copied, because `crop_path` is relative to `<label_type>/`:

```bash
DATA=/path/to/data            # data_generation.py's --out: <label_type>/{correct,incorrect}/, manifest.csv, rawlabels/
LT=CurbRamp
CITY=amsterdam                # a city_id from the manifest
RUN=$DATA/loco/$CITY
mkdir -p $RUN/$LT
ln -s $DATA/$LT/correct $DATA/$LT/incorrect $DATA/$LT/generation_run.json $RUN/$LT/
cp $DATA/deployment_priors.json $RUN/
python split_data.py --label_type $LT --out $RUN --manifest $DATA/$LT/manifest.csv --rawlabels $DATA/rawlabels \
    --hard-examples analysis/hard_examples_2026-10-17.csv --holdout-cities $CITY --seed 42
python fine_tune_classifier.py --label_type $LT --data-dir $RUN --seed 42
python evaluate.py --label_type $LT --data-dir $RUN --per-city
```

`$RUN/$LT/per_city.md` then has the held-out city's accuracy, AUC and per-class precision/recall in its
`test_heldout` table, next to the seen cities in `test`. The comparison row is that city's row in the main run's
`test` table (`evaluate.py --per-city` on `$DATA`), where the city was trained on. That row covers only the city's
test share (about 15% of its rows), while `test_heldout` holds all of its rows, so the two differ in sample as well
as in training. `--min-city-n` applies to both splits. These per-city jobs are not in the SLURM files; on klone,
wrap the three commands per city in a copy of `fine_tune.slurm`. For a first leave-one-city-out run
[#15](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/15) suggests one small US city, one large US
city, Amsterdam, cdmx and one international city, each its own training run. The production-side counterpart, whether the 0.92
gate holds per city for the deployed models, is [`per-city-calibration-2026-10.md`](per-city-calibration-2026-10.md)
(`python -m calibration.per_city`).

## NoSidewalk pilot

`nosidewalk_submit.sh` runs the NoSidewalk pilot of [#42](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/42)
in one command: a NoSidewalk-only rawLabels pull (unless `CACHE` points at a complete cache), then per crop arm
(depth-sized, whole-view) a data job (`data_generation.py --verdict-unit face`, `calibration/nosidewalk_prior.py`,
`split_data.py --group-col face_id --holdout-cities tucson-az,chicago-il`, override with `HOLDOUT=`), three seeds of train + evaluate + calibrate
(Agree only), and a CPU-only report job (`analysis/nosidewalk_pilot.py`). From the repo root, in the activated environment:

```bash
DATA=/gscratch/makelab/$USER/sidewalk-validator-ai/nosidewalk-2026-11 RUNS=/gscratch/scrubbed/$USER/nosidewalk \
    PANO_STORE=/path/to/Panoramas EXPERTS=... ./nosidewalk_submit.sh    # DRY_RUN=1 prints the commands only
```

Three things the first run (2026-11-05) needed that the launcher does not do for you:

- **Stage the panoramas first.** The pilot reads a staged copy of its panoramas (`PANO_STORE`, on scrubbed), not the
  makelab2 store. The staging recipe is the round-3 one and is not in the repo: list the selection's panorama paths,
  pull them from makelab2 in sequential 1000-file `rsync --files-from` batches, one ssh connection per batch, **no
  retries** (the makelab hosts ban fast reconnects; stop on any error other than rsync's 23, "some files missing"),
  then copy the store's `.pano-store` marker last. Panoramas absent from the store become `no_pano` rows in the
  manifest (3 of 832 in the first run).
- **The DINOv2 backbone must already be in the Hugging Face cache.** Compute nodes cannot reach Hugging Face's Xet
  server, so the job file sets `HF_HOME` (default `/gscratch/makelab/$USER/hf_cache`) and `HF_HUB_OFFLINE=1`.
  Download once on a login node:
  `HF_HUB_DISABLE_XET=1 HF_HOME=/gscratch/makelab/$USER/hf_cache python -c "from huggingface_hub import snapshot_download as s; s('facebook/dinov2-large')"`.
- **An `sbatch` that fails with a socket timeout may still have submitted the job.** Check `squeue -u $USER` before
  resubmitting; the first attempt queued a duplicate chain that had to be cancelled and its outputs wiped.

**Step (b), the masked expert round** (`analysis/nosidewalk_round.py`). On klone it needs a gate run that kept its
checkpoints, the phase-1 panoramas staged, and one crop-and-score job:

```bash
KEEP_BEST=1 DATA=... GATE=$DATA/gate2 RUNS=/gscratch/scrubbed/$USER/nosidewalk-runs/gate2 ./nosidewalk_gate_submit.sh
RUN=/gscratch/scrubbed/$USER/nosidewalk-2026-11/round-b        # holds labels.csv and stage_files.txt from `pool`
RUN=$RUN DEST=/gscratch/scrubbed/$USER/pano-stage/NoSidewalk sbatch --export=ALL analysis/ai_labels_stage.slurm
RUN=$RUN RUNS=/gscratch/scrubbed/$USER/nosidewalk-runs/gate2 STORE=/gscratch/scrubbed/$USER/pano-stage/NoSidewalk \
    sbatch --export=ALL --dependency=afterok:<stage and fold job ids> nosidewalk_round.slurm
```

Copy `manifest.csv`, `crops_run.json` and `predictions_fold<k>.csv` back for `nosidewalk_round.py build`.

To score a further list of labels with the same fold models (`nosidewalk_round.py neighbours`, issue #102), give it
its **own** `RUN` directory: `crops` rewrites `manifest.csv` when it resumes, and the job rescores every fold whose
prediction file is older than the manifest, so reusing a run directory overwrites prediction files that a key pins.
Submit the scoring job with `--dependency=afterok:<stage job> --kill-on-invalid-dep=yes` (the staging job is not
requeued, so a preempted one would otherwise leave the scoring job waiting forever). The staging job pulls from the
makelab2 pano store and removes the staged store's `.pano-store` marker while it runs, so no other crop job can use
that store until it ends. The gate2 fold weights and the crops of this study are kept on durable storage under
`/gscratch/makelab/$USER/nosidewalk-2026-11-keep/` (`docs/nosidewalk-2026-11.md`).

Design, bar and results: [`nosidewalk-2026-11.md`](nosidewalk-2026-11.md).

## Split leak (issue #3)

Three stages, each submitted from the repo root with `analysis/split_leak_submit.sh` (`STAGE=0|1|2`, `DATA` = round
3's data directory, `RUNS` on `/gscratch/scrubbed`, never under `DATA`). Stage 0 is one CPU job: it recomputes each
type's grouped split and stops unless it equals round 3's `split.csv` byte for byte, writes the label-level splits
for seeds 42, 43 and 44 under `$RUNS/<Type>/splits/`, audits them (`design.json`) and writes the planning figures
(`bound.md`). Stages 1 and 2 refuse until those exist; each is one GPU array (`ckpt-all`, `--requeue`, 24 h per
task, at most `MAX_PARALLEL`, default 4, at once) that trains into `$RUNS/<Type>/<arm>-s<seed>`, scores the arm's
own eval rows and deletes the weights, followed by a report job. `FRESH_G=1` at Stage 2 refuses unless Stage 1
also ran with it. Nothing is written under `DATA`. Design, rule and
the GPU-hour estimates: [`split-leak-2026-11.md`](split-leak-2026-11.md).

## Depth agreement (issue #21)

Two jobs, run from `/gscratch/scrubbed/$USER/depth-ablation-2026-11` (both refuse any other directory):
`analysis/depth_agreement_stage.slurm` (one rsync connection for the sample's `.depth.npz` artifacts, no requeue),
then `analysis/depth_agreement.slurm` (ViT-B and ViT-L depth on round 3's render plus Google's depth, one GPU,
about 1 GPU-h). The ViT-L checkpoint is `depth_anything_v2_metric_vkitti_vitl.pth` from
`depth-anything/Depth-Anything-V2-Metric-VKITTI-Large`. **Its revision is not pinned yet** (TODO(#21)), and the GPU
job refuses to start until `VITL_REV` (a 40-hex commit) and `VITL_SHA256` (verified against the file) are set: read
the commit on a login node and pin both here and in the job file. Recipe and expected outputs:
[`depth-ablation-2026-11.md`](depth-ablation-2026-11.md), "Reproduce".

## Crop-constant sweep (issue #21)

Run from a clone on scrubbed (stage 1's was `/gscratch/scrubbed/$USER/sva-crop-constant`); everything but the
training logs (the clone's `logs/`) is written under the working directory `/gscratch/scrubbed/$USER/crop-constant-2026-11`. `analysis/crop_constant_submit.sh` (`DRY_RUN=1` prints the commands) chains the
optional restage (`analysis/ai_labels_stage.slurm`, always with `DEST` inside the working directory, because its own
default is the lab's durable store), `analysis/crop_constant_recrop.slurm` for `preflight`, the `recrop` array and
`gates` (the job file refuses any other working directory and writes 8 MiB first), and one
`analysis/confident_learning.slurm` training per arm, type and seed with `RUNS=$W/runs/c<C>`. Measure the re-cut rate
with `SMOKE=1` first. With `SHARED_STORE` (decision 3) the SurfaceProblem panoramas are read in place from another
study's scrubbed store, never written, and the launch refuses a store without its marker, one that would be more than
20 days old by the end of the re-cut, or one that lacks any of them. `RAWLABELS` defaults to `$(dirname $R3)/rawlabels`:
on klone round 3's rawLabels snapshot sits beside `retrain-2026-10`, not inside it, and both it and `R3` must be
absolute. Stage 1 ran 2026-11-28 to 11-29 (`SHARED_STORE=/gscratch/scrubbed/$USER/pano-stage/context-arms`; by the
launching session's notes `RESTAGE=0` and trainings at `--nice=50`, a command line no kept record shows) and read
`no_change`; its read-out ran as a CPU job on klone (`compare`, then `report`). Run
records are kept in `/gscratch/makelab/$USER/crop-constant-2026-11-keep`. The recipe, cost, rule and result are in
[`crop-constant-2026-11.md`](crop-constant-2026-11.md).

## Round-4 recipe launch (issue #74)

From the stream's own clone of the branch (never the shared clone), with `$WORK/gold_uids.csv` copied from the Mac:

```bash
cd /gscratch/scrubbed/$USER/sva-round4-disagree
STAGE=smoke analysis/round4_submit.sh           # 1 CPU + 2 GPU jobs; then round4.py verify-smoke and STAGE=smoke-rerun
STAGE=pilot analysis/round4_submit.sh           # 1 CPU prep, 27 trainings, 2 scoring jobs, 1 CPU collect
```

The launcher's preflight (login node, each step under `timeout`) refuses a dirty or unpushed checkout, missing
inputs, a failed real 8 MiB write to scrubbed or to the keep directory, under 5 GB or 2,000 files free on
`/gscratch/makelab`, `facebook/dinov2-large` missing from `HF_HOME` (it prints the `HF_HUB_DISABLE_XET=1` download
line) and a pandas other than 2.x. Outputs: the mirror and evaluation files in
`/gscratch/scrubbed/$USER/round4-disagree-2026-11/data`, runs and the kept `best/` weights in `.../runs` (scrubbed
purges after 21 days), small artifacts in `/gscratch/makelab/$USER/round4-disagree-2026-11-keep`. Every job id is
in `round4_jobs.txt` with its full, shell-quoted command (pasting a line resubmits that one job); `MAX_GPU_JOBS`
(40) caps this stream across stages, and stage 2 or a pilot rerun needs it raised. Resume by resubmitting:
trainings resume from their last complete checkpoint, a finished run exits "already evaluated", and a gold-scoring
job that hit its 4-hour limit skips the outputs it already wrote (`collect` lists any gold predictions still
missing). Details: [`round4-2026-11.md`](round4-2026-11.md).
