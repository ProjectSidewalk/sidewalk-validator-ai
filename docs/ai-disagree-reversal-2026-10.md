# Reversing the AI's Disagree votes: runbook (October 2026)

[SidewalkWebpage#5793](https://github.com/ProjectSidewalk/SidewalkWebpage/issues/5793) agreed to undo the SidewalkAI
validator's Disagree votes. Where the AI was a label's only voter, or broke a tie between humans, its vote alone set
`label.correct = FALSE`. That hides the label from the map and counts against the labeler's accuracy, and humans
who voted on the same labels sided with those Disagrees only about half the time. This doc is the runbook for the
database side. The scripts are `analysis/ai_disagree_to_unsure.sh` (dry run and update) and
`analysis/ai_disagree_census.sh` (the census). The test is `tests/test_ai_disagree_to_unsure.py`.

**Status (2026-12-09): done.** New AI Disagree votes stopped on 2026-10-27 (step 1 below). On 2026-12-09 the script
converted the test instance (436 votes, 6 cities) and then production (98,313 votes, 53 cities), one city per
transaction, with no failures. Afterwards no AI Disagree vote was left in either database, and the app's own
recount, accuracy and quality SQL found nothing to change on any label the AI voted on or on its labelers. The
backups are on the database host under `~/ai-disagree/` of the person who ran it. The whole production run took
about five minutes; the largest city took 45 s end to end.

## The numbers on 2026-12-09 (production, 64 schemas; the dry run, which the apply matched)

| | |
|---|---|
| AI Disagree votes to convert (53 cities; 6,469 on deleted or tutorial labels) | 98,313 |
| labels recounted | 98,364 |
| `correct` FALSE → NULL / NULL → TRUE / unchanged | 43,058 / 15,374 / 39,932 |
| labels that become visible right away | 27,946 |
| labelers whose `high_quality` flips low → high / high → low | 53 / 3 |
| labels those flips un-hide / hide, AI-voted or not | 20,622 / 61 |
| labels still hidden because their labeler stays low quality | 7,956 |

A plain recount with no conversion would change 68 labels and 8 `user_stat` rows: counts that had already drifted,
which the script also puts right. The three high → low flips are labelers the conversion lifts from under 50
judged labels to 50 or more (a tie the AI had made becomes a correct label) while their accuracy is still not above
60%. The test instance holds 436 AI Disagree
votes. The whole production dry run takes about 17 s.

## The numbers so far (census of 2026-10-24, before any change)

From a read-only query on production, all city schemas, non-deleted, non-tutorial labels, posted
[on #5793](https://github.com/ProjectSidewalk/SidewalkWebpage/issues/5793#issuecomment-6389544178):

| | labels |
|---|---|
| AI Disagree votes (52 cities, 2025-08-13 to 2026-10-24) | 91,506 |
| of those, label hidden (`correct = FALSE`) | 67,668 |
| no human vote: the AI decided alone | 29,800 |
| humans tied: the AI broke the tie | 7,371 |
| human majority agreed with the AI, where humans voted | 56% |

The census SQL from that day was not saved. `ai_disagree_census.sh` recreates it from the posted description, and
its header comment gives each definition. It counts only an AI vote on the label's current type, and it leaves ties
out of the agreement rate. A rerun can therefore differ a little from the table even before counting new votes.
This doc will name cities only after the dry run has been run and each city has been checked as public at that time.

## Three steps, and who does each

1. **Stop new AI Disagree votes. Done on 2026-10-27, in sidewalk-ai-api.** Every `incorrect` accuracy map is capped
   at 0.9199 (sidewalk-ai-api#19), under the website's 0.92 gate (`city-params.ai-validation-min-accuracy.<city>`),
   so the website files every AI Disagree as Unsure. Production has no AI Disagree vote after 2026-10-27. If a
   later map lifts that cap, the AI casts Disagrees again and the script's `after` row shows them.
2. **Convert the AI's existing Disagree votes to Unsure** (this script, `--apply`). This keeps the record that the AI
   looked at the label, as Mikey suggested on the issue.
3. **Recompute what those votes decided**: each label's counts and `correct`, then each labeler's
   `own_labels_validated`, `accuracy` and `high_quality`. The same script does this in the same transaction as step 2.

Steps 2 and 3 need write access on makelab1 (Mikey, or Jon). The scripts run there as your own peer-auth role.

## What the script does

`ai_disagree_to_unsure.sh` handles one city schema at a time. It reads every `sidewalk_*` schema except
`sidewalk_login` and `*backup*`, the same rule as `pull_ai_assessments.sh`, unless `--cities` narrows the list. It
skips any schema before evolution 400 (`label.deleted_source`), because this port does not describe an older
release.

**The dry run (default)** writes nothing. Every connection opens with `default_transaction_read_only=on`. The guard
is restated in each connection string that sets a `search_path`, because libpq's `options=` replaces PGOPTIONS.
Each report row also carries the connection's own `transaction_read_only`, and the script refuses the row unless it
reads `on`. The dry run issues no UPDATE. It computes the new state with CTEs in which the AI's Disagree votes are
read as Unsure.

**`--apply`** does this for each city:

1. It reruns the dry run and stores that row as `before`.
2. It writes the AI's Disagree rows to the backup CSV, using a read-only connection: `schema_name,
   label_validation_id, label_id, label_type, validation_result, end_timestamp`.
3. It opens one transaction (`SET TRANSACTION READ WRITE` lifts the read-only default for that transaction alone,
   with a 10 s lock timeout). It first locks the `label` rows of the backed-up votes. The app locks a label's row
   before it saves a vote on it, so a vote being saved at that moment is counted, and a later one waits for the
   commit. It then runs four steps. Each step prints its row count to stderr and is checked against the dry run:
   1. `label_validation`: exactly the rows in the backup that are still AI Disagree become `Unsure`. The city aborts
      if the count differs from the backup's row count.
   2. Labels: the port of `LabelTable.recalculateValidationCountsWhere` on every label the AI voted on. This is what
      `recalculateValidationCounts(Some(<AI user_id>))` would do. A vote counts under `FilteredTables.isVerdictVote`:
      it is not by the label's author, it is on the label's current type, and the validator is not excluded.
      `correct` is TRUE when agrees outnumber disagrees, FALSE for the reverse, and NULL on a tie.
   3. `user_stat.own_labels_validated` and `accuracy` for those labels' labelers: the port of
      `UserStatTable.updateAccuracyWhere` over `FilteredTables.accuracyLabels`. A label counts if it is not deleted,
      or was deleted outside Explore while incorrect. It must not be a tutorial label, and neither the label's
      street nor its audit's street may be the tutorial street (`config.tutorial_street_edge_id`). As in the app, a
      user is rewritten only when the stored count differs or the accuracy differs at 3 decimals. All of that
      user's `user_stat` rows are rewritten, because `user_id` is not unique there
      ([SidewalkWebpage#4776](https://github.com/ProjectSidewalk/SidewalkWebpage/issues/4776)).
   4. `user_stat.high_quality` for the same labelers: `UserStatTable.computedHighQuality`, as evolution 347 writes
      it. `high_quality_manual` wins when set. Otherwise a labeler is high quality when
      `(meters_audited = 0 OR labels_per_meter > 0.0375) AND (accuracy > 0.6 OR own_labels_validated < 50)`.
      Excluded rows are not touched (`updateUserQualityForLabelersValidatedBy`).

   Steps 2 to 4 abort the city (ROLLBACK) if their count is off the dry run by more than 10 rows and 2%. Votes cast
   between the dry run and the write can move the counts a little. A bigger difference means the SQL is not doing
   what the dry run said.
4. After COMMIT it reruns the dry run as the `after` row. If everything went through, `ai_disagree_rows`,
   `labels_recounted`, `accuracy_changed`, the quality flips, `stat_rows_rewritten` and `quality_rows_changed` are
   all 0.

**Why the script recomputes `high_quality` itself:** the nightly `UserStatActor` (01:30, `ScheduledJobs.scala:36`)
recomputes `accuracy` for everyone, but `high_quality` only for users active in the last 36 hours
(`UserStatActor.scala:70-74`). A labeler whom the AI pushed below 60% and who has since stopped contributing would
otherwise stay low quality, and their labels would stay hidden.

**Left alone:** `label_ai_assessment` keeps the AI's raw verdict. It links to the converted vote through
`label_validation_id`, and that link is the record of the conversion. The AI never edits labels, so there are no
`label_history` or `label_edit` rows to change. No AI Agree votes are added and nothing is re-gated under the new
calibration maps. Those can come later as a separate pass.

### Report columns (one row per city and phase, plus a TOTAL row per phase)

| column | meaning |
|---|---|
| `phase` | `dry_run` (default mode), or `before` / `after` (`--apply`) |
| `schema` | city schema; `label_id` is a per-city serial, so every row carries it |
| `ai_disagree_rows` | AI Disagree vote rows to convert |
| `on_deleted_or_tutorial` | of those, rows on deleted or tutorial labels (converted too, so "the AI says Disagree nowhere" holds everywhere) |
| `labels_recounted` | labels whose `(agree, disagree, unsure, correct)` changes |
| `false_to_null` | `correct` FALSE → NULL: the AI alone, or the AI breaking a tie |
| `null_to_true` | NULL → TRUE: humans ahead by one, and the AI had tied it |
| `correct_unchanged` | counts change but `correct` stays (e.g. the humans also voted it down) |
| `other_transition` | any other change of `correct`. Removing one Disagree cannot cause one, so non-zero means the stored counts were already out of date. The recount fixes them, and the script warns |
| `becomes_visible_now` | non-deleted, non-tutorial labels hidden before and shown after under the visibility rule below, with today's `high_quality` |
| `becomes_visible_after_quality_flip` | shown only once step 4 makes the labeler high quality |
| `stays_hidden_low_quality` | no longer incorrect, but still hidden because the labeler stays low quality |
| `becomes_hidden` | shown before, hidden after (expected 0) |
| `labelers_touched` | labelers of labels the AI voted on |
| `accuracy_changed` | of those, users whose `own_labels_validated` or `accuracy` step 3 rewrites |
| `quality_low_to_high`, `quality_high_to_low` | `high_quality` flips in step 4. high→low should be 0. Either can include a flag that was already stale for another reason, which step 4 corrects as the app would |
| `no_longer_judged` | `own_labels_validated` drops below 50, so accuracy stops counting against the labeler |
| `stat_rows_rewritten`, `quality_rows_changed` | `user_stat` rows steps 3 and 4 write (the figures `--apply` checks itself against) |
| `quality_flip_unhides_all` | **every** non-deleted, non-tutorial label of the labelers in `quality_low_to_high` that is hidden before (old counts, old `high_quality`) and shown after (new counts, new `high_quality`), including labels the AI never voted on. A labeler's flip un-hides all of their labels that are not incorrect, so this, not `becomes_visible_after_quality_flip`, is the number of labels that come back through step 4. It overlaps `becomes_visible_after_quality_flip` (which is the AI-voted subset of it) and can include labels counted in `becomes_visible_now` |
| `quality_flip_hides_all` | the mirror for `quality_high_to_low`: every such label shown before and hidden after. It overlaps `becomes_hidden` |

The script checks two invariants on every row and warns if either fails. First, `false_to_null + null_to_true +
correct_unchanged + other_transition = labels_recounted`. Second, `ai_disagree_rows ≥ labels_recounted`. The
second can fail only when stored counts were already off their votes. `--apply` refuses a city that fails the
first.

### Which labels the map and Gallery show

The visibility columns use the Gallery's server-side rule (`LabelTable.getGalleryLabelsQuery`):
`(labeler high_quality OR correct = TRUE) AND correct IS DISTINCT FROM FALSE AND (disagree_count < 3 OR
disagree_count < 2 * agree_count)`. The pages' default filters add the following on top of that rule:

- **LabelMap**: the default validation filter shows correct, unsure and unvalidated labels, and hides incorrect
  ones (`psMapUtilities.js`, `filterSidebar.scala.html`). Its high-quality filter is on by default
  (`MapSidebarFilter`), and it hides a low-quality labeler's labels even when they are validated correct. So on the
  map, `becomes_visible_now` is about right, and a label in `becomes_visible_after_quality_flip` appears only after
  step 4.
- **Gallery**: since SidewalkWebpage#5992 (v11.21.0) the default shows unsure labels too, so a label whose AI vote
  becomes Unsure (`correct` NULL with one vote) appears there like an unvalidated one.
- The public API applies neither page filter.

## Commands

All of these run on makelab1 from a checkout of this repo (or a copy of the one file). Output goes outside the repo,
because it names private cities.

```bash
# 0. Which database on the test instance holds the copy? (Expected: sidewalk_test; check before relying on it.)
psql -X -p 6432 -l

# 1. Rehearse on the test instance: dry run, then apply, then dry run again (expect zeros).
analysis/ai_disagree_to_unsure.sh -t > ~/ai-disagree/test_dry_run.csv
analysis/ai_disagree_to_unsure.sh -t --apply --backup-dir ~/ai-disagree/test > ~/ai-disagree/test_apply.csv
analysis/ai_disagree_to_unsure.sh -t > ~/ai-disagree/test_after.csv
#    If the copy is in another database there: DB_NAME=<name> DB_PORT=6432 analysis/ai_disagree_to_unsure.sh ...

# 2. Dry run on production (read-only; safe at any time).
analysis/ai_disagree_to_unsure.sh > ~/ai-disagree/prod_dry_run.csv
analysis/ai_disagree_census.sh > ~/ai-disagree/prod_census.csv

# 3. Apply off-peak. It asks you to type the database name first. Try one city first, e.g. --cities seattle.
analysis/ai_disagree_to_unsure.sh --apply --backup-dir ~/ai-disagree/prod > ~/ai-disagree/prod_apply.csv
```

**There is no single quiet hour across the cities.** The nightly AI validation job (`ScheduledJobs.GetAiValidations`,
00:30) and the user-stats job (`UserStats`, 01:30) are both shifted by each city's `config.offset_hours`
(`GetAiValidationsActor.scala:34-45`), so they run at a different time in each schema. Neither can cast a Disagree
any more, but both write to the tables the script locks, so a city converted during its own job hour can wait on a
lock or make the job wait. Applying in `--cities` batches that avoid each batch's job hours keeps them apart.

`--apply` creates `<backup-dir>/run-<UTC time>/` and never overwrites an earlier run. For each city it writes
`<schema>_ai_disagree_votes.csv` and `<schema>_report.csv` (the before and after rows). Each city's transaction locks
the labels and `user_stat` rows it updates until it commits. In the rehearsal on real tables that was about 4 s for
a city with 13,000 votes to convert; a vote on one of those labels waits that long. Run it off-peak. A city that
fails rolls back whole. The script then goes on to the next city and exits 1 at the end, naming the cities that failed.

### Checks afterwards

- Rerun the dry run. Every city's `ai_disagree_rows` and `labels_recounted` should be 0. A non-zero
  `ai_disagree_rows` means the AI voted Disagree after the backup was taken: the cap in step 1 is gone. A non-zero
  `labels_recounted` alone is a label whose counts are off its votes. A rerun skips a city with nothing left to
  convert, so fix that with the recount in the next point.
- In each city's admin API, `POST /adminapi/recalculateValidationCounts` recounts every label in that city. It
  should return `{"labels_updated": 0}`, or only labels the AI never voted on whose counts had drifted.
- `POST /adminapi/updateUserStats` (with no `hoursCutoff`, it covers every user since the beginning) recomputes
  accuracy and `high_quality` for everyone. It also recomputes audited distance and labels-per-meter, so its
  "updated for N users" can be non-zero for reasons unrelated to this change. Compare it with a run of the same
  call before the apply if you want a clean signal.

### Undoing it

The backup CSV holds every vote row that was converted. To put them back for one city, load the CSV and reverse
step 1, then recount with the endpoints above:

```sql
-- psql on the city schema, READ WRITE; the CSV is the run's <schema>_ai_disagree_votes.csv
CREATE TEMP TABLE b (schema_name TEXT, label_validation_id INT, label_id INT, label_type TEXT,
                     validation_result TEXT, end_timestamp TEXT);
\copy b FROM '<csv>' WITH (FORMAT csv, HEADER true)
UPDATE label_validation SET validation_result = 'Disagree'
FROM b WHERE label_validation.label_validation_id = b.label_validation_id
  AND b.schema_name = current_schema() AND label_validation.validation_result = 'Unsure';
```

Then `POST /adminapi/recalculateValidationCounts` and `POST /adminapi/updateUserStats` restore the counts, accuracy
and quality flags.

### What follows on its own

- **Clusters and the API.** The nightly clustering job re-clusters every region whose set of eligible labels
  changed (`ClusteringSessionTable.getRegionsToCluster`), so the returned labels reach the clusters and the API
  the night after a city is converted. Expect that night's job to redo many regions.
- **The validation queue.** A label whose only vote is now an AI Unsure is served like an unvoted one
  (SidewalkWebpage#5833), ahead of labels the AI agreed with.
- **The reliability score.** The AI's Disagree votes no longer exist to grade anyone, which is what
  SidewalkWebpage#5974 waits for.

## Second half: re-gating the old models' other votes

`analysis/ai_regate_old_votes.sh` finishes what #5793 proposed. It gives every vote the old models cast the vote the
production-calibrated maps give its stored verdict and confidence, then recomputes labels and labelers exactly as
above. It is `ai_disagree_to_unsure.sh` with the vote rule swapped; the recount, the lock, the checks, the backup and
the report work the same way. **Status (2026-12-09): done.** It re-gated the test instance (357 votes, 8 cities)
and then production (135,482 votes, 53 cities), one city per transaction, with no failures, and production's
figures matched the dry run below exactly. Afterwards the dry run found nothing left to change, every one of the
1,020,049 old-model votes sat on its map's side of the gate, and the app's own recount, accuracy and quality SQL
found nothing to change on any label the AI voted on or on its labelers. The backups are on the database host under
`~/ai-regate/` of the person who ran it.

**Which maps.** The five `accuracy_mappings/*.json` at sidewalk-ai-api `745e0c5` (PR #16), which
`calibration/calibrate_from_production.py` fitted on 14 months of the old models' production outcomes
([calibration-2026-10.md](calibration-2026-10.md)). They were merged on 2026-10-18 but never served: production went
from API 1.0.4 straight to the retrained models (1.2.0) on 2026-10-27, so every old-model vote was cast under the
2025 maps. A vote is Agree when the verdict is Agree and its confidence reaches the lowest point where the model's
`correct` map serves 0.92 or more, and Unsure otherwise:

| model | Crosswalk | CurbRamp | NoCurbRamp | Obstacle | SurfaceProblem |
|---|---|---|---|---|---|
| Agree from confidence | 0.8825 | 0.855 | 0.999 | 0.999996 | 0.999987 |

No `incorrect` map reaches 0.92, so a Disagree verdict is Unsure, which is what the first half did.

**Which votes.** The AI's votes linked from a `label_ai_assessment` row made from 2025-08-16 on by a model whose
`validator_training_date` is before 2026-10 (the stored date is 2025-01-25 or 2025-08-15 for the old weights and
2026-10-20 for the retrained ones). The retrained models' votes and the 163 assessments from before 2025-08-16 are
left alone, and so is `label_ai_assessment` itself.

**The numbers on 2026-12-09 (production, 64 schemas; the dry run, which the apply matched).**

| | |
|---|---|
| votes that change (53 cities) | 135,482 |
| Unsure → Agree (Crosswalk, CurbRamp, Obstacle) | 47,512 |
| Agree → Unsure (NoCurbRamp, SurfaceProblem) | 87,970 |
| labels that become correct (NULL → TRUE) | 21,161 |
| labels that lose `correct` (TRUE → NULL) | 34,392 |
| labels that become incorrect (NULL → FALSE: the AI's Agree had tied a human Disagree) | 3,858 |
| labels that stop being incorrect (FALSE → NULL) | 959 |
| labels that become visible / hidden | 6,240 / 7,458 |
| labelers whose `high_quality` flips low → high / high → low | 4 / 4 |
| labels those flips un-hide / hide | 408 / 981 |

**Report columns that differ from the first script's.** `votes_to_change`, `unsure_to_agree` and `agree_to_unsure`
replace `ai_disagree_rows`; `true_to_null` and `null_to_false` join the other `correct` transitions, and
`other_transition` is only a label going straight between correct and incorrect; `newly_judged` mirrors
`no_longer_judged`. The backup is `<schema>_regated_votes.csv`: `schema_name, label_validation_id, label_id,
label_type, old_result, new_result, end_timestamp, validator_model_id, validation_confidence`.

**Commands.** As in "Commands" above with the other script name, test instance first (this is what was run):

```bash
analysis/ai_regate_old_votes.sh -t --apply --backup-dir ~/ai-regate/test > ~/ai-regate/test_apply.csv
analysis/ai_regate_old_votes.sh --cities <one city> --apply --backup-dir ~/ai-regate/prod > ~/ai-regate/prod_one.csv
```

**Undoing it** for one city, then the two admin endpoints as above:

```sql
CREATE TEMP TABLE b (schema_name TEXT, label_validation_id INT, label_id INT, label_type TEXT, old_result TEXT,
                     new_result TEXT, end_timestamp TEXT, validator_model_id TEXT, validation_confidence TEXT);
\copy b FROM '<csv>' WITH (FORMAT csv, HEADER true)
UPDATE label_validation SET validation_result = b.old_result::validation_option
FROM b WHERE label_validation.label_validation_id = b.label_validation_id
  AND b.schema_name = current_schema() AND label_validation.validation_result::TEXT = b.new_result;
```

**How it was checked.** `tests/test_ai_regate_old_votes.py` covers each way a vote can move and each vote that must
stay. In the rehearsal on two large cities' real tables (Postgres 18), every one of the 260,377 old-model votes
ended up equal to the vote the five map files give through the API's own lookup, computed separately in Python;
only the backed-up votes moved; and the app's own recount, accuracy and quality SQL found nothing left to change.

## Where the port differs from the Scala, and why

- **The scope is every label the AI voted on.** That is `recalculateValidationCounts(Some(<AI user_id>))`, not just
  the labels with an AI Disagree. Labels with only an AI Agree are recounted too. They change only if their stored
  counts had already drifted, and those changes show up in `other_transition` or `correct_unchanged`.
- **Step 1 converts the rows in the backup, not "every AI Disagree now".** A Disagree cast between the backup and the
  write is left as it is and shows up in the `after` row, so the backup always matches exactly what changed.
- **The four app operations run in one transaction per city.** The app runs them as separate actions. Here one
  failure rolls back the vote change and the recount together.
- **Step 4 applies `computedHighQuality` to every non-excluded `user_stat` row of the labelers**, as
  `updateUserQualityForLabelersValidatedBy` does, so a `high_quality` that was already stale for another reason is
  corrected too. `labels_per_meter` and `meters_audited` are read as stored. They are not recomputed, because the
  conversion does not change them.
- **The dry run adds a column the plan did not list**, `correct_unchanged`. Labels whose counts change while
  `correct` does not need their own column for the transition counts to add up to `labels_recounted`. The plan's
  "`other` should be ~0" holds for the remaining column, `other_transition`.

## How this was tested

`tests/test_ai_disagree_to_unsure.py` starts a `postgres:16` container, or uses a local database named in
`AI_DISAGREE_TEST_DB`, and builds the tables the scripts read, with the column types from the evolutions. It seeds
two cities that reuse the same `label_id`s, plus one city at evolution 399 and the schemas the loop must skip. The
seed covers a lone AI Disagree, a tie the AI broke, humans ahead by one, a label humans also voted down, labels
deleted in Explore and from the LabelMap, a tutorial label, an excluded validator, an AI vote on a label's old type,
labelers at exactly 50 validations and exactly 0.6 accuracy, a manually low-quality labeler and a duplicated
`user_stat` row. The test checks:

- every dry-run column against hand-computed values;
- that the dry run leaves the data byte-identical;
- that `--apply` refuses without `--backup-dir` and without confirmation;
- the label counts and `user_stat` values after `--apply`;
- the backup files, and a zero `after` row;
- that a second apply finds nothing to do;
- that a step count that disagrees with the backup rolls the city back whole;
- the census's counts.

- that a vote being saved while the write runs ends up in the label's counts.

**Rehearsal on real tables (2026-12-09).** `label`, `label_validation`, `user_stat`, `audit_task`, `config` and
`play_evolutions` of two large cities were copied, with their indexes, from a development dump into a throwaway
Postgres 18. After `--apply`: only the backed-up votes changed, and only their `validation_result`; only AI-voted
labels changed, and only their four count columns; only `own_labels_validated`, `accuracy` and `high_quality`
changed in `user_stat`. The app's own recount, accuracy and quality SQL (pasted from SidewalkWebpage at
`709329378`) then found nothing left to change on those labels and labelers. The undo SQL put every vote back.
None of the three tables has a trigger. The functions the port copies are unchanged between `7215f10e0` and
`709329378`.
