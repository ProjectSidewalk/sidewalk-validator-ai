"""End-to-end test of analysis/ai_regate_old_votes.sh against a real Postgres.

Runs the way tests/test_ai_disagree_to_unsure.py does (its `pg` fixture, tables and helpers are reused), so it needs
the same throwaway database or Docker and is skipped without either.

The seed covers each way a vote can move under the maps and each thing that must stay put: an Unsure that clears its
model's gate, one that does not, an Agree that no longer clears, one that still does, either move against a human
Disagree, a Disagree verdict, a retrained model's vote, an assessment from before the old models, the gate's exact
edge, a deleted label, a human Agree beside the AI's, two assessments on one vote, a vote on the label's old type, a
leftover Disagree vote, and labelers whose quality flag flips each way or who drop under 50 judged labels.
"""
import csv
import io
import os
import uuid
from pathlib import Path

import test_ai_disagree_to_unsure as base
from test_ai_disagree_to_unsure import AI, rows, snapshot

pg = base.pg  # the module-scoped database fixture
SCRIPT = base.REPO / "analysis" / "ai_regate_old_votes.sh"

# The assessment columns the vote rule reads, and ai_vote(label, vote, verdict, model, confidence, trained, assessed):
# the AI's vote on a label with the assessment that produced it.
ASSESSMENT_COLUMNS = """
ALTER TABLE label_ai_assessment ADD COLUMN validation_confidence DOUBLE PRECISION,
    ADD COLUMN validator_model_id TEXT, ADD COLUMN validator_training_date TIMESTAMPTZ,
    ADD COLUMN timestamp TIMESTAMPTZ;
CREATE FUNCTION ai_vote(l INT, r validation_option, verdict validation_option, model TEXT, conf DOUBLE PRECISION,
                        trained TIMESTAMPTZ DEFAULT '2025-01-25', assessed TIMESTAMPTZ DEFAULT '2026-01-01',
                        t label_type DEFAULT 'CurbRamp')
RETURNS VOID LANGUAGE sql AS $$
    INSERT INTO label_validation (label_id, label_type, validation_result, user_id) VALUES (l, t, r, '{ai}');
    INSERT INTO label_ai_assessment (label_id, label_validation_id, validation_result, validation_confidence,
                                     validator_model_id, validator_training_date, timestamp)
    SELECT l, label_validation_id, verdict, conf, 'sidewalk-validator-ai-' || model, trained, assessed
    FROM label_validation WHERE label_id = l AND user_id = '{ai}' AND label_type = t $$;
"""

# Stored counts, `correct`, accuracy and high_quality are what the app holds for these votes.
CITY_A_SEED = """
INSERT INTO audit_task (user_id, street_edge_id) VALUES ('L1', 1), ('L2', 1), ('L3', 1), ('L4', 1);
INSERT INTO user_stat (user_id, meters_audited, labels_per_meter, high_quality, own_labels_validated, accuracy) VALUES
    ('L1', 100, 0.5, TRUE, 6, 4.0 / 6), ('L2', 100, 0.5, TRUE, 51, 31.0 / 51), ('L3', 100, 0.5, FALSE, 50, 0.6),
    ('L4', 100, 0.5, FALSE, 50, 0.5), ('H1', 0, NULL, TRUE, 0, NULL), ('{ai}', 0, NULL, TRUE, 0, NULL);
DO $$
DECLARE l INT;
BEGIN
    -- 1 an Unsure whose Agree verdict clears the curb ramp gate (0.855)
    l := add_label('L1', 1, 0, 0, 1, NULL); PERFORM ai_vote(l, 'Unsure', 'Agree', 'curbramp', 0.90);
    -- 2 ... and one that does not
    l := add_label('L1', 1, 0, 0, 1, NULL); PERFORM ai_vote(l, 'Unsure', 'Agree', 'curbramp', 0.80);
    -- 3 an Agree that no longer clears the missing curb ramp gate (0.999)
    l := add_label('L1', 1, 1, 0, 0, TRUE); PERFORM ai_vote(l, 'Agree', 'Agree', 'nocurbramp', 0.95);
    -- 4 ... and one that still does
    l := add_label('L1', 1, 1, 0, 0, TRUE); PERFORM ai_vote(l, 'Agree', 'Agree', 'nocurbramp', 0.9995);
    -- 5 an Agree that goes, leaving a human Disagree to decide
    l := add_label('L1', 1, 1, 1, 0, NULL);
    PERFORM vote(l, 'H1', 'Disagree'); PERFORM ai_vote(l, 'Agree', 'Agree', 'nocurbramp', 0.95);
    -- 6 an Agree that arrives and ties a human Disagree
    l := add_label('L1', 1, 0, 1, 1, FALSE);
    PERFORM vote(l, 'H1', 'Disagree'); PERFORM ai_vote(l, 'Unsure', 'Agree', 'curbramp', 0.90);
    -- 7 a Disagree verdict stays Unsure however confident
    l := add_label('L1', 1, 0, 0, 1, NULL); PERFORM ai_vote(l, 'Unsure', 'Disagree', 'curbramp', 0.99);
    -- 8 a retrained model's vote is left alone
    l := add_label('L1', 1, 1, 0, 0, TRUE); PERFORM ai_vote(l, 'Agree', 'Agree', 'curbramp', 0.60, '2026-10-20');
    -- 9 so is an assessment from before the old models' weights
    l := add_label('L1', 1, 0, 0, 1, NULL);
    PERFORM ai_vote(l, 'Unsure', 'Agree', 'curbramp', 0.99, '2025-01-25', '2025-08-14');
    -- 10, 11 the obstacle gate's edge: at it, and one step under
    l := add_label('L1', 1, 0, 0, 1, NULL); PERFORM ai_vote(l, 'Unsure', 'Agree', 'obstacle', 0.999996);
    l := add_label('L1', 1, 0, 0, 1, NULL); PERFORM ai_vote(l, 'Unsure', 'Agree', 'obstacle', 0.999995);
    -- 12 a label deleted in Explore: its vote moves too, its labeler's accuracy does not
    l := add_label('L1', 1, 0, 0, 1, NULL, TRUE, 'Explore'); PERFORM ai_vote(l, 'Unsure', 'Agree', 'curbramp', 0.90);
    -- 13 an Agree that goes while a human Agree keeps the label correct
    l := add_label('L1', 1, 2, 0, 0, TRUE);
    PERFORM vote(l, 'H1', 'Agree'); PERFORM ai_vote(l, 'Agree', 'Agree', 'nocurbramp', 0.95);
    -- 14 two assessments on one vote: the later one decides
    l := add_label('L1', 1, 0, 0, 1, NULL);
    PERFORM ai_vote(l, 'Unsure', 'Agree', 'curbramp', 0.90, '2025-01-25', '2026-02-01');
    INSERT INTO label_ai_assessment (label_id, label_validation_id, validation_result, validation_confidence,
                                     validator_model_id, validator_training_date, timestamp)
    SELECT label_id, label_validation_id, 'Agree', 0.50, 'sidewalk-validator-ai-curbramp', '2025-01-25', '2026-01-01'
    FROM label_validation WHERE label_id = l AND user_id = '{ai}';
    -- 15 a vote on the label's old type moves, and the label's counts do not
    l := add_label('L1', 1, 0, 0, 0, NULL);
    PERFORM ai_vote(l, 'Agree', 'Agree', 'nocurbramp', 0.95, '2025-01-25', '2026-01-01', 'NoCurbRamp');
    -- 16 a Disagree vote still stored as one becomes Unsure
    l := add_label('L1', 1, 0, 1, 0, FALSE); PERFORM ai_vote(l, 'Disagree', 'Disagree', 'curbramp', 0.99);

    -- L2: 31 right (one by a lone AI Agree that goes), 20 wrong: 0.608 on 51 becomes exactly 0.6 on 50, so low quality.
    FOR i IN 1..30 LOOP l := add_label('L2', 2, 1, 0, 0, TRUE); PERFORM vote(l, 'H1', 'Agree'); END LOOP;
    FOR i IN 1..20 LOOP l := add_label('L2', 2, 0, 1, 0, FALSE); PERFORM vote(l, 'H1', 'Disagree'); END LOOP;
    l := add_label('L2', 2, 1, 0, 0, TRUE); PERFORM ai_vote(l, 'Agree', 'Agree', 'nocurbramp', 0.95);
    PERFORM add_label('L2', 2, 0, 0, 0, NULL);  -- unvalidated, never seen by the AI: shown only while L2 is high quality
    -- L3: 30 right, 20 wrong: exactly 0.6 on 50 becomes 0.608 on 51 with an AI Agree that arrives, so high quality.
    FOR i IN 1..30 LOOP l := add_label('L3', 3, 1, 0, 0, TRUE); PERFORM vote(l, 'H1', 'Agree'); END LOOP;
    FOR i IN 1..20 LOOP l := add_label('L3', 3, 0, 1, 0, FALSE); PERFORM vote(l, 'H1', 'Disagree'); END LOOP;
    l := add_label('L3', 3, 0, 0, 1, NULL); PERFORM ai_vote(l, 'Unsure', 'Agree', 'curbramp', 0.90);
    PERFORM add_label('L3', 3, 0, 0, 0, NULL);
    -- L4: 25 right (one by a lone AI Agree that goes), 25 wrong: 50 judged becomes 49, which is too few to judge.
    FOR i IN 1..24 LOOP l := add_label('L4', 4, 1, 0, 0, TRUE); PERFORM vote(l, 'H1', 'Agree'); END LOOP;
    FOR i IN 1..25 LOOP l := add_label('L4', 4, 0, 1, 0, FALSE); PERFORM vote(l, 'H1', 'Disagree'); END LOOP;
    l := add_label('L4', 4, 1, 0, 0, TRUE); PERFORM ai_vote(l, 'Agree', 'Agree', 'nocurbramp', 0.95);
END $$;
"""

# City B reuses label_id 1 for an unrelated label: nothing may be keyed across cities on label_id.
CITY_B_SEED = """
INSERT INTO audit_task (user_id, street_edge_id) VALUES ('L1', 1);
INSERT INTO user_stat (user_id, meters_audited, labels_per_meter, high_quality, own_labels_validated, accuracy)
VALUES ('L1', 100, 0.5, TRUE, 1, 1.0);
SELECT ai_vote(add_label('L1', 1, 1, 0, 0, TRUE), 'Agree', 'Agree', 'surfaceproblem', 0.9999);
"""

EXPECTED_A = {
    # Unsure -> Agree: 1, 6, 10, 12, 14, L3. Agree -> Unsure: 3, 5, 13, 15, L2, L4. Disagree -> Unsure: 16.
    "votes_to_change": 13, "unsure_to_agree": 6, "agree_to_unsure": 6, "on_deleted_or_tutorial": 1,
    # Every changed vote but 15 (old type) moves its label's counts.
    "labels_recounted": 12, "null_to_true": 5, "false_to_null": 2, "true_to_null": 3, "null_to_false": 1,
    "correct_unchanged": 1, "other_transition": 0,
    # The re-gate shows 6, 16 and L3's, and hides 5 (incorrect) and L2's (unvalidated, by a low-quality labeler).
    "becomes_visible_now": 3, "becomes_visible_after_quality_flip": 0, "stays_hidden_low_quality": 0,
    "becomes_hidden": 2, "labelers_touched": 4, "accuracy_changed": 4,
    "quality_low_to_high": 2, "quality_high_to_low": 1, "no_longer_judged": 1, "newly_judged": 0,
    "stat_rows_rewritten": 4, "quality_rows_changed": 3,
    # L3's flip shows its AI label and its unvalidated one; L2's hides its AI label and its unvalidated one.
    "quality_flip_unhides_all": 2, "quality_flip_hides_all": 2,
}


def seed(pg):
    pg.sql(base.TYPES_SQL)
    for schema in ("sidewalk_login", "sidewalk_x_backup"):
        pg.sql(f"DROP SCHEMA IF EXISTS {schema} CASCADE; CREATE SCHEMA {schema};")
    columns = ASSESSMENT_COLUMNS.format(ai=AI)
    pg.sql(base.CITY_TABLES.format(s="sidewalk_testa", evo=420) + columns + CITY_A_SEED.format(ai=AI))
    pg.sql(base.CITY_TABLES.format(s="sidewalk_testb", evo=420) + columns + CITY_B_SEED.format(ai=AI))
    # A schema whose assessment table lacks the columns the vote rule reads is skipped, not guessed at.
    pg.sql(base.CITY_TABLES.format(s="sidewalk_testold", evo=420))
    return pg


def assessments(pg):
    return pg.sql("SELECT md5(string_agg((label_ai_assessment.*)::text, '|' ORDER BY label_ai_assessment_id)) "
                  "FROM sidewalk_testa.label_ai_assessment")


def psql_wrapper(pg, before_write):
    """A PSQL stand-in that runs `before_write` (shell) just before the write connection opens."""
    wrapper = Path(os.environ.get("TMPDIR", "/tmp")) / f"psql-wrap-{uuid.uuid4().hex[:6]}.sh"
    wrapper.write_text(f"#!/bin/bash\nif [[ \"$*\" == *lock_timeout* ]]; then\n{before_write}\nfi\nexec psql \"$@\"\n")
    target = pg.put(wrapper)
    wrapper.unlink()
    return f"bash {target}"


def test_dry_run_reports_and_writes_nothing(pg):
    seed(pg)
    before = {s: snapshot(pg, s) for s in ("sidewalk_testa", "sidewalk_testb")}
    out = pg.run(SCRIPT)
    assert out.returncode == 0, out.stderr
    r = rows(out.stdout)
    a = r[("dry_run", "sidewalk_testa")]
    assert {k: int(a[k]) for k in EXPECTED_A} == EXPECTED_A
    # City B's one AI Agree (surface problem at 0.9999, under the 0.999987 gate) goes, and its label is unvalidated.
    b = r[("dry_run", "sidewalk_testb")]
    assert (int(b["votes_to_change"]), int(b["agree_to_unsure"]), int(b["true_to_null"])) == (1, 1, 1)
    assert {k[1] for k in r} == {"sidewalk_testa", "sidewalk_testb", "TOTAL"}
    assert "skipping sidewalk_testold" in out.stderr
    assert {s: snapshot(pg, s) for s in before} == before


def test_apply_requires_backup_dir_and_confirmation(pg):
    seed(pg)
    before = snapshot(pg, "sidewalk_testa")
    out = pg.run(SCRIPT, "--apply")
    assert out.returncode == 1 and "--backup-dir" in out.stderr
    out = pg.run(SCRIPT, "--apply", "--backup-dir", pg.tmpdir())  # no --yes, no terminal
    assert out.returncode == 1 and "needs a terminal" in out.stderr
    assert snapshot(pg, "sidewalk_testa") == before


def test_apply_regates_and_recomputes(pg):
    seed(pg)
    backup = pg.tmpdir()
    kept = assessments(pg)
    out = pg.run(SCRIPT, "--cities", "testa,sidewalk_testb", "--apply", "--yes", "--backup-dir", backup)
    assert out.returncode == 0, out.stderr
    r = rows(out.stdout)
    assert {k: int(r[("before", "sidewalk_testa")][k]) for k in EXPECTED_A} == EXPECTED_A
    after = r[("after", "sidewalk_testa")]
    assert {k: int(after[k]) for k in EXPECTED_A if k != "labelers_touched"} == {
        k: 0 for k in EXPECTED_A if k != "labelers_touched"}
    assert "step 1: 13 AI vote row(s)" in out.stderr and "step 2: 12 label(s)" in out.stderr

    q = lambda s: pg.sql(f"SET search_path = sidewalk_testa, public; {s}")
    # Labels 1-16: the AI's vote, then the label's counts and `correct`.
    votes = q(f"SELECT validation_result FROM label_validation WHERE user_id = '{AI}' AND label_id <= 16 "
              "ORDER BY label_id").splitlines()
    assert votes == ["Agree", "Unsure", "Unsure", "Agree", "Unsure", "Agree", "Unsure", "Agree", "Unsure", "Agree",
                     "Unsure", "Agree", "Unsure", "Agree", "Unsure", "Unsure"]
    labels = q("SELECT label_id, agree_count, disagree_count, unsure_count, COALESCE(correct::text, 'null') "
               "FROM label WHERE label_id <= 16 ORDER BY 1").splitlines()
    assert labels == [
        "1|1|0|0|true", "2|0|0|1|null", "3|0|0|1|null", "4|1|0|0|true", "5|0|1|1|false", "6|1|1|0|null",
        "7|0|0|1|null", "8|1|0|0|true", "9|0|0|1|null", "10|1|0|0|true", "11|0|0|1|null", "12|1|0|0|true",
        "13|1|0|1|true", "14|1|0|0|true", "15|0|0|0|null", "16|0|0|1|null"]
    stats = q("SELECT user_id, own_labels_validated, round(accuracy::numeric, 4), high_quality FROM user_stat "
              "WHERE user_id LIKE 'L%' ORDER BY user_stat_id").splitlines()
    assert stats == ["L1|7|0.8571|t", "L2|50|0.6000|f", "L3|51|0.6078|t", "L4|49|0.4898|t"]
    assert assessments(pg) == kept

    # The backup names its city on every row and holds exactly the changed votes, with both values.
    run_dir = out.stderr.split("Backups and per-city reports: ")[1].split()[0]
    backup_a = list(csv.DictReader(io.StringIO(pg.read(f"{run_dir}/sidewalk_testa_regated_votes.csv"))))
    assert len(backup_a) == 13 and {row["schema_name"] for row in backup_a} == {"sidewalk_testa"}
    assert sorted((row["old_result"], row["new_result"]) for row in backup_a) == (
        [("Agree", "Unsure")] * 6 + [("Disagree", "Unsure")] + [("Unsure", "Agree")] * 6)
    backup_b = list(csv.DictReader(io.StringIO(pg.read(f"{run_dir}/sidewalk_testb_regated_votes.csv"))))
    assert [(row["schema_name"], row["label_id"], row["new_result"]) for row in backup_b] == [
        ("sidewalk_testb", "1", "Unsure")]
    assert pg.sql("SELECT agree_count, unsure_count, correct IS NULL FROM sidewalk_testb.label "
                  "WHERE label_id = 1") == "0|1|t"

    # A second run has nothing left to do.
    again = pg.run(SCRIPT, "--cities", "testa", "--apply", "--yes", "--backup-dir", backup)
    assert again.returncode == 0, again.stderr
    assert "nothing to re-gate in sidewalk_testa" in again.stderr


def test_apply_rolls_back_when_a_step_is_off(pg):
    """A vote that changes between the backup and the write aborts the city whole."""
    seed(pg)
    before = snapshot(pg, "sidewalk_testa")
    sneak = (f"  PGOPTIONS= psql -X -q -d {base.DB} -c \"UPDATE sidewalk_testa.label_validation "
             f"SET validation_result = 'Agree' WHERE label_id = 1 AND user_id = '{AI}'\" >/dev/null")
    env_backup = dict(pg.env)
    pg.env = {**pg.env, "PSQL": psql_wrapper(pg, sneak)}
    try:
        out = pg.run(SCRIPT, "--cities", "testa", "--apply", "--yes", "--backup-dir", pg.tmpdir())
    finally:
        pg.env = env_backup
    assert out.returncode == 1
    assert "step 1 changed 12 rows, not the 13 in the backup" in out.stderr
    # Only the sneaked change is there; the script's transaction left nothing behind.
    pg.sql(f"UPDATE sidewalk_testa.label_validation SET validation_result = 'Unsure' "
           f"WHERE label_id = 1 AND user_id = '{AI}'")
    assert snapshot(pg, "sidewalk_testa") == before


def test_apply_counts_a_vote_saved_during_the_write(pg):
    """A human vote saved the way the app saves it, still uncommitted when the write starts, ends up in the counts."""
    seed(pg)
    save_vote = (f"  PGOPTIONS= psql -X -q -d {base.DB} >/dev/null 2>&1 <<'SQL' &\n"
                 "SET search_path = sidewalk_testa, public;\n"
                 "BEGIN;\n"
                 "SELECT 1 FROM label WHERE label_id = 3 FOR UPDATE;\n"
                 "UPDATE label SET agree_count = agree_count + 1, correct = TRUE WHERE label_id = 3;\n"
                 "SELECT vote(3, 'H1', 'Agree');\n"
                 "SELECT pg_sleep(3);\n"
                 "COMMIT;\n"
                 "SQL\n"
                 "  sleep 1")
    env_backup = dict(pg.env)
    pg.env = {**pg.env, "PSQL": psql_wrapper(pg, save_vote)}
    try:
        out = pg.run(SCRIPT, "--cities", "testa", "--apply", "--yes", "--backup-dir", pg.tmpdir())
    finally:
        pg.env = env_backup
    assert out.returncode == 0, out.stderr
    # Label 3: the AI's Agree went, the human's Agree is counted.
    assert pg.sql("SELECT agree_count, disagree_count, unsure_count, correct FROM sidewalk_testa.label "
                  "WHERE label_id = 3") == "1|0|1|t"
    assert int(rows(out.stdout)[("after", "sidewalk_testa")]["labels_recounted"]) == 0
