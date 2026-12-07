"""Tests for analysis/vlm_gemini.py (issue #63, the Gemini leg). CPU only, no network: ``post`` is a stub, and the
google-genai SDK is never imported except by the one adapter test that skips without it."""
import datetime
import doctest
import json
import os
import shutil
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis import vlm_baseline as vb
from analysis import vlm_gemini as vg

LISTED, UNLISTED = "pub-a", "other-z"     # synthetic deployment ids


def test_doctests():
    res = doctest.testmod(vg)
    assert res.failed == 0 and res.attempted > 0


# ---- the score ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer,conf,p", [("no", 80, 0.8), ("yes", 80, 0.2), ("no", 0, 0.0), ("yes", 0, 1.0),
                                           ("no", 100, 1.0), ("yes", 100, 0.0), ("YES", 50, 0.5)])
def test_score_mapping(answer, conf, p):
    s = vg.score_response({"text": json.dumps({"answer": answer, "confidence": conf}), "finish_reason": "STOP"})
    assert s["p_incorrect"] == pytest.approx(p) and s["p_correct"] == pytest.approx(1 - p)
    assert s["unscored_reason"] == "" and s["score_source"] == "self_reported"
    assert all(s[c] is None for c in vg.LOGPROB_COLUMNS)


@pytest.mark.parametrize("text,reason", [
    (None, "empty answer"), ("  ", "empty answer"), ("No.", "not JSON"), ("[1]", "not a JSON object"),
    ('{"answer": "maybe", "confidence": 50}', "answer not yes/no"), ('{"confidence": 50}', "answer not yes/no"),
    ('{"answer": "yes"}', "confidence not a number"),
    ('{"answer": "yes", "confidence": "80"}', "confidence not a number"),
    ('{"answer": "yes", "confidence": true}', "confidence not a number"),
    ('{"answer": "no", "confidence": 100.5}', "confidence outside 0-100"),
    ('{"answer": "no", "confidence": -1}', "confidence outside 0-100"),
    ('{"answer": "yes", "confidence": ' + "9" * 400 + "}", "confidence not a number"),   # overflows a float
    ('{"answer": "yes", "confidence": 1e400}', "confidence not a number")])
def test_malformed_reply_is_unscored_never_half(text, reason):
    s = vg.score_response({"text": text, "finish_reason": "STOP"})
    assert s["p_incorrect"] is None and s["p_correct"] is None and s["unscored_reason"] == reason


def test_unscored_reason_names_an_abnormal_finish():
    s = vg.score_response({"text": '{"answer": "ye', "finish_reason": "MAX_TOKENS"})
    assert s["unscored_reason"] == "not JSON (finish_reason MAX_TOKENS)" and s["finish_reason"] == "MAX_TOKENS"


# ---- the request --------------------------------------------------------------------------------------------------

def test_request_is_build_prompt_unchanged_plus_the_fixed_sentence():
    for t in vb.LABEL_TYPES:
        for v in vb.VARIANTS:
            r = vg.build_request("gemini-x", t, "/c/q.webp", v, thinking_level="minimal")
            (turn,) = r["contents"]
            assert turn["role"] == "user" and turn["parts"][0] == {"image": "/c/q.webp"}   # image first
            assert turn["parts"][1]["text"] == vb.build_prompt(t, v) + " " + vg.JSON_SENTENCE
    c = r["config"]
    assert c["temperature"] == 0.0 and c["response_mime_type"] == "application/json"
    assert c["response_schema"] == vg.RESPONSE_SCHEMA and c["thinking_level"] == "minimal"
    assert vg.RESPONSE_SCHEMA["properties"]["answer"]["enum"] == ["yes", "no"]


def test_retryable_errors():
    class ApiError(Exception):
        def __init__(self, code):
            super().__init__(f"HTTP {code}")
            self.code = code
    assert all(vg.is_retryable(ApiError(c)) for c in (408, 429, 500, 503))
    assert not any(vg.is_retryable(e) for e in (ApiError(400), ApiError(403), FileNotFoundError("x"), ValueError()))


def test_cost_and_cities_file(tmp_path):
    assert vg.estimate_cost_usd("gemini-3.8-flash", 2_000_000, 0, 0) == pytest.approx(1.5)
    assert vg.estimate_cost_usd("gemini-unknown", 10, 10, 10) is None
    (tmp_path / "a.json").write_text(json.dumps(["b", "a"]))
    (tmp_path / "b.txt").write_text("# public\na\n\nb\n")
    (tmp_path / "c.json").write_text(json.dumps({"cities": [{"city_id": "a", "visibility": "public"},
                                                            {"city_id": "b", "visibility": "public"},
                                                            {"city_id": "z", "visibility": "private"}]}))
    got = [vg.load_cities_file(str(tmp_path / f)) for f in ("a.json", "b.txt", "c.json")]
    assert got[0] == got[1] == got[2] and got[0][0] == ["a", "b"]


# ---- end to end against a stub ``post`` ---------------------------------------------------------------------------

def _data_root(tmp_path, abs_prefix=None):
    """Two types x two deployments x {train, test, test_heldout} x two classes x 6 rows. Row j of a (city, class)
    has panorama ``<city>-<class>-<j>`` in every split, so each query shares a panorama with one train row."""
    root = tmp_path / "round3"
    rows = []
    for t in ("CurbRamp", "Obstacle"):
        for city in (LISTED, UNLISTED):
            for split in ("train", "test", "test_heldout"):
                for cls in ("correct", "incorrect"):
                    for j in range(6):
                        crop = f"{cls}/{city}_{split}_{j}.webp"
                        (root / t / cls).mkdir(parents=True, exist_ok=True)
                        (root / t / crop).write_bytes(b"RIFF0000WEBP")
                        rows.append({"label_uid": f"{city}:{t}-{split}-{cls}-{j}", "city": city, "label_type": t,
                                     "label_class": cls, "split": split, "pano_id": f"{city}-{cls}-{j}",
                                     "crop_path": f"{abs_prefix}/{t}/{crop}" if abs_prefix else crop, "status": "ok"})
    df = pd.DataFrame(rows)
    for t, g in df.groupby("label_type"):
        g.to_csv(root / t / "split.csv", index=False)
    return root, df


class _Stub:
    """Answers "no" at 80 for Obstacle and "yes" at 70 for CurbRamp; ``bad`` query images get a non-JSON reply."""

    def __init__(self, bad=(), fail=None):
        self.requests, self.bad, self.fail = [], set(bad), fail

    def __call__(self, request):
        self.requests.append(request)
        if self.fail:
            self.fail(request)
        q = request["contents"][-1]
        if os.path.basename(q["parts"][0]["image"]) in self.bad:
            return {"text": "Yes.", "finish_reason": "STOP", "usage": {"prompt": 300, "output": 2}}
        no = "obstacle" in q["parts"][-1]["text"]
        return {"text": json.dumps({"answer": "no" if no else "yes", "confidence": 80 if no else 70}),
                "finish_reason": "STOP", "model_version": "gemini-x-001",
                "usage": {"prompt": 300, "output": 10, "thinking": 5, "cached": 0, "total": 315}}


def _ledger_by_type(path):
    """Ledger rows summed per label type, in first-appearance order (the ledger is written per chunk since #47)."""
    out = {}
    for line in open(path):
        r = json.loads(line)
        a = out.setdefault(r["label_type"], {"model_versions": set(), "est_cost_usd": 0.0})
        for k in ("n_calls", "n_attempts", "n_scored", "n_unscored", "n_failed", "n_timeouts", "input_tokens",
                  "output_tokens", "thinking_tokens"):
            a[k] = a.get(k, 0) + r[k]
        a["est_cost_usd"] += r["est_cost_usd"] or 0.0
        a["model_versions"] |= set(r["model_versions"])
        a["leg"] = r["leg"]
    for a in out.values():
        a["model_versions"] = sorted(a["model_versions"])
    return out


def _args(root, tmp_path, **kw):
    cities = tmp_path / "cities.txt"
    cities.write_text(LISTED + "\n")
    a = {"model": "gemini-3.8-flash", "data-root": root, "out-dir": tmp_path / "scores", "cities-file": cities,
         "usage-log": tmp_path / "usage.jsonl", "label-types": "CurbRamp,Obstacle", "concurrency": 2, **kw}
    return ["score"] + [x for k, v in a.items() for x in (f"--{k}", str(v))]


def test_scores_listed_deployments_only_and_resumes(tmp_path):
    root, split = _data_root(tmp_path)
    stub = _Stub(bad={f"{LISTED}_test_0.webp"})
    vg.main(_args(root, tmp_path), post=stub)
    leg = tmp_path / "scores" / "gemini-3.8-flash"
    cr = pd.read_csv(leg / "CurbRamp.csv")
    assert list(cr.columns) == vg.SCORE_COLUMNS
    want = split[(split.label_type == "CurbRamp") & (split.city == LISTED) & split.split.isin(vb.HELDOUT_SPLITS)]
    assert sorted(cr.label_uid) == sorted(want.label_uid) and cr.label_uid.str.startswith(LISTED + ":").all()
    assert not any(UNLISTED in json.dumps(r) for r in stub.requests)          # nothing of the other deployment sent
    assert cr[list(vg.LOGPROB_COLUMNS)].isna().all().all() and set(cr.score_source) == {"self_reported"}
    bad = cr[cr.label_uid.str.contains(r"-test-(?:in)?correct-0$")]
    assert len(bad) == 2 and bad.p_incorrect.isna().all() and (bad.unscored_reason == "not JSON").all()
    good = cr.drop(bad.index)
    assert good.p_incorrect.round(6).eq(0.3).all() and good.unscored_reason.isna().all()
    meta = json.load(open(leg / "CurbRamp.meta.json"))
    assert meta["backend"] == vg.BACKEND and meta["model"] == "gemini-3.8-flash" and meta["temperature"] == 0.0
    assert meta["json_sentence"] == vg.JSON_SENTENCE and meta["response_schema"] == vg.RESPONSE_SCHEMA
    assert meta["thinking_level"] == "low" and meta["score_source"] == "self_reported"     # the default (#105 review)
    assert {r["config"]["thinking_level"] for r in stub.requests} == {"low"}
    assert meta["prompt"] == vb.build_prompt("CurbRamp") and meta["n_cities"] == 1
    assert meta["n_crops_listed"] == 24 and meta["n_crops_heldout"] == 48 and len(meta["cities_sha256"]) == 64
    assert meta["finish_reasons"] == {"STOP": 24} and meta["n_unscored"] == 2 and meta["runs"][0]["n_failed"] == 0
    assert UNLISTED not in json.dumps(meta) and "label_uid" not in json.dumps(meta)
    usage = _ledger_by_type(tmp_path / "usage.jsonl")
    assert list(usage) == ["CurbRamp", "Obstacle"]
    u = usage["Obstacle"]
    # 22 scored replies (300 in, 10 out, 5 thinking) and 2 unscored ones (300 in, 2 out), Obstacle as CurbRamp
    assert (u["n_calls"], u["n_scored"], u["n_unscored"], u["n_failed"]) == (24, 22, 2, 0)
    assert (u["input_tokens"], u["output_tokens"], u["thinking_tokens"]) == (24 * 300, 22 * 10 + 2 * 2, 22 * 5)
    assert u["est_cost_usd"] == pytest.approx((24 * 300 * 0.75 + (22 * 15 + 2 * 2) * 3.75) / 1e6)
    assert u["model_versions"] == ["gemini-x-001"] and u["leg"] == "gemini-3.8-flash"
    # resume: nothing left, nothing sent, no ledger line
    n, n_lines = len(stub.requests), len(open(tmp_path / "usage.jsonl").readlines())
    vg.main(_args(root, tmp_path), post=stub)
    assert len(stub.requests) == n and len(open(tmp_path / "usage.jsonl").readlines()) == n_lines
    # a partial CSV is completed without duplicates
    pd.read_csv(leg / "Obstacle.csv").head(5).to_csv(leg / "Obstacle.csv", index=False)
    vg.main(_args(root, tmp_path), post=stub)
    ob = pd.read_csv(leg / "Obstacle.csv")
    assert len(stub.requests) == n + 19 and len(ob) == 24 and ob.label_uid.is_unique
    # other settings into the same leg are refused
    with pytest.raises(SystemExit, match="thinking_level"):
        vg.main(_args(root, tmp_path, **{"thinking-level": "high"}), post=stub)


def test_limit_takes_half_per_class_per_type(tmp_path):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    vg.main(_args(root, tmp_path, limit=4), post=stub)
    for t in ("CurbRamp", "Obstacle"):
        d = pd.read_csv(tmp_path / "scores" / "gemini-3.8-flash" / f"{t}.csv")
        cls = d.label_uid.str.extract(r"-(correct|incorrect)-")[0]
        assert cls.value_counts().to_dict() == {"correct": 2, "incorrect": 2}
    assert len(stub.requests) == 8


def test_fewshot_examples_are_listed_off_pano_and_match_the_open_weight_rule(tmp_path):
    root, split = _data_root(tmp_path)
    stub = _Stub()
    vg.main(_args(root, tmp_path, fewshot=4, **{"label-types": "CurbRamp"}), post=stub)
    img = {os.path.join(str(root), "CurbRamp", r.crop_path): r
           for r in split[split.label_type == "CurbRamp"].itertuples()}
    q = vb.build_prompt("CurbRamp")
    train = vg.with_city(vb.load_split_rows(str(root), "CurbRamp", ("train",)))
    pools = vg.listed_pools(train, [LISTED])
    for r in stub.requests:
        *ex, query = r["contents"]
        qrow = img[query["parts"][0]["image"]]
        users, answers = ex[0::2], ex[1::2]
        rows = [img[u["parts"][0]["image"]] for u in users]
        assert len(rows) == 4 and all(x.city == LISTED and x.split == "train" for x in rows)
        assert qrow.pano_id not in {x.pano_id for x in rows}
        assert all(u["parts"][1]["text"] == q for u in users)                  # examples: question unchanged
        assert [a["parts"][0]["text"] for a in answers] == [vb.answer_word(x.label_class) for x in rows]
        assert query["parts"][1]["text"] == q + " " + vg.JSON_SENTENCE
        assert [x.label_uid for x in rows] == vb.fewshot_examples(pools, qrow.pano_id, 4).label_uid.tolist()
    meta = json.load(open(tmp_path / "scores" / "gemini-3.8-flash-fewshot4" / "CurbRamp.meta.json"))
    assert meta["fewshot"] == 4 and meta["fewshot_seed"] == vb.FEWSHOT_SEED
    assert isinstance(meta["fewshot_matches_open_weight_arm"], bool)
    assert all(u.startswith(LISTED + ":") for u in meta["fewshot_examples"])


def test_refuses_a_git_checkout_for_outputs_and_ledger(tmp_path):
    root, _ = _data_root(tmp_path)
    inside = os.path.join(vg.REPO_DIR, "scores-should-not-exist")
    stub = _Stub()
    try:
        with pytest.raises(SystemExit, match="--out-dir"):
            vg.main(_args(root, tmp_path, **{"out-dir": inside}), post=stub)
        with pytest.raises(SystemExit, match="--usage-log"):
            vg.main(_args(root, tmp_path, **{"usage-log": os.path.join(inside, "usage.jsonl")}), post=stub)
        assert not os.path.exists(inside) and not stub.requests
    finally:   # a regressed guard must not leave the directory behind and fail every later run
        shutil.rmtree(inside, ignore_errors=True)
    vg.main(_args(root, tmp_path, **{"usage-log": "none", "limit": 2}), post=stub)
    assert stub.requests and not (tmp_path / "usage.jsonl").exists()


def test_retries_then_records_failures_for_the_next_run(tmp_path, monkeypatch):
    monkeypatch.setattr(vg, "backoff_s", lambda attempt: 0.0)

    class ApiError(Exception):
        def __init__(self, code):
            super().__init__(f"HTTP {code}")
            self.code = code
    root, _ = _data_root(tmp_path)
    calls = {}

    def flaky(req):     # each crop: 429 twice, then fine; one crop always 503
        key = req["contents"][-1]["parts"][0]["image"]
        calls[key] = calls.get(key, 0) + 1
        if key.endswith(f"{LISTED}_test_1.webp") or calls[key] <= 2:
            raise ApiError(503 if key.endswith("_test_1.webp") else 429)
    stub = _Stub(fail=flaky)
    with pytest.raises(SystemExit) as e:          # crops left unscored after retries: a non-zero exit (#47)
        vg.main(_args(root, tmp_path, retries=2, limit=0, **{"label-types": "CurbRamp"}), post=stub)
    assert e.value.code == vg.EXIT_UNSCORED_LEFT
    cr = pd.read_csv(tmp_path / "scores" / "gemini-3.8-flash" / "CurbRamp.csv")
    assert len(cr) == 22 and not cr.label_uid.str.contains(r"-test-(?:in)?correct-1$").any()
    u = _ledger_by_type(tmp_path / "usage.jsonl")["CurbRamp"]
    assert u["n_failed"] == 2 and u["n_calls"] == 22 and u["n_attempts"] == 22 * 3 + 2 * 3
    stub.fail = None                                    # the next run retries only the two failures
    vg.main(_args(root, tmp_path, **{"label-types": "CurbRamp"}), post=stub)
    assert len(pd.read_csv(tmp_path / "scores" / "gemini-3.8-flash" / "CurbRamp.csv")) == 24


def test_non_retryable_error_stops_after_writing_the_good_rows(tmp_path):
    class ApiError(Exception):
        code = 400
    root, _ = _data_root(tmp_path)

    def bad_one(req):
        if req["contents"][-1]["parts"][0]["image"].endswith(f"{LISTED}_test_2.webp"):
            raise ApiError("invalid argument")
    with pytest.raises(SystemExit, match="non-retryable"):
        vg.main(_args(root, tmp_path, chunk=100, **{"label-types": "CurbRamp"}), post=_Stub(fail=bad_one))
    assert len(pd.read_csv(tmp_path / "scores" / "gemini-3.8-flash" / "CurbRamp.csv")) == 22


def test_crop_root_rewrite(tmp_path):
    root, _ = _data_root(tmp_path, abs_prefix="/elsewhere/round3")
    stub = _Stub()
    with pytest.raises(SystemExit, match="missing"):
        vg.main(_args(root, tmp_path, limit=2), post=stub)
    vg.main(_args(root, tmp_path, limit=2, **{"crop-root-from": "/elsewhere/round3", "crop-root-to": root}),
            post=stub)
    assert all(r["contents"][-1]["parts"][0]["image"].startswith(str(root)) for r in stub.requests)


# ---- the SDK adapter ------------------------------------------------------------------------------------------------

def test_from_sdk_response_reads_text_finish_and_usage():
    part = SimpleNamespace(text='{"answer": "no", "confidence": 90}', thought=False)
    thought = SimpleNamespace(text="hmm", thought=True)
    resp = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"),
                                    content=SimpleNamespace(parts=[thought, part]))],
        usage_metadata=SimpleNamespace(prompt_token_count=812, candidates_token_count=12, thoughts_token_count=40,
                                       cached_content_token_count=None, total_token_count=864),
        model_version="gemini-x-001")
    r = vg.from_sdk_response(resp)
    assert r["text"] == part.text and r["finish_reason"] == "STOP" and r["model_version"] == "gemini-x-001"
    assert r["usage"] == {"prompt": 812, "output": 12, "thinking": 40, "cached": 0, "total": 864}
    blocked = vg.from_sdk_response(SimpleNamespace(candidates=[], usage_metadata=None,
                                                   prompt_feedback=SimpleNamespace(block_reason=SimpleNamespace(
                                                       name="SAFETY"))))
    assert blocked["finish_reason"] == "BLOCKED_SAFETY" and blocked["text"] is None


def test_sdk_request_objects(tmp_path):
    types = pytest.importorskip("google.genai.types")
    img = tmp_path / "q.webp"
    img.write_bytes(b"RIFF0000WEBP")
    r = vg.build_request("m", "CurbRamp", str(img), examples=[(str(img), "Yes")], thinking_level="minimal")
    cfg = vg.to_sdk_config(r["config"], types)
    assert cfg.temperature == 0.0 and cfg.thinking_config.thinking_level.name == "MINIMAL"
    assert cfg.response_mime_type == "application/json"
    contents = vg.to_sdk_contents(r["contents"], types)
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[-1].parts[0].inline_data.mime_type == "image/webp"
    assert contents[-1].parts[1].text == r["contents"][-1]["parts"][1]["text"]
    assert vg.to_sdk_config({**r["config"], "thinking_level": None}, types).thinking_config is None


def test_score_frame_never_imports_the_sdk(tmp_path):
    """A stub run never loads google-genai (``post`` is injected), so CI needs no SDK."""
    root, _ = _data_root(tmp_path)
    before = "google.genai" in sys.modules
    vg.main(_args(root, tmp_path, limit=2), post=_Stub())
    assert ("google.genai" in sys.modules) == before
    assert np.isfinite(pd.read_csv(tmp_path / "scores" / "gemini-3.8-flash" / "CurbRamp.csv").p_incorrect).all()


def test_a_meta_with_no_scored_rows_does_not_bind_the_leg(tmp_path):
    """A run that fails before scoring anything leaves a meta and no CSV; the retry with other settings must go
    through (seen on the first pilot: ``minimal`` thinking was refused by the API). With a scored row it binds."""
    path, meta_path = str(tmp_path / "CurbRamp.csv"), str(tmp_path / "CurbRamp.meta.json")
    vg.vb._write_meta(meta_path, {"backend": vg.BACKEND, "binding": {"thinking_level": "minimal"}})
    vg.check_owned(path, meta_path, {"thinking_level": "low"})          # no CSV: allowed
    row = {c: "" for c in vg.SCORE_COLUMNS}
    row["label_uid"] = "x:1"
    vg.append_rows(path, [row])
    with pytest.raises(SystemExit, match="other settings"):
        vg.check_owned(path, meta_path, {"thinking_level": "low"})


# ---- the binding (#105 review) ------------------------------------------------------------------------------------

def _legacy_meta(meta_path):
    """Strip the binding keys a meta written before they were bound lacks (the first real leg's metas)."""
    meta = json.load(open(meta_path))
    for k in vg.LEGACY_UNBOUND_KEYS:
        meta["binding"].pop(k, None)
    vg.vb._write_meta(str(meta_path), meta)


def test_leg_settings_bind_across_label_types(tmp_path):
    """Type A scored under one setting, type B under another, into the same leg: refused, whichever setting differs
    (a check against type B's own meta alone would accept it, since B has none yet)."""
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    vg.main(_args(root, tmp_path, name="g", limit=2, **{"label-types": "CurbRamp", "thinking-level": "low"}),
            post=stub)
    other = tmp_path / "other-cities.txt"
    other.write_text(f"{LISTED}\npub-b\n")
    n = len(stub.requests)
    for kw, key in (({"thinking-level": "high"}, "thinking_level"), ({"model": "gemini-4-argon"}, "model"),
                    ({"cities-file": other}, "cities_sha256")):
        a = {"label-types": "Obstacle", "thinking-level": "low", **kw}
        with pytest.raises(SystemExit, match=key):
            vg.main(_args(root, tmp_path, name="g", limit=2, **a), post=stub)
    assert len(stub.requests) == n
    assert not (tmp_path / "scores" / "g" / "Obstacle.csv").exists()
    vg.main(_args(root, tmp_path, name="g", limit=2, **{"label-types": "Obstacle", "thinking-level": "low"}),
            post=stub)                                   # the same settings go through
    assert (tmp_path / "scores" / "g" / "Obstacle.csv").exists()


def test_query_text_and_fewshot_seed_are_bound(tmp_path, monkeypatch):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    vg.main(_args(root, tmp_path, limit=4, **{"label-types": "CurbRamp"}), post=stub)
    meta_path = tmp_path / "scores" / "gemini-3.8-flash" / "CurbRamp.meta.json"
    b = json.load(open(meta_path))["binding"]
    assert b["fewshot_seed"] == vb.FEWSHOT_SEED and len(b["query_text_sha256"]) == 64
    n = len(stub.requests)
    with monkeypatch.context() as m:
        m.setitem(vb.DEFINITIONS, "CurbRamp", vb.DEFINITIONS["CurbRamp"] + " Edited.")
        with pytest.raises(SystemExit, match="query_text_sha256"):
            vg.main(_args(root, tmp_path, limit=8, **{"label-types": "CurbRamp"}), post=stub)
    with monkeypatch.context() as m:
        m.setattr(vb, "FEWSHOT_SEED", vb.FEWSHOT_SEED + 1)
        with pytest.raises(SystemExit, match="fewshot_seed"):
            vg.main(_args(root, tmp_path, limit=8, **{"label-types": "CurbRamp"}), post=stub)
    assert len(stub.requests) == n
    assert json.load(open(meta_path))["prompt"] == vb.build_prompt("CurbRamp")       # not overwritten


def test_a_meta_from_before_the_new_binding_keys_still_resumes(tmp_path, capsys):
    """The first real leg's metas carry no ``query_text_sha256`` / ``fewshot_seed``: same arguments resume, with a
    printed note and the unchecked keys recorded in the run; other settings are still refused."""
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    args = dict(limit=4, **{"label-types": "CurbRamp,Obstacle", "thinking-level": "low"})
    vg.main(_args(root, tmp_path, **args), post=stub)
    leg = tmp_path / "scores" / "gemini-3.8-flash"
    for t in ("CurbRamp", "Obstacle"):
        _legacy_meta(leg / f"{t}.meta.json")
    capsys.readouterr()
    vg.main(_args(root, tmp_path, **{**args, "limit": 8}), post=stub)
    out = capsys.readouterr().out
    assert "predates the binding of fewshot_seed, query_text_sha256" in out
    meta = json.load(open(leg / "CurbRamp.meta.json"))
    assert meta["runs"][-1]["binding_unchecked"] == ["fewshot_seed", "query_text_sha256"]
    assert len(pd.read_csv(leg / "CurbRamp.csv")) == 8
    _legacy_meta(leg / "Obstacle.meta.json")
    with pytest.raises(SystemExit, match="thinking_level"):
        vg.main(_args(root, tmp_path, **{**args, "thinking-level": "high"}), post=stub)


def test_summarize_scores_reads_all_empty_text_columns_without_a_pandas4_warning(tmp_path):
    """Every reply scored: unscored_reason (and here finish_reason, answer) read back as all-NaN float64 columns,
    which ``fillna("")`` warns about on pandas 3 (#105 review)."""
    path = str(tmp_path / "CurbRamp.csv")
    rows = [{**{c: None for c in vg.SCORE_COLUMNS}, "label_uid": f"pub-a:{i}", "p_incorrect": 0.3, "confidence": 70,
             "unscored_reason": "", "finish_reason": "", "answer": ""} for i in range(3)]
    vg.append_rows(path, rows)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = vg.summarize_scores(path)
    assert (s["n_rows"], s["n_scored"], s["n_unscored"]) == (3, 3, 0) and s["unscored_reasons"] == {}
    assert s["finish_reasons"] == {"": 3} and s["answers"] == {"": 3}


# ---- the usage ledger (#105 review) --------------------------------------------------------------------------------

def test_usage_ledger_in_a_new_directory_is_created_before_anything_is_sent(tmp_path):
    root, _ = _data_root(tmp_path)
    ledger = tmp_path / "not-yet" / "deeper" / "usage.jsonl"
    vg.main(_args(root, tmp_path, limit=2, **{"usage-log": ledger}), post=_Stub())
    assert [json.loads(x)["label_type"] for x in open(ledger)] == ["CurbRamp", "Obstacle"]


def test_usage_ledger_line_is_written_when_the_run_is_interrupted(tmp_path):
    """Ctrl-C in the third chunk: the rows of the first two chunks are on disk, and the ledger still counts every
    request that completed (billed), including those of the interrupted chunk that never reached the CSV."""
    root, _ = _data_root(tmp_path)

    def interrupt(req):
        if len(stub.requests) == 10:
            raise KeyboardInterrupt
    stub = _Stub(fail=interrupt)
    with pytest.raises(KeyboardInterrupt):
        vg.main(_args(root, tmp_path, concurrency=1, chunk=4, **{"label-types": "CurbRamp"}), post=stub)
    assert len(pd.read_csv(tmp_path / "scores" / "gemini-3.8-flash" / "CurbRamp.csv")) == 8
    rows = [json.loads(x) for x in open(tmp_path / "usage.jsonl")]
    assert [r["status"] for r in rows] == ["ok", "ok", "interrupted"]   # one row per chunk (#47)
    u = _ledger_by_type(tmp_path / "usage.jsonl")["CurbRamp"]
    assert u["n_calls"] == len(stub.requests) - 1 >= 9
    assert u["input_tokens"] == 300 * u["n_calls"]


# ---- the cities file (#105 review) --------------------------------------------------------------------------------

def test_cities_file_bom_and_trailing_comments_are_read(tmp_path):
    want = vg.load_cities_file(_write(tmp_path / "plain.txt", "a-city\nb-city\n"))
    assert want[0] == ["a-city", "b-city"]
    assert vg.load_cities_file(_write(tmp_path / "bom.txt", "a-city\r\nb-city\r\n", "utf-8-sig")) == want
    assert vg.load_cities_file(_write(tmp_path / "bom.json", json.dumps(["b-city", "a-city"]), "utf-8-sig")) == want
    assert vg.load_cities_file(_write(tmp_path / "notes.txt", "# public\nb-city  # a note\na-city\t# x\n")) == want


@pytest.mark.parametrize("text,why", [
    (json.dumps([{"city_id": "a-city"}]), "strings only"),
    (json.dumps({"deployments": ["a-city"]}), "cities"),
    (json.dumps({"cities": ["a-city"]}), "cities"),
    ("42", "JSON must be"),
    ("Seattle\n", "not deployment ids"),
    ("a-city b-city\n", "not deployment ids"),
    (json.dumps(["a_city"]), "not deployment ids"),
    ("# only a comment\n", "no city ids")])
def test_malformed_cities_file_exits(tmp_path, text, why):
    with pytest.raises(SystemExit, match=why):
        vg.load_cities_file(_write(tmp_path / "c.txt", text))


def _write(path, text, encoding="utf-8"):
    path.write_text(text, encoding=encoding)
    return str(path)


def test_a_cities_list_matching_no_crop_exits_before_anything_is_written(tmp_path, capsys):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    none = _write(tmp_path / "none.txt", "pub-x\npub-y\n")
    with pytest.raises(SystemExit, match="none of the 2 ids"):
        vg.main(_args(root, tmp_path, **{"cities-file": none}), post=stub)
    assert not stub.requests and not (tmp_path / "scores").exists()
    some = _write(tmp_path / "some.txt", f"{LISTED}\npub-x\npub-y\n")
    vg.main(_args(root, tmp_path, limit=2, **{"cities-file": some}), post=stub)
    out = capsys.readouterr().out
    assert "2 of 3 ids in --cities-file match no held-out crop" in out and "pub-x" not in out


# ---- argument validation, resume and city derivation (#105 review nits) -------------------------------------------

@pytest.mark.parametrize("kw,why", [({"fewshot": -2}, "--fewshot"), ({"fewshot": 3}, "--fewshot"),
                                    ({"label-types": "CurbRamp, Obstacle"}, "--label-types"),
                                    ({"label-types": "CurbRamp,CurbRamp"}, "--label-types"),
                                    ({"label-types": "Curbramp"}, "--label-types"),
                                    ({"concurrency": 0}, "--concurrency"), ({"retries": -1}, "--retries")])
def test_bad_arguments_fail_before_anything_is_sent_or_written(tmp_path, kw, why):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    with pytest.raises(SystemExit, match=why):
        vg.main(_args(root, tmp_path, **kw), post=stub)
    assert not stub.requests and not (tmp_path / "scores").exists() and not (tmp_path / "usage.jsonl").exists()


def test_resume_refuses_rows_outside_the_listed_deployments(tmp_path):
    """A CSV holding rows of a deployment no longer on the list (its meta deleted, so the binding cannot catch it)
    is refused before any request, by count."""
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    both = tmp_path / "both.txt"
    both.write_text(f"{LISTED}\n{UNLISTED}\n")
    vg.main(_args(root, tmp_path, limit=4, **{"label-types": "CurbRamp", "cities-file": both}), post=stub)
    leg = tmp_path / "scores" / "gemini-3.8-flash"
    (leg / "CurbRamp.meta.json").unlink()
    n = len(stub.requests)
    with pytest.raises(SystemExit, match="rows are not held-out crops") as e:
        vg.main(_args(root, tmp_path, limit=8, **{"label-types": "CurbRamp"}), post=stub)
    assert len(stub.requests) == n and UNLISTED not in str(e.value)


def test_city_is_derived_from_label_uid_when_split_has_no_city_column(tmp_path):
    root, _ = _data_root(tmp_path)
    for t in ("CurbRamp", "Obstacle"):
        p = root / t / "split.csv"
        pd.read_csv(p).drop(columns="city").to_csv(p, index=False)
    stub = _Stub()
    vg.main(_args(root, tmp_path, **{"label-types": "CurbRamp"}), post=stub)
    cr = pd.read_csv(tmp_path / "scores" / "gemini-3.8-flash" / "CurbRamp.csv")
    assert len(cr) == 24 and cr.label_uid.str.startswith(LISTED + ":").all()
    assert not any(UNLISTED in json.dumps(r) for r in stub.requests)


# ---- the arms and run control of #47 ------------------------------------------------------------------------------

LEG_1112_QUERY_TEXT_SHA256 = {
    # The query texts the 2026-11-12 leg (gemini-3.8-flash, zero-shot) was scored with, read from its metas' query_text.
    # A change to the default prompt path would silently make leg Z (its replicate) a different arm.
    "CurbRamp": "8e8a3d393001cd309d6a8fb86e00dd31b724d134176a0e63552331c8e8cf37d2",
    "NoCurbRamp": "1ab573544c09bf6f022bf8f85e9a2d63599eefef3996983fefcb194da63e2c71",
    "Obstacle": "13f72ae2581d97f4c73fa8a0c3298e3f3f307f456411321861d0713cc31e088d",
    "SurfaceProblem": "5985c6ce142e59f9d00fd180c7f8eaf4844a0d1a86ac5433a298cf5fb57bd5f1",
    "Crosswalk": "29342da6b41e4c77291885fd493186ca8e5014a23cf2550083b0c64dfaf1bcba",
}


def test_default_query_text_is_the_1112_legs():
    import hashlib
    for t, h in LEG_1112_QUERY_TEXT_SHA256.items():
        assert hashlib.sha256(vg.query_text(t).encode()).hexdigest() == h
        b = vg.type_binding(vg.leg_binding(SimpleNamespace(model="m", variant="definition", fewshot=0,
                                                           thinking_level="low"), "c"), t, "definition")
        assert b["query_text_sha256"] == h and b["definitions_sha256"] is None and b["context_sentence"] is None
        assert vg.prompt_text(t, definitions=vb.DEFINITIONS) == vb.build_prompt(t)   # same template


def _defs(tmp_path, **override):
    d = {t: f"Rewritten {t} definition." for t in vb.LABEL_TYPES}
    d.update(override)
    p = tmp_path / "defs.json"
    p.write_text(json.dumps(d))
    return p, d


def test_definitions_file_replaces_the_definition_and_is_bound(tmp_path):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    defs, d = _defs(tmp_path)
    vg.main(_args(root, tmp_path, name="r", limit=2, **{"definitions-file": defs}), post=stub)
    for r in stub.requests:
        text = r["contents"][-1]["parts"][-1]["text"]
        t = "Obstacle" if "obstacle label" in text else "CurbRamp"
        assert text == d[t] + " " + vb.CENTRE_SENTENCE + " " + vb.build_prompt(t, "no-definition").split(
            vb.CENTRE_SENTENCE + " ")[1] + " " + vg.JSON_SENTENCE
    meta = json.load(open(tmp_path / "scores" / "r" / "CurbRamp.meta.json"))
    assert meta["binding"]["definitions_sha256"] == vg.definitions_sha256(d) and meta["definition"] == d["CurbRamp"]
    n = len(stub.requests)
    with pytest.raises(SystemExit, match="definitions_sha256"):      # the same leg without the file: refused
        vg.main(_args(root, tmp_path, name="r", limit=4), post=stub)
    defs2, _ = _defs(tmp_path, CurbRamp="Another wording.")
    with pytest.raises(SystemExit, match="definitions_sha256"):
        vg.main(_args(root, tmp_path, name="r", limit=4, **{"definitions-file": defs2}), post=stub)
    assert len(stub.requests) == n
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"CurbRamp": "x"}))
    with pytest.raises(SystemExit, match="missing or empty"):
        vg.main(_args(root, tmp_path, name="r2", limit=2, **{"definitions-file": bad}), post=stub)


def test_wave_sample_is_seeded_stratified_and_a_run_without_it_fills_the_remainder(tmp_path):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    vg.main(_args(root, tmp_path, name="a", **{"sample-per-type": 6}), post=stub)
    vg.main(_args(root, tmp_path, name="b", **{"sample-per-type": 6}), post=_Stub())
    a = pd.read_csv(tmp_path / "scores" / "a" / "CurbRamp.csv")
    b = pd.read_csv(tmp_path / "scores" / "b" / "CurbRamp.csv")
    assert len(a) == 6 and sorted(a.label_uid) == sorted(b.label_uid)                 # same crops in every leg
    assert a.label_uid.str.contains("-incorrect-").sum() == 3                          # 12/12 classes: 3 + 3
    meta = json.load(open(tmp_path / "scores" / "a" / "CurbRamp.meta.json"))
    assert meta["runs"][0]["sample_sha256"] == vg.uid_sha256(a.label_uid)
    assert meta["runs"][0]["sample_seed"] == vg.SAMPLE_SEED
    n = len(stub.requests)
    vg.main(_args(root, tmp_path, name="a"), post=stub)                                 # wave 2: the remainder
    a2 = pd.read_csv(tmp_path / "scores" / "a" / "CurbRamp.csv")
    assert len(a2) == 24 and a2.label_uid.is_unique and len(stub.requests) == n + 2 * 18
    with pytest.raises(SystemExit, match="--limit and --sample-per-type"):
        vg.main(_args(root, tmp_path, name="c", limit=2, **{"sample-per-type": 6}), post=stub)


def test_sample_subcommand_matches_the_scored_sample(tmp_path):
    root, _ = _data_root(tmp_path)
    cities = tmp_path / "cities.txt"
    cities.write_text(LISTED + "\n")
    out, summary = tmp_path / "sample", tmp_path / "summary.json"
    vg.main(["sample", "--data-root", str(root), "--cities-file", str(cities), "--label-types", "CurbRamp,Obstacle",
             "--sample-per-type", "6", "--out", str(out), "--summary", str(summary)])
    got = json.load(open(summary))
    uids = open(out / "CurbRamp.txt").read().split()
    assert got["types"]["CurbRamp"]["sample_sha256"] == vg.uid_sha256(uids) and len(uids) == 6
    assert got["sample_seed"] == vg.SAMPLE_SEED and "label_uid" not in json.dumps(got) and LISTED not in json.dumps(got)
    vg.main(_args(root, tmp_path, name="a", **{"sample-per-type": 6, "label-types": "CurbRamp"}), post=_Stub())
    assert sorted(pd.read_csv(tmp_path / "scores" / "a" / "CurbRamp.csv").label_uid) == sorted(uids)


class _ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


def test_stop_after_is_checked_before_every_attempt_retries_included():
    clock = {"t": datetime.datetime(2026, 12, 7, 4, 59, tzinfo=datetime.timezone.utc)}
    stop = datetime.datetime(2026, 12, 7, 5, 0, tzinfo=datetime.timezone.utc)
    calls = []

    def post(req):            # every attempt fails retryably and moves the clock a minute on
        calls.append(req)
        clock["t"] += datetime.timedelta(minutes=1)
        raise _ApiError(429)
    sc = vg.Scorer(post, retries=6, sleep=lambda s: None, stop_after=stop, now=lambda: clock["t"])
    r = sc.score({"contents": []})
    assert len(calls) == 1 and r["stopped"] and r["retryable"] and r["_attempts"] == 1


def test_stop_after_in_the_past_sends_nothing_and_exits_with_its_status(tmp_path):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    with pytest.raises(SystemExit) as e:
        vg.main(_args(root, tmp_path, limit=4, **{"stop-after": "2020-01-01T00:00-08:00"}), post=stub)
    assert e.value.code == vg.EXIT_STOP_TIME and not stub.requests
    with pytest.raises(SystemExit, match="UTC offset"):
        vg.main(_args(root, tmp_path, limit=4, **{"stop-after": "2026-12-07T05:00"}), post=stub)


def test_max_cost_stops_before_a_chunk_that_would_pass_it_and_counts_earlier_runs(tmp_path):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    per_call = (300 * 0.75 + 15 * 3.75) / 1e6           # the stub's usage at gemini-3.8-flash prices
    cap = 2.5 * 4 * per_call                            # room for two chunks of 4
    kw = {"label-types": "CurbRamp", "concurrency": 1, "chunk": 4, "max-cost-usd": cap}
    with pytest.raises(SystemExit) as e:
        vg.main(_args(root, tmp_path, **kw), post=stub)
    assert e.value.code == vg.EXIT_COST_CAP and len(stub.requests) == 8
    with pytest.raises(SystemExit) as e:                # a relaunch counts the leg's ledger rows: nothing sent
        vg.main(_args(root, tmp_path, **kw), post=stub)
    assert e.value.code == vg.EXIT_COST_CAP and len(stub.requests) == 8
    with pytest.raises(SystemExit) as e:                # another experiment's spend is its own
        vg.main(_args(root, tmp_path, experiment="other", **kw), post=stub)
    assert e.value.code == vg.EXIT_COST_CAP and len(stub.requests) == 16
    with pytest.raises(SystemExit, match="--max-cost-usd"):
        vg.main(_args(root, tmp_path, **{**kw, "usage-log": "none"}), post=stub)


def test_ledger_has_a_row_per_chunk_with_run_id_status_experiment_and_timeouts(tmp_path, monkeypatch):
    monkeypatch.setattr(vg, "backoff_s", lambda attempt: 0.0)
    root, _ = _data_root(tmp_path)
    seen = set()

    def once_timeout(req):
        key = req["contents"][-1]["parts"][0]["image"]
        if key.endswith(f"{LISTED}_test_3.webp") and key not in seen:
            seen.add(key)
            raise TimeoutError("read timed out")
    vg.main(_args(root, tmp_path, concurrency=1, chunk=8, experiment="exp-1", **{"label-types": "CurbRamp"}),
            post=_Stub(fail=once_timeout))
    rows = [json.loads(x) for x in open(tmp_path / "usage.jsonl")]
    assert len(rows) == 3 and [r["chunk"] for r in rows] == [0, 1, 2]
    assert len({r["run_id"] for r in rows}) == 1 and {r["status"] for r in rows} == {"ok"}
    assert {r["experiment"] for r in rows} == {"exp-1"} and sum(r["n_timeouts"] for r in rows) == 2


def test_requests_carry_vertex_billing_labels(tmp_path):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    vg.main(_args(root, tmp_path, limit=2, name="g-3.8", experiment="gemini-arms-2026-12"), post=stub)
    assert {json.dumps(r["config"]["labels"], sort_keys=True) for r in stub.requests} == {
        json.dumps({"experiment": "gemini-arms-2026-12", "leg": "g-3_8"}, sort_keys=True)}
    types = pytest.importorskip("google.genai.types")
    cfg = vg.to_sdk_config(stub.requests[0]["config"], types)
    assert cfg.labels == {"experiment": "gemini-arms-2026-12", "leg": "g-3_8"}


def test_request_timeout_defaults_to_300_s():
    import inspect
    assert vg.DEFAULT_TIMEOUT_S == 300
    assert inspect.signature(vg.VertexGemini).parameters["timeout_s"].default == 300


def test_raw_dir_keeps_one_line_per_request_with_image_hashes(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(vg, "backoff_s", lambda attempt: 0.0)
    root, _ = _data_root(tmp_path)

    def bad(req):
        if req["contents"][-1]["parts"][0]["image"].endswith(f"{LISTED}_test_1.webp"):
            raise _ApiError(503)
    stub = _Stub(fail=bad)
    raw = tmp_path / "raw"
    with pytest.raises(SystemExit):
        vg.main(_args(root, tmp_path, retries=1, fewshot=2, **{"raw-dir": raw, "label-types": "CurbRamp"}),
                post=stub)
    lines = [json.loads(x) for x in open(raw / "gemini-3.8-flash-fewshot2" / "CurbRamp.jsonl")]
    assert len(lines) == 24 and len({x["label_uid"] for x in lines}) == 24
    err = [x for x in lines if "error" in x]
    assert len(err) == 2 and all(x["attempts"] == 2 for x in err)
    ok = next(x for x in lines if "error" not in x)
    assert json.loads(ok["text"])["answer"] == "yes" and ok["usage"]["prompt"] == 300
    assert len(ok["image_sha256"]) == 3 and ok["image_sha256"][-1] == hashlib.sha256(b"RIFF0000WEBP").hexdigest()
    inside = os.path.join(vg.REPO_DIR, "raw-should-not-exist")
    with pytest.raises(SystemExit, match="--raw-dir"):
        vg.main(_args(root, tmp_path, limit=2, **{"raw-dir": inside}), post=stub)
    assert not os.path.exists(inside)


def test_fewshot_examples_are_resolved_and_checked_for_every_heldout_row_first(tmp_path):
    """A clash-replacement example used only by a crop outside this run's --limit is still checked: its file
    missing stops the leg before any request."""
    root, split = _data_root(tmp_path)
    train = vg.with_city(vb.load_split_rows(str(root), "CurbRamp", ("train",)))
    pools = {c: p[p.city == LISTED].reset_index(drop=True) for c, p in vb.fewshot_pools(train).items()}
    held = vg.with_city(vb.load_split_rows(str(root), "CurbRamp"))
    base, by_uid = vg.resolve_examples(held[held.city == LISTED], pools, 2)
    extra = {u for e in by_uid.values() for u in e.label_uid} - set(base.label_uid)
    assert extra                                                  # the fixture has clashes
    row = train[train.label_uid == sorted(extra)[0]].iloc[0]
    os.remove(row.image)
    stub = _Stub()
    with pytest.raises(SystemExit, match="missing"):
        vg.main(_args(root, tmp_path, limit=2, fewshot=2, **{"label-types": "CurbRamp"}), post=stub)
    assert not stub.requests


def test_fewshot_seed_draws_another_order_and_is_bound(tmp_path):
    root, _ = _data_root(tmp_path)
    stub = _Stub()
    vg.main(_args(root, tmp_path, limit=2, fewshot=2, name="f2", **{"fewshot-seed": 1, "label-types": "CurbRamp"}),
            post=stub)
    meta = json.load(open(tmp_path / "scores" / "f2-fewshot2" / "CurbRamp.meta.json"))
    train = vg.with_city(vb.load_split_rows(str(root), "CurbRamp", ("train",)))

    def examples(seed):
        pools = {c: p[p.city == LISTED].reset_index(drop=True) for c, p in vb.fewshot_pools(train, seed=seed).items()}
        return vb.fewshot_examples(pools, None, 2).label_uid.tolist()
    # seed 1 and the default seed give disjoint examples on this fixture (seed 7 did not), so a run that ignored the
    # seed would be caught here
    assert set(examples(1)).isdisjoint(examples(vb.FEWSHOT_SEED))
    assert meta["fewshot_seed"] == 1 and meta["binding"]["fewshot_seed"] == 1
    assert meta["fewshot_examples"] == examples(1)
    with pytest.raises(SystemExit, match="fewshot_seed"):
        vg.main(_args(root, tmp_path, limit=4, fewshot=2, name="f2", **{"label-types": "CurbRamp"}), post=stub)
    with pytest.raises(SystemExit, match="--fewshot-seed needs"):
        vg.main(_args(root, tmp_path, limit=4, **{"fewshot-seed": 1}), post=stub)


def test_examples_subcommand_lists_every_file_a_fewshot_leg_sends(tmp_path):
    root, _ = _data_root(tmp_path)
    cities = tmp_path / "cities.txt"
    cities.write_text(LISTED + "\n")
    out = tmp_path / "examples.txt"
    vg.main(["examples", "--data-root", str(root), "--cities-file", str(cities), "--label-types", "CurbRamp",
             "--fewshot", "2", "--out", str(out)])
    listed = set(open(out).read().split())
    stub = _Stub()
    vg.main(_args(root, tmp_path, fewshot=2, **{"label-types": "CurbRamp"}), post=stub)
    sent = {os.path.relpath(p, str(root)).replace(os.sep, "/") for r in stub.requests
            for c in r["contents"][:-1] for p in [x["image"] for x in c["parts"] if "image" in x]}
    assert sent == listed and all(x.startswith("CurbRamp/") for x in listed)


def _context(root, types=("NoCurbRamp",), drop=None):
    for t in types:
        split = pd.read_csv(root / t / "split.csv")
        cdir = root / t / "context"
        rows = []
        for r in split.itertuples():
            stem = r.crop_path[:-len(".webp")]
            (cdir / "wide" / os.path.dirname(stem)).mkdir(parents=True, exist_ok=True)
            (cdir / "wide" / f"{stem}.webp").write_bytes(b"RIFF0000WEBPwide")
            if r.label_uid != drop:
                rows.append({"label_uid": r.label_uid, "wide_path": f"wide/{stem}.webp",
                             "view_path": f"view/{stem}.webp", "wide_half_px": 1024, "wide_clipped": r.Index % 2 == 0})
        pd.DataFrame(rows).to_csv(cdir / "index.csv", index=False)


def test_context_root_sends_the_wide_crop_second_and_is_bound(tmp_path):
    root, split = _data_root(tmp_path)
    _context(root, ("CurbRamp",))
    stub = _Stub()
    vg.main(_args(root, tmp_path, limit=2, name="c", **{"context-root": root, "label-types": "CurbRamp"}), post=stub)
    for r in stub.requests:
        (turn,) = r["contents"]
        tight, wide, text = turn["parts"]
        assert "/context/wide/" in wide["image"].replace(os.sep, "/")
        assert os.path.basename(wide["image"]) == os.path.basename(tight["image"])
        assert text["text"] == vg.CONTEXT_SENTENCE + " " + vg.query_text("CurbRamp")
    meta = json.load(open(tmp_path / "scores" / "c" / "CurbRamp.meta.json"))
    assert meta["binding"]["context_sentence"] == vg.CONTEXT_SENTENCE and meta["n_wide_clipped_listed"] == 12
    with pytest.raises(SystemExit, match="context_sentence"):
        vg.main(_args(root, tmp_path, limit=4, name="c", **{"label-types": "CurbRamp"}), post=stub)
    with pytest.raises(SystemExit, match="--context-root with --fewshot"):
        vg.main(_args(root, tmp_path, limit=2, fewshot=2, **{"context-root": root}), post=stub)
    drop = split[(split.label_type == "CurbRamp") & (split.city == LISTED) & (split.split == "test")].label_uid.iloc[-1]
    _context(root, ("CurbRamp",), drop=drop)
    n = len(stub.requests)
    with pytest.raises(SystemExit, match="no wide crop"):
        vg.main(_args(root, tmp_path, limit=2, name="c2", **{"context-root": root, "label-types": "CurbRamp"}),
                post=stub)
    assert len(stub.requests) == n


# ---- review 1 of #139: pins for the pre-registered settings and the run control ------------------------------------

def test_wave_sample_is_pinned_on_a_synthetic_frame():
    """Seed 20261206, rows sorted by ``label_uid`` before the permutation (so the input order does not matter),
    largest-remainder allocation: the exact sample of a frame CI holds."""
    df = pd.DataFrame({"label_uid": [f"d{i % 3}:{i:02d}" for i in range(30)],
                       "label_class": ["incorrect" if i % 3 == 0 else "correct" for i in range(30)]})
    shuffled = df.sample(frac=1, random_state=5).reset_index(drop=True)
    want = ["d0:06", "d0:18", "d1:28", "d2:02", "d2:11", "d2:14", "d2:20"]
    assert vg.SAMPLE_SEED == 20261206
    assert vg.wave_sample(shuffled, 7).label_uid.tolist() == vg.wave_sample(df, 7).label_uid.tolist() == want


def test_committed_definitions_hash_is_the_preregistered_one():
    path = os.path.join(vg.REPO_DIR, "docs", "vlm-gemini-arms-2026-12", "definitions.json")
    _, digest = vg.load_definitions(path, vb.LABEL_TYPES)
    assert digest == "26b3bf9b2010abbb1a2b33e4e5ee5d370dca5bf4b9050a08a8e6b3fb5f277e3d"


def test_ledger_spend_counts_only_this_experiment_and_leg(tmp_path):
    p = tmp_path / "ledger.jsonl"
    rows = [{"experiment": "x", "leg": "a", "est_cost_usd": 1.0}, {"experiment": "x", "leg": "b", "est_cost_usd": 10.0},
            {"experiment": "y", "leg": "a", "est_cost_usd": 100.0}, {"leg": "a", "est_cost_usd": 1000.0},
            {"experiment": vg.DEFAULT_EXPERIMENT, "leg": "a", "est_cost_usd": 2.0}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert vg.ledger_spent_usd(str(p), "x", "a") == (1.0, 1.0)
    assert vg.ledger_spent_usd(str(p), vg.DEFAULT_EXPERIMENT, "a") == (1002.0, 2.0)   # no key = the default


def test_cost_cap_allows_a_next_chunk_that_lands_exactly_on_it():
    led = vg.Ledger(None, "gemini-3.8-flash", "leg", "x", "r", prior=(1.0, 0.5))
    assert not led.would_pass(1.5) and led.would_pass(1.49) and not led.would_pass(None)


def test_harness_ledger_feeds_the_arms_cost_table(tmp_path):
    """Rows the harness writes (cumulative ``wall_s`` per chunk, a ``run_id``) give ``vlm_gemini_arms.ledger_costs``
    the run's calls, cost and elapsed time: the largest ``wall_s``, not the sum."""
    import time
    from analysis import vlm_gemini_arms as va
    root, _ = _data_root(tmp_path)
    vg.main(_args(root, tmp_path, concurrency=1, chunk=4, experiment="exp-1", **{"label-types": "CurbRamp"}),
            post=_Stub(fail=lambda req: time.sleep(0.03)))
    rows = [json.loads(x) for x in open(tmp_path / "usage.jsonl")]
    assert len(rows) == 6 and all(r["run_id"] == rows[0]["run_id"] and r["run_id"] for r in rows)
    walls = [r["wall_s"] for r in rows]
    # cumulative since the type's run began: six chunks of 4 calls at >= 30 ms each, so the last is several times
    # the first (a per-chunk or constant wall_s would not be)
    assert walls == sorted(walls) and walls[0] > 0 and walls[-1] > 3 * walls[0]
    c = va.ledger_costs(str(tmp_path / "usage.jsonl"), "exp-1").set_index("leg").loc["gemini-3.8-flash"]
    assert c.n_calls == 24 and c.est_cost_usd == pytest.approx(sum(r["est_cost_usd"] for r in rows))
    assert c.scoring_hours == pytest.approx(max(walls) / 3600)


def test_preregistered_exemplar_seed_and_context_sentence_are_pinned():
    """The pre-registration (``docs/vlm-gemini-arms-2026-12.md``) fixes leg F's seed and leg C's sentence."""
    import hashlib
    assert vb.FEWSHOT_SEED == 20261021
    assert (hashlib.sha256(vg.CONTEXT_SENTENCE.encode("utf-8")).hexdigest()
            == "9fc79cf23bbe022ef5fe7cbbfc05ab89145652d8d5ec86ffc9228cd7a3e76190")
