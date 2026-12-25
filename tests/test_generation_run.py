"""data_generation.main() end to end on a CPU with the depth model stubbed and panoramas read from a tiny synthetic
pano store, plus the store reader itself: what the manifest records, resume guards, and failure handling."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

import crop_pose
import data_generation as dg
import split_data

AI = dg.AI_USER_ID
DEPTH_AT_CENTRE = 7.3
CITY = "toy-city"
PANO_BGR = (200, 100, 30)  # a solid pano in OpenCV channel order, so a BGR/RGB swap is visible in the crop


def _votes(agree, disagree):
    return json.dumps([{"validation": "Agree", "validator_type": "Human"}] * agree
                      + [{"validation": "Disagree", "validator_type": "Human"}] * disagree)


def write_city(tmp_path, rows):
    """The city's rawLabels export and a one-city /v3/api/cities listing in the cache, so main() needs no network."""
    pd.DataFrame(rows).to_csv(tmp_path / f"{CITY}.csv", index=False)
    (tmp_path / dg.CITIES_CACHE_FILE).write_text(json.dumps({"fetched_on": "2026-10-19", "url": dg.CITIES_API,
        "cities": [{"city_id": CITY, "visibility": "public", "url": "https://sidewalk-toy.cs.washington.edu"}]}))


def label(i, agree, disagree, user="u", pano=None):
    return {"label_id": i, "user_id": user, "pano_id": pano or f"p{i}", "pano_source": "gsv",
            "label_type": "CurbRamp", "validations": _votes(agree, disagree), "pano_x": 3000 + 10 * i,
            "pano_y": 2600, "pano_width": 8192, "pano_height": 4096, "camera_pitch": 2.0, "camera_roll": None,
            "severity": 1, "tags": "[]", "high_quality_user": True, "image_capture_date": "2024-09"}


def write_pano(store, city, pano_id, size=(64, 32), bgr=PANO_BGR):
    """A solid ``size`` = (w, h) jpg at the store path the API and the generator both read."""
    path = store / city / pano_id[:2] / f"{pano_id}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((size[1], size[0], 3), bgr, np.uint8))
    return path


def mark_store(store, contents="toy store v1\nsecond line\n"):
    store.mkdir(parents=True, exist_ok=True)
    (store / dg.PANO_STORE_MARKER).write_text(contents)
    return store


def make_store(tmp_path, rows, city=CITY):
    store = mark_store(tmp_path / "store")
    (store / city).mkdir(parents=True, exist_ok=True)  # the city directory exists even if every pano is removed
    for pano_id in {r["pano_id"] for r in rows}:
        write_pano(store, city, pano_id)
    return store


def remove_panos(store, pano_ids, city=CITY):
    for p in pano_ids:
        os.remove(dg.pano_store_path(str(store), city, p))


def test_vote_thresholds_at_the_boundaries(tmp_path):
    rows = [label(1, 3, 0), label(2, 2, 0), label(3, 0, 2), label(4, 0, 1)]
    write_city(tmp_path, rows)
    eligible, _ = dg.eligible_labels(pd.read_csv(tmp_path / f"{CITY}.csv").assign(city=CITY), "CurbRamp")
    assert dict(zip(eligible.label_id, eligible.label_class)) == {1: "correct", 3: "incorrect"}


class FakeDepth:
    def __init__(self):
        self.calls = 0
        self.centre_bgr = None

    def infer_image(self, bgr):
        self.calls += 1
        assert bgr.shape == (dg.VIEW_SIZE, dg.VIEW_SIZE, 3)
        self.centre_bgr = tuple(int(v) for v in bgr[dg.VIEW_SIZE // 2, dg.VIEW_SIZE // 2])
        d = np.full(bgr.shape[:2], 20.0, np.float32)
        d[dg.VIEW_SIZE // 2, dg.VIEW_SIZE // 2] = DEPTH_AT_CENTRE
        return d


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    """Two human panos (one shared by two labels) and one AI-authored label, all in a synthetic store; depth stubbed.

    Store panos are resized to 2048x1024 here instead of the real 8192x4096 (``PANO_SIZE``), which keeps the numpy
    renderer fast; the real constant is tested on the reader directly."""
    rows = [label(1, 4, 0, pano="shared"), label(2, 0, 3, pano="shared"), label(3, 0, 3),
            label(4, 0, 4, user=AI), label(5, 5, 0)]
    write_city(tmp_path, rows)
    store = make_store(tmp_path, rows)
    monkeypatch.setattr(dg, "PANO_SIZE", (2048, 1024))
    read = []
    real_read = dg.read_store_panorama

    def spy(store_dir, city, pano_id):
        read.append(pano_id)
        return real_read(store_dir, city, pano_id)
    depth = FakeDepth()
    monkeypatch.setattr(dg, "read_store_panorama", spy)
    monkeypatch.setattr(dg, "load_depth_model", lambda encoder, device: depth)
    return {"tmp": tmp_path, "store": store, "read": read, "depth": depth}


def run_main(tmp, *extra, store=None, ai=True):
    dg.main(["--label_type", "CurbRamp", "--rawlabels-cache", str(tmp), "--out", str(tmp / "out"),
             "--pano-store", str(store or tmp / "store"), *(["--include-ai-labels"] if ai else []), "--allow-cpu",
             *extra])
    return pd.read_csv(tmp / "out" / "CurbRamp" / "manifest.csv")


def test_main_records_tilt_depth_and_crop_size(stubbed):
    m = run_main(stubbed["tmp"]).set_index("label_uid")
    assert (m.status == "ok").all()
    assert m.loc["toy-city:4", "author"] == "ai" and m.loc["toy-city:4", "tilt_applied"] == 0
    assert (m.loc[m.author == "human", "tilt_applied"] == 1).all()
    assert np.allclose(m.depth_m, DEPTH_AT_CENTRE)
    assert (m.crop_half_px == int(6100 / DEPTH_AT_CENTRE)).all()
    assert stubbed["read"].count("shared") == 1  # consecutive labels on one pano reuse it
    run = json.loads((stubbed["tmp"] / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["settings"] == {"tilt_beta": 0.95, "depth_encoder": "vitb", "depth_dataset": "vkitti",
                               "renderer": "numpy", "include_ai_labels": True,
                               "package_source": dg.package_source(), "source_beta": {"mapillary": 0.0,
                                                                                      "panoramax": 1.0},
                               "mapillary_api": False}
    assert run["pano_store"] == str(stubbed["store"].resolve())  # provenance, outside the resume settings
    assert run["pano_store_marker"] == "toy store v1"  # the marker's first line


def test_experts_from_the_environment_reach_manifest_and_record(stubbed, monkeypatch):
    rows = [label(1, 4, 0, pano="shared"), label(2, 0, 3, pano="shared"), label(3, 0, 3),
            label(4, 0, 4, user=AI), label(5, 5, 0)]
    one_expert_no = json.dumps([{"user_id": "ex", "validation": "Disagree", "validator_type": "Human"}])
    rows += [label(6, 0, 0), label(7, 0, 0)]
    rows[5]["validations"] = rows[6]["validations"] = one_expert_no
    write_city(stubbed["tmp"], rows)
    for r in rows[5:]:
        write_pano(stubbed["store"], CITY, r["pano_id"])
    monkeypatch.setenv("EXPERTS", "someone=ex")
    m = run_main(stubbed["tmp"], "--limit", "2").set_index("label_uid")
    run = json.loads((stubbed["tmp"] / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["n_experts"] == 1
    assert run["class_source_counts"] == {"margin": 5, "expert": 2}  # the whole selection, not the --limit 2
    assert set(m.class_source) <= {"margin", "expert"} and m.class_source.notna().all()


def test_resume_refreshes_class_source_of_kept_rows(stubbed, monkeypatch):
    run_main(stubbed["tmp"])
    path = stubbed["tmp"] / "out" / "CurbRamp" / "manifest.csv"
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    m["class_source"] = "stale"
    m.to_csv(path, index=False)
    m = run_main(stubbed["tmp"])
    assert (m.class_source == "margin").all()


def test_manifest_records_provider_and_store_path(stubbed):
    m = run_main(stubbed["tmp"]).set_index("label_uid")
    assert "pano_zoom" not in m.columns
    assert (m.pano_source == "gsv").all()  # the provider column is unchanged
    assert m.loc["toy-city:3", "pano_path"] == str(stubbed["store"] / CITY / "p3" / "p3.jpg")
    assert (m.pano_native_w == 64).all() and (m.pano_native_h == 32).all()  # the stored size, before the resize


def test_relative_store_path_is_made_absolute_once(stubbed, monkeypatch):
    monkeypatch.chdir(stubbed["tmp"])
    m = run_main(stubbed["tmp"], store="store")  # relative to the working directory
    assert m.pano_path.str.startswith(str(stubbed["store"].resolve())).all()
    run = json.loads((stubbed["tmp"] / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["pano_store"] == str(stubbed["store"].resolve())


def test_store_pixels_reach_the_crop_as_rgb(stubbed):
    """The store jpg is BGR (cv2.imread); depth gets the BGR view, the saved crop is RGB."""
    m = run_main(stubbed["tmp"], "--limit", "1")
    assert np.allclose(stubbed["depth"].centre_bgr, PANO_BGR, atol=3)
    crop = np.asarray(Image.open(stubbed["tmp"] / "out" / "CurbRamp" / m.crop_path[0]).convert("RGB"))
    assert np.allclose(crop[crop.shape[0] // 2, crop.shape[1] // 2], PANO_BGR[::-1], atol=3)


def test_resume_refuses_changed_settings_and_keeps_the_record(stubbed):
    tmp = stubbed["tmp"]
    first = run_main(tmp)
    run_path = tmp / "out" / "CurbRamp" / "generation_run.json"
    before = run_path.read_text()
    with pytest.raises(SystemExit, match=r"tilt_beta 0\.95 -> 0\.5.*holds 5 ok rows"):
        run_main(tmp, "--tilt-beta", "0.5")
    assert run_path.read_text() == before  # a refused resume never rewrites the settings
    calls = stubbed["depth"].calls
    again = run_main(tmp, "--tilt-beta", "0.5", "--force-reselect")
    assert stubbed["depth"].calls == calls + len(first)  # every crop redone under the new beta
    assert (again.tilt_beta == 0.5).all()
    assert json.loads(run_path.read_text())["settings"]["tilt_beta"] == 0.5


def test_moving_the_store_does_not_refuse_a_resume(stubbed):
    """The store path is a location, not a selection setting: the same panos under a new mount resume cleanly."""
    tmp = stubbed["tmp"]
    run_main(tmp)
    moved = tmp / "mnt" / "store"
    moved.parent.mkdir()
    stubbed["store"].rename(moved)
    calls = stubbed["depth"].calls
    run_main(tmp, store=moved)
    assert stubbed["depth"].calls == calls  # every ok row kept
    assert json.loads((tmp / "out" / "CurbRamp" / "generation_run.json").read_text())["pano_store"] == str(moved)


def test_plain_resume_skips_ok_rows(stubbed):
    run_main(stubbed["tmp"])
    calls = stubbed["depth"].calls
    run_main(stubbed["tmp"])
    assert stubbed["depth"].calls == calls


def test_fatal_errors_are_raised_not_recorded(stubbed, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("broken invariant")
    monkeypatch.setattr(dg, "create_perspective_crop", boom)
    with pytest.raises(AssertionError):
        run_main(stubbed["tmp"])
    assert dg.is_fatal(RuntimeError("CUDA error: device-side assert"))
    assert not dg.is_fatal(ValueError("bad depth"))


def test_aborts_after_consecutive_errors(stubbed, monkeypatch):
    def fail(*a, **k):
        raise ValueError("bad depth")
    monkeypatch.setattr(dg, "create_perspective_crop", fail)
    monkeypatch.setattr(dg, "MAX_CONSECUTIVE_ERRORS", 2)
    with pytest.raises(SystemExit, match="2 consecutive"):
        run_main(stubbed["tmp"])


def test_non_fatal_errors_are_counted_by_category_with_their_traceback(stubbed, monkeypatch, capsys):
    """Issue #9 item 6: a non-fatal exception while cutting one label's crop becomes an ``error:<ExceptionType>`` row
    and prints its traceback, the run goes on, and the end-of-run summary counts each category next to ``ok``."""
    real = dg.create_perspective_crop
    failures = [ValueError("bad depth"), IndexError("row out of range")]

    def flaky(*a, **k):
        if failures:
            raise failures.pop(0)
        return real(*a, **k)
    monkeypatch.setattr(dg, "create_perspective_crop", flaky)
    m = run_main(stubbed["tmp"])
    out, err = capsys.readouterr()
    counts = m.status.value_counts().to_dict()
    assert counts.pop("error:ValueError") == 1 and counts.pop("error:IndexError") == 1
    assert set(counts) == {"ok"}
    assert "ValueError: bad depth" in err and "IndexError: row out of range" in err  # traceback.print_exc
    summary = next(line for line in out.splitlines() if line.startswith("  status counts:"))
    assert "'error:ValueError': 1" in summary and "'error:IndexError': 1" in summary
    assert f"'ok': {counts['ok']}" in summary


# ---------------------------------------------------------------- the store reader

def test_pano_size_is_the_serving_size():
    assert dg.PANO_SIZE == (8192, 4096)


def test_read_store_panorama_resizes_like_the_api(tmp_path):
    """cv2.imread + resize to 8192x4096 with INTER_LINEAR, the method of sidewalk-ai-api's cache path (byte-identity
    across the two repos also needs the same opencv build)."""
    path = write_pano(tmp_path, "seattle-wa", "abcdef")
    pano, info = dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef")
    assert info == {"pano_path": str(path), "pano_native_w": 64, "pano_native_h": 32}
    assert pano.shape == (4096, 8192, 3)
    expected = cv2.resize(cv2.imread(str(path)), (8192, 4096), interpolation=cv2.INTER_LINEAR)
    assert np.array_equal(pano, expected)


def test_missing_file_is_no_pano(tmp_path):
    mark_store(tmp_path)
    (tmp_path / "seattle-wa").mkdir()
    assert dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef") == (
        "no_pano", {"pano_path": None, "pano_native_w": None, "pano_native_h": None})


def test_missing_file_with_the_store_gone_is_fatal(tmp_path):
    """A no_pano is only believed while the marker and the city directory are still there."""
    (tmp_path / "seattle-wa").mkdir()  # no marker: e.g. the mount dropped after the startup check
    with pytest.raises(dg.PanoStoreUnavailable, match="marker"):
        dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef")
    mark_store(tmp_path)
    with pytest.raises(dg.PanoStoreUnavailable, match="city directory"):
        dg.read_store_panorama(str(tmp_path), "cdmx", "abcdef")
    assert dg.is_fatal(dg.PanoStoreUnavailable("x"))


def test_io_error_other_than_missing_is_fatal(tmp_path, monkeypatch):
    """A stale NFS handle or a dropped mount (errno 107 here) must stop the run, not become no_pano."""
    write_pano(tmp_path, "seattle-wa", "abcdef")
    mark_store(tmp_path)
    real_stat = dg.os.stat

    def flaky_stat(path, *a, **k):
        if str(path).endswith(".jpg"):
            raise OSError(107, "Transport endpoint is not connected", str(path))
        return real_stat(path, *a, **k)
    monkeypatch.setattr(dg.os, "stat", flaky_stat)
    with pytest.raises(dg.PanoStoreUnavailable, match="not connected"):
        dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef")


def test_unreadable_file_is_bad_pano(tmp_path):
    (tmp_path / dg.PANO_STORE_MARKER).write_text("store\n")
    path = tmp_path / "seattle-wa" / "ab" / "abcdef.jpg"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a jpeg at all")
    assert dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef") == (
        "bad_pano", {"pano_path": str(path), "pano_native_w": None, "pano_native_h": None})


def test_unreadable_file_on_a_dropped_store_is_fatal(tmp_path):
    """A mount that drops between the stat and the read makes imread fail; that is an outage, not a bad file."""
    path = tmp_path / "seattle-wa" / "ab" / "abcdef.jpg"   # no marker: the store is gone
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a jpeg at all")
    with pytest.raises(dg.PanoStoreUnavailable, match="marker"):
        dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef")


def test_mid_run_marker_must_be_a_file(tmp_path):
    """The mid-run re-check holds the marker to the same standard as startup: a directory of that name is no marker."""
    (tmp_path / dg.PANO_STORE_MARKER).mkdir()
    (tmp_path / "seattle-wa").mkdir()
    with pytest.raises(dg.PanoStoreUnavailable, match="wrong kind"):
        dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef")


def test_non_2_to_1_file_is_bad_pano(tmp_path):
    path = write_pano(tmp_path, "seattle-wa", "abcdef", size=(64, 48))  # e.g. a cropped or truncated download
    assert dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef") == (
        "bad_pano", {"pano_path": str(path), "pano_native_w": 64, "pano_native_h": 48})


@pytest.mark.parametrize("native, recorded, bad", [
    (13312, 16384, True), (16384, 13312, True), (16384, 3328, True),
    (16384, 16384, False), (13312, 13312.0, False), (8192, 16384, False), (13312, "3328", False),
    (4096, 13312, False),                                                    # a resized copy proves nothing
    (4998, 16384, False), (5120, 16384, True),                               # MIN_NATIVE_WIDTH
    (5000, 16384, True), (16384, 15000, True),                               # its edge; an eighth of a halving off
    (16384, 16100, True), (16384, 16300, False),                             # 0.025 and 0.007 of one
    (13312, None, False), (13312, float("nan"), False), (None, 16384, False)])
def test_size_mismatch(native, recorded, bad):
    info = {"pano_native_w": native, "pano_native_h": native and native // 2}
    row = {"pano_width": recorded, "pano_height": None if recorded is None else float(recorded) / 2}
    assert dg.size_mismatch(info, row) is bad
    proven = not bad and None not in (native, recorded) and native == float(recorded)
    assert dg.size_unverified(info, row) is (not bad and not proven)   # used, but counted


@pytest.mark.parametrize("w, h, bad", [(8192, 2048, True), (8192, 4050, True),
                                       (8192, 4080, False), (0, 0, False), (np.inf, 4096, False), (8192, np.inf, False)])
def test_size_mismatch_other_shapes_and_unusable_records(w, h, bad):
    info, row = {"pano_native_w": 8192, "pano_native_h": 4096}, {"pano_width": w, "pano_height": h}
    with np.errstate(all="raise"):
        assert dg.size_mismatch(info, row) is bad and dg.size_unverified(info, row) is not bad


def cut_off_reader(panos):
    """``read_store_panorama``, with ``panos`` reported as the 13:16 cut of the 8192x4096 the rows record."""
    real = dg.read_store_panorama

    def read(store, city, pano_id):
        bgr, info = real(store, city, pano_id)
        return bgr, {**info, "pano_native_w": 6656, "pano_native_h": 3328} if pano_id in panos else info
    return read


def test_a_cut_off_store_file_is_skipped_not_cropped(stubbed, monkeypatch, capsys):
    """A 2:1 file of another frame than the label's gets its own status and no crop, and counts as missing toward
    --max-missing-frac, as bad_pano does."""
    monkeypatch.setattr(dg, "read_store_panorama", cut_off_reader({"p3"}))
    remove_panos(stubbed["store"], ["p5"])                                  # with p3, two of five labels: 40%
    with pytest.raises(SystemExit, match=r"2 of 5 attempted labels in the manifest \(40%\) are\s+no_pano/bad_pano/size_mis"):
        run_main(stubbed["tmp"], "--max-missing-frac", "0.39")
    m = run_main(stubbed["tmp"], "--max-missing-frac", "0.4")
    assert m.groupby("pano_id").status.first().to_dict() == {"p3": "size_mismatch", "p4": "ok", "p5": "no_pano",
                                                             "shared": "ok"}
    assert not any(os.path.exists(stubbed["tmp"] / "out" / "CurbRamp" / c)
                   for c in m[m.pano_id == "p3"].crop_path.dropna())
    assert dg.size_report({CITY: 1}, 3) in capsys.readouterr().out          # the three cut are from 64x32 copies
    # a run from before the check left the row ok: resuming must cut it again (here: refuse it again), not keep it
    path = stubbed["tmp"] / "out" / "CurbRamp" / "manifest.csv"
    old = pd.read_csv(path, dtype=str, keep_default_na=False).replace({"status": {"size_mismatch": "ok"}})
    old.to_csv(path, index=False)
    (stubbed["tmp"] / "out" / "CurbRamp" / old[old.pano_id == "p3"].crop_path.iloc[0]).write_bytes(b"x")
    m = run_main(stubbed["tmp"], "--max-missing-frac", "0.4")
    assert set(m[m.pano_id == "p3"].status) == {"size_mismatch"} and (m.status == "ok").sum() == 3
    assert "Redoing 1 ok rows whose crop was cut from a store file of another frame" in capsys.readouterr().out


def test_cut_off_files_in_a_row_stop_a_run_but_not_its_resume(stubbed, monkeypatch):
    """A store staged at a wrong scale refuses every file: stop early. Rows already refused, or cut before the check,
    come back to back on a resume, and must not stop it."""
    monkeypatch.setattr(dg, "MAX_CONSECUTIVE_MISSING_PANOS", 3)
    out = stubbed["tmp"] / "out" / "CurbRamp"
    run_main(stubbed["tmp"])                                                # all ok: four panoramas
    m = pd.read_csv(out / "manifest.csv", dtype=str, keep_default_na=False)
    m.assign(pano_native_w="6656", pano_native_h="3328").to_csv(out / "manifest.csv", index=False)
    monkeypatch.setattr(dg, "read_store_panorama", cut_off_reader({"p3", "p4", "p5", "shared"}))
    for _ in range(2):                                                      # from old ok rows, then from refused ones
        with pytest.raises(SystemExit, match="100%"):
            run_main(stubbed["tmp"])
        assert set(pd.read_csv(out / "manifest.csv").status) == {"size_mismatch"}
    (out / "manifest.csv").unlink()
    with pytest.raises(SystemExit, match=r"3 panoramas in a row .*last: size_mismatch"):
        run_main(stubbed["tmp"])


def test_a_panorama_with_a_usable_label_is_no_outage(stubbed, monkeypatch):
    """One panorama's labels can disagree about its size: if its first is refused and its next is ok, the count of
    unusable panoramas in a row starts again."""
    write_city(stubbed["tmp"], [label(1, 4, 0, pano="shared"), label(2, 0, 3, pano="shared"), label(6, 0, 3, pano="zz")])
    seen = []

    def first_label_only(info, row):
        seen.append(row["label_id"])
        return row["label_id"] == seen[0]
    monkeypatch.setattr(dg, "size_mismatch", first_label_only)
    monkeypatch.setattr(dg, "MAX_CONSECUTIVE_MISSING_PANOS", 2)
    m = run_main(stubbed["tmp"], "--max-missing-frac", "0.9")
    assert m.status.tolist() == ["size_mismatch", "ok", "no_pano"]


def test_limit_over_an_existing_run_keeps_the_rows_beyond_it(stubbed):
    before = run_main(stubbed["tmp"])
    after = run_main(stubbed["tmp"], "--limit", "1")
    assert set(after.label_uid) == set(before.label_uid) and (after.status == "ok").all()


def test_city_key_is_part_of_the_path(tmp_path):
    """The same pano_id in two cities is two files; each label reads its own city's."""
    write_pano(tmp_path, "seattle-wa", "abcdef", bgr=(10, 10, 10))
    write_pano(tmp_path, "teaneck-nj", "abcdef", bgr=(240, 240, 240))
    a, ia = dg.read_store_panorama(str(tmp_path), "seattle-wa", "abcdef")
    b, ib = dg.read_store_panorama(str(tmp_path), "teaneck-nj", "abcdef")
    assert ia["pano_path"].endswith("seattle-wa/ab/abcdef.jpg") and ib["pano_path"].endswith("teaneck-nj/ab/abcdef.jpg")
    assert a.mean() < 50 < 200 < b.mean()


def test_missing_store_fails_fast(stubbed, monkeypatch):
    def no_download(*a, **k):
        raise AssertionError("labels were loaded before the store was checked")
    monkeypatch.setattr(dg, "load_city", no_download)
    with pytest.raises(SystemExit, match="is not a directory"):
        run_main(stubbed["tmp"], store=stubbed["tmp"] / "nope")
    unmarked = stubbed["tmp"] / "unmarked"
    (unmarked / CITY).mkdir(parents=True)
    with pytest.raises(SystemExit, match=r"no \.pano-store marker"):
        run_main(stubbed["tmp"], store=unmarked)
    with pytest.raises(SystemExit):  # argparse error: --pano-store is required unless --select-only
        dg.main(["--label_type", "CurbRamp", "--rawlabels-cache", str(stubbed["tmp"]), "--allow-cpu"])


def test_store_without_selected_city_directories_fails_before_depth(stubbed, monkeypatch):
    """City directories are checked after selection (only cities with a selected label need one), but before the
    depth model loads and before anything is written."""
    monkeypatch.setattr(dg, "load_depth_model", lambda e, d: pytest.fail("depth model loaded"))
    empty = mark_store(stubbed["tmp"] / "empty-store")
    (empty / "other-city").mkdir(parents=True)
    with pytest.raises(SystemExit, match="no directory for any selected city"):
        run_main(stubbed["tmp"], store=empty)
    assert not (stubbed["tmp"] / "out" / "deployment_priors.json").exists()


def test_empty_marker_is_accepted(stubbed):
    mark_store(stubbed["store"], contents="")
    run_main(stubbed["tmp"], "--limit", "1")
    run = json.loads((stubbed["tmp"] / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["pano_store_marker"] == ""


def _second_city(stubbed):
    """A selected city whose labels are in the rawLabels cache but which has no store directory."""
    pd.DataFrame([label(10, 0, 3, pano="q10")]).to_csv(stubbed["tmp"] / "other-city.csv", index=False)
    return ["--cities", f"{CITY},other-city"]


def test_absent_city_directory_is_fatal_even_on_a_limit_run(stubbed):
    for extra in ([], ["--limit", "2"]):
        with pytest.raises(SystemExit, match="no directory for other-city.*--allow-missing-cities"):
            run_main(stubbed["tmp"], *_second_city(stubbed), *extra)


def test_allow_missing_cities_makes_their_labels_no_pano(stubbed):
    m = run_main(stubbed["tmp"], *_second_city(stubbed), "--allow-missing-cities").set_index("label_uid")
    assert m.loc["other-city:10", "status"] == "no_pano"
    assert (m.drop(index="other-city:10").status == "ok").all()


def test_marker_gone_mid_run_is_fatal(stubbed, monkeypatch):
    """The startup check passes, then the store goes away: the first no_pano is checked against the marker and stops
    the run instead of writing a row."""
    remove_panos(stubbed["store"], ["p4"])  # read order p3, p4, p5, shared
    real_check = dg.check_pano_store

    def check_then_unmount(*a, **k):
        result = real_check(*a, **k)
        (stubbed["store"] / dg.PANO_STORE_MARKER).unlink()
        return result
    monkeypatch.setattr(dg, "check_pano_store", check_then_unmount)
    with pytest.raises(dg.PanoStoreUnavailable, match="marker"):
        run_main(stubbed["tmp"])
    m = pd.read_csv(stubbed["tmp"] / "out" / "CurbRamp" / "manifest.csv")
    assert "no_pano" not in set(m.status)


def test_dropped_mount_mid_run_is_fatal_not_no_pano(stubbed, monkeypatch):
    real_stat = dg.os.stat

    def dropped(path, *a, **k):
        if str(path).endswith("p4.jpg"):
            raise OSError(107, "Transport endpoint is not connected", str(path))
        return real_stat(path, *a, **k)
    monkeypatch.setattr(dg.os, "stat", dropped)
    with pytest.raises(dg.PanoStoreUnavailable):
        run_main(stubbed["tmp"])
    m = pd.read_csv(stubbed["tmp"] / "out" / "CurbRamp" / "manifest.csv")
    assert set(m.status) == {"ok"}  # p3 only; no row for p4


# ---------------------------------------------------------------- missing and unusable panoramas

def test_too_many_missing_panos_fails_the_run(stubbed):
    remove_panos(stubbed["store"], ["p4", "shared"])  # 3 of 5 labels' panos
    with pytest.raises(SystemExit, match="above --max-missing-frac 0.2"):
        run_main(stubbed["tmp"])
    run_main(stubbed["tmp"], "--max-missing-frac", "0.9")  # the same shrinkage, accepted explicitly


def test_consecutive_missing_panos_abort(stubbed, monkeypatch):
    remove_panos(stubbed["store"], ["p3", "p4", "p5", "shared"])  # the city directory stays, empty
    monkeypatch.setattr(dg, "MAX_CONSECUTIVE_MISSING_PANOS", 3)
    with pytest.raises(SystemExit, match=r"3 panoramas in a row.*Check the --pano-store path.*city directory names"):
        run_main(stubbed["tmp"])


def test_bad_pano_is_a_status(stubbed):
    for p in ("p3", "p4", "p5", "shared"):
        with open(dg.pano_store_path(str(stubbed["store"]), CITY, p), "wb") as f:
            f.write(b"\xff\xd8 truncated")
    with pytest.raises(SystemExit, match="no_pano/bad_pano"):  # all missing -> non-zero exit
        run_main(stubbed["tmp"])
    m = pd.read_csv(stubbed["tmp"] / "out" / "CurbRamp" / "manifest.csv")
    assert set(m.status) == {"bad_pano"} and m.pano_path.str.endswith(".jpg").all()


def test_legacy_manifest_is_redone_from_the_store(stubbed, monkeypatch, capsys):
    """A manifest from the tile fetcher (pano_zoom, no pano_path): its ok rows are stale and redone from the store,
    its incomplete_pano rows are retried, and a pano still missing is not a first-time failure for the
    consecutive-missing stop."""
    tmp = stubbed["tmp"]
    run_main(tmp)
    path = tmp / "out" / "CurbRamp" / "manifest.csv"
    old = pd.read_csv(path, dtype=str, keep_default_na=False)
    old.loc[old.pano_id.isin(["p3", "p4", "p5"]), "status"] = "incomplete_pano"
    old = old.drop(columns=["pano_path", "pano_native_w", "pano_native_h"]).assign(pano_zoom="4")
    old.to_csv(path, index=False)  # the old column set; the "shared" pano's two rows stay ok
    remove_panos(stubbed["store"], ["p3", "p4", "p5"])
    monkeypatch.setattr(dg, "MAX_CONSECUTIVE_MISSING_PANOS", 2)
    calls = stubbed["depth"].calls
    capsys.readouterr()
    m = run_main(tmp, "--max-missing-frac", "0.9")
    out = capsys.readouterr().out
    assert "Redoing 2 ok rows made by the removed tile fetcher" in out and "predate the pano store" in out
    assert stubbed["depth"].calls == calls + 2  # both pre-store crops re-rendered
    assert list(m.columns) == dg.MANIFEST_COLUMNS
    assert sorted(m.status) == ["no_pano"] * 3 + ["ok"] * 2
    assert m.loc[m.status == "ok", "pano_path"].str.endswith("shared.jpg").all()


# ---------------------------------------------------------------- split order

def test_assign_splits_order_is_deterministic():
    rng = np.random.default_rng(0)
    m = pd.DataFrame({"label_uid": [f"c:{i}" for i in range(40)], "city": "c",
                      "pano_id": [f"p{i // 2}" for i in range(40)],
                      "label_class": rng.choice(["correct", "incorrect"], 40), "status": "ok"})
    a = split_data.assign_splits(m, seed=5)
    b = split_data.assign_splits(m.sample(frac=1, random_state=1), seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert a.label_uid.tolist() == sorted(a.label_uid)


# ---------------------------------------------------------------- resume regressions (verification of 8975153)

def test_resume_after_one_missing_pano_passes(stubbed):
    """1 of 5 labels no_pano (20%, not above 0.2): the first run and a plain resume both exit 0. The resume retries
    only that label, which fails again, and is judged on the cumulative manifest (still 1 of 5)."""
    remove_panos(stubbed["store"], ["p3"])
    m = run_main(stubbed["tmp"])
    assert (m.status == "no_pano").sum() == 1 and len(m) == 5
    m = run_main(stubbed["tmp"])
    assert (m.status == "no_pano").sum() == 1 and len(m) == 5


def test_completed_run_rerun_has_nothing_to_do(stubbed, capsys):
    run_main(stubbed["tmp"])
    capsys.readouterr()
    run_main(stubbed["tmp"])
    assert "Nothing to do" in capsys.readouterr().out


def test_resume_does_not_count_previously_missing_panos_as_consecutive(tmp_path, monkeypatch):
    """Four missing panos among 20 with the consecutive limit at 3: the first run passes (they are spread out), and
    so does the resume, which reads exactly those four back to back."""
    rows = ([label(i, 0, 3, pano=f"p{i:02d}") for i in range(1, 11)]
            + [label(i, 5, 0, pano=f"p{i:02d}") for i in range(11, 21)])
    write_city(tmp_path, rows)
    store = make_store(tmp_path, rows)
    remove_panos(store, ["p02", "p05", "p08", "p12"])
    monkeypatch.setattr(dg, "PANO_SIZE", (2048, 1024))
    monkeypatch.setattr(dg, "load_depth_model", lambda e, d: FakeDepth())
    monkeypatch.setattr(dg, "MAX_CONSECUTIVE_MISSING_PANOS", 3)
    m = run_main(tmp_path, "--max-missing-frac", "0.9")
    assert len(m) == 20 and (m.status == "no_pano").sum() == 4
    m = run_main(tmp_path, "--max-missing-frac", "0.9")
    assert len(m) == 20 and (m.status == "no_pano").sum() == 4


def test_changed_package_commit_refuses_resume(stubbed, monkeypatch):
    run_main(stubbed["tmp"])
    monkeypatch.setattr(dg, "package_source", lambda dist="sidewalk-panorama-tools": "https://example@deadbeef")
    with pytest.raises(SystemExit, match="package_source"):
        run_main(stubbed["tmp"])
    run_main(stubbed["tmp"], "--force-reselect")


def test_changed_city_list_refuses_resume_and_keeps_crops(stubbed, capsys):
    """A city joining the listing stops a resume even when it adds no selected label (the selection hash is
    unchanged); --force-reselect then keeps every crop, unlike a settings change."""
    tmp = stubbed["tmp"]
    run_main(tmp)
    pd.DataFrame([{**label(1, 5, 0), "label_type": "Obstacle"}]).to_csv(tmp / "new-city.csv", index=False)
    # no store directory for new-city: it has no selected label, so none is needed
    listing = json.loads((tmp / "cities.json").read_text())
    listing["cities"].append({"city_id": "new-city", "visibility": "public",
                              "url": "https://sidewalk-new.cs.washington.edu"})
    (tmp / "cities.json").write_text(json.dumps(listing))
    with pytest.raises(SystemExit, match=r"city list changed \(added: new-city; removed: none\)"):
        run_main(tmp)
    run = json.loads((tmp / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["cities"] == [CITY]  # left untouched by the refusal
    capsys.readouterr()
    m = run_main(tmp, "--force-reselect")
    out = capsys.readouterr().out
    assert (m.status == "ok").all() and "skipped (already ok)': 5" in out
    assert "city list changed: {'added': ['new-city']" in out
    assert "no pano-store directory for new-city; none of their labels is selected" in out
    run = json.loads((tmp / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["cities"] == ["new-city", CITY] and run["city_source"]["from"] == "cache"


def test_master_era_cache_and_run_dir(stubbed, monkeypatch, capsys):
    """A run made before city discovery: the cache has CSVs but no cities.json. A plain resubmission stops without
    writing a listing into it (so data_generation.slurm's guard still fires) and without a live download; --cities with
    the old list resumes it offline, keeping every crop."""
    tmp = stubbed["tmp"]
    run_main(tmp)
    (tmp / "cities.json").unlink()  # now shaped like a master-era cache
    monkeypatch.setattr(dg, "_get_json", lambda url: pytest.fail("network"))
    with pytest.raises(SystemExit, match="before city discovery"):
        run_main(tmp)
    assert not (tmp / "cities.json").exists()
    capsys.readouterr()
    m = run_main(tmp, "--cities", CITY)  # the escape hatch: the old list, explicitly
    assert (m.status == "ok").all() and "skipped (already ok)': 5" in capsys.readouterr().out
    assert not (tmp / "cities.json").exists()


def test_store_needs_directories_only_for_cities_with_selected_labels(stubbed):
    pd.DataFrame([{**label(1, 0, 0), "label_type": "Obstacle"}]).to_csv(stubbed["tmp"] / "quiet-city.csv",
                                                                       index=False)
    m = run_main(stubbed["tmp"], "--cities", f"{CITY},quiet-city")  # no quiet-city directory, nothing selected there
    assert (m.status == "ok").all()


# Real Mapillary pano_ids are all digits (issue #72 review B1: read_csv made them int64 and the run crashed).
MLY_DB, MLY_NOPOSE, MLY_AI = "1792391791667719", "1065203879101102", "2001774006895864"


def non_gsv_rows():
    """One label per pose path of crop_pose.pose_for_row (issue #72), each on its own panorama, plus one label on an
    unsupported provider."""
    return [label(1, 4, 0, pano="gsvpano"),                                              # gsv_db
            {**label(2, 0, 3, pano=MLY_DB), "pano_source": "mapillary", "camera_pitch": 2.0,
             "camera_roll": -6.0},                                                       # mapillary_db, beta 0
            {**label(3, 4, 0, pano=MLY_NOPOSE), "pano_source": "mapillary", "camera_pitch": None},  # API, if a token
            {**label(4, 0, 3, pano="pmx"), "pano_source": "panoramax", "camera_pitch": -4.0,
             "camera_roll": 3.0},                                                        # panoramax_db, beta 1
            {**label(5, 4, 0, pano="pzero"), "pano_source": "panoramax", "camera_pitch": 0,
             "camera_roll": 0},                                                          # 0/0: unknown
            {**label(6, 0, 3, pano=MLY_AI, user=AI), "pano_source": "mapillary", "camera_pitch": 3.0,
             "camera_roll": 1.0},                                                        # AI: rig frame
            {**label(7, 4, 0, pano="ppitch"), "pano_source": "panoramax", "camera_pitch": 5.0,
             "camera_roll": None},                                                       # pitch only: offset
            {**label(8, 4, 0, pano="i3d"), "pano_source": "infra3d", "camera_pitch": 1.0},  # dropped
            label(9, 0, 3, pano="gsv2")]  # a fourth incorrect label, so the downsample keeps all four correct ones


#: The fixture's AI label toy-city:6 is on a panorama that draws 0.278 in the issue #79 holdout (seed 42), so the
#: default 0.5 would hold it out of training; the tests of its rig-frame render keep it in with a smaller fraction.
KEEP_NON_GSV_AI = ("--ai-holdout-frac", "0.25")


@pytest.fixture
def non_gsv(tmp_path, monkeypatch):
    rows = non_gsv_rows()
    write_city(tmp_path, rows)
    make_store(tmp_path, rows)
    monkeypatch.setattr(dg, "PANO_SIZE", (2048, 1024))
    monkeypatch.setattr(dg, "load_depth_model", lambda e, d: FakeDepth())
    calls = {}
    real = dg.create_perspective_crop

    def spy(depth_model, pano_rgb, x, y, **kw):
        calls[round(x * 8192)] = {"y": y, **{k: kw[k] for k in ("camera_pitch", "camera_roll", "apply_tilt", "beta")}}
        return real(depth_model, pano_rgb, x, y, **kw)
    monkeypatch.setattr(dg, "create_perspective_crop", spy)
    return tmp_path, calls


def test_non_gsv_labels_are_kept_and_posed_per_provider(non_gsv, capsys):
    """No Mapillary or Panoramax label is dropped for its provider; each one's pose, sign, beta and click offset are
    in the manifest, and the run record and summary count them per provider. An unsupported provider is dropped."""
    tmp, _ = non_gsv
    m = run_main(tmp, *KEEP_NON_GSV_AI).set_index("label_uid")
    assert (m.status == "ok").all() and len(m) == 8 and "toy-city:8" not in m.index
    got = {uid: (r.pose_source, r.tilt_applied, r.tilt_beta) for uid, r in m.iterrows()}
    assert got == {"toy-city:1": ("gsv_db", 1, 0.95), "toy-city:2": ("mapillary_db", 0, 0.0),
                   "toy-city:3": ("none", 0, 0.0), "toy-city:4": ("panoramax_db", 1, 1.0),
                   "toy-city:5": ("none", 0, 1.0), "toy-city:6": ("rig_frame", 0, 0.0),
                   "toy-city:7": ("panoramax_db", 0, 0.0), "toy-city:9": ("gsv_db", 1, 0.95)}
    # Package sign: pitch negated for both website-stored sources, roll as stored; GSV unchanged.
    assert (m.loc["toy-city:1", ["pose_pitch", "camera_pitch"]] == 2.0).all()
    assert m.loc["toy-city:2", "pose_pitch"] == -2.0 and m.loc["toy-city:2", "pose_roll"] == -6.0
    assert m.loc["toy-city:4", "pose_pitch"] == 4.0 and m.loc["toy-city:4", "pose_roll"] == 3.0
    assert m.loc["toy-city:2", "camera_pitch"] == 2.0  # the DB column itself is recorded as stored
    assert m.loc["toy-city:7", "click_lat_offset_deg"] == 5.0 and (m.drop("toy-city:7").click_lat_offset_deg.fillna(0)
                                                                   == 0).all()
    assert m.loc[["toy-city:3", "toy-city:5", "toy-city:6"], "pose_pitch"].isna().all()
    assert str(m.loc["toy-city:2", "pano_id"]) == MLY_DB  # the numeric id survived as a string
    run = json.loads((tmp / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["pose_counts"] == {
        "gsv": {"gsv_db/db": 2},
        "mapillary": {"mapillary_db/mapillary_click_rig_frame": 1, "none/mapillary_no_db_pose_api_off": 1,
                      "rig_frame/ai_label": 1},
        "panoramax": {"none/panoramax_zero_or_absent_pose": 1, "panoramax_db/level_frame_click": 1,
                      "panoramax_db/panoramax_pitch_only_click_offset": 1}}
    summary = capsys.readouterr().out.split("Processing complete.")[1]
    assert "dropped for unusable pano geometry (before selection): {'unsupported_source': 1}" in summary
    assert "'none/panoramax_zero_or_absent_pose': 1" in summary
    assert "('panoramax', 'panoramax_db'): 2" in summary


def test_each_rows_pose_and_beta_reach_the_renderer(non_gsv):
    """What create_perspective_crop is called with, per row: the per-source beta (not --tilt-beta) and pose, and the
    Panoramax pitch-only click moved back to the rig latitude."""
    tmp, calls = non_gsv
    run_main(tmp, "--tilt-beta", "0.9", *KEEP_NON_GSV_AI)
    y = 2600 / 4096
    want = {3010: (2.0, None, True, 0.9, y),                   # GSV: --tilt-beta reaches it
            3020: (-2.0, -6.0, True, 0.0, y),                  # Mapillary: pose known, beta 0 (rig-frame click)
            3030: (None, None, False, 0.0, y),
            3040: (4.0, 3.0, True, 1.0, y),                    # Panoramax, both angles: beta 1.0, not 0.9
            3050: (None, None, False, 0.0, y),
            3060: (None, None, False, 0.0, y),
            3070: (-5.0, None, True, 0.0, y + 5.0 / 180),      # pitch only: latitude shifted by pers:pitch
            3090: (2.0, None, True, 0.9, y)}
    got = {x: (c["camera_pitch"], c["camera_roll"], c["apply_tilt"], c["beta"], c["y"]) for x, c in calls.items()}
    assert got.keys() == want.keys()
    for x in want:
        assert got[x][:4] == want[x][:4] and got[x][4] == pytest.approx(want[x][4]), x


def _guard_run(tmp_path, monkeypatch, panoramax):
    """Two correct and two incorrect labels (so the downsample keeps all four): three GSV and the Panoramax label
    ``panoramax`` (label 3, correct), each on its own panorama, with the non_gsv fixture's renderer spy."""
    rows = [label(1, 4, 0, pano="g1"), label(2, 0, 3, pano="g2"), {**label(3, 4, 0, pano="pmx3"), **panoramax},
            label(4, 0, 3, pano="g4")]
    write_city(tmp_path, rows)
    make_store(tmp_path, rows)
    monkeypatch.setattr(dg, "PANO_SIZE", (2048, 1024))
    monkeypatch.setattr(dg, "load_depth_model", lambda e, d: FakeDepth())
    calls = {}
    real = dg.create_perspective_crop

    def spy(depth_model, pano_rgb, x, y, **kw):
        calls[round(x * 8192)] = y
        return real(depth_model, pano_rgb, x, y, **kw)
    monkeypatch.setattr(dg, "create_perspective_crop", spy)
    return calls


def test_panoramax_pose_past_the_tilt_cap_is_skipped_not_rendered(tmp_path, monkeypatch):
    """A Panoramax pose past MAX_POSE_TILT_DEG is not a rig pose, and the viewer levelled the click by it, so the
    label is skipped with its own status (not rendered uncorrected as ok) and the reason is counted (#72)."""
    calls = _guard_run(tmp_path, monkeypatch, {"pano_source": "panoramax", "camera_pitch": 50.0, "camera_roll": 3.0})
    m = run_main(tmp_path).set_index("label_uid")
    assert m.loc["toy-city:3", "status"] == crop_pose.OVER_TILT_STATUS
    assert (m.drop("toy-city:3").status == "ok").all() and len(m) == 4
    assert 3030 not in calls and sorted(calls) == [3010, 3020, 3040]
    assert not (tmp_path / "out" / "CurbRamp" / "correct" / "toy-city_3.webp").exists()
    assert (tmp_path / "out" / "CurbRamp" / "correct" / "toy-city_1.webp").exists()
    run = json.loads((tmp_path / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["pose_counts"]["panoramax"] == {"none/panoramax_db_over_tilt": 1}


def test_pitch_only_click_past_a_pole_is_skipped_without_an_error(tmp_path, monkeypatch, capsys):
    """A pitch-only offset that moves the click past a pole would make label_view raise; the label is skipped with
    its own status instead, so it never counts toward MAX_CONSECUTIVE_ERRORS and prints no traceback (#72)."""
    calls = _guard_run(tmp_path, monkeypatch, {"pano_source": "panoramax", "pano_y": 4090, "camera_pitch": 5.0,
                                               "camera_roll": None})
    monkeypatch.setattr(dg, "MAX_CONSECUTIVE_ERRORS", 1)
    m = run_main(tmp_path).set_index("label_uid")
    assert m.loc["toy-city:3", "status"] == crop_pose.PAST_POLE_STATUS
    assert (m.drop("toy-city:3").status == "ok").all() and len(m) == 4
    assert 3030 not in calls and sorted(calls) == [3010, 3020, 3040]
    assert not (tmp_path / "out" / "CurbRamp" / "correct" / "toy-city_3.webp").exists()
    assert "Traceback" not in capsys.readouterr().err


def test_a_skip_is_decided_before_the_panorama_is_read(tmp_path, monkeypatch):
    """A skipped label reads no panorama: its status is the skip even when its panorama is missing, so it never counts
    toward --max-missing-frac or the consecutive-missing stop, and a skip costs no decode (#72, PR #96 review)."""
    _guard_run(tmp_path, monkeypatch, {"pano_source": "panoramax", "camera_pitch": 50.0, "camera_roll": 3.0})
    remove_panos(tmp_path / "store", ["pmx3"])
    reads = []
    real_read = dg.read_store_panorama

    def spy(store_dir, city, pano_id):
        reads.append(pano_id)
        return real_read(store_dir, city, pano_id)
    monkeypatch.setattr(dg, "read_store_panorama", spy)
    m = run_main(tmp_path, "--max-missing-frac", "0").set_index("label_uid")
    assert m.loc["toy-city:3", "status"] == crop_pose.OVER_TILT_STATUS
    assert pd.isna(m.loc["toy-city:3", "pano_path"])  # nothing recorded from another label's panorama
    assert "pmx3" not in reads and sorted(reads) == ["g1", "g2", "g4"]
    assert (m.drop("toy-city:3").status == "ok").all()


def test_numeric_mapillary_pano_ids_beside_a_gsv_city(tmp_path, monkeypatch):
    """A city whose every pano_id is digits (all Mapillary) next to a GSV city: the ids stay strings, so the frame
    sorts by pano_id and the store path can take pano_id[:2] (review B1)."""
    mly = [{**label(i, 4 if i == 1 else 0, 0 if i == 1 else 3, pano=p), "pano_source": "mapillary",
            "camera_pitch": None} for i, p in enumerate([MLY_DB, MLY_NOPOSE, MLY_AI], start=1)]
    gsv = [label(i, 4 if i == 1 else 0, 0 if i == 1 else 3) for i in (1, 2, 3)]
    write_city(tmp_path, gsv)
    pd.DataFrame(mly).to_csv(tmp_path / "mly-city.csv", index=False)
    (tmp_path / dg.CITIES_CACHE_FILE).write_text(json.dumps({"fetched_on": "2026-10-28", "url": dg.CITIES_API,
        "cities": [{"city_id": c, "visibility": "public", "url": f"https://sidewalk-{c}.cs.washington.edu"}
                   for c in (CITY, "mly-city")]}))
    store = make_store(tmp_path, gsv)
    (store / "mly-city").mkdir()
    for r in mly:
        write_pano(store, "mly-city", r["pano_id"])
    monkeypatch.setattr(dg, "PANO_SIZE", (2048, 1024))
    monkeypatch.setattr(dg, "load_depth_model", lambda e, d: FakeDepth())
    run_main(tmp_path)
    m = pd.read_csv(tmp_path / "out" / "CurbRamp" / "manifest.csv", dtype=str)
    assert (m.status == "ok").all() and len(m) == 6
    assert set(m.loc[m.city == "mly-city", "pano_id"]) == {MLY_DB, MLY_NOPOSE, MLY_AI}
    assert dg.load_city("mly-city", cache_dir=str(tmp_path))["pano_id"].tolist() == [MLY_DB, MLY_NOPOSE, MLY_AI]


class _GraphSession:
    """A stand-in for requests.Session answering the Graph API with the Richmond doctest rotation."""
    calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        _GraphSession.calls.append((url, headers["Authorization"]))

        class Resp:
            status_code = 200
            text = ""

            def json(self):
                return {"id": url.rsplit("/", 1)[1],
                        "computed_rotation": [1.3857263583832, 0.71804330335161, -0.58250746512038]}
        return Resp()


def test_mapillary_api_pose_is_fetched_once_and_cached(non_gsv, monkeypatch, capsys):
    """With a token, the Mapillary label without a DB pose gets the Graph API rotation as its recorded pose (crop
    still uncorrected: beta 0); the answer is cached, so a re-run makes no call. The token is never printed."""
    tmp, _ = non_gsv
    _GraphSession.calls = []
    monkeypatch.setattr("requests.Session", _GraphSession)
    monkeypatch.setattr(dg.crop_pose, "API_PAUSE_S", 0)
    monkeypatch.setenv("TOY_MLY_TOKEN", "sekrit-token")
    m = run_main(tmp, "--mapillary-token-env", "TOY_MLY_TOKEN").set_index("label_uid")
    assert _GraphSession.calls == [(f"https://graph.mapillary.com/{MLY_NOPOSE}", "OAuth sekrit-token")]
    r = m.loc["toy-city:3"]
    assert r.pose_source == "mapillary_api" and r.tilt_applied == 0 and r.tilt_beta == 0.0
    assert (round(r.pose_pitch, 4), round(r.pose_roll, 4)) == (-2.2318, -6.355)
    cache = (tmp / "out" / "CurbRamp" / dg.crop_pose.MAPILLARY_CACHE_FILE).read_text()
    assert "sekrit" not in cache and "sekrit" not in capsys.readouterr().out
    run = json.loads((tmp / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["settings"]["mapillary_api"] is True
    run_main(tmp, "--mapillary-token-env", "TOY_MLY_TOKEN")
    assert len(_GraphSession.calls) == 1  # answered from the cache


def test_a_token_that_no_row_needs_does_not_invalidate_the_run(stubbed, monkeypatch, capsys):
    """--mapillary-token-env on a run with no Mapillary label lacking a DB pose makes no call and records
    mapillary_api false, so adding it to a resubmission keeps every crop (review S7)."""
    tmp = stubbed["tmp"]
    run_main(tmp)
    monkeypatch.setattr("requests.Session", lambda: pytest.fail("no lookup was needed"))
    monkeypatch.setenv("TOY_MLY_TOKEN", "t")
    capsys.readouterr()
    m = run_main(tmp, "--mapillary-token-env", "TOY_MLY_TOKEN")
    assert (m.status == "ok").all() and "skipped (already ok)': 5" in capsys.readouterr().out
    run = json.loads((tmp / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["settings"]["mapillary_api"] is False


def test_mapillary_api_failures_stop_before_any_crop(non_gsv, monkeypatch):
    tmp, _ = non_gsv

    class Session:
        def get(self, *a, **k):
            raise ConnectionError("down")
    monkeypatch.setattr("requests.Session", Session)
    monkeypatch.setenv("TOY_MLY_TOKEN", "t")
    with pytest.raises(SystemExit, match="1 Mapillary Graph API lookups got no answer"):
        run_main(tmp, "--mapillary-token-env", "TOY_MLY_TOKEN")
    assert not list((tmp / "out" / "CurbRamp").glob("*/*.webp"))
    monkeypatch.delenv("TOY_MLY_TOKEN")
    with pytest.raises(SystemExit, match="TOY_MLY_TOKEN: that environment variable is unset"):
        run_main(tmp, "--mapillary-token-env", "TOY_MLY_TOKEN")


def test_priors_are_not_written_on_a_refused_resume(stubbed):
    tmp = stubbed["tmp"]
    run_main(tmp)
    priors = tmp / "out" / "deployment_priors.json"
    assert priors.exists()
    priors.unlink()
    with pytest.raises(SystemExit, match="Refusing to resume"):
        run_main(tmp, "--tilt-beta", "0.5")
    assert not priors.exists()


def test_including_ai_labels_keeps_the_human_crops(stubbed):
    """Turning on --include-ai-labels is a selection change (it needs --force-reselect), not a settings change: the
    human-authored crops still selected are kept and only the AI-authored labels are rendered. (This fixture's only
    AI label is incorrect, so no human correct label is displaced from the downsample.)"""
    tmp = stubbed["tmp"]
    first = run_main(tmp, ai=False)
    assert (first.author == "human").all()
    with pytest.raises(SystemExit, match=r"the selection changed") as refused:
        run_main(tmp)
    assert "settings changed" not in str(refused.value)  # no longer a crop setting
    calls = stubbed["depth"].calls
    again = run_main(tmp, "--force-reselect").set_index("label_uid")
    assert set(first.label_uid) <= set(again.index)  # every human row kept
    added = set(again.index) - set(first.label_uid)
    assert added and (again.loc[sorted(added), "author"] == "ai").all()
    assert stubbed["depth"].calls == calls + len(added)  # no human crop redone
    run = json.loads((tmp / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["settings"]["include_ai_labels"] is True  # still recorded, as provenance


def test_excluding_ai_labels_again_drops_only_the_ai_rows(stubbed):
    """The reverse flip: the AI rows leave the manifest and nothing is rendered."""
    tmp = stubbed["tmp"]
    first = run_main(tmp)
    assert (first.author == "ai").any()
    calls = stubbed["depth"].calls
    again = run_main(tmp, "--force-reselect", ai=False)
    assert stubbed["depth"].calls == calls
    assert sorted(again.label_uid) == sorted(first.label_uid[first.author == "human"])


def _expert_only_labels(stubbed):
    """Five margin labels plus two that only an expert (``ex``) voted on."""
    rows = [label(1, 4, 0, pano="shared"), label(2, 0, 3, pano="shared"), label(3, 0, 3),
            label(4, 0, 4, user=AI), label(5, 5, 0), label(6, 0, 0), label(7, 0, 0)]
    no = json.dumps([{"user_id": "ex", "validation": "Disagree", "validator_type": "Human"}])
    rows[5]["validations"] = rows[6]["validations"] = no
    write_city(stubbed["tmp"], rows)
    for r in rows[5:]:
        write_pano(stubbed["store"], CITY, r["pano_id"])

def test_setting_experts_is_a_selection_change(stubbed, monkeypatch, capsys):
    """EXPERTS adds labels, so setting or unsetting it changes the selection, not a crop setting."""
    monkeypatch.delenv("EXPERTS", raising=False)
    _expert_only_labels(stubbed)
    first = run_main(stubbed["tmp"])
    monkeypatch.setenv("EXPERTS", "someone=ex")
    with pytest.raises(SystemExit, match="the selection changed") as e:
        run_main(stubbed["tmp"])
    assert "settings changed" not in str(e.value)
    calls = stubbed["depth"].calls
    again = run_main(stubbed["tmp"], "--force-reselect")
    assert set(first.label_uid) <= set(again.label_uid)
    assert stubbed["depth"].calls == calls + 2
    monkeypatch.delenv("EXPERTS")
    with pytest.raises(SystemExit, match="the selection changed"):
        run_main(stubbed["tmp"])


def test_fixed_crop_size_skips_depth_and_is_recorded(stubbed, monkeypatch):
    def no_depth_model(encoder, device):
        raise RuntimeError("the depth model was loaded for fixed-size crops")
    monkeypatch.setattr(dg, "load_depth_model", no_depth_model)
    m = run_main(stubbed["tmp"], "--fixed-crop-half-px", "300").set_index("label_uid")
    assert (m.status == "ok").all() and (m.crop_half_px == 300).all() and m.depth_m.isna().all()
    assert (m.clipped == 0).all()
    assert m.loc["toy-city:4", "author"] == "ai" and m.loc["toy-city:4", "tilt_applied"] == 0
    assert (m.loc[m.author == "human", "tilt_applied"] == 1).all()  # tilt correction still applies
    assert stubbed["depth"].calls == 0
    crop = np.asarray(Image.open(stubbed["tmp"] / "out" / "CurbRamp" / m.crop_path.iloc[0]).convert("RGB"))
    assert np.allclose(crop[crop.shape[0] // 2, crop.shape[1] // 2], PANO_BGR[::-1], atol=3)  # saved as RGB
    run = json.loads((stubbed["tmp"] / "out" / "CurbRamp" / "generation_run.json").read_text())
    assert run["settings"] == {"tilt_beta": 0.95, "renderer": "numpy", "include_ai_labels": True,
                               "package_source": dg.package_source(), "source_beta": {"mapillary": 0.0,
                                                                                      "panoramax": 1.0},
                               "mapillary_api": False, "fixed_crop_half_px": 300}
    assert run["fixed_crop_half_px"] == 300 and "depth_encoder" not in run  # no unused encoder in the record


def test_resume_refuses_switching_between_depth_and_fixed_sizing(stubbed):
    tmp = stubbed["tmp"]
    run_main(tmp)
    with pytest.raises(SystemExit, match=r"fixed_crop_half_px None -> 300"):
        run_main(tmp, "--fixed-crop-half-px", "300")
    m = run_main(tmp, "--fixed-crop-half-px", "300", "--force-reselect")
    assert (m.crop_half_px == 300).all() and m.depth_m.isna().all()  # every depth-sized row redone
    with pytest.raises(SystemExit, match=r"fixed_crop_half_px 300 -> None"):
        run_main(tmp)
    calls = stubbed["depth"].calls
    m = run_main(tmp, "--force-reselect")
    assert (m.crop_half_px == int(6100 / DEPTH_AT_CENTRE)).all() and np.allclose(m.depth_m, DEPTH_AT_CENTRE)
    assert stubbed["depth"].calls == calls + len(m)  # and every fixed-size row


def test_depth_encoder_does_not_block_a_fixed_size_resume(stubbed):
    tmp = stubbed["tmp"]
    run_main(tmp, "--fixed-crop-half-px", "300")
    run_path = tmp / "out" / "CurbRamp" / "generation_run.json"
    run_main(tmp, "--fixed-crop-half-px", "300", "--depth-encoder", "vitl")  # unused, so no refusal
    run = json.loads(run_path.read_text())  # a record that still names the encoder (written before it was dropped)
    run["settings"].update(depth_encoder="vitb", depth_dataset="vkitti")
    run_path.write_text(json.dumps(run))
    m = run_main(tmp, "--fixed-crop-half-px", "300", "--depth-encoder", "vitl")
    assert (m.crop_half_px == 300).all()
    with pytest.raises(SystemExit, match=r"fixed_crop_half_px 300 -> 200"):
        run_main(tmp, "--fixed-crop-half-px", "200")


@pytest.mark.parametrize("half", ["0", "-5", str(dg.VIEW_SIZE // 2 + 1), "5000"])
def test_fixed_crop_size_must_be_inside_the_view(stubbed, half):
    with pytest.raises(SystemExit, match=f"must be 1 to {dg.VIEW_SIZE // 2}"):
        run_main(stubbed["tmp"], "--fixed-crop-half-px", half)


def test_largest_fixed_crop_size_is_accepted(stubbed):
    # Half the view is the whole view, unclipped (centre_crop clips only past the edge).
    m = run_main(stubbed["tmp"], "--fixed-crop-half-px", str(dg.MAX_FIXED_CROP_HALF_PX), "--limit", "1")
    assert m.status.tolist() == ["ok"] and m.clipped.tolist() == [0]


# --- the AI-label holdout carved before selection (issue #79) --------------------------------------------------------

import ai_label_holdout  # noqa: E402

AI_UID = "toy-city:4"  # the fixture's only AI-authored label (incorrect), alone on panorama p4
AI_DRAW = ai_label_holdout.holdout_fraction(42, "toy-city:p4")  # 0.921...: kept in training at the default 0.5


def _frac_holding(held):
    """A --ai-holdout-frac just above (held) or just below (kept) the fixture AI label's draw."""
    return str(min(AI_DRAW + 1e-6, 0.999999) if held else max(AI_DRAW - 1e-6, 1e-6))


def _run_record(tmp):
    return json.loads((tmp / "out" / "CurbRamp" / "generation_run.json").read_text())


def test_ai_label_held_out_never_reaches_the_manifest(stubbed):
    tmp = stubbed["tmp"]
    m = run_main(tmp, "--ai-holdout-frac", _frac_holding(True))
    assert AI_UID not in set(m.label_uid) and (m.author == "human").all()
    held = pd.read_csv(tmp / "out" / "CurbRamp" / ai_label_holdout.HOLDOUT_FILE, dtype=str)
    assert held.label_uid.tolist() == [AI_UID] and held.label_class.tolist() == ["incorrect"]
    rec = _run_record(tmp)["ai_labels"]
    assert rec["policy"] == "included_tagged"
    assert rec["holdout_counts"] == {"toy-city": {"correct": 0, "incorrect": 1}} and rec["included_counts"] == {}
    assert rec["eligible_ai_counts"] == {"toy-city": {"correct": 0, "incorrect": 1}}
    import hashlib
    assert rec["holdout_sha256"] == hashlib.sha256(
        (tmp / "out" / "CurbRamp" / ai_label_holdout.HOLDOUT_FILE).read_bytes()).hexdigest()


def test_ai_label_kept_in_training_is_counted_and_the_holdout_file_is_empty(stubbed):
    tmp = stubbed["tmp"]
    m = run_main(tmp, "--ai-holdout-frac", _frac_holding(False)).set_index("label_uid")
    assert m.loc[AI_UID, "author"] == "ai"
    held = pd.read_csv(tmp / "out" / "CurbRamp" / ai_label_holdout.HOLDOUT_FILE)
    assert len(held) == 0 and list(held.columns) == ai_label_holdout.HOLDOUT_COLUMNS
    rec = _run_record(tmp)["ai_labels"]
    assert rec["included_counts"] == {"toy-city": {"correct": 0, "incorrect": 1}} and rec["holdout_counts"] == {}


def test_excluded_policy_still_writes_the_holdout_and_keeps_the_selection_hash(stubbed):
    """Without --include-ai-labels the holdout is carved anyway (both ablation arms score one set), and since the
    selection would have dropped those rows, the selection hash is what it was before issue #79."""
    tmp = stubbed["tmp"]
    run_main(tmp, "--ai-holdout-frac", _frac_holding(True), ai=False)
    rec = _run_record(tmp)
    assert rec["ai_labels"]["policy"] == "excluded" and rec["ai_labels"]["included_counts"] == {}
    assert rec["ai_labels"]["holdout_counts"] == {"toy-city": {"correct": 0, "incorrect": 1}}
    # the selection hash a pre-#79 run computes: human-authored eligible labels through the unchanged selection
    raw = pd.read_csv(tmp / f"{CITY}.csv").assign(city=CITY)
    eligible, _ = dg.eligible_labels(raw, "CurbRamp")
    sel = dg.select_training_labels(eligible, seed=42)
    sel["label_uid"] = sel.city + ":" + sel.label_id.astype(str)
    assert rec["selection_sha256"] == dg.selection_hash(sel)
    # and moving the fraction under `excluded` is no selection change: the resume goes through without a refusal
    run_main(tmp, "--ai-holdout-frac", _frac_holding(False), ai=False)
    assert _run_record(tmp)["ai_labels"]["holdout_counts"] == {}


def test_changing_the_fraction_with_ai_labels_included_is_a_selection_change_not_a_setting(stubbed):
    tmp = stubbed["tmp"]
    run_main(tmp, "--ai-holdout-frac", _frac_holding(False))
    with pytest.raises(SystemExit, match="the selection changed") as refused:
        run_main(tmp, "--ai-holdout-frac", _frac_holding(True))
    assert "settings changed" not in str(refused.value)
    calls = stubbed["depth"].calls
    m = run_main(tmp, "--ai-holdout-frac", _frac_holding(True), "--force-reselect")
    assert AI_UID not in set(m.label_uid) and stubbed["depth"].calls == calls  # nothing re-rendered
    assert "ai_holdout_frac" not in _run_record(tmp)["settings"]  # provenance lives in ["ai_labels"]
    assert _run_record(tmp)["ai_labels"]["holdout_frac"] == float(_frac_holding(True))


def test_select_only_prints_the_holdout_and_writes_no_file(stubbed, capsys):
    tmp = stubbed["tmp"]
    dg.main(["--label_type", "CurbRamp", "--rawlabels-cache", str(tmp), "--out", str(tmp / "out"), "--select-only",
             "--include-ai-labels", "--ai-holdout-frac", _frac_holding(True)])
    out = capsys.readouterr().out
    assert out.count("AI-label holdout (issue #79): 1 AI-authored labels held out") == 1  # printed once, by apply
    assert not (tmp / "out" / "CurbRamp" / ai_label_holdout.HOLDOUT_FILE).exists()


@pytest.mark.parametrize("bad", ["1", "1.5", "-0.2"])
def test_holdout_fraction_outside_the_open_interval_is_a_usage_error(stubbed, bad, capsys):
    with pytest.raises(SystemExit):
        run_main(stubbed["tmp"], "--ai-holdout-frac", bad)
    assert "at least 0 and below 1" in capsys.readouterr().err


def test_limit_does_not_shrink_the_recorded_included_counts(stubbed):
    """included_counts counts the selection before --limit: a smoke run must not misreport what training got."""
    tmp = stubbed["tmp"]
    m = run_main(tmp, "--limit", "1")
    assert len(m) == 1
    rec = _run_record(tmp)["ai_labels"]
    assert rec["included_counts"] == {"toy-city": {"correct": 0, "incorrect": 1}}  # AI label kept (draw 0.92)


def test_fraction_zero_reproduces_the_pre_holdout_selection(stubbed):
    """--ai-holdout-frac 0 keeps every AI label in an included run (pre-#79 selection) and still records it."""
    tmp = stubbed["tmp"]
    m = run_main(tmp, "--ai-holdout-frac", "0")
    assert AI_UID in set(m.label_uid)
    rec = _run_record(tmp)["ai_labels"]
    assert rec["holdout_frac"] == 0 and rec["holdout_counts"] == {}
    assert rec["included_counts"] == {"toy-city": {"correct": 0, "incorrect": 1}}
    assert len(pd.read_csv(tmp / "out" / "CurbRamp" / ai_label_holdout.HOLDOUT_FILE)) == 0
# ---------------------------------------------------------------- --job-window-crops (issue #53, job_crop.py)

JOB_W, JOB_H = 512, 256  # the recorded frame of the job-crop fixture's labels AND its store files, as the backend needs


def job_label(i, agree, disagree, user="u", pano=None, x=None, y=170, w=JOB_W, h=JOB_H):
    return {**label(i, agree, disagree, user=user, pano=pano), "pano_x": 200 + 20 * i if x is None else x,
            "pano_y": y, "pano_width": w, "pano_height": h}


@pytest.fixture
def job_store(tmp_path, monkeypatch):
    """The ``stubbed`` labels in a frame that matches their 512x256 store files (the stubbed store's 64x32 files
    would all be ``dims_mismatch``), one label near the seam and one near the bottom pole; the depth model must never
    load."""
    import job_crop
    rows = [job_label(1, 4, 0, pano="shared"), job_label(2, 0, 3, pano="shared", x=5),
            job_label(3, 0, 3, y=250), job_label(4, 0, 4, user=AI), job_label(5, 5, 0)]
    write_city(tmp_path, rows)
    store = mark_store(tmp_path / "store")
    for pano_id in {r["pano_id"] for r in rows}:
        write_pano(store, CITY, pano_id, size=(JOB_W, JOB_H))
    monkeypatch.setattr(dg, "PANO_SIZE", (JOB_W, JOB_H))
    monkeypatch.setattr(job_crop, "_NATIVE_CACHE", {"path": None, "img": None})

    def no_depth_model(encoder, device):
        raise RuntimeError("the depth model was loaded for job-window crops")
    monkeypatch.setattr(dg, "load_depth_model", no_depth_model)
    return {"tmp": tmp_path, "store": store, "rows": rows}


def _job_out(tmp):
    return tmp / "out" / "CurbRamp"


def test_job_window_crops_cut_the_backend_window_and_record_it(job_store):
    import job_crop
    tmp = job_store["tmp"]
    m = run_main(tmp, "--job-window-crops").set_index("label_uid")
    assert (m.status == "ok").all() and len(m) == 5
    assert m.depth_m.isna().all() and (m.tilt_applied == 0).all()  # no depth, no tilt correction on this path
    for r in job_store["rows"]:
        box, _ = job_crop.window_for(r["pano_x"], r["pano_y"], JOB_W, JOB_H)
        uid = f"{CITY}:{r['label_id']}"
        assert m.loc[uid, "crop_half_px"] == box.width // 2 and m.loc[uid, "clipped"] == int(box.shifted)
        crop = np.asarray(Image.open(_job_out(tmp) / m.loc[uid, "crop_path"]).convert("RGB"))
        assert crop.shape[:2] == (box.height, box.width)  # 3:2, stored at its own size (narrower than 1440)
        assert abs(box.width / box.height - 1.5) < 0.02
        assert np.allclose(crop[box.height // 2, box.width // 2], PANO_BGR[::-1], atol=3)  # saved as RGB
    assert m.loc[f"{CITY}:3", "clipped"] == 1  # y = 250 of 256: shifted off the bottom pole
    run = json.loads((_job_out(tmp) / "generation_run.json").read_text())
    assert run["settings"] == {"tilt_beta": 0.95, "include_ai_labels": True,  # no renderer: no view is rendered
                               "package_source": dg.package_source(), "source_beta": {"mapillary": 0.0,
                                                                                      "panoramax": 1.0},
                               "mapillary_api": False, "job_window_crops": True}
    assert run["job_window_crops"] is True and "depth_encoder" not in run and "fixed_crop_half_px" not in run
    side = pd.read_csv(_job_out(tmp) / job_crop.SIDECAR_FILE)
    assert list(side.columns) == job_crop.SIDECAR_COLUMNS
    assert sorted(side.label_uid) == sorted(m.index) and side.label_uid.is_unique
    seam = side.set_index("label_uid").loc[f"{CITY}:2"]
    assert seam.left + seam.width > JOB_W  # x = 5 wraps across the seam
    assert (side.pano_native_w == JOB_W).all() and (side.rule_version == job_crop.RULE_VERSION).all()


def test_job_window_crops_skip_what_the_backend_skips(job_store, capsys):
    tmp = job_store["tmp"]
    rows = job_store["rows"] + [job_label(6, 0, 3, y=JOB_H),  # pano_y == height: kept by valid_geometry, out of frame
                                job_label(7, 0, 3, w=2 * JOB_W, h=2 * JOB_H)]  # placed on a frame of another size
    write_city(tmp, rows)
    for pano_id in ("p6", "p7"):
        write_pano(job_store["store"], CITY, pano_id, size=(JOB_W, JOB_H))
    m = run_main(tmp, "--job-window-crops").set_index("label_uid")
    assert m.loc[f"{CITY}:6", "status"] == "out_of_frame" and m.loc[f"{CITY}:7", "status"] == "dims_mismatch"
    assert (m.drop([f"{CITY}:6", f"{CITY}:7"]).status == "ok").all()
    out = capsys.readouterr().out
    assert "'out_of_frame': 1" in out and "'dims_mismatch': 1" in out
    side = pd.read_csv(_job_out(tmp) / "job_crops.csv")
    assert f"{CITY}:6" not in set(side.label_uid) and f"{CITY}:7" not in set(side.label_uid)
    split = split_data.assign_splits(pd.read_csv(_job_out(tmp) / "manifest.csv"))
    assert set(split.label_uid) == set(m.index[m.status == "ok"])  # skipped rows never reach a split


def test_job_window_crops_resume_rules(job_store):
    tmp = job_store["tmp"]
    run_path = _job_out(tmp) / "generation_run.json"
    run_main(tmp, "--job-window-crops")
    side = _job_out(tmp) / "job_crops.csv"
    before = side.read_text()
    run_main(tmp, "--job-window-crops")  # plain resume: every ok row kept, nothing appended
    assert side.read_text() == before
    run_main(tmp, "--job-window-crops", "--depth-encoder", "vitl")  # no depth: the encoder cannot block it
    with pytest.raises(SystemExit, match=r"job_window_crops True -> None"):
        run_main(tmp)
    with pytest.raises(SystemExit, match=r"fixed_crop_half_px None -> 300.*job_window_crops True -> None"):
        run_main(tmp, "--fixed-crop-half-px", "300")
    assert json.loads(run_path.read_text())["job_window_crops"] is True  # a refused resume keeps the record


def test_depth_run_refuses_to_resume_as_job_crops_until_forced(stubbed, monkeypatch):
    import job_crop
    tmp = stubbed["tmp"]
    run_main(tmp)
    with pytest.raises(SystemExit, match=r"job_window_crops None -> True"):
        run_main(tmp, "--job-window-crops")
    monkeypatch.setattr(job_crop, "_NATIVE_CACHE", {"path": None, "img": None})
    calls = stubbed["depth"].calls
    with pytest.raises(SystemExit, match="No crops"):  # the stubbed store's 64x32 files are not the 8192x4096 frame
        run_main(tmp, "--job-window-crops", "--force-reselect")
    m = pd.read_csv(tmp / "out" / "CurbRamp" / "manifest.csv")
    assert stubbed["depth"].calls == calls and len(m) == 5 and (m.status == "dims_mismatch").all()  # all redone


def test_job_window_crops_and_fixed_size_are_exclusive(job_store):
    with pytest.raises(SystemExit, match="two different crop geometries; pass one"):
        run_main(job_store["tmp"], "--job-window-crops", "--fixed-crop-half-px", "300")


def test_job_window_crops_force_reselect_rewrites_the_sidecar(job_store):
    tmp = job_store["tmp"]
    run_main(tmp, "--job-window-crops")
    run_main(tmp, "--job-window-crops", "--tilt-beta", "0.5", "--force-reselect")  # a setting changed: all redone
    side = pd.read_csv(_job_out(tmp) / "job_crops.csv")
    assert len(side) == 5 and side.label_uid.is_unique


def test_job_window_crops_need_no_gpu_and_no_allow_cpu(job_store, monkeypatch):
    def no_device(allow_cpu):
        raise AssertionError("resolve_device was called for job-window crops")
    monkeypatch.setattr(dg, "resolve_device", no_device)
    tmp = job_store["tmp"]
    dg.main(["--label_type", "CurbRamp", "--rawlabels-cache", str(tmp), "--out", str(tmp / "out"),
             "--pano-store", str(tmp / "store"), "--include-ai-labels", "--job-window-crops"])  # no --allow-cpu
    assert (pd.read_csv(_job_out(tmp) / "manifest.csv").status == "ok").all()


def test_job_window_resume_ignores_the_renderer_and_package_commit(job_store, monkeypatch):
    tmp = job_store["tmp"]
    run_main(tmp, "--job-window-crops")
    run_path = _job_out(tmp) / "generation_run.json"
    run = json.loads(run_path.read_text())  # as if the first run was a CPU smoke on another panorama-tools commit
    run["settings"].update(renderer="numpy", package_source="old@abc")
    run_path.write_text(json.dumps(run))
    before = (_job_out(tmp) / "job_crops.csv").read_text()
    run_main(tmp, "--job-window-crops")  # no refusal, every ok row kept
    assert (_job_out(tmp) / "job_crops.csv").read_text() == before


def test_fixed_size_resume_still_compares_the_renderer(stubbed):
    tmp = stubbed["tmp"]
    run_main(tmp, "--fixed-crop-half-px", "300")
    run_path = tmp / "out" / "CurbRamp" / "generation_run.json"
    run = json.loads(run_path.read_text())
    run["settings"]["renderer"] = "torch"
    run_path.write_text(json.dumps(run))
    with pytest.raises(SystemExit, match=r"renderer 'torch' -> 'numpy'"):  # fixed-size crops ARE rendered views
        run_main(tmp, "--fixed-crop-half-px", "300")


def test_depth_rerun_of_a_job_dir_removes_the_stale_sidecar(job_store, monkeypatch):
    tmp = job_store["tmp"]
    run_main(tmp, "--job-window-crops")
    assert (_job_out(tmp) / "job_crops.csv").exists()
    monkeypatch.setattr(dg, "load_depth_model", lambda encoder, device: FakeDepth())
    m = run_main(tmp, "--force-reselect")
    assert (m.status == "ok").all() and m.depth_m.notna().all()
    assert not (_job_out(tmp) / "job_crops.csv").exists()


def test_job_window_crops_are_never_skipped_for_a_panoramax_pose(tmp_path, monkeypatch):
    """--job-window-crops cuts the backend's window from the native file and uses neither the pose nor the click
    offset, so a Panoramax pose past the tilt cap is cut like any other label there (#72, decision 4)."""
    import job_crop
    rows = [job_label(1, 4, 0, pano="g1"), job_label(2, 0, 3, pano="g2"),
            {**job_label(3, 4, 0, pano="pmx3"), "pano_source": "panoramax", "camera_pitch": 50.0, "camera_roll": 3.0},
            job_label(4, 0, 3, pano="g4")]
    write_city(tmp_path, rows)
    store = mark_store(tmp_path / "store")
    for pano_id in {r["pano_id"] for r in rows}:
        write_pano(store, CITY, pano_id, size=(JOB_W, JOB_H))
    monkeypatch.setattr(dg, "PANO_SIZE", (JOB_W, JOB_H))
    monkeypatch.setattr(job_crop, "_NATIVE_CACHE", {"path": None, "img": None})
    m = run_main(tmp_path, "--job-window-crops").set_index("label_uid")
    assert (m.status == "ok").all() and len(m) == 4
    assert m.loc["toy-city:3", "pose_source"] == "none"  # the pose was still refused, and recorded as such
    assert (_job_out(tmp_path) / "correct" / "toy-city_3.webp").exists()
