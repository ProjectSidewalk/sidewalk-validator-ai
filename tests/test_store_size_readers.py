"""Every script that cuts pixels out of the pano store refuses a file that isn't the whole panorama, and says how many
(issue #144). The rule itself is tested in test_generation_run.py; here each reader runs on real files.

The store: ``whole`` (8192x4096), ``cut`` (6656x3328, the 13:16 cut at half the real size), ``copy`` (a 4096x2048 resized
copy), and no file for ``gone``. Every label records 8192x4096, except label 4, on ``cut`` too, which records the cut size: one panorama's labels
can disagree, so a check per panorama would be wrong for one of them."""
import contextlib
import json
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

import data_generation as dg
from test_generation_run import mark_store, write_pano

REPO = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO, "analysis"))
CITY = "toy-city"
SIZES = {"whole": (8192, 4096), "cut": (6656, 3328), "copy": (4096, 2048)}
LABELS = {1: ("whole", SIZES["whole"]), 2: ("cut", SIZES["whole"]), 3: ("copy", SIZES["whole"]), 4: ("cut", SIZES["cut"]),
          5: ("gone", SIZES["whole"])}
WANT = {f"{CITY}:1": "ok", f"{CITY}:2": "size_mismatch", f"{CITY}:3": "ok", f"{CITY}:4": "ok",
        f"{CITY}:5": "no_pano"}
REPORT = dg.size_report(1, 1)       # one refused, one used without proof: the 4096 copy; the missing one is neither


@pytest.fixture
def store(tmp_path, monkeypatch):
    """The store and the city's rawLabels export; views and depth are stubbed (the pixels don't matter here)."""
    s = mark_store(tmp_path / "store")
    for pano, size in SIZES.items():
        write_pano(s, CITY, pano, size=size)
    rows().drop(columns=["pano_path"]).to_csv(tmp_path / f"{CITY}.csv", index=False)
    monkeypatch.setattr(dg, "PANO_SIZE", (256, 128))
    monkeypatch.setattr(dg, "load_depth_model", lambda encoder, device: None)
    monkeypatch.setattr(dg, "render_label_view", lambda pano, *a, **k: (np.zeros((64, 64, 3), np.uint8), True))
    monkeypatch.setattr(dg, "create_perspective_crop", lambda *a, **k: (
        np.zeros((8, 8, 3), np.uint8), {"depth_m": 5.0, "crop_half_px": 4, "clipped": 0}))
    return s


def rows():
    return pd.DataFrame([{
        "label_uid": f"{CITY}:{i}", "city": CITY, "label_id": str(i), "pano_id": pano, "label_type": "CurbRamp",
        "pano_x": 1000 + i, "pano_y": 2000, "pano_width": w, "pano_height": h, "pano_source": "gsv", "author": "human",
        "user_id": "u", "label_class": "correct", "camera_pitch": 1.0, "camera_roll": 0.5, "validations": "[]",
        "severity": 1, "tags": "[]", "pano_path": f"/store/{CITY}/{pano[:2]}/{pano}.jpg"}
        for i, (pano, (w, h)) in LABELS.items()])


def statuses(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False).drop_duplicates("label_uid", keep="last")
    return dict(zip(d.label_uid, d.status))


def test_retype_crops(store, tmp_path, capsys):
    import retype
    rows().to_csv(tmp_path / "labels.csv", index=False)
    run = retype.main(["crops", "--labels", str(tmp_path / "labels.csv"), "--pano-store", str(store), "--out",
                       str(tmp_path / "out"), "--allow-cpu"])
    assert statuses(tmp_path / "out/manifest.csv") == WANT
    assert run["status_counts_this_run"]["size_mismatch"] == 1 and run["size_unverified_this_run"] == 1
    assert len(list((tmp_path / "out/crops").iterdir())) == 3
    assert REPORT in capsys.readouterr().out


def test_ai_labels_crops_and_a_resume_over_an_old_run(store, tmp_path, capsys):
    import ai_labels_eval as ae
    rows().to_csv(tmp_path / "labels.csv", index=False)
    out = tmp_path / "out"
    argv = ["crops", "--labels", str(tmp_path / "labels.csv"), "--pano-store", str(store), "--out", str(out), "--allow-cpu"]
    ae.main(argv)
    assert statuses(out / "manifest.csv") == WANT and REPORT in capsys.readouterr().out
    run = json.loads((out / "crops_run.json").read_text())
    assert run["status_counts"]["size_mismatch"] == 1 and run["size_unverified_this_run"] == 1
    # a manifest from before the check holds the cut crop as ok: the resume must not keep it
    m = pd.read_csv(out / "manifest.csv", dtype=str, keep_default_na=False).replace({"status": {"size_mismatch": "ok"}})
    (out / f"crops/{CITY}_2.webp").write_bytes(b"x")
    m.to_csv(out / "manifest.csv", index=False)
    ae.main(argv)
    said = capsys.readouterr().out
    assert statuses(out / "manifest.csv") == WANT
    assert "redoing 1 ok crops" in said and "resuming: 3 crops already ok, 2 rows retried" in said


def test_generation_resume_cuts_an_old_mismatched_row_again(tmp_path):
    base = tmp_path / "CurbRamp"
    (base / "correct").mkdir(parents=True)
    path, sizes = str(base / "manifest.csv"), rows().set_index("label_uid")[["pano_width", "pano_height"]].to_dict("index")
    sel = dict.fromkeys(WANT, "correct")
    with dg.ManifestWriter(path, str(base), sel) as m:
        for r in rows().to_dict("records"):
            (base / f"correct/{r['label_id']}.webp").write_bytes(b"x")
            w, h = SIZES.get(r["pano_id"], (None, None))
            m.write({**r, "crop_path": f"correct/{r['label_id']}.webp", "status": "ok", "pano_native_w": w,
                     "pano_native_h": h})
    with dg.ManifestWriter(path, str(base), sel, sizes=sizes) as m:
        assert m.done == set(WANT) - {f"{CITY}:2"} and dict(m.stale) == {"size_mismatch": 1}


def test_context_backfill(store, tmp_path, capsys):
    import context_crops
    base = tmp_path / "data/CurbRamp"
    base.mkdir(parents=True)
    (base / "generation_run.json").write_text(json.dumps({"settings": {"renderer": "numpy"}, "tilt_beta": 0.95}))
    m = rows().drop(columns=["pano_x", "pano_y", "pano_width", "pano_height"])
    m.assign(status="ok", crop_half_px=4, tilt_beta=0.95, tilt_applied=1,
             crop_path=[f"correct/{i}.webp" for i in LABELS]).to_csv(base / "manifest.csv", index=False)
    assert context_crops.main(["backfill", "--data-dir", str(tmp_path / "data"), "--label_type", "CurbRamp",
                               "--pano-store", str(store), "--rawlabels-cache", str(tmp_path), "--allow-cpu"]) == 1
    idx = pd.read_csv(base / "context" / context_crops.INDEX_FILE)
    assert set(idx.label_uid) == {u for u, s in WANT.items() if s == "ok"}
    said = capsys.readouterr()
    assert REPORT in said.out and f"('{CITY}:2', 'size_mismatch')" in said.err


def test_depth_pass_and_its_retry(store, tmp_path, capsys):
    import depth_agreement as da
    model = types.SimpleNamespace(infer_image=lambda bgr: np.full((64, 64), 5.0))
    out = str(tmp_path / "d.csv")

    def run():
        da.depth_pass(rows(), out, ("vitb",), None, model_loader=lambda e, d: model, render=dg.render_label_view,
                      pano_store=str(store))
    run()
    assert statuses(out) == WANT and REPORT in capsys.readouterr().out
    write_pano(store, CITY, "cut", size=SIZES["whole"])                      # the store is repaired
    run()
    assert statuses(out) == {**WANT, f"{CITY}:2": "ok"} and dg.size_report(0, 0) in capsys.readouterr().out


def test_crop_constant_recrop(store, tmp_path, capsys):
    """Round 3 cut its row from the same cut-off file, so ``native_mismatch`` alone would let it through."""
    import crop_constant_sweep as cc
    f = rows().assign(depth_m=5.0, crop_half_px=4, crop_path=[f"correct/{i}.webp" for i in LABELS],
                      pano_native_w=[SIZES.get(p, (0, 0))[0] for p, _ in LABELS.values()],
                      pano_native_h=[SIZES.get(p, (0, 0))[1] for p, _ in LABELS.values()])
    out = cc.recrop(f, str(tmp_path / "w"), 0, 100, pano_store=str(store), render=dg.render_label_view)
    rec = cc.load_recrop(str(tmp_path / "w"))
    assert dict(zip(rec.label_uid, rec.status)) == WANT and out["statuses"]["size_mismatch"] == 1
    assert REPORT in capsys.readouterr().out
    assert not os.path.exists(os.path.join(cc.arm_dir(str(tmp_path / "w"), 6100), "CurbRamp/correct/2.webp"))
    assert cc.recrop(f, str(tmp_path / "w"), 0, 100, pano_store=str(store))["processed"] == 0     # final, not retried


class _Any:
    """Stands in for torch and the segmenter: every attribute, call and item is itself; a mask when asked."""
    config = types.SimpleNamespace(id2label={0: "x"})
    __call__ = __getattr__ = __getitem__ = lambda self, *a, **k: self
    keys = lambda self: []                                                   # noqa: E731  (model(**inputs))

    def numpy(self):
        return np.zeros((1024, 1024))


def test_sidewalk_seg_render(store, tmp_path, monkeypatch, capsys):
    import sidewalk_seg as ss
    no = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=no, backends=types.SimpleNamespace(mps=no), no_grad=contextlib.nullcontext, __version__="0"))
    loader = types.SimpleNamespace(from_pretrained=lambda *a, **k: _Any())
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoImageProcessor=loader, Mask2FormerForUniversalSegmentation=loader, __version__="0"))
    cols = ["pano_x", "pano_y", "pano_width", "pano_height"]
    rows().drop(columns=cols).assign(depth_m=5.0, crop_half_px=4, tilt_beta=0.95, crop_path="c.webp",
                                     pano_native_w=8192, pano_native_h=4096).to_csv(tmp_path / "l.csv", index=False)
    ss.main(["render-segment", "--labels", str(tmp_path / "l.csv"), "--store", str(store), "--rawlabels-dir",
             str(tmp_path), "--out-dir", str(tmp_path / "o"), "--seg-revision", "0" * 40, "--allow-cpu"])
    assert statuses(tmp_path / "o/views.csv") == WANT and REPORT in capsys.readouterr().out
    assert len(os.listdir(tmp_path / "o/views_512")) == 3
    run = json.loads((tmp_path / "o/seg_run.json").read_text())
    assert run["status_counts"]["size_mismatch"] == 1 and run["size_unverified"] == 1


def test_no_reader_skips_the_check():
    """A new script that reads the store must check the size too. serving_parity.py is exempt: it reads one file it copied
    itself, through both paths, and has no label's recorded size to compare with."""
    unchecked = []
    for folder in (REPO, os.path.join(REPO, "analysis")):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".py"):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    text = f.read()
                if "dg.read_store_panorama" in text and not ("size_mismatch(" in text and "size_unverified(" in text
                                                             and "size_report(" in text):
                    unchecked.append(name)
    assert unchecked == ["serving_parity.py"]
