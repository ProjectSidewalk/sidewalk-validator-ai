"""split_data.py: mistakes that would leak training labels into the test set, or hide that they did.

Each test names the mistake it catches (found by breaking the code and seeing that no other test noticed)."""
import numpy as np
import pandas as pd
import pytest

import split_data as sd
from test_split_data import write_chain


def _manifest(rows):
    """Manifest rows from ``(city, label_id, pano_id)``; every label is ``ok`` and "correct"."""
    return pd.DataFrame([{"label_uid": f"{c}:{i}", "city": c, "label_id": str(i), "pano_id": p, "label_class": "correct",
                          "status": "ok", "crop_path": f"correct/{c}_{i}.webp"} for c, i, p in rows])


def _metres(lat1, lon1, lat2, lon2):
    """Great-circle distance from the angle between two 3-D unit vectors: a second formula, not the code's own."""
    def unit(lat, lon):
        lat, lon = np.radians(lat), np.radians(lon)
        return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    a, b = unit(lat1, lon1), unit(lat2, lon2)
    return sd.EARTH_RADIUS_M * np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(axis=-1))


def test_distance_is_right_in_every_direction():
    # Mistake: a wrong east-west term. The other tests move labels north only, where that term is zero, so labels
    # 2 m apart along a street could land on both sides of the split.
    rng = np.random.default_rng(0)
    lat = rng.uniform(-60, 65, 400)
    lon = rng.uniform(-179, 179, 400)
    for step in (3e-5, 1e-2, 40.0):
        dlat, dlon = rng.uniform(-step, step, (2, 400))
        lat2 = np.clip(lat + dlat, -89, 89)
        want = _metres(lat, lon, lat2, lon + dlon)
        assert sd.haversine_m(lat, lon, lat2, lon + dlon) == pytest.approx(want, rel=1e-6, abs=1e-5)


def test_labels_close_together_along_an_east_west_street_stay_in_one_split():
    # 200 pairs of panoramas, the two labels of a pair 2 m apart east-west at 60 degrees north
    deg = 2 / (111_195 * np.cos(np.radians(60)))
    m = _manifest([("a", 2 * k + s, f"p{k}-{s}") for k in range(200) for s in (0, 1)])
    coords = pd.DataFrame({"latitude": 60.0, "longitude": [k * 0.01 + s * deg for k in range(200) for s in (0, 1)]},
                          index=m["label_uid"])
    df = sd.assign_splits(m, merge_radius_m=3.0, coords=coords)
    pair = df["pano_id"].str.split("-").str[0]
    assert (df.groupby(pair)["split"].nunique() == 1).all()
    assert df["split"].nunique() == 3


def test_a_repeated_label_is_refused_but_the_same_id_in_two_cities_is_not():
    # Mistake: a label listed twice, under two panoramas, could be trained on and tested on.
    with pytest.raises(ValueError, match="label_uid is not unique"):
        sd.assign_splits(_manifest([("a", 1, "p1"), ("a", 1, "p2")]))
    df = sd.assign_splits(_manifest([("a", 1, "p1"), ("b", 1, "p2")]))
    assert df["label_uid"].tolist() == ["a:1", "b:1"]


def test_merging_without_coordinates_is_refused():
    # Mistake: a split asked to keep near labels together, but given no positions.
    with pytest.raises(ValueError, match="needs coords"):
        sd.assign_splits(_manifest([("a", 1, "p1")]), merge_radius_m=3.0)


def _write(tmp_path, m, crops=True):
    base = tmp_path / "CurbRamp"
    (base / "correct").mkdir(parents=True)
    m.assign(latitude="", longitude="").to_csv(base / "manifest.csv", index=False)
    if crops:
        for p in m["crop_path"]:
            (base / p).write_bytes(b"x")
    return ["--label_type", "CurbRamp", "--out", str(tmp_path), "--merge-radius-m", "0"], base / "split.csv"


def test_labels_without_a_panorama_id_are_separate_groups(tmp_path):
    # Mistake: reading a blank panorama id as the word "nan" puts all such labels in one group and one split.
    argv, out = _write(tmp_path, _manifest([("a", i, "") for i in range(100)]))
    assert sd.main(argv) == 0
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert df["split"].value_counts().to_dict() == {"train": 70, "val": 15, "test": 15}
    assert set(df["pano_id"]) == {""}


@pytest.mark.parametrize("big,warns", [(20, False), (70, True)])
def test_a_lopsided_split_is_said_out_loud(tmp_path, capsys, big, warns):
    # Mistake: one panorama holding most labels leaves train far from 70%, and nobody is told.
    rows = [("a", i, "big" if i < big else f"p{i}") for i in range(100)]
    argv, _ = _write(tmp_path, _manifest(rows))
    assert sd.main(argv) == 0
    err = capsys.readouterr().err
    assert ("achieved train/val/test shares" in err) == warns
    assert "no crop file" not in err


def test_a_big_group_is_judged_by_its_share_of_the_rows(tmp_path):
    # Mistake: a limit on the row count alone. 60 of 2,000 rows (3%) is under the 5% limit; 120 is over it.
    for chain, code in ((60, 0), (120, 2)):
        (tmp_path / str(chain)).mkdir()
        write_chain(tmp_path / str(chain), chain=chain, n=2000)
        assert sd.main(["--label_type", "Toy", "--out", str(tmp_path / str(chain))]) == code


def test_missing_crop_files_are_reported(tmp_path, capsys):
    argv, _ = _write(tmp_path, _manifest([("a", i, f"p{i}") for i in range(10)]), crops=False)
    assert sd.main(argv) == 0
    assert "10 ok rows have no crop file" in capsys.readouterr().err


def test_the_printed_summary_counts_each_split():
    # Mistake: the table people copy into the docs counting the wrong split or the wrong class.
    m = _manifest([("a", i, f"p{i // 2}") for i in range(10)])
    m["label_class"] = ["incorrect"] * 3 + ["correct"] * 7
    m["split"] = ["train"] * 6 + ["val"] * 1 + ["test"] * 3
    rows = sd.summary(m).to_dict("records")
    assert rows == [
        {"split": "train", "rows": 6, "correct": 3, "incorrect": 3, "share_incorrect": 0.5, "panoramas": 3,
         "share_rows": 0.6},
        {"split": "val", "rows": 1, "correct": 1, "incorrect": 0, "share_incorrect": 0.0, "panoramas": 1,
         "share_rows": 0.1},
        {"split": "test", "rows": 3, "correct": 3, "incorrect": 0, "share_incorrect": 0.0, "panoramas": 2,
         "share_rows": 0.3}]
