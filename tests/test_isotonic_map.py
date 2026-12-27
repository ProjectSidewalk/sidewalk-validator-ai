"""The shared map builder: format, monotonicity, and agreement with the API's own lookup loop."""
import json
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from calibration import _isotonic_map as im


def _noisy_curve(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.5, 1.0, n)
    y = (rng.uniform(size=n) < 0.3 + 0.65 * (c - 0.5) / 0.5).astype(int)
    return c, y


def test_map_is_monotone_and_in_api_format():
    c, y = _noisy_curve()
    api_map = im.build_api_map({"correct": im.fit_isotonic(c, y), "incorrect": None})
    im.validate_api_map(api_map)
    assert list(api_map) == ["correct", "incorrect"]
    keys = list(api_map["correct"])
    assert keys[0] == "0.5" and keys[-1] == "1.0" and "0.9999" in keys and "0.8475" in keys
    assert all(len(k.split(".")[1]) <= 6 for k in keys)
    assert set(api_map["incorrect"].values()) == {0.0}       # no data -> never passes the gate
    json.loads(json.dumps(api_map))                           # plain JSON types


def test_validate_rejects_bad_maps():
    good = {"correct": {"0.5": 0.1, "0.9": 0.2}, "incorrect": {"0.5": 0.3}}
    im.validate_api_map(good)
    for bad in [{"correct": {"0.9": 0.2, "0.5": 0.1}, "incorrect": {"0.5": 0.3}},   # descending keys
                {"correct": {"0.5": 0.3, "0.9": 0.2}, "incorrect": {"0.5": 0.3}},   # decreasing values
                {"correct": {"0.5": 0.12345}, "incorrect": {"0.5": 0.3}},           # > 4 decimals
                {"correct": {"0.5": 0.1}}]:                                          # missing class
        with pytest.raises(ValueError):
            im.validate_api_map(bad)


def test_api_lookup_round_trip():
    c, y = _noisy_curve()
    curve = im.fit_isotonic(c, y)
    class_map = im.curve_to_class_map(curve)
    def floor4(v):
        return np.floor(v * 1e4 + 1e-9) / 1e4
    # On grid points the dict serves exactly the guarded curve, rounded down.
    for t in im.GRID:
        assert im.api_lookup(class_map, t) == pytest.approx(floor4(float(im.curve_value(curve, t, True)[0])), abs=1e-12)
    # Anywhere else it serves the curve at the grid point at or below c, never above the curve at c.
    rng = np.random.default_rng(1)
    for q in rng.uniform(0.5, 1.0, 500):
        floor = im.GRID[im.GRID <= q].max()
        served = im.api_lookup(class_map, q)
        assert served == pytest.approx(floor4(float(im.curve_value(curve, floor, True)[0])), abs=1e-12)
        assert served <= float(im.curve_value(curve, q, True)[0])    # never above the curve, no tolerance
        assert served <= float(im.curve_value(curve, q)[0])
    # The vectorised lookup agrees with the copied loop, including below the first threshold.
    qs = np.r_[0.3, rng.uniform(0.5, 1.0, 200), 1.0]
    assert np.allclose(im.api_lookup_many(class_map, qs), [im.api_lookup(class_map, q) for q in qs])
    assert im.api_lookup(class_map, 0.3) == 0


def test_wilson_and_thin_block_guard():
    # hand-checked Wilson bound
    assert float(im.wilson_lower(0.95, 100)) == pytest.approx(0.9008, abs=1e-4)   # z=1.645, by hand
    assert float(im.wilson_lower(0.5, 0)) == 0.0
    # a thin block (40 < 300 labels, all correct) is served at its Wilson lower bound, not 1.0
    curve = im.fit_isotonic(np.full(40, 0.6), np.ones(40))
    assert im.curve_to_class_map(curve, conservative=False)["0.6"] == 1.0
    assert im.curve_to_class_map(curve)["0.6"] == pytest.approx(round(float(im.wilson_lower(1.0, 40)), 4))
    assert curve.thin().tolist() == [True]
    # a big block (>= 300) is served at its mean: no shift
    big = im.fit_isotonic(np.full(1000, 0.7), np.r_[np.ones(950), np.zeros(50)])
    assert im.curve_to_class_map(big)["0.7"] == 0.95 and not big.thin().any()
    # a thin, perfect block after a big good block keeps the running maximum (the big block's mean)
    c = np.r_[np.full(5000, 0.7), np.full(3, 0.99)]
    y = np.r_[np.ones(4700), np.zeros(300), np.ones(3)]
    m = im.curve_to_class_map(im.fit_isotonic(c, y))
    im.validate_api_map({"correct": m, "incorrect": m})
    assert m["0.7"] == 0.94 and m["0.99"] == 0.94


def test_fractional_outcomes():
    # vote shares (1-1 -> 0.5, 2-1 -> 0.667) are fitted as means
    curve = im.fit_isotonic([0.9, 0.9, 0.9], [0.5, 2 / 3, 1.0])
    assert float(curve.value(0.9)[0]) == pytest.approx((0.5 + 2 / 3 + 1) / 3)


def test_reliability_and_ece():
    conf = np.array([0.55, 0.55, 0.95, 0.95, 1.0])
    correct = np.array([1, 0, 1, 1, 1])
    tab = im.reliability_table(conf, correct, predicted=np.full(5, 0.75))
    assert tab.n.tolist() == [2, 2, 1]                        # 1.0 falls in the closed last bin
    assert tab.observed.tolist() == [0.5, 1.0, 1.0]
    assert im.expected_calibration_error(tab) == pytest.approx((2 * 0.25 + 2 * 0.25 + 0.25) / 5)
    g = im.gate_summary([0.5, 0.95, 0.93, 0.1], [0, 1, 0, 1])
    assert g == {"coverage": 0.5, "n_pass": 2, "precision": 0.5}


def test_unsupported_low_confidence_is_zero_and_range_recorded():
    iso = im.fit_isotonic([0.8, 0.9, 0.95, 1.0], [1, 1, 1, 1])
    class_map = im.curve_to_class_map(iso)
    assert im.api_lookup(class_map, 0.6) == 0.0
    assert im.curve_value(iso, 0.85)[0] == 1.0 and 0 < im.api_lookup(class_map, 0.85) < 1.0  # n=4: thin-block guard
    assert im.fit_range(iso) == {"n": 4, "min_confidence": 0.8, "max_confidence": 1.0}
    capped = im.cap_class_map(im.curve_to_class_map(iso, conservative=False))
    assert max(capped.values()) == im.HOLD_BACK_CAP < im.GATE
    im.validate_api_map({"correct": capped, "incorrect": class_map})


def test_predict_verdicts_tie_goes_to_correct():
    verdict, conf = im.predict_verdicts([0.5, 0.3, 0.9], [0.5, 0.7, 0.1])
    assert verdict.tolist() == ["correct", "incorrect", "correct"]
    assert conf.tolist() == [0.5, 0.7, 0.9]


def test_reliability_table_zero_weight_bin():
    tab = im.reliability_table([0.55, 0.95], [1, 0], weight=[0.0, 1.0])
    assert tab.n.tolist() == [1] and tab.observed.tolist() == [0.0]


def test_rounding_never_lifts_onto_the_gate():
    # a big block whose mean is 0.91996 must be served as 0.9199, not rounded up to 0.92
    n = 100_000
    y = np.r_[np.ones(91_996), np.zeros(n - 91_996)]
    m = im.curve_to_class_map(im.fit_isotonic(np.full(n, 0.9), y))
    assert m["0.9"] == 0.9199 and im.api_lookup(m, 0.95) < im.GATE


def test_decreasing_outcome_gives_a_flat_map():
    c = np.linspace(0.5, 1.0, 2000)
    y = (c < 0.75).astype(float)            # right at low confidence, wrong at high: isotonic must pool to flat
    m = im.curve_to_class_map(im.fit_isotonic(c, y))
    im.validate_api_map({"correct": m, "incorrect": m})
    vals = [v for k, v in m.items() if float(k) >= c.min()]
    assert len(set(vals)) == 1
    assert vals[0] == pytest.approx(y.mean(), abs=1e-3)   # the pooled mean, ~0.5


def test_thin_guard_uses_kish_effective_n():
    # 100 labels of weight 5: weight sum 500 >= 300, but Kish n = 100 < 300 -> thin
    curve = im.fit_isotonic(np.full(100, 0.8), np.ones(100), weight=np.full(100, 5.0))
    assert curve.block_n[0] == pytest.approx(100) and curve.thin().tolist() == [True]
    # exactly 300 labels is NOT thin (the guard is "fewer than 300")
    assert im.fit_isotonic(np.full(300, 0.8), np.ones(300)).thin().tolist() == [False]
    assert im.fit_isotonic(np.full(299, 0.8), np.ones(299)).thin().tolist() == [True]


def test_gate_summary_boundary():
    assert im.gate_summary([0.92, 0.9199], [1, 0]) == {"coverage": 0.5, "n_pass": 1, "precision": 1.0}


def test_grid_is_fine_near_one():
    keys = {im.threshold_key(t) for t in im.GRID}
    # every 1e-6 from 0.99998 to 1.0: 21 keys, the finest a 6-decimal key allows
    assert {im.threshold_key(i / 1_000_000) for i in range(999_980, 1_000_001)} <= keys
    assert "0.999987" in keys and "0.999996" in keys and len(im.GRID) == 231
    # a gating block that starts between coarse grid points is served from its own start, not the next coarse point
    c = np.r_[np.full(1000, 0.99990), np.full(1000, 0.9999866)]
    y = np.r_[np.full(1000, 0.8), np.full(1000, 0.95)]
    m = im.curve_to_class_map(im.fit_isotonic(c, y))
    assert im.api_lookup(m, 0.9999875) == 0.95   # with only 0.99998/0.99999 this would serve 0.8


def test_zero_below_fitted_range():
    curve = im.fit_isotonic(np.full(500, 0.9), np.ones(500))
    m = im.curve_to_class_map(curve)
    assert im.api_lookup(m, 0.8) == 0.0 and im.api_lookup(m, 0.95) == 1.0
    assert float(curve.value(0.8)[0]) == 0.0


def _blocks(*blocks):
    """Rows of consecutive blocks ``(right, wrong)``: within a block the right rows come first (lower confidence), so
    isotonic regression pools it whole. Right rows weigh 1 and wrong ones 0.7, as a prior correction would."""
    y = np.concatenate([np.r_[np.ones(r), np.zeros(w)] for r, w in blocks])
    c = 0.9 + np.arange(len(y)) * 1e-6
    return c, y, np.where(y == 1, 1.0, 0.7)


def _exact_blocks(c, y, w):
    """The isotonic fit in exact fractions: ``[start, sum(w*y), sum(w), sum(w*w)]`` per block, equal means joined."""
    rows = {}
    for ci, yi, wi in zip(c.tolist(), y.tolist(), w.tolist()):
        r, fy, fw = rows.setdefault(ci, [0, 0, 0]), Fraction(yi), Fraction(wi)
        r[0], r[1], r[2] = r[0] + fw * fy, r[1] + fw, r[2] + fw * fw
    out = []
    for start in sorted(rows):
        out.append([start, *rows[start]])
        while len(out) > 1 and out[-2][1] * out[-1][2] >= out[-1][1] * out[-2][2]:
            last = out.pop()
            out[-1][1:] = [a + b for a, b in zip(out[-1][1:], last[1:])]
    return out


def _exact_map(blocks):
    """The served class map of ``_exact_blocks``, with every mean, size and comparison exact up to the last step."""
    values, best = [], 0
    for _, swy, sw, sw2 in blocks:
        n, mean = sw * sw / sw2, swy / sw
        # a size within a millionth of 300 is 300: the weights are floats, so "all equal" weights are too
        v = Fraction(float(im.wilson_lower(float(mean), float(n)))) if n < 300 - Fraction(1, 10**6) else mean
        best = max(best, v)
        values.append(best)
    starts = [b[0] for b in blocks]
    out = {}
    for g in im.GRID.tolist():
        k = np.searchsorted(starts, g, side="right") - 1
        # the 1e-13 is the floor's own allowance, for a mean that is on a 4-decimal value but for its weights' rounding
        out[repr(g)] = 0.0 if k < 0 else math.floor((values[k] + Fraction(1, 10**13)) * 10**4) / 10**4
    return out


@pytest.mark.parametrize("seed", range(60))
def test_blocks_and_served_values_equal_exact_arithmetic(seed):
    """Up to 8 groups of labels, most with one shared right:wrong ratio (so with truly equal means), at sizes around
    300. By turns: weight 1, the two class weights of a prior correction, a weight per row, tied confidences, and class
    weights that put the shared mean exactly on a 4-decimal value."""
    rng = np.random.default_rng(seed)
    kind, base = seed % 5, (int(rng.integers(40, 80)), int(rng.integers(2, 12)))
    y, c = [], []
    for g in range(int(rng.integers(1, 9))):
        right, wrong = (np.array(base) * rng.integers(1, 6) if rng.uniform() < 0.7
                        else rng.integers([1, 0], [300, 60]))
        y += [1.0] * int(right) + [0.0] * int(wrong)
        c += [0.6 + 0.04 * g + (0 if kind == 3 else 1e-5 * i) for i in range(int(right + wrong))]
    y, c = np.array(y), np.array(c)
    on_grid = int(rng.integers(8000, 9990)) / 1e4
    w1, w0 = {0: (1.0, 1.0), 4: (1.0, base[0] * (1 - on_grid) / (on_grid * base[1]))}.get(kind, rng.uniform(0.2, 3, 2))
    w = rng.uniform(0.2, 5, len(y)) if kind == 2 else np.where(y == 1, w1, w0)
    shuffle = rng.permutation(len(y))
    blocks = _exact_blocks(c, y, w)
    curve = im.fit_isotonic(c[shuffle], y[shuffle], w[shuffle])
    assert curve.block_start.tolist() == [b[0] for b in blocks]
    assert curve.block_mean.tolist() == pytest.approx([float(b[1] / b[2]) for b in blocks], rel=0, abs=1e-14)
    assert curve.block_n.tolist() == pytest.approx([float(b[2] ** 2 / b[3]) for b in blocks], rel=1e-12)
    assert im.curve_to_class_map(curve) == _exact_map(blocks)


@pytest.mark.parametrize("ratios", [
    [(120, 40), (180, 60)],                       # two thin halves of a block of 400
    [(60, 20), (90, 30), (30, 10), (150, 50)],    # a run of four
    [(300, 100), (30, 10)],                       # one side has its 300 labels already
])
def test_neighbouring_blocks_with_the_same_mean_are_one_block(ratios):
    # all 3 to 1, but a float fit can return their means about 1e-16 apart. Left as separate blocks, those under 300
    # labels are served at their lower bound; the one block is served at its mean.
    c, y, w = _blocks(*ratios)
    curve = im.fit_isotonic(c, y, w)
    assert curve.block_start.tolist() == [c[0]] and not curve.thin().any()
    assert im.curve_to_class_map(curve)["0.9025"] == math.floor(300 / 370 * 1e4) / 1e4


@pytest.mark.parametrize("gap, blocks", [(4e-14, 1), (1.4e-12, 1), (5e-10, 1), (1e-8, 2), (1e-5, 2)])
def test_how_far_apart_two_means_must_be(gap, blocks):
    # rounding gaps of the sizes in BLOCK_MEAN_TOL's note are one block; the smallest real steps, 1e-5, stay two
    curve = im.fit_isotonic(np.repeat([0.9, 0.95], 200), np.repeat([0.75, 0.75 + gap], 200))
    assert curve.block_n.tolist() == [400 / blocks] * blocks


def test_small_steps_do_not_add_up_to_one_block():
    # 50 groups, each 6e-10 above the last: neighbours are within the tolerance, the first and the last are not
    curve = im.fit_isotonic(np.repeat(0.9 + np.arange(50) * 1e-3, 10), np.repeat(0.75 + np.arange(50) * 6e-10, 10))
    assert curve.block_n.tolist() == [20] * 25     # 1.2e-9 above a block's first value starts the next


def test_a_joined_block_is_served_at_its_own_mean():
    # Blocks of 0.75 and 0.75 + 8e-10, 100 and 300 labels: the mean is 0.75 + 6e-10, not either end.
    curve = im.fit_isotonic(np.repeat([0.9, 0.95], [100, 300]), np.repeat([0.75, 0.75 + 8e-10], [100, 300]))
    assert curve.block_mean.tolist() == pytest.approx([0.75 + 6e-10], rel=0, abs=1e-13)
    # A mean of exactly 0.92, on 129,500 rows: the float fit is 7e-13 under it, which would be served as 0.9199.
    y = np.concatenate([np.r_[np.ones(230 * k), np.zeros(29 * k)] for k in (300, 200)])
    c = 0.9 + np.arange(len(y)) * (0.09 / len(y))
    m = im.curve_to_class_map(im.fit_isotonic(c, y, np.where(y == 1, 1.0, 230 * 0.08 / (0.92 * 29))))
    assert {v for k, v in m.items() if float(k) >= 0.9} == {0.92}


def test_a_block_of_exactly_300_equal_weights_is_not_thin():
    # its size comes out as 299.9999999999998 or 300.0000000000001, depending on the weight
    y = np.r_[np.ones(285), np.zeros(15)]
    for weight in np.r_[1.1, 1.7, np.random.default_rng(0).uniform(0.3, 3, 50)]:
        assert im.curve_to_class_map(im.fit_isotonic(np.full(300, 0.8), y, np.full(300, weight)))["0.8"] == 0.95
        assert im.fit_isotonic(np.full(299, 0.8), y[1:], np.full(299, weight)).thin().tolist() == [True]
    # the allowance is for rounding only: slightly unequal weights, at a size of 299.99999, are still under 300
    uneven = im.fit_isotonic(np.full(300, 0.8), y, np.tile([1 - 2e-4, 1 + 2e-4], 150))
    assert 299.9999 < uneven.block_n[0] < 299.99999 and uneven.thin().tolist() == [True]


def test_all_right_blocks_and_rows_without_weight():
    # a run of all-right groups is one block at 1.0; rows of weight 0 between two blocks are a thin block, not NaN
    c = np.linspace(0.9, 1.0, 400)
    assert im.curve_to_class_map(im.fit_isotonic(c, np.ones(400), np.linspace(0.3, 0.9, 400)))["0.9025"] == 1.0
    curve = im.fit_isotonic(np.repeat([0.7, 0.8, 0.9], 400), np.tile([1.0, 0.0], 600),
                            np.repeat([1.0, 0.0, 1.0], 400))
    assert np.isfinite(curve.block_mean).all() and set(im.curve_to_class_map(curve).values()) == {0.0, 0.5}
    middle = im.fit_isotonic(np.repeat([0.7, 0.8, 0.9], [400, 5, 400]),
                             np.r_[np.tile([1.0, 0.0], 200), np.ones(405)], np.repeat([1.0, 0.0, 1.0], [400, 5, 400]))
    assert middle.block_mean.tolist() == pytest.approx([0.5, 0.75, 1.0])
    assert middle.thin().tolist() == [False, True, False]
    assert im.api_lookup(im.curve_to_class_map(middle), 0.8) == 0.5


def test_equal_neighbours_are_joined_through_calibrate():
    """The whole path of a served map: predictions, class weights from a prior, fit, map. The correct verdicts are two
    groups, 120:40 and 180:60, whose lower bounds are far under the mean of the 400."""
    from calibration import calibrate as cal
    right = np.r_[np.ones(120), np.zeros(40), np.ones(180), np.zeros(60)].astype(bool)
    pred = pd.DataFrame({"split": "val", "true": np.where(np.r_[right, np.zeros(100, bool)], "correct", "incorrect"),
                         "p_correct": np.r_[0.9 + np.arange(400) * 1e-6, np.full(100, 0.1)]})
    pred["p_incorrect"] = 1 - pred.p_correct
    curves, _ = cal.fit_curves(cal.verdicts(pred), {"correct": 0.7, "incorrect": 0.3})
    # 300 of 500 labels are correct: weights 0.7 / 0.6 and 0.3 / 0.4
    mean = 300 * (0.7 / 0.6) / (300 * (0.7 / 0.6) + 100 * (0.3 / 0.4))
    assert im.build_api_map(curves)["correct"]["0.9025"] == math.floor(mean * 1e4) / 1e4


def test_blocks_with_close_but_different_means_stay_apart():
    # 0.9 and 0.90001: as close as the closest real steps in the studies' maps (1.2e-5)
    c, y, _ = _blocks((9000, 1000), (9001, 1000))
    curve = im.fit_isotonic(c, y)
    assert curve.block_n.tolist() == [10000, 10001]
    assert curve.block_mean.tolist() == pytest.approx([0.9, 9001 / 10001], abs=1e-12)
