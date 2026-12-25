"""Shared pieces for turning (confidence, correct?) pairs into the accuracy map sidewalk-ai-api serves.

The serving format, read by https://github.com/ProjectSidewalk/sidewalk-ai-api/blob/main/main.py, is one JSON file per
label type::

    {"correct":   {"0.5": 0.9412, "0.5025": 0.9412, ..., "1.0": 0.9931},
     "incorrect": {"0.5": 0.3120, ...}}

The outer key is the model's predicted class (``correct`` = the AI says Agree, ``incorrect`` = Disagree). For a
prediction with softmax confidence ``c`` for that class, the API walks the inner dict **in insertion order** and keeps
the value of the last threshold ``<= c``. So thresholds must be written in ascending order, and the values should be
non-decreasing, or a dip in the map becomes a dip in the served accuracy. SidewalkWebpage records an AI vote only when
the served value is ``>= 0.92``.

This module fits a monotone non-decreasing precision-vs-confidence curve with isotonic regression and samples it on a
fixed grid (``GRID``). Each map value is the mean of the isotonic block it falls in (a calibrated point estimate),
except that blocks with fewer than 300 labels are served at their 90% Wilson lower bound (the thin-block guard).
Because the API returns the
value at the grid point at or below ``c``, and the curve is non-decreasing, the served value is never above the
fitted curve at ``c``.

Below the lowest confidence seen in the fit data the curve is 0.0, not a flat extrapolation, so a grid point with no
support can never clear the gate. Above the highest it is held flat (confidences top out at 1.0).

**The pinned round-3 NoCurbRamp map predates a fix here.** Until ``BLOCK_MEAN_TOL`` (December 2026), two neighbouring
blocks with the same mean stayed two blocks when rounding left their means 1e-16 apart. Each looked smaller than the
one block they are, so the thin-block guard could serve a value too low. Refitting the five served round-3 maps now
gives the same files except ``nocurbramp.json``, whose ``incorrect`` side differs at two thresholds: ``"0.9995"``
(0.7206 pinned, 0.7711 now) and ``"0.9997"`` (0.7506, 0.7711). That verdict is held back, so no vote changes, and the
pinned map stays. A refit of NoCurbRamp whose sha256 is not the pinned ``8dc1f830...`` is therefore expected; to
rebuild the pinned bytes, run ``calibrate.py`` at commit ``e4eb432`` (docs/calibration-2026-10.md, "A refit of the
round-3 NoCurbRamp map").

Example::

    verdict, confidence = predict_verdicts(p_correct, p_incorrect)
    iso = fit_isotonic(confidence, correct, weight)
    class_map = curve_to_class_map(iso)          # {"0.5": ..., ..., "1.0": ...}
    api_lookup(class_map, 0.973)                 # what the API would serve
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

GATE = 0.92
"""SidewalkWebpage's ``ai-validation-min-accuracy``: an AI verdict becomes a vote only at or above this value."""

HOLD_BACK_CAP = 0.9199
"""Value a held-back class's map is capped at: just under the gate, so that verdict never becomes a vote."""

API_CLASSES = ("correct", "incorrect")

# 0.5 .. 1.0 in steps of 0.0025, plus extra points near 1.0 where most confidences sit: in production (Oct 2026) half
# of all verdicts have confidence above 0.99905 and 29% above 0.9999, spread down to the 6th decimal. The API serves
# the value at the grid point at or below c, so without these points everything in (0.9999, 1.0) would get the
# curve's value at 0.9999. Isotonic blocks are finer still near 1.0 (float32 spacing is ~6e-8), so from 0.99998 the
# grid steps by 1e-6, the finest a 6-decimal key allows: with coarser points there, Obstacle Agree lost 32% and
# SurfaceProblem Agree 10% of the votes their curves support (the gating block started between grid points). Built from integers so the string keys are exact ("0.8475", never "0.8474999999999999").
_GRID_STEPS = [i / 10000 for i in range(5000, 10001, 25)]
_TOP_STEPS = ([0.999, 0.9993, 0.9995, 0.9997, 0.9998, 0.9999, 0.99992, 0.99994, 0.99996, 0.99997]
              + [i / 1_000_000 for i in range(999_980, 1_000_001)])   # 0.99998 .. 1.0 every 1e-6
GRID = np.array(sorted(set(_GRID_STEPS) | set(_TOP_STEPS)))

RELIABILITY_EDGES = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999, 1.0])
"""Default confidence bins for reliability tables. The last bin is closed on the right so 1.0 is included."""


def threshold_key(t):
    """Format a grid threshold as the map's string key: at most 6 decimals, no trailing zeros (``"0.5"``, ``"1.0"``)."""
    s = f"{t:.6f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def predict_verdicts(p_correct, p_incorrect):
    """The model's verdict and confidence, with the same tie rule as the API.

    sidewalk-ai-api takes ``logits.argmax(-1)``, which returns the first index on a tie; index 0 is ``correct``. So
    the verdict is ``incorrect`` only when ``p_incorrect > p_correct``. Confidence is the max softmax probability.

    Returns:
        ``(verdict, confidence)`` as numpy arrays (strings ``correct``/``incorrect``, floats).
    """
    p_correct = np.asarray(p_correct, dtype=float)
    p_incorrect = np.asarray(p_incorrect, dtype=float)
    verdict = np.where(p_incorrect > p_correct, "incorrect", "correct")
    return verdict, np.maximum(p_correct, p_incorrect)


MAP_Z = 1.645
"""z for the thin-block guard: the lower end of a two-sided 90% Wilson interval."""

THIN_BLOCK_N = 300
"""Isotonic blocks with fewer labels than this are served at their 90% Wilson lower bound instead of their mean."""


def wilson_lower(p, n, z=MAP_Z):
    """Lower end of the Wilson score interval for a mean ``p`` (may be a fractional outcome rate) on ``n`` examples.

    Returns 0 where ``n`` is 0. Example: ``wilson_lower(0.95, 100)`` is 0.9008 at the default 90% level.
    """
    p = np.asarray(p, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z2n = z * z / n
        lo = (p + z2n / 2 - z * np.sqrt(p * (1 - p) / n + z2n / (4 * n))) / (1 + z2n)
    return np.where(n > 0, np.clip(lo, 0.0, 1.0), 0.0)


BLOCK_MEAN_TOL = 1e-9
"""Fitted values within this of a block's first value belong to that block. Weights are floats, so two equal means can
come out slightly apart and cannot be compared exactly. Over the 1,128 maps refitted from the studies' predictions on
2026-12-24 every step was either below 6e-16 (rounding) or above 1e-5 (real); on made-up weighted data the rounding gap
reached 4e-14 at 10,000 rows and 1.4e-12 at a million. The served value is the block's own mean, computed from its rows,
so no value comes from the tolerance."""

BLOCK_N_TOL = 1e-6
"""A block this close to ``THIN_BLOCK_N`` labels has them: the Kish size of 300 rows of weight 1.1 comes out as
299.99999999999983."""


class IsotonicCurve:
    """A fitted non-decreasing step curve of P(verdict correct) against confidence, with its isotonic blocks.

    Attributes:
        block_start: ascending confidence at which each block starts (its smallest fitted confidence).
        block_mean: the block's (weighted) mean outcome, computed from its rows (the isotonic fit, without the fit's
            rounding).
        block_n: the block's size (Kish effective size when weighted), used for the confidence bound.
        n, x_min, x_max: number of examples and the fitted confidence range.

    The curve at ``c`` is the mean of the last block starting at or before ``c``, and 0 below ``x_min``: no
    extrapolation below the data, and no linear interpolation between blocks (the step value is never above it).
    """

    def __init__(self, confidence, correct, weight=None):
        confidence = np.asarray(confidence, dtype=float)
        correct = np.asarray(correct, dtype=float)
        weight = np.ones_like(confidence) if weight is None else np.asarray(weight, dtype=float)
        order = np.argsort(confidence, kind="mergesort")
        x, y, w = confidence[order], correct[order], weight[order]
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(confidence, correct, sample_weight=weight)
        fitted = iso.predict(x)
        # a new block starts where the fitted value is above the block's first value by more than rounding
        starts = [0]
        for i in np.flatnonzero(np.diff(fitted)) + 1:
            if fitted[i] - fitted[starts[-1]] > BLOCK_MEAN_TOL:
                starts.append(i)
        starts = np.array(starts)
        ends = np.r_[starts[1:], len(x)]
        self.block_start = x[starts]
        sw = np.array([w[a:b].sum() for a, b in zip(starts, ends)])
        sw2 = np.array([(w[a:b] ** 2).sum() for a, b in zip(starts, ends)])
        swy = np.array([(w[a:b] * y[a:b]).sum() for a, b in zip(starts, ends)])
        # rows of weight 0 (a class whose prior is 0) have no mean of their own: keep the fit's value
        self.block_mean = np.where(sw > 0, swy / np.where(sw > 0, sw, 1), fitted[starts])
        self.block_n = np.where(sw2 > 0, sw ** 2 / np.where(sw2 > 0, sw2, 1), 0.0)
        self.n, self.x_min, self.x_max = len(x), float(x[0]), float(x[-1])

    def _block(self, c):
        return np.searchsorted(self.block_start, np.atleast_1d(np.asarray(c, dtype=float)), side="right") - 1

    def value(self, c):
        """Point estimate (block mean) at confidence(s) ``c``; 0 below the fitted range."""
        b = self._block(c)
        return np.where(b >= 0, self.block_mean[np.clip(b, 0, None)], 0.0)

    def thin(self, min_n=THIN_BLOCK_N):
        """Boolean mask of the blocks the thin-block guard applies to (fewer than ``min_n`` labels)."""
        return self.block_n < min_n - BLOCK_N_TOL

    def guarded_block_values(self, min_n=THIN_BLOCK_N, z=MAP_Z):
        """Per-block served values: the block mean, or its 90% Wilson lower bound for thin blocks.

        A running maximum over blocks keeps the result non-decreasing (under the monotone model, a lower bound for
        an earlier block is also a lower bound for every later one).
        """
        v = np.where(self.thin(min_n), wilson_lower(self.block_mean, self.block_n, z), self.block_mean)
        return np.maximum.accumulate(v)

    def lower(self, c, min_n=THIN_BLOCK_N, z=MAP_Z):
        """Guarded value at ``c`` (see ``guarded_block_values``); 0 below the fitted range."""
        v = self.guarded_block_values(min_n, z)
        b = self._block(c)
        return np.where(b >= 0, v[np.clip(b, 0, None)], 0.0)


def fit_isotonic(confidence, correct, weight=None):
    """Fit a non-decreasing curve of P(verdict correct) against confidence.

    Args:
        confidence: array of softmax confidences for the predicted class (0.5..1.0 for a binary model).
        correct: outcome per example in [0, 1]: 0/1, or a fractional share (e.g. the share of human votes that
            agree with the verdict); isotonic regression fits the mean either way.
        weight: optional per-example weights (e.g. prior-correction weights); defaults to 1.

    Returns:
        An ``IsotonicCurve``, or ``None`` when there is no data, which ``curve_to_class_map`` turns into an
        all-zero map (the verdict never gates).
    """
    if len(np.asarray(confidence)) == 0:
        return None
    return IsotonicCurve(confidence, correct, weight)


def fit_range(curve):
    """The confidence range a curve was fitted on, for reports: ``{"n", "min_confidence", "max_confidence"}``."""
    if curve is None:
        return {"n": 0, "min_confidence": None, "max_confidence": None}
    return {"n": int(curve.n), "min_confidence": curve.x_min, "max_confidence": curve.x_max}


def curve_value(curve, c, conservative=False):
    """The curve at confidence(s) ``c``: block mean, or with ``conservative`` the thin-block-guarded value; 0 with no
    curve."""
    c = np.atleast_1d(np.asarray(c, dtype=float))
    if curve is None:
        return np.zeros_like(c)
    return curve.lower(c) if conservative else curve.value(c)


def curve_to_class_map(curve, grid=GRID, conservative=True):
    """Sample the curve on ``grid`` and return one class's inner dict, ascending, values rounded to 4 decimals.

    By default (``conservative``) each value is the isotonic block mean, a calibrated point estimate, EXCEPT that a
    block with fewer than ``THIN_BLOCK_N`` labels is served at its 90% Wilson lower bound, so a thin block (typically
    at the low-confidence end) cannot clear the gate on a lucky estimate. Values are rounded DOWN to 4 decimals,
    which preserves monotonicity and keeps every served value at or below the curve.
    """
    # Round DOWN to 4 decimals, so rounding can never lift a value onto the gate (0.91996 is served as 0.9199).
    values = np.floor(curve_value(curve, grid, conservative) * 1e4 + 1e-9) / 1e4
    return {threshold_key(t): float(v) for t, v in zip(grid, values)}


def cap_class_map(class_map, cap=HOLD_BACK_CAP):
    """Cap every value of one class's map at ``cap`` (used to hold a class back from the gate); stays monotone."""
    return {k: min(v, cap) for k, v in class_map.items()}


def build_api_map(curves, grid=GRID, conservative=True):
    """Build the full API map from ``{"correct": curve_or_None, "incorrect": curve_or_None}``."""
    return {cls: curve_to_class_map(curves.get(cls), grid, conservative) for cls in API_CLASSES}


def api_lookup(class_map, confidence):
    """Serve ``confidence`` through one class's map exactly as sidewalk-ai-api's ``main.py`` does.

    Copied from the ``/process`` handler ("Find the highest mapping that's less than or equal to the confidence"):
    walk the dict in insertion order and keep the last value whose threshold is ``<= confidence``; 0 if none.
    """
    accuracy = 0
    for threshold, acc in class_map.items():
        if float(threshold) <= confidence:
            accuracy = acc
    return accuracy


def api_lookup_many(class_map, confidences):
    """Vectorised ``api_lookup`` for an ascending map (what ``validate_api_map`` checks). Returns a float array."""
    thresholds = np.array([float(k) for k in class_map], dtype=float)
    if np.any(np.diff(thresholds) <= 0):
        raise ValueError("api_lookup_many needs strictly ascending thresholds (the API's loop would differ)")
    values = np.array(list(class_map.values()), dtype=float)
    idx = np.searchsorted(thresholds, np.asarray(confidences, dtype=float), side="right") - 1
    out = np.where(idx >= 0, values[np.clip(idx, 0, None)], 0.0)
    return out


def validate_api_map(api_map):
    """Raise ``ValueError`` unless ``api_map`` is in the strict serving format.

    Checks: exactly the keys ``correct`` and ``incorrect``; string thresholds that parse as floats in [0, 1] with at
    most 6 decimals, strictly ascending in insertion order; values in [0, 1] with at most 4 decimals, non-decreasing.
    """
    if set(api_map) != set(API_CLASSES):
        raise ValueError(f"map keys must be {API_CLASSES}, got {sorted(api_map)}")
    for cls, class_map in api_map.items():
        if not class_map:
            raise ValueError(f"{cls}: empty map")
        thresholds = []
        for k, v in class_map.items():
            if not isinstance(k, str):
                raise ValueError(f"{cls}: threshold {k!r} is not a string")
            t = float(k)
            if not 0.0 <= t <= 1.0 or ("." in k and len(k.split(".")[1]) > 6):
                raise ValueError(f"{cls}: bad threshold {k!r}")
            if not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0 or round(v, 4) != v:
                raise ValueError(f"{cls}: bad value {v!r} at {k}")
            thresholds.append(t)
        if any(b <= a for a, b in zip(thresholds, thresholds[1:])):
            raise ValueError(f"{cls}: thresholds are not strictly ascending")
        values = list(class_map.values())
        if any(b < a for a, b in zip(values, values[1:])):
            raise ValueError(f"{cls}: values decrease")


def reliability_table(confidence, correct, predicted=None, weight=None, edges=RELIABILITY_EDGES):
    """Per-confidence-bin counts and rates, for reliability diagrams and ECE.

    Args:
        confidence: confidences of the predicted class.
        correct: 0/1 outcomes.
        predicted: optional predicted accuracy per example (e.g. the map's served value); its weighted mean per bin
            is reported as ``predicted``. Defaults to the confidence itself.
        weight: optional per-example weights.
        edges: bin edges; bins are ``[e_i, e_{i+1})`` except the last, which also includes its right edge.

    Returns:
        DataFrame with one row per non-empty bin: ``bin_lo, bin_hi, n, weight, mean_confidence, predicted,
        observed, se`` where ``observed`` is the weighted rate of correct verdicts and ``se`` its binomial standard
        error (using the effective sample size when weighted).
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    predicted = confidence if predicted is None else np.asarray(predicted, dtype=float)
    weight = np.ones_like(confidence) if weight is None else np.asarray(weight, dtype=float)
    edges = np.asarray(edges, dtype=float)
    idx = np.clip(np.searchsorted(edges, confidence, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        w = weight[m]
        if w.sum() <= 0:          # e.g. a class reweighted to a prior of 0: nothing to measure in this bin
            continue
        obs = np.average(correct[m], weights=w)
        n_eff = w.sum() ** 2 / (w ** 2).sum()
        rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": int(m.sum()), "weight": float(w.sum()),
                     "mean_confidence": float(np.average(confidence[m], weights=w)),
                     "predicted": float(np.average(predicted[m], weights=w)),
                     "observed": float(obs), "se": float(np.sqrt(obs * (1 - obs) / n_eff))})
    return pd.DataFrame(rows, columns=["bin_lo", "bin_hi", "n", "weight", "mean_confidence", "predicted",
                                       "observed", "se"])


def expected_calibration_error(table):
    """Weight-averaged ``|predicted - observed|`` over the bins of a ``reliability_table``."""
    if len(table) == 0:
        return float("nan")
    return float(np.average((table.predicted - table.observed).abs(), weights=table.weight))


def gate_summary(served, correct, weight=None, gate=GATE):
    """Coverage and precision of the verdicts a gate lets through.

    Args:
        served: served accuracy per example.
        correct: 0/1 outcome per example, or ``None`` when outcomes are unknown (precision is then NaN).
        weight: optional weights.

    Returns:
        dict with ``coverage`` (weighted fraction with served >= gate), ``n_pass`` and ``precision`` (weighted
        rate of correct verdicts among those passing; NaN if none pass).
    """
    served = np.asarray(served, dtype=float)
    weight = np.ones_like(served) if weight is None else np.asarray(weight, dtype=float)
    passed = served >= gate
    coverage = float(weight[passed].sum() / weight.sum()) if weight.sum() > 0 else float("nan")
    precision = float("nan")
    if correct is not None and passed.any():
        precision = float(np.average(np.asarray(correct, dtype=float)[passed], weights=weight[passed]))
    return {"coverage": coverage, "n_pass": int(passed.sum()), "precision": precision}
