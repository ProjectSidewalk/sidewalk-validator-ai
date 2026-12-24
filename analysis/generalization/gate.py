"""What the AI may vote in a city it never saw, at the site's 0.92 bar, under a few abstention rules.

For each fold model: fit the confidence map (isotonic, P(incorrect | score)) on its own familiar ``val`` rows, reweighted
to the type's production prior, as calibration/calibrate.py does. Apply it to the unseen cities. In each city, rows are
reweighted to that city's own share of incorrect labels (majority of >= 2 human votes, shrunk with 20 pseudo-labels), so
precision and coverage are what the city's own traffic would give. Rules:
  today   vote whenever the map clears the bar
  local   the map is refitted to the city's own incorrect share (needs only a count of human verdicts, no model change)
  strict  the bar inside the map is raised to ``g`` (chosen on development cities)
"""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

BAR = 0.92


def priors(votes):
    """``(type share, (type, city) share)`` of incorrect among labels with >= 2 human votes and a majority."""
    a, b = votes.ca + votes.ea, votes.cd + votes.ed; k = votes[(a + b >= 2) & (a != b)].assign(bad=lambda d: (d.cd + d.ed > d.ca + d.ea).astype(int))
    g = k.groupby("label_type").bad.mean(); c = k.groupby(["label_type", "city"]).bad.agg(["sum", "size"])
    p = g.reindex(c.index.get_level_values(0)).to_numpy()
    return g.to_dict(), dict(zip(c.index, (c["sum"] + 20 * p) / (c["size"] + 20)))


def weights(y, p):
    """Row weights that give share ``p`` of incorrect rows; sums to 1."""
    y = np.asarray(y); return np.where(y == 1, p / max(y.sum(), 1), (1 - p) / max((1 - y).sum(), 1))


def votes_for(vz, vy, z, prior, g=BAR):
    """Agree and Disagree masks for scores ``z``."""
    m = IsotonicRegression(out_of_bounds="clip").fit(vz, vy, sample_weight=weights(vy, prior) * len(vy)).predict(z)
    return 1 - m >= g, m >= g


def city_result(y, mask, p, side):
    """Weighted precision and coverage of one verdict in one city, plus the raw counts."""
    w = weights(y, p); ok = (y == 0) if side == "agree" else (y == 1)
    return dict(n=len(y), voted=int(mask.sum()), right=int((mask & ok).sum()), cover=w[mask].sum(), prec=w[mask & ok].sum() / w[mask].sum() if mask.any() else np.nan)
