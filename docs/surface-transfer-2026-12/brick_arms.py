"""Build the training splits of the brick-target experiment (surface-transfer-2026-12).

    python brick_arms.py <split.csv> <rawlabels dir> <experts.txt, one user_id per line> <out dir>

drop:    train and val rows tagged brick/cobblestone that the volunteer margin made ``incorrect`` and that no expert
         supports are removed.
control: as many non-brick margin-``incorrect`` rows are removed instead, matched on split and city; where a city has
         too few, the rest come from the other cities. No expert vote is used to pick them, except that rows an
         expert also rejected are spared, as in ``drop``.
Rows are removed after the round-3 selection, so nothing else changes. Test rows are untouched. The inputs and
outputs are private (they carry deployment names). Never put expert ids in the repo.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

split_csv, raw, experts, out = sys.argv[1:]
experts, out = set(Path(experts).read_text().split()), Path(out)
s = pd.read_csv(split_csv, dtype=str, keep_default_na=False)
assert s.label_uid.is_unique and (s.label_uid == s.city + ':' + s.label_id).all()

rejected = set()  # labels with at least one expert Disagree and no expert Agree
for city in s.city.unique():
    r = pd.read_csv(Path(raw) / f'{city}.csv', dtype=str, usecols=['label_id', 'label_type', 'validations'])
    r = r[r.label_type == 'SurfaceProblem'].dropna(subset=['validations'])
    for i, v in zip(r.label_id, r.validations):
        votes = {x['validation'] for x in json.loads(v) if x['user_id'] in experts and x.get('validator_type') != 'AI'}
        if 'Disagree' in votes and 'Agree' not in votes:
            rejected.add(f'{city}:{i}')

brick = s.tags.str.contains('brick|cobble', case=False)
pool = s.split.isin(['train', 'val']) & (s.class_source == 'margin') & (s.label_class == 'incorrect') \
    & ~s.label_uid.isin(rejected)
drop, rng, control = s[pool & brick], np.random.default_rng(20261223), []
for sp, d in drop.groupby('split'):
    c = s[pool & ~brick & (s.split == sp)]
    pick = []
    for city, n in d.city.value_counts().sort_index().items():
        ids = c.label_uid[c.city == city].to_numpy()
        pick += list(rng.choice(ids, min(n, len(ids)), replace=False))
    rest = c.label_uid[~c.label_uid.isin(pick)].to_numpy()
    control += pick + list(rng.choice(rest, len(d) - len(pick), replace=False))
for name, ids in (('drop', set(drop.label_uid)), ('control', set(control))):
    k = s[~s.label_uid.isin(ids)]
    assert len(ids) == len(drop) and len(k) == len(s) - len(drop)
    k.to_csv(out / f'split_{name}.csv', index=False, lineterminator='\n')
    print(name, 'removed', s[s.label_uid.isin(ids)].split.value_counts().to_dict(),
          'left', k.groupby(['split', 'label_class']).size().to_dict())
