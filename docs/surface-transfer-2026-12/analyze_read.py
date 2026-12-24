"""Score the blind model read of SurfaceProblem crops (surface-transfer-2026-12).

The readings are a model's opinion, never ground truth. The inputs are private (they carry
deployment names), so they stay outside the repo:
    python analyze_read.py <work dir with readings.csv and the PRIVATE_* files>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

W = Path(sys.argv[1])
B = 2000  # planned 4000; reduced for speed before any output was seen
HELD = ['city A', 'city B', 'tucson-az']
LONG = {'c': 'correct', 'i': 'incorrect', 'x': 'cant_tell'}


def wauc(y, s, w):
    """AUC of s for y == 1 with item weights; ties count half."""
    p, n = y == 1, y == 0
    if not p.any() or not n.any():
        return np.nan
    d = s[p][:, None] - s[n][None, :]
    ww = w[p][:, None] * w[n][None, :]
    return float((((d > 0) + 0.5 * (d == 0)) * ww).sum() / ww.sum())


def rate(k, n):
    lo, hi = proportion_confint(k, n, method='wilson')
    return f'{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]'


def boot_idx(m, rng):
    """Stratified resample: draw within each sampling cell."""
    return np.concatenate([rng.choice(g, len(g)) for g in m.groupby('cell').indices.values()])


r = pd.read_csv(W / 'readings.csv')
o = pd.read_csv(W / 'PRIVATE_order.csv').merge(r, on='item', validate='one_to_one')
for c in ('guide', 'functional'):
    o[c] = o[c].map(LONG)
first, second = o[o.rep == 0], o[o.rep == 1]
print('cards', len(o), 'verdicts', o.guide.value_counts().to_dict(), 'low confidence', (o.conf == 'l').mean().round(3))

print('\n== repeats')
q = first.merge(second, on='label_uid', validate='one_to_one', suffixes=('', '2'))
q['gap'] = (q.item2.str[1:].astype(int) - q.item.str[1:].astype(int)).abs()
for lab, g in (('all', q), ('gap > 20', q[q.gap > 20])):
    print(lab, *[f'{c} {rate((g[c] == g[c + "2"]).sum(), len(g))}' for c in ('guide', 'functional')], sep=' | ')

print('\n== anchors (experts)')
a = pd.read_pickle(W / 'PRIVATE_anchors.pkl').merge(first, on='label_uid', validate='one_to_one')
for c in ('guide', 'functional'):
    dec = a[a[c] != 'cant_tell']
    print(c, rate((dec[c] == dec.exp).sum(), len(dec)), pd.crosstab(dec.exp, dec[c]).to_dict('index'))
    for p, g in dec.groupby('prio'):
        print('   prio', p, rate((g[c] == g.exp).sum(), len(g)))
    for lab, g in (('held-out', dec[dec.split == 'test_heldout']), ('familiar', dec[dec.split != 'test_heldout']),
                   ('high conf', dec[dec.conf == 'h']), ('low conf', dec[dec.conf == 'l'])):
        print('  ', lab, rate((g[c] == g.exp).sum(), len(g)))
print('crowd vs expert on the same anchors', rate((a.true == a.exp).sum(), len(a)))

m = pd.read_pickle(W / 'PRIVATE_main.pkl').merge(first, on='label_uid', validate='one_to_one').reset_index(drop=True)
m['w'] = m.cell_N / m.cell_n
m = m[["label_uid", "grp", "cell", "true", "model", "right", "y", "s", "w", "guide", "functional", "cause", "conf"]]
rng = np.random.default_rng(20261223)
boots = [boot_idx(m, rng) for _ in range(B)]


def ci(f):
    v = np.array([f(m.iloc[i]) for i in boots])
    return f'{f(m):.3f} [{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]'


print('\n== reader says correct, by cell (n raw)')
for c in ('guide', 'functional'):
    print(c); print(m.pivot_table(index=['grp', 'true'], columns='right', values=c, aggfunc=lambda x: f"{(x == 'correct').sum()}/{len(x)}").to_string())

print('\n== held-out disagreements: who is right (weighted share)')
for c in ('guide', 'functional'):
    for grp in ['held-out', *HELD, 'familiar']:
        for t in ('either', 'incorrect', 'correct'):
            def sel(x):
                x = x[~x.right]
                x = x[x.grp.isin(HELD)] if grp == 'held-out' else x[x.grp == grp]
                return x if t == 'either' else x[x.true == t]
            share = lambda f: (lambda x: float(np.average(f(sel(x)), weights=sel(x).w)) if len(sel(x)) else np.nan)
            print(f"{c:10} {grp:9} crowd={t:9} n={len(sel(m)):3} "
                  f"crowd wrong {ci(share(lambda x: x[c] == x.model))} | model wrong {ci(share(lambda x: x[c] == x.true))} | "
                  f"ambiguous {share(lambda x: x[c] == 'cant_tell')(m):.3f}")

print('\n== overall crowd error rate against the reader (weighted)')
for c in ('guide', 'functional'):
    for grp in [*HELD, 'familiar']:
        for t in ('incorrect', 'correct'):
            f = lambda x: float(np.average((x[c] != x.true)[(x.grp == grp) & (x.true == t)], weights=x.w[(x.grp == grp) & (x.true == t)]))
            print(c, grp, 'crowd', t, ci(f))

print('\n== AUC against crowd and reader, same items')


def heldout_auc(x, y):
    """Per-deployment weighted AUC, combined with pair-count weights."""
    num = den = 0
    for g in HELD:
        k = (x.grp == g).to_numpy()
        yy, ww = y[k], x.w.to_numpy()[k]
        v, pairs = wauc(yy, x.s.to_numpy()[k], ww), ww[yy == 1].sum() * ww[yy == 0].sum()
        if pairs and v == v:
            num += v * pairs; den += pairs
    return num / den


def one(x, y, g):
    k = (x.grp == g).to_numpy()
    return wauc(y[k], x.s.to_numpy()[k], x.w.to_numpy()[k])


def target(x, c, treat):
    if c == 'crowd':
        return x, x.y.to_numpy()
    ct = x[c] == 'cant_tell'
    if treat == 'a':
        x = x[~ct]; return x, (x[c] == 'incorrect').astype(int).to_numpy()
    y = (x[c] == 'incorrect').astype(int)
    y = y.where(~ct, x.y if treat == 'b' else (x.model == 'correct').astype(int))
    return x, y.to_numpy()


def table(x, c, treat):
    z, y = target(x, c, treat)
    return dict(held=heldout_auc(z, y), **{g: one(z, y, g) for g in [*HELD, 'familiar']})


def fmt(f):
    v = np.array([f(m.iloc[i]) for i in boots])
    return f'{f(m):.3f} [{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]'


for c, treats in (('crowd', 'a'), ('guide', 'abc'), ('functional', 'abc')):
    for tr in treats:
        print(f'{c}/{tr}', ' '.join(f'{k}: {fmt(lambda x: table(x, c, tr)[k])}' for k in ('held', *HELD, 'familiar')))
for c in ('guide', 'functional'):
    def closed(x):
        cr, rd = table(x, 'crowd', 'a'), table(x, c, 'a')
        return 1 - (rd['familiar'] - rd['held']) / (cr['familiar'] - cr['held'])
    def gap(x):
        rd = table(x, c, 'a'); return rd['familiar'] - rd['held']
    print(c, 'gap under reader', fmt(gap), '| gap closed', fmt(closed))
print('gap under crowd', fmt(lambda x: (lambda t: t['familiar'] - t['held'])(table(x, 'crowd', 'a'))))

print('\n== causes on crowd-incorrect held-out rows the reader calls correct')
k = m[m.grp.isin(HELD) & (m.true == 'incorrect') & (m.guide == 'correct')]
print(k.pivot_table(index='cause', columns='grp', values='w', aggfunc=['size', 'sum'], fill_value=0).round(0).to_string())
