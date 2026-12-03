"""QC 1: does a guide land on its OWN known sites more than other guides do?

Null: calls of guides from other families, same library and class, over the same sites. This
controls for target abundance and for how easily a site is ligated or mapped.
"""
import numpy as np
import pandas as pd
from scipy.stats import binom

from .calls import family


def covers(start, end, positions, tol):
    m = np.zeros(len(start), bool)
    for p in positions:
        m |= (start - tol <= p) & (end + tol >= p)
    return m


def enrichment(calls, known, ref, tol=10, min_reads=20, alpha=0.01, fold=5):
    """One row per testable guide. `calls` is one library, role and class."""
    c = calls[calls.ref == ref]
    s, e, g = c.start.to_numpy(), c.end.to_numpy(), c.guide.to_numpy()
    fam = np.array([family(x) for x in g])
    rows = []
    for guide, n in c.guide.value_counts().items():
        pos = [p for r, p in known.get(guide, []) if r == ref]
        if n < min_reads or not pos:
            continue
        # other guides that share one of these sites are not a null for it
        shared = {x for x in set(g) if any(r == ref and p in pos for r, p in known.get(x, []))}
        other = (fam != family(guide)) & ~np.isin(g, list(shared))
        if other.sum() < 50:
            continue
        hit = covers(s, e, pos, tol)
        mine = g == guide
        obs = int(hit[mine].sum())
        p0 = (hit[other].sum() + 0.5) / (other.sum() + 1)
        rows.append({"guide": guide, "n": int(n), "obs": obs, "expected": n * p0, "p0": p0,
                     "pval": binom.sf(obs - 1, n, p0),
                     "pass": obs >= 5 and obs >= fold * n * p0})
    r = pd.DataFrame(rows)
    if len(r):
        r["pass"] &= r.pval < alpha / len(r)
    return r


def boot_ratio(r, rng, n=1000):
    """Pooled observed/expected with a 95% interval from resampling guides."""
    if not len(r):
        return (np.nan,) * 3
    o, e = r.obs.to_numpy(float), r.expected.to_numpy(float)
    idx = rng.integers(0, len(r), (n, len(r)))
    b = o[idx].sum(1) / e[idx].sum(1)
    return (o.sum() / e.sum(), *np.percentile(b, [2.5, 97.5]))
