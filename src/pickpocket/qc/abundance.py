"""QC 3: which guide x site pairs exceed what guide abundance x site abundance predicts?

Null per library: rank-1 expectation mu = guide total x site total, fitted by iterative
proportional fitting with strong cells masked, then summed over libraries. Over-dispersion is
estimated on unmasked cells. Pairs that do not pass are UNLABELLED, not negative: power is low.
"""
import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from .calls import family


def _ipf(o, rounds=8, iters=30, fold=4, least=5):
    """Rank-1 fit that ignores cells with o >= least and o > fold * mu."""
    mask = np.ones_like(o, bool)
    for _ in range(rounds):
        r, c = np.ones(o.shape[0]), np.ones(o.shape[1])
        x = np.where(mask, o, 0)
        for _ in range(iters):
            r = x.sum(1) / np.maximum((mask * c).sum(1), 1e-12)
            c = x.sum(0) / np.maximum((mask * r[:, None]).sum(0), 1e-12)
        mu = np.outer(r, c)
        new = ~((o >= least) & (o > fold * mu))
        if (new == mask).all():
            break
        mask = new
    return mu, mask


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def label(calls, bin_nt=50):
    """Add guide family and target site to calls."""
    return calls.assign(fam=[family(g) for g in calls.guide],
                        site=calls.ref + ":" + ((calls.start + calls.end) // 2 // bin_nt).astype(str))


def matrices(c):
    """Observed and expected counts, families x sites. Libraries are fitted separately, then summed."""
    fams, sites = sorted(c.fam.unique()), sorted(c.site.unique())
    fi, si = {f: i for i, f in enumerate(fams)}, {s: i for i, s in enumerate(sites)}
    O = np.zeros((len(fams), len(sites)))
    M, keep = np.zeros_like(O), np.ones_like(O, bool)
    for _, v in c.groupby("library"):
        o = np.zeros_like(O)
        np.add.at(o, (v.fam.map(fi).to_numpy(), v.site.map(si).to_numpy()), 1)
        mu, mask = _ipf(o)
        O += o
        M += mu
        keep &= mask
    return O, M, keep, fams, sites


def cells(calls, bin_nt=50, min_guide=20, min_site=20):
    """One row per observed guide-family x bin cell: O, mu, ratio, q, best arm, commonest guide.

    `calls` holds one class and one group of targets.
    """
    c = label(calls, bin_nt)
    c = c[c.groupby("fam").fam.transform("size") >= min_guide]
    c = c[c.groupby("site").site.transform("size") >= min_site]
    if not len(c):
        return pd.DataFrame(), np.nan
    O, M, keep, fams, sites = matrices(c)
    u = keep & (M > 0.5)
    alpha = max(0.0, float(((O - M)[u] ** 2 - M[u]).sum() / (M[u] ** 2).sum())) if u.any() else 0.0
    i, j = np.nonzero(O)
    o, m = O[i, j], np.maximum(M[i, j], 1e-9)
    p = poisson.sf(o - 1, m) if alpha < 1e-6 else nbinom.sf(o - 1, 1 / alpha, 1 / (1 + alpha * m))
    # correct over every cell of the matrix, not only the observed ones
    q = np.minimum(bh(np.concatenate([p, np.ones(O.size - len(p))]))[:len(p)], 1)
    out = pd.DataFrame({"fam": np.array(fams)[i], "site": np.array(sites)[j], "O": o.astype(int), "mu": m,
                        "ratio": o / m, "q": q})
    c = c.assign(n=c.target_arm.str.len()).sort_values(["n"], ascending=False)
    k = c.groupby(["fam", "site"]).agg(target=("target_arm", "first"), libs=("library", "nunique"),
                                       guide=("guide", lambda x: x.mode().iloc[0]),
                                       start=("start", "min"), end=("end", "max"), ref=("ref", "first")).reset_index()
    return out.merge(k, on=["fam", "site"]), alpha


def tier(r):
    """Evidence tier of a cell, by enrichment over abundance."""
    return np.select([(r.q < .05) & (r.O >= 3), r.ratio >= 4, r.ratio >= 1], ["q<.05", "4x+ n.s.", "1-4x"], "<1x")


def merge_sites(tiers, halo=2):
    """Collapse adjacent bins of one family and group into one site, and drop halo cells.

    A cell of a weaker group within `halo` bins of a known or q<.05 cell of the same family is the edge
    of that signal, not a separate observation.
    """
    t = tiers.copy()
    t[["r", "b"]] = [(x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in t.site]
    strong = {}
    for x in t[t.group.isin(["known", "q<.05"])].itertuples():
        strong.setdefault((x.fam, x.r), []).append((x.b, x.group))
    keep = []
    for x in t.itertuples():
        near = [g for b, g in strong.get((x.fam, x.r), []) if abs(b - x.b) <= halo]
        keep.append(x.group == "known" or (x.group == "q<.05" and "known" not in near)
                    or (x.group not in ("known", "q<.05") and not near))
    t = t[keep].sort_values(["group", "fam", "r", "b"])
    new = (t.b.diff() != 1) | (t.fam != t.fam.shift()) | (t.r != t.r.shift()) | (t.group != t.group.shift())
    return t.assign(run=new.cumsum()).groupby("run").agg(group=("group", "first"), fam=("fam", "first"), r=("r", "first"),
                                                         b0=("b", "min"), b1=("b", "max")).reset_index(drop=True)


def replicate(tiers, calls, bin_nt=50, min_guide=3, seed=0, n_boot=1000, p_cut=1e-3, least=3, detail=False):
    """Do the sites of one assay recur in another, beyond that assay's OWN abundance null?

    `tiers` has fam, site and group from assay A; `calls` are assay B's calls for the same class and
    target. Each merged site (one bin either side) is counted once. A site is `confirmed` when B has at
    least `least` calls there and Poisson P(X >= observed) < p_cut; `exp_confirmed` is the share that B's
    abundance alone would confirm. The weaker tiers are the control for B's over-dispersion. The ratio
    sum(observed) / sum(expected) is dominated by a few strong sites, so it is also given without the
    family that contributes most. With `detail`, returns (summary, one row per site).
    """
    c = label(calls, bin_nt)
    c = c[c.groupby("fam").fam.transform("size") >= min_guide]
    if not len(c) or not len(tiers):
        return (pd.DataFrame(), pd.DataFrame()) if detail else pd.DataFrame()
    O, M, _, fams, sites = matrices(c)
    fi, si = {f: i for i, f in enumerate(fams)}, {s: i for i, s in enumerate(sites)}
    t = merge_sites(tiers)
    t = t[t.fam.isin(list(fi))]
    rng, rows, per = np.random.default_rng(seed), [], []
    for grp, v in t.groupby("group"):
        o, m = np.zeros(len(v)), np.zeros(len(v))
        for k, r in enumerate(v.itertuples()):
            for b in range(r.b0 - 1, r.b1 + 2):
                j = si.get(f"{r.r}:{b}")
                if j is not None:
                    o[k] += O[fi[r.fam], j]
                    m[k] += M[fi[r.fam], j]
        ok = m > 0
        if ok.sum() < 5:
            continue
        o, m, fam = o[ok], m[ok], v.fam.to_numpy()[ok]
        per.append(v[ok].assign(seen=o, expected=m))
        conf = (o >= least) & (poisson.sf(o - 1, m) < p_cut)
        per[-1]["confirmed"] = conf
        need = np.maximum(poisson.isf(p_cut, m) + 1, least)      # smallest count that would confirm
        exp = poisson.sf(need - 1, m)
        codes, u = pd.factorize(fam)
        so, sm, sc, sn = (np.bincount(codes, x, len(u)) for x in (o, m, conf.astype(float), np.ones(len(o))))
        ix = rng.integers(0, len(u), (n_boot, len(u)))
        q = lambda a, b: np.percentile(a[ix].sum(1) / np.maximum(b[ix].sum(1), 1e-9), [2.5, 97.5])
        (rlo, rhi), (clo, chi) = q(so, sm), q(sc, sn)
        rest = np.arange(len(u)) != (so - sm).argmax()
        rows.append({"group": grp, "sites": len(o), "families": len(u), "expected": m.sum(), "observed": int(o.sum()),
                     "ratio": o.sum() / m.sum(), "lo": rlo, "hi": rhi,
                     "ratio_without_top_family": so[rest].sum() / max(sm[rest].sum(), 1e-9) if rest.any() else np.nan,
                     "confirmed": int(conf.sum()), "confirmed_share": conf.mean(), "conf_lo": clo, "conf_hi": chi,
                     "exp_confirmed": exp.mean(), "families_confirmed": len(set(fam[conf]))})
    return (pd.DataFrame(rows), pd.concat(per) if per else pd.DataFrame()) if detail else pd.DataFrame(rows)
