"""Benchmark protocol shared by every Stage 2 runner (LightGBM in run.py, AutoGluon in automl.py): which rows train,
with which labels and weights, on which splits, and how predictions are scored. numpy, pandas and scikit-learn only.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from ..paths import DATA

STABLE = ["rRNA", "snRNA"]
SILVER = 0.95


def prepare(u, bs):
    """Non-reserved units (reset index) and each split's posteriors: anchors from its training families and targets;
    units without a refitted posterior keep the full fit."""
    u = u.copy()
    for c in ("posterior", "posterior_no_snokarr"):
        u[c] = pd.to_numeric(u[c], errors="coerce")
    w = u[(u.fam_fold >= 0).to_numpy()].reset_index(drop=True)
    post = {(i, j): w.unit.map(v.set_index("unit").posterior).fillna(w.posterior)
            for (i, j), v in bs.groupby(["fam_fold", "tgt_fold"])}
    return w, post


def load(version):
    """Units of a frozen label version joined to the features run.py wrote for it; returns (w, post)."""
    lab = DATA / "processed" / "labels" / version
    out = DATA / "processed" / "bench" / version
    u = pd.read_csv(lab / "units.tsv.gz", sep="\t", keep_default_na=False, na_values=[""])
    bs = pd.read_csv(lab / "posteriors_by_split.tsv.gz", sep="\t")
    pairs = pd.read_csv(out / "pairs.tsv.gz", sep="\t").rename(columns={"guide": "guide_seq", "target": "target_seq"})
    u = u.merge(pairs, on=["guide_seq", "target_seq", "cls"], how="left")
    u = u.merge(pd.read_csv(out / "features.tsv.gz", sep="\t"), on="pid", how="left")
    return prepare(u, bs)


# ---- labels per split

def labels(u, post, i=None, j=None, variant="full"):
    """y and weight for training rows; NaN y = not used. Gold 1; data units by the split's posterior; negatives 0."""
    y = pd.Series(np.nan, index=u.index)
    w = pd.Series(0.0, index=u.index)
    gold = u.tier == "gold"
    y[gold], w[gold] = 1.0, 1.0
    neg = (u.tier == "negative") & u.biotype.isin(STABLE)
    y[neg], w[neg] = 0.0, 1.0
    data = u.tier.isin(["silver", "bronze", "unlabelled"]) & u.biotype.isin(STABLE)
    if variant == "no_snokarr":
        p = u.posterior_no_snokarr
        strong = (u[["GSE114825", "PARIS2", "eCLIP"]] == 2).sum(axis=1)
    else:
        p = post.get((i, j), u.posterior) if i is not None and j is not None else u.posterior
        strong = u.n_strong
    p = pd.Series(p, index=u.index)
    keep = data & (p >= 0.5)
    y[keep] = 1.0
    w[keep] = np.where((p[keep] >= SILVER) & (strong[keep] >= 2), 1.0, p[keep])
    return y, w


def splits(u, setting):
    K = int(u.fam_fold.max()) + 1
    if setting == "double":
        for i, j in itertools.product(range(K), range(K)):
            yield i, j, (u.fam_fold != i) & (u.tgt_fold != j), (u.fam_fold == i) & (u.tgt_fold == j)
    elif setting == "family":
        for i in range(K):
            yield i, None, u.fam_fold != i, u.fam_fold == i
    elif setting == "target":
        for j in range(K):
            yield None, j, u.tgt_fold != j, u.tgt_fold == j


# ---- metrics

def _curve(y, s):
    """Distinct-threshold cumulative TP and FP, scores descending (as sklearn's _binary_clf_curve)."""
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    return tp, last + 1 - tp


def fast_aps(y, s):
    """Equal to sklearn average_precision_score for binary y (checked in tests)."""
    tp, fp = _curve(y, s)
    prec = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0, tp]) / tp[-1] * prec))


def fast_auroc(y, s):
    """Equal to sklearn roc_auc_score for binary y (trapezoid over distinct thresholds)."""
    tp, fp = _curve(y, s)
    tpr, fpr = np.r_[0, tp] / tp[-1], np.r_[0, fp] / fp[-1]
    return float(np.trapezoid(tpr, fpr))


def metric(y, s, g, n_boot=500, seed=0):
    ok = ~np.isnan(s)
    y, s, g = y[ok], s[ok], g[ok]
    if len(set(y)) < 2:
        return {}
    pr, rc, _ = precision_recall_curve(y, s)
    out = {"n": len(y), "positives": int(y.sum()), "prevalence": y.mean(), "auroc": roc_auc_score(y, s),
           "aps": average_precision_score(y, s), "recall_at_5fdr": rc[pr >= 0.95].max() if (pr >= 0.95).any() else 0.0}
    codes, uniq = pd.factorize(g)
    by = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    a, p = [], []
    for _ in range(n_boot):
        ix = np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))])
        if 0 < y[ix].sum() < len(ix):
            a.append(fast_auroc(y[ix], s[ix]))
            p.append(fast_aps(y[ix], s[ix]))
    out |= {"auroc_lo": np.percentile(a, 2.5), "auroc_hi": np.percentile(a, 97.5),
            "aps_lo": np.percentile(p, 2.5), "aps_hi": np.percentile(p, 97.5)}
    return out


def paired(y, a, b, g, n_boot=2000, seed=0):
    """APS(a) - APS(b) on the units both score, with the same guide-group resamples for both."""
    ok = ~np.isnan(a) & ~np.isnan(b)
    y, a, b, g = y[ok], a[ok], b[ok], g[ok]
    codes, uniq = pd.factorize(g)
    by = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        ix = np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))])
        if 0 < y[ix].sum() < len(ix):
            d.append(fast_aps(y[ix], a[ix]) - fast_aps(y[ix], b[ix]))
    return {"diff": average_precision_score(y, a) - average_precision_score(y, b), "lo": np.percentile(d, 2.5),
            "hi": np.percentile(d, 97.5), "p_le_0": np.mean(np.array(d) <= 0)}


def eval_sets(u):
    """name -> boolean mask over units; y = 1 for positives in the mask."""
    st = u.biotype.isin(STABLE) & (u.tier != "reserved")
    neg = u.tier == "negative"
    src_tier = u.src_unit.map(u.set_index("unit").tier)
    nk = u.tier.isin(["silver", "bronze"]) & st & (u.posterior_no_snokarr.fillna(0) < 0.5)
    nk_units = set(u.unit[nk])
    sets = {}
    for nt in ("swap", "window"):
        sets[nt] = st & (u.tier.isin(["gold", "silver"]) | (neg & (u.neg_type == nt)))
        for cls in ("C/D", "H/ACA"):
            sets[f"{nt}, {cls}"] = sets[nt] & (u.cls == cls)
    for t in ("gold", "silver", "bronze"):
        sets[f"tier {t}"] = st & ((u.tier == t) | (neg & (u.neg_type == "swap") & (src_tier == t)))
    sets["needs snoKARR"] = st & (nk | (neg & (u.neg_type == "swap") & u.src_unit.isin(nk_units)))
    sets["C/D mRNA (held out)"] = (u.biotype == "mRNA_exonic") & u.tier.isin(["bronze", "negative"])
    return sets


# ---- feature round of 2026-12-02: extension features and published-tool features, joined by pair id

FEATURE_TOOLS = ["risearch2", "rime"]     # snoGloBe trained on snoRNABase rRNA/snRNA sites (our Gold): baseline only


def load_ext(w, version, tools=FEATURE_TOOLS):
    """Add features_ext.tsv.gz and external_features/<tool>.tsv.gz columns to the units (by pid)."""
    out = DATA / "processed" / "bench" / version
    parts = [pd.read_csv(out / "features_ext.tsv.gz", sep="\t")]
    if (out / "features_cons.tsv.gz").exists():                   # wave 2 (conservation.py)
        parts.append(pd.read_csv(out / "features_cons.tsv.gz", sep="\t"))
    parts += [pd.read_csv(f, sep="\t") for t in tools if (f := out / "external_features" / f"{t}.tsv.gz").exists()]
    for p in parts:
        w = w.merge(p, on="pid", how="left")
    return w
