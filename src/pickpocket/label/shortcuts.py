"""Shortcut baselines (plan 3, stage 0) on the double-grouped split.

Each feature set is fitted on the training cell of every (family fold i, target fold j) split and scored on its test
cell (family in fold i AND target block in fold j); test predictions are pooled over the 25 splits. Positives are Gold
and Silver; Bronze is left out. Stated before running: a shortcut is near chance when its pooled AUROC is at most 0.60.
`pairing` (longest complement) is the positive control: it should be well above chance if the labels carry pairing.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from ..qc.duplex import longest

LIMIT = 0.60
SHORTCUTS = ["abundance", "gc", "guide_kmer", "target_kmer"]
KMERS = ["".join(p) for p in itertools.product("ACGT", repeat=3)]


def kmer(s):
    v = np.zeros(64)
    for i in range(len(s) - 2):
        j = KMERS.index(s[i:i + 3]) if s[i:i + 3] in KMERS else -1
        if j >= 0:
            v[j] += 1
    return v / max(v.sum(), 1)


def gcf(s):
    return (s.count("G") + s.count("C")) / max(len(s), 1)


def features(u, half_pair=50):
    """Feature sets per unit: dict name -> matrix."""
    core = [s[max(len(s) // 2 - half_pair, 0):len(s) // 2 + half_pair] for s in u.target_seq]
    gk = {s: kmer(s) for s in set(u.guide_seq)}
    return {
        "abundance": np.c_[np.log1p(u.guide_calls), np.log1p(u.site_calls)],
        "gc": np.c_[[gcf(s) for s in u.guide_seq], [gcf(s) for s in u.target_seq]],
        "guide_kmer": np.vstack([gk[s] for s in u.guide_seq]),
        "target_kmer": np.vstack([kmer(s) for s in u.target_seq]),
        "pairing": np.c_[[longest((g, t)) for g, t in zip(u.guide_seq, core)]],
    }


def evaluate(u, feats, seed=0, n_boot=500):
    """u: units with y (1/0), fam_fold, tgt_fold, group. Returns one row per feature set."""
    rows = []
    rng = np.random.default_rng(seed)
    for name, X in feats.items():
        pred = np.full(len(u), np.nan)
        for i, j in itertools.product(range(u.fam_fold.max() + 1), range(u.tgt_fold.max() + 1)):
            tr = ((u.fam_fold != i) & (u.tgt_fold != j)).to_numpy()
            te = ((u.fam_fold == i) & (u.tgt_fold == j)).to_numpy()
            if not te.any() or u.y[tr].nunique() < 2:
                continue
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
            m.fit(X[tr], u.y[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
        ok = ~np.isnan(pred)
        y, p, g = u.y.to_numpy()[ok], pred[ok], u.group.to_numpy()[ok]
        if len(set(y)) < 2:
            continue
        codes, uniq = pd.factorize(g)
        by = [np.flatnonzero(codes == k) for k in range(len(uniq))]
        aucs, aps = [], []
        for _ in range(n_boot):
            ix = np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))])
            if len(set(y[ix])) == 2:
                aucs.append(roc_auc_score(y[ix], p[ix]))
                aps.append(average_precision_score(y[ix], p[ix]))
        rows.append({"features": name, "tested": int(ok.sum()), "positives": int(y.sum()), "prevalence": y.mean(),
                     "auroc": roc_auc_score(y, p), "auroc_lo": np.percentile(aucs, 2.5), "auroc_hi": np.percentile(aucs, 97.5),
                     "auprc": average_precision_score(y, p), "auprc_lo": np.percentile(aps, 2.5), "auprc_hi": np.percentile(aps, 97.5)})
    return pd.DataFrame(rows)
