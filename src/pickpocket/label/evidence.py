"""Per-study evidence for every guide family x 50-nt bin of stable RNA, and of chrM (the decoy).

Each assay is reduced to one response per item, against its own abundance null (`qc.abundance`, the same matrices,
filters and over-dispersion as the QC battery):
    2  strong   q < .05 and at least 3 reads (the QC tier `q<.05`)
    1  weak     at least 2 reads and 4-fold over the null, not strong
    0  none     neither, and the assay had the power to see a pair (P(strong | 4-fold pair) >= 0.5)
   -1  missing  no power, or the family or site is not in the assay's matrix
CLASH and FLASH are one study (GSE114825): its response is the stronger of the two.
Chimeric eCLIP is a rater for C/D only (plan 2.1: not used for H/ACA).
"""
import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from ..qc import abundance as A

STUDY = {"CLASH": "GSE114825", "FLASH": "GSE114825", "PARIS2": "PARIS2", "eCLIP": "eCLIP", "snoKARR": "snoKARR"}
STUDIES = ["GSE114825", "PARIS2", "eCLIP", "snoKARR"]
NOT_FOR = {"eCLIP": {"H/ACA"}}            # study -> classes it may not rate
BIOTYPES = ["rRNA", "snRNA", "chrM"]
BIN = 50
FOLD, LEAST, POWER = 4, 3, 0.5
MIN_GUIDE = MIN_SITE = 20                  # as in the QC battery


def _sf(o, m, alpha):
    """P(X >= o) under the null mean m (negative binomial with over-dispersion alpha, Poisson if alpha is 0)."""
    if alpha < 1e-6:
        return poisson.sf(o - 1, m)
    return nbinom.sf(o - 1, 1 / alpha, 1 / (1 + alpha * m))


def _need(m, alpha, p_crit):
    """Smallest count that would be called strong at null mean m."""
    if alpha < 1e-6:
        k = poisson.isf(p_crit, m)
    else:
        k = nbinom.isf(p_crit, 1 / alpha, 1 / (1 + alpha * m))
    return np.maximum(np.nan_to_num(k, nan=1e9, posinf=1e9) + 1, LEAST)


def assay(calls, cls, biotype):
    """One assay, class and biotype: every family x bin of its matrix with O, M and the response."""
    x = calls[(calls.cls == cls) & (calls.biotype == biotype) & (calls.n_guides == 1) & (calls.target_arm.str.len() >= 25)]
    c = A.label(x, BIN)
    c = c[c.groupby("fam").fam.transform("size") >= MIN_GUIDE]
    c = c[c.groupby("site").site.transform("size") >= MIN_SITE]
    if not len(c):
        return pd.DataFrame()
    O, M, keep, fams, sites = A.matrices(c)
    u = keep & (M > 0.5)
    alpha = max(0.0, float(((O - M)[u] ** 2 - M[u]).sum() / (M[u] ** 2).sum())) if u.any() else 0.0
    m = np.maximum(M, 1e-9)
    p = _sf(O, m, alpha)
    q = A.bh(p.ravel()).reshape(p.shape)
    strong = (q < .05) & (O >= LEAST)
    weak = ~strong & (O >= 2) & (O >= FOLD * m)
    p_crit = p[q < .05].max() if (q < .05).any() else .05 / p.size
    need = _need(m, alpha, p_crit)
    power = _sf(need, FOLD * m, alpha)
    resp = np.where(strong, 2, np.where(weak, 1, np.where(power >= POWER, 0, -1)))
    i, j = np.indices(O.shape)
    return pd.DataFrame({"cls": cls, "biotype": biotype, "fam": np.array(fams)[i.ravel()], "site": np.array(sites)[j.ravel()],
                         "O": O.ravel().astype(int), "M": M.ravel(), "resp": resp.ravel(), "power": power.ravel()})


def build(data):
    """data: name -> (study, calls), as `qc.cross_assay.datasets()` returns.

    Returns one row per item (cls, biotype, fam, site) with one response column per study (-1 = missing),
    the reads of each dataset (O_<name>) and its null mean (M_<name>).
    """
    parts = []
    for name, (_, d) in data.items():
        for cls in ("C/D", "H/ACA"):
            if cls in NOT_FOR.get(STUDY[name], ()):
                continue
            for bt in BIOTYPES:
                a = assay(d, cls, bt)
                if len(a):
                    parts.append(a.assign(dataset=name))
    a = pd.concat(parts, ignore_index=True)
    key = ["cls", "biotype", "fam", "site"]
    out = a[key].drop_duplicates().reset_index(drop=True)
    for name in a.dataset.unique():
        v = a[a.dataset == name].set_index(key)
        out = out.join(v[["O", "M"]].rename(columns={"O": f"O_{name}", "M": f"M_{name}"}), on=key)
    a["study"] = a.dataset.map(STUDY)
    r = a.groupby(key + ["study"]).resp.max().unstack("study")
    out = out.join(r, on=key)
    for s in STUDIES:
        out[s] = out[s].fillna(-1).astype(int) if s in out else -1
    for c in out.columns:
        if c.startswith("O_"):
            out[c] = out[c].fillna(0).astype(int)
        elif c.startswith("M_"):
            out[c] = out[c].fillna(0.0)
    out = out[(out[STUDIES] >= 0).any(axis=1)].reset_index(drop=True)
    out[["ref", "bin"]] = out.site.str.rsplit(":", n=1, expand=True)
    out["bin"] = out["bin"].astype(int)
    return out
