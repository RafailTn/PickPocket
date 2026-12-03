"""Phase 3: label table, tiers, negatives, splits, null controls and shortcut baselines.

    PATH=$PWD/deps/chimera/.pixi/envs/default/bin:$PATH PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.label.build

Writes data/processed/labels/{evidence,units,posteriors_by_split}.tsv.gz and results/labels/REPORT.md.

Tiers (plan 2.3), stable RNA (rRNA, snRNA):
  gold      curated site (data/ref/sno.tsv), label 1 whatever the assays say
  silver    posterior >= 0.95 (local FDR <= 5%) and strong in >= 2 independent studies
  bronze    posterior >= 0.5, soft label weighted by the posterior
  unlabelled strong in some study but posterior < 0.5; kept for positive-unlabelled learning
  negative  see negatives.py. Matched to curated positives: any evidence-free pair, so every family and site keeps
            the same ratio. Matched to Silver or Bronze positives: only `certified` pairs (testable and silent in a
            study other than chimeric eCLIP). User's rule, 2026-12-02. Never near the family's own curated sites.
  reserved  families kept for independent tests (splits.RESERVED): never anchors, never in training
C/D mRNA (the only genomic stratum that passed the gate): the recurring pairs of the passing assay pairs, as bronze
weighted by that pair's excess over the popularity null (1 - expected/observed). Their swap negatives are certified
pairs only (`mrna_certified`): no call of the family within one locus in any dataset, and a 4-fold pair would have been
seen with probability >= 0.5 in a dataset other than chimeric eCLIP, under that dataset's popularity null.

Gate (plan 5), stated before running: Silver FDR estimated by (a) permuting each study's responses among free items
and (b) chrM decoys scored with the stable-RNA parameters must both be <= 5%; every shortcut feature set must have
pooled double-grouped AUROC <= 0.60 against swap negatives. Window negatives are used only if they pass the same test.
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

from ..paths import DATA, RESULTS
from ..qc import calls as C
from ..qc import cross_assay as X
from ..qc.duplex import longest
from . import ds, evidence as E, negatives as N, shortcuts as S, splits as P

OUT = DATA / "processed" / "labels"
REPORT = RESULTS / "labels"
HALF = 100                      # target window: center +- 100 nt
SILVER, BRONZE = 0.95, 0.5
RATIO_SWAP, RATIO_WINDOW = 5, 5
STABLE = ["rRNA", "snRNA"]
U3 = "SNORD3"


class Genome:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.idx = {}
        for line in open(str(path) + ".fai"):
            n, ln, off, lb, lby = line.split("\t")[:5]
            self.idx[n] = (int(ln), int(off), int(lb), int(lby))

    def get(self, ref, s, e, strand="+"):
        ln, off, lb, lby = self.idx[ref]
        s, e = max(s, 0), min(e, ln)
        a, b = off + s // lb * lby + s % lb, off + e // lb * lby + e % lb
        self.f.seek(a)
        x = self.f.read(b - a).replace(b"\n", b"").decode().upper()
        return x.translate(str.maketrans("ACGTN", "TGCAN"))[::-1] if strand == "-" else x


def window(seq, center):
    """Target window around a 1-based center: (start0, end0, sequence)."""
    c = int(center) - 1
    s, e = max(c - HALF, 0), min(c + HALF, len(seq))
    return s, e, seq[s:e]


def curated(sno_tsv):
    s = pd.read_csv(sno_tsv, sep="\t", keep_default_na=False)
    rows = []
    for g, cls, k in zip(s.guide, s.guide_type, s.known_targets):
        for t in filter(None, k.split(";")):
            ref, pos = t.rsplit(":", 1)
            rows.append((cls, C.family(g), g, ref, int(pos)))
    d = pd.DataFrame(rows, columns=["cls", "fam", "guide", "ref", "center"])
    # several copies of one family list the same site: one curated site per family and position
    return d[d.fam != U3].drop_duplicates(["cls", "fam", "ref", "center"]).reset_index(drop=True)


def representative(data, stable_only=True):
    """family -> most-called guide id over all datasets."""
    n = {}
    for _, (_, d) in data.items():
        x = d[d.biotype.isin(STABLE)] if stable_only else d
        for g, k in x.guide.value_counts().items():
            n[g] = n.get(g, 0) + k
    best = {}
    for g, k in sorted(n.items(), key=lambda t: (-t[1], t[0])):      # ties broken by name, not by hash order
        best.setdefault(C.family(g), g)
    return best


# ---- label model

def fit_class(ev_c, anchor_keys, exclude_keys):
    """Fit DS on one class. Returns posterior per item (NaN for excluded), pi, theta."""
    key = list(zip(ev_c.fam, ev_c.ref, ev_c.bin))
    anchors = np.array([k in anchor_keys for k in key])
    use = np.array([k not in exclude_keys or k in anchor_keys for k in key])
    R = ev_c[E.STUDIES].to_numpy()
    strata = (ev_c.biotype == "snRNA").to_numpy().astype(int)
    q, pi, theta = ds.fit(R[use], anchors[use], strata[use])
    post = np.full(len(ev_c), np.nan)
    post[use] = q
    return post, pi, theta, anchors, use


def gold_anchors(gold, ev):
    """Anchor bin of each curated site: the bin within 50 nt with most reads (the centre bin if none)."""
    reads = ev.assign(n=ev.filter(like="O_").sum(axis=1)).set_index(["cls", "fam", "ref", "bin"]).n.to_dict()
    out = []
    for r in gold.itertuples():
        b0 = int(r.center) // E.BIN
        cand = [b0, b0 - 1, b0 + 1]
        out.append(max(cand, key=lambda b: (reads.get((r.cls, r.fam, r.ref, b), 0), b == b0)))
    return out


def runs(items):
    """Adjacent bins of one class, family and reference -> one unit (index of the run per row)."""
    t = items.sort_values(["cls", "fam", "ref", "bin"])
    new = (t.cls != t.cls.shift()) | (t.fam != t.fam.shift()) | (t.ref != t.ref.shift()) | (t.bin.diff() != 1)
    return t.assign(run=new.cumsum())


def tier_of(post, n_strong):
    return np.select([(post >= SILVER) & (n_strong >= 2), post >= BRONZE], ["silver", "bronze"], "unlabelled")


# ---- main pieces

def stable_units(ev, gold, stable):
    """Fit the label model per class and return (units, items with posteriors, model parameters)."""
    gold = gold[gold.ref.isin(stable)].copy()
    gold["bin"] = gold_anchors(gold, ev)
    res = gold[gold.fam.isin(P.RESERVED)]
    gold = gold[~gold.fam.isin(P.RESERVED)]
    ev = ev[ev.fam != U3]
    st = ev[ev.biotype.isin(STABLE) & ~ev.fam.isin(P.RESERVED)].copy()
    st["post"], st["anchor"], st["halo"] = np.nan, False, False
    params, units = {}, []
    for cls in ("C/D", "H/ACA"):
        e = st[st.cls == cls]
        g = gold[gold.cls == cls]
        anchor = set(zip(g.fam, g.ref, g.bin))
        halo = {(f, r, b + d) for f, r, b in anchor for d in range(-P_HALO, P_HALO + 1)}
        post, pi, theta, anchors, use = fit_class(e, anchor, halo)
        st.loc[e.index, "post"] = post
        st.loc[e.index, "anchor"] = anchors
        st.loc[e.index, "halo"] = ~use
        params[cls] = {"pi": pi.tolist(), "theta": theta.tolist(), "items": int(use.sum()), "anchors": int(anchors.sum())}
    # data units
    strong = (st[E.STUDIES] == 2).any(axis=1)
    cand = st[(~st.anchor.astype(bool)) & (~st.halo.astype(bool)) & ((st.post >= BRONZE) | strong)]
    r = runs(cand)
    agg = r.groupby("run").agg(cls=("cls", "first"), fam=("fam", "first"), ref=("ref", "first"), biotype=("biotype", "first"),
                               b0=("bin", "min"), b1=("bin", "max"), posterior=("post", "max"),
                               **{s: (s, "max") for s in E.STUDIES})
    agg["n_strong"] = (agg[E.STUDIES] == 2).sum(axis=1)
    agg["tier"] = tier_of(agg.posterior, agg.n_strong)
    agg["center"] = ((agg.b0 + agg.b1 + 1) * E.BIN) // 2
    agg["bin"] = (agg.center // E.BIN).astype(int)
    agg["src_bins"] = agg.b0.astype(str) + "-" + agg.b1.astype(str)
    # gold units: support from the anchor bin and its neighbours
    sup = st.set_index(["cls", "fam", "ref", "bin"])
    allev = ev.set_index(["cls", "fam", "ref", "bin"])
    rows = []
    for t, tier in ((gold, "gold"), (res, "reserved")):
        for x in t.itertuples():
            ks = [(x.cls, x.fam, x.ref, x.bin + d) for d in (-1, 0, 1)]
            v = allev.reindex(ks)[E.STUDIES].fillna(-1).max()
            p = sup.post.get((x.cls, x.fam, x.ref, x.bin), np.nan) if tier == "gold" else np.nan
            rows.append({"cls": x.cls, "fam": x.fam, "ref": x.ref, "center": x.center, "bin": x.bin, "tier": tier,
                         "posterior": p, "curated_guide": x.guide, **v.astype(int).to_dict(),
                         "n_strong": int((v == 2).sum()), "src_bins": str(x.bin)})
    g = pd.DataFrame(rows)
    g["biotype"] = np.where(g.ref.map(lambda r: r in stable and stable[r] == "rRNA"), "rRNA", "snRNA")
    u = pd.concat([g, agg.drop(columns=["b0", "b1"]).assign(curated_guide="")], ignore_index=True)
    u["mod"] = np.where(u.tier.isin(["gold", "reserved"]), np.where(u.cls == "C/D", "Nm", "Psi"), "")
    return u, st, params


P_HALO = N.HALO


def mrna_units(data, rep):
    """Recurring C/D mRNA pairs of the assay pairs that passed the genomic gate."""
    vd = pd.read_csv(RESULTS / "qc" / "cross_assay" / "verdict.tsv", sep="\t", keep_default_na=False)
    row = vd[(vd.cls == "C/D") & (vd.biotype == "mRNA_exonic") & vd["pass"].astype(str).eq("True")]
    if not len(row) or not row.recurs.iloc[0]:
        return pd.DataFrame(), {}
    x = {k: X.stratum(d, "C/D", "mRNA_exonic") for k, (_, d) in data.items()}
    p = {k: X.pairs(v) for k, v in x.items()}
    w, rows, info = {}, [], {}
    for pair in row.recurs.iloc[0].split(", "):
        a, b = pair.split(" x ")
        r = X.recurrence(p[a], p[b])
        ex = max(0.0, 1 - r["expected"] / max(r["observed"], 1))
        info[pair] = {"observed": r["observed"], "expected": r["expected"], "weight": ex}
        for t in p[a].merge(p[b]).itertuples():
            w[(t.fam, t.loc)] = 1 - (1 - w.get((t.fam, t.loc), 0.0)) * (1 - ex)
    genes = pd.concat([v.assign(loc=v.ref.astype(str) + ":" + v.strand.astype(str) + ":" +
                                ((v.start + v.end) // 2 // X.BIN).astype(str))[["fam", "loc", "gene"]] for v in x.values()])
    gene = genes.groupby(["fam", "loc"]).gene.agg(lambda s: s.mode().iat[0] if len(s.mode()) else "").to_dict()
    for (fam, loc), weight in w.items():
        ref, strand, b = loc.split(":")
        rows.append({"cls": "C/D", "fam": fam, "ref": ref, "strand": strand, "bin": int(b), "center": int(b) * X.BIN + X.BIN // 2,
                     "biotype": "mRNA_exonic", "tier": "bronze", "posterior": weight, "gene": gene.get((fam, loc), "")})
    return pd.DataFrame(rows), info


def mrna_certified(data, mp):
    """(cls, fam, ref, bin) of candidate families x candidate loci that may be C/D mRNA negatives (see module text)."""
    fams = set(mp.fam)
    locs = set(zip(mp.ref.astype(str), mp.strand.astype(str), mp.bin.astype(int)))
    seen, power = set(), {}
    for name, (_, d) in data.items():
        p = X.pairs(X.stratum(d, "C/D", "mRNA_exonic"))
        if not len(p):
            continue
        key = [tuple(l.rsplit(":", 2)) for l in p["loc"]]
        for f, (r, s, b) in zip(p.fam, key):
            seen.update((f, r, s, int(b) + k) for k in (-1, 0, 1))
        if E.STUDY[name] == "eCLIP":
            continue
        fi, uf = pd.factorize(p.fam)
        li, ul = pd.factorize(pd.Series(p["loc"]))
        pr, col = X.presence(fi, li)
        row = {f: i for i, f in enumerate(uf)}
        for j, l in enumerate(ul):
            r, s, b = l.rsplit(":", 2)
            k = (r, s, int(b))
            if k not in locs:
                continue
            for f in fams & row.keys():
                q = 1 - (1 - pr[row[f], col[j]]) ** E.FOLD          # P(seen) for a pair 4-fold over popularity
                power[(f,) + k] = max(power.get((f,) + k, 0.0), q)
    return {("C/D", f, r, b) for (f, r, s, b), q in power.items() if q >= E.POWER and (f, r, s, b) not in seen}


def null_permutation(st, n_perm=20, seed=0):
    """Silver-like bins (posterior >= 0.95, strong in >= 2 studies) when each study's responses are permuted among the
    free items of its class and stratum; anchors keep their responses. Returns (real, mean permuted) per class."""
    rng = np.random.default_rng(seed)
    out = {}
    for cls, e in st.groupby("cls"):
        use = ~e.halo.astype(bool)
        e = e[use]
        anchors = e.anchor.astype(bool).to_numpy()
        R = e[E.STUDIES].to_numpy().copy()
        strata = (e.biotype == "snRNA").to_numpy().astype(int)
        q, _, _ = ds.fit(R, anchors, strata)
        n_real = int(((q >= SILVER) & ((R == 2).sum(1) >= 2) & ~anchors).sum())
        perm = []
        for _ in range(n_perm):
            Rp = R.copy()
            for s in range(R.shape[1]):
                for k in (0, 1):
                    m = np.flatnonzero(~anchors & (strata == k))
                    Rp[m, s] = Rp[rng.permutation(m), s]
            qp, _, _ = ds.fit(Rp, anchors, strata)
            perm.append(int(((qp >= SILVER) & ((Rp == 2).sum(1) >= 2) & ~anchors).sum()))
        out[cls] = {"real": n_real, "permuted_mean": float(np.mean(perm)), "permuted_max": int(np.max(perm)),
                    "free_items": int((~anchors).sum())}
    return out


def null_chrm(ev, params, st):
    """chrM items scored with each class's fitted parameters and its rRNA prior."""
    out = {}
    for cls in ("C/D", "H/ACA"):
        d = ev[(ev.cls == cls) & (ev.biotype == "chrM") & (ev.fam != U3) & ~ev.fam.isin(P.RESERVED)]
        e = st[(st.cls == cls) & ~st.halo.astype(bool) & ~st.anchor.astype(bool) & (st.biotype == "rRNA")]
        if not len(d):
            continue
        th, pi = np.array(params[cls]["theta"]), np.array(params[cls]["pi"])
        R = d[E.STUDIES].to_numpy()
        q, _, _ = ds.fit(R, np.zeros(len(d), bool), None, theta=th, pi=pi[:1])
        dec = int(((q >= SILVER) & ((R == 2).sum(1) >= 2)).sum())
        real = int(((e.post >= SILVER) & ((e[E.STUDIES] == 2).sum(axis=1) >= 2)).sum())
        rate_d, rate_r = dec / len(d), real / max(len(e), 1)
        out[cls] = {"decoy_items": len(d), "decoy_silver": dec, "rrna_items": len(e), "rrna_silver": real,
                    "fdr": rate_d / rate_r if rate_r > 0 else np.nan}
    return out


def by_split(units, st):
    """Refit the label model for every (family fold, target fold) with anchors from training families and targets only.
    Returns a long table: unit, fam_fold i, tgt_fold j, posterior; gold units are scored as free items."""
    st = st.copy()
    key = list(zip(st.cls, st.fam, st.ref, st.bin))
    pos_of = {k: i for i, k in enumerate(key)}
    gold = units[units.tier == "gold"]
    data = units[units.tier.isin(["silver", "bronze", "unlabelled"]) & units.biotype.isin(STABLE)]
    rows = []
    K = int(units.fam_fold.max()) + 1
    for i, j in itertools.product(range(K), range(K)):
        for cls in ("C/D", "H/ACA"):
            e = st[(st.cls == cls) & ~st.halo.astype(bool)]
            g = gold[(gold.cls == cls) & (gold.fam_fold != i) & (gold.tgt_fold != j)]
            anchor = set(zip(g.fam, g.ref, g.bin))
            k = list(zip(e.fam, e.ref, e.bin))
            anchors = np.array([x in anchor for x in k])
            q, _, _ = ds.fit(e[E.STUDIES].to_numpy(), anchors, (e.biotype == "snRNA").to_numpy().astype(int))
            post = dict(zip(k, q))
            for u in data[data.cls == cls].itertuples():
                b0, b1 = map(int, u.src_bins.split("-"))
                v = [post.get((u.fam, u.ref, b), np.nan) for b in range(b0, b1 + 1)]
                rows.append((u.unit, i, j, np.nanmax(v) if not np.all(np.isnan(v)) else np.nan))
            for u in gold[(gold.cls == cls) & (gold.fam_fold == i) & (gold.tgt_fold == j)].itertuples():
                rows.append((u.unit, i, j, post.get((u.fam, u.ref, u.bin), np.nan)))
    return pd.DataFrame(rows, columns=["unit", "fam_fold", "tgt_fold", "posterior"])


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    sno = C.read_fasta(DATA / "ref" / "sno.fa")
    ref = C.read_fasta(DATA / "ref" / "stable.fa")
    st_tsv = pd.read_csv(DATA / "ref" / "stable.tsv", sep="\t")
    stable = dict(zip(st_tsv.ref, st_tsv.biotype))
    stable = {k: v for k, v in stable.items() if v in STABLE}
    data = X.datasets()
    print("loaded", {k: len(v[1]) for k, v in data.items()}, flush=True)
    rep = representative(data)
    ev = E.build(data)
    ev.to_csv(OUT / "evidence.tsv.gz", sep="\t", index=False, float_format="%.5g")
    print("evidence", len(ev), flush=True)
    gold = curated(DATA / "ref" / "sno.tsv")
    units, st, params = stable_units(ev, gold, stable)
    # evidence without snoKARR: the held-out-assay test
    ev_nk = ev.assign(snoKARR=-1)
    ev_nk = ev_nk[(ev_nk[E.STUDIES] >= 0).any(axis=1)]
    u_nk, st_nk, _ = stable_units(ev_nk, gold, stable)
    nk = st_nk.set_index(["cls", "fam", "ref", "bin"]).post
    units["posterior_no_snokarr"] = [
        np.nanmax([nk.get((u.cls, u.fam, u.ref, b), np.nan) for b in range(int(u.src_bins.split("-")[0]), int(u.src_bins.split("-")[-1]) + 1)])
        if u.tier not in ("gold", "reserved") else np.nan for u in units.itertuples()]
    mr, mr_info = mrna_units(data, rep)
    print("units", units.tier.value_counts().to_dict(), "mRNA", len(mr), flush=True)

    # guide groups and target blocks
    gcl = P.cdhit_clusters(sno)
    group = P.guide_groups(sno, gcl)
    rcl = P.cdhit_clusters({k: v for k, v in ref.items() if k in stable})
    units["strand"] = "+"
    if len(mr):
        units = pd.concat([units, mr], ignore_index=True)
    units["group"] = units.fam.map(lambda f: group.get(f, f))
    units["tgt_block"] = [("gene:" + g) if b == "mRNA_exonic" else P.target_block(r, c, rcl)
                          for r, c, b, g in zip(units.ref, units.center, units.biotype, units.get("gene", pd.Series("", index=units.index)).fillna(""))]
    units["label"] = np.select([units.tier.isin(["gold", "silver"]), units.tier == "bronze"], [1.0, 1.0], np.nan)
    units["weight"] = np.select([units.tier.isin(["gold", "silver"]), units.tier == "bronze"], [1.0, units.posterior.fillna(0)], 0.0)
    units["unit"] = [f"u{i:06d}" for i in range(len(units))]

    # negatives
    evs = ev[(ev.fam != U3) & ~ev.fam.isin(P.RESERVED)]
    pos = units[units.label.eq(1) & units.biotype.isin(STABLE)].copy()
    ref_len = {r: len(ref[r]) // E.BIN + 1 for r in stable}
    cur = [(c, f, r, int(x) // E.BIN) for c, f, r, x in zip(gold.cls, gold.fam, gold.ref, gold.center)]
    certified = N.pool(evs) - N.near(cur)
    free = N.evidence_free(evs, pos.groupby("cls").fam.unique().to_dict(), ref_len, cur)
    pos["target_seq"] = [window(ref[r], c)[2] for r, c in zip(pos.ref, pos.center)]
    # user's rule (2026-12-02): untestable negatives only for curated positives; Silver and Bronze get certified ones
    every, used = set(zip(pos.fam, pos.ref, pos.bin)), set()
    is_cur = (pos.tier == "gold").to_numpy()
    sw = pd.concat([N.swap(pos[is_cur], certified | free, RATIO_SWAP, group, seed=0, exclude=every),
                    N.swap(pos[~is_cur], certified, RATIO_SWAP, group, seed=2, exclude=every)], ignore_index=True)
    wn = pd.concat([N.window(pos[is_cur], certified | free, ref, RATIO_WINDOW, HALF, seed=0, used=used),
                    N.window(pos[~is_cur], certified, ref, RATIO_WINDOW, HALF, seed=2, used=used)], ignore_index=True)
    negs = []
    for t, name in ((sw, "swap"), (wn, "window")):
        if not len(t):
            continue
        src = units.loc[t.src]
        n = pd.DataFrame({"cls": t.cls.to_numpy(), "fam": t.fam.to_numpy(), "ref": t.ref.to_numpy(), "bin": t.bin.to_numpy(),
                          "center": src.center.to_numpy() if name == "swap" else t.bin.to_numpy() * E.BIN + E.BIN // 2,
                          "biotype": src.biotype.to_numpy(), "tier": "negative", "neg_type": name,
                          "certified": [k in certified for k in zip(t.cls, t.fam, t.ref, t.bin)],
                          "src_unit": src.unit.to_numpy(), "strand": "+", "label": 0.0, "weight": 1.0})
        negs.append(n)
    # mRNA swap negatives: certified pairs only (positives are data-derived)
    if len(mr):
        mp = units[units.biotype == "mRNA_exonic"]
        el = mrna_certified(data, mp) - set(zip(mp.cls, mp.fam, mp.ref, mp.bin))
        print("mRNA certified pairs", len(el), flush=True)
        ms = N.swap(mp, el, RATIO_SWAP, group, seed=1)
        src = units.loc[ms.src]
        negs.append(pd.DataFrame({"cls": ms.cls.to_numpy(), "fam": ms.fam.to_numpy(), "ref": ms.ref.to_numpy(), "bin": ms.bin.to_numpy(),
                                  "center": src.center.to_numpy(), "biotype": "mRNA_exonic", "tier": "negative", "neg_type": "swap",
                                  "certified": True, "src_unit": src.unit.to_numpy(), "strand": src.strand.to_numpy(),
                                  "gene": src.gene.to_numpy(), "label": 0.0, "weight": 1.0}))
    neg = pd.concat(negs, ignore_index=True)
    neg["group"] = neg.fam.map(lambda f: group.get(f, f))
    neg["tgt_block"] = units.set_index("unit").tgt_block.reindex(neg.src_unit).to_numpy()
    wmask = neg.neg_type == "window"
    neg.loc[wmask, "tgt_block"] = [P.target_block(r, c, rcl) for r, c in zip(neg.ref[wmask], neg.center[wmask])]
    neg["unit"] = [f"n{i:06d}" for i in range(len(neg))]
    units = pd.concat([units, neg], ignore_index=True)

    # sequences, abundance
    gen = None
    seqs, ws, we = [], [], []
    for r in units.itertuples():
        if r.biotype == "mRNA_exonic":
            gen = gen or Genome(DATA / "ref" / "genome.fa")
            s0, e0 = int(r.center) - 1 - HALF, int(r.center) - 1 + HALF
            seqs.append(gen.get(r.ref, s0, e0, r.strand))
            ws.append(max(s0, 0)); we.append(e0)
        else:
            s0, e0, s = window(ref[r.ref], r.center)
            seqs.append(s); ws.append(s0); we.append(e0)
    units["target_seq"], units["win_start"], units["win_end"] = seqs, ws, we
    # one guide sequence per family for positives and negatives alike, or the guide itself would give the label away
    cur = gold.groupby("fam").guide.first().to_dict()
    first = {}
    for g in sno:
        first.setdefault(C.family(g), g)
    pick = {f: next((g for g in (rep.get(f), cur.get(f), first.get(f)) if g in sno), "") for f in units.fam.unique()}
    units["guide"] = units.fam.map(pick)
    units["guide_seq"] = units.guide.map(sno).fillna("")
    oc = [c for c in ev.columns if c.startswith("O_")]
    tot = ev.assign(n=ev[oc].sum(axis=1))
    gcalls = tot[tot.biotype.isin(STABLE)].groupby(["cls", "fam"]).n.sum()
    scalls = tot[tot.biotype.isin(STABLE)].groupby(["ref", "bin"]).n.sum()
    units["guide_calls"] = [gcalls.get((c, f), 0) for c, f in zip(units.cls, units.fam)]
    # reads of OTHER families at the site: the pair's own reads would leak the label into the abundance baseline
    own = tot[tot.biotype.isin(STABLE)].set_index(["cls", "fam", "ref", "bin"]).n
    units["site_calls"] = [scalls.get((r, b), 0) - own.get((c, f, r, b), 0)
                           for c, f, r, b in zip(units.cls, units.fam, units.ref, units.bin)]
    units["lc"] = [longest((g, t[max(len(t) // 2 - 50, 0):len(t) // 2 + 50])) if g and t else 0
                   for g, t in zip(units.guide_seq, units.target_seq)]
    med = units[units.tier.isin(["gold", "silver"])].groupby("cls").lc.median()
    units["hard"] = (units.tier == "negative") & (units.lc >= units.cls.map(med))

    # folds
    lab = units.label.fillna(0) * units.weight
    fam_fold = P.assign_folds(units.group, units.cls, lab)
    st_mask = units.biotype != "mRNA_exonic"
    tgt_fold = P.assign_folds(units.tgt_block[st_mask], units.cls[st_mask], lab[st_mask])
    if (~st_mask).any():
        tgt_fold |= P.assign_folds(units.tgt_block[~st_mask], units.cls[~st_mask], lab[~st_mask])
    units["fam_fold"] = units.group.map(fam_fold).astype(int)
    units["tgt_fold"] = units.tgt_block.map(tgt_fold).astype(int)
    reserved = units.fam.isin(P.RESERVED)
    units.loc[reserved, ["fam_fold", "tgt_fold"]] = -1
    units.loc[reserved & (units.tier != "reserved"), "tier"] = "reserved"

    # per-split posteriors (anchors from training families and targets only)
    bs = by_split(units[~reserved], st)
    bs.to_csv(OUT / "posteriors_by_split.tsv.gz", sep="\t", index=False, float_format="%.5g")
    cols = ["unit", "cls", "fam", "group", "guide", "guide_seq", "biotype", "ref", "strand", "center", "bin", "src_bins",
            "win_start", "win_end", "target_seq", "tier", "label", "weight", "posterior", "posterior_no_snokarr",
            *E.STUDIES, "n_strong", "mod", "neg_type", "certified", "hard", "src_unit", "gene", "lc", "guide_calls",
            "site_calls", "tgt_block", "fam_fold", "tgt_fold"]
    for c in cols:
        if c not in units:
            units[c] = np.nan
    units[cols].to_csv(OUT / "units.tsv.gz", sep="\t", index=False, float_format="%.5g")

    # null controls and shortcuts
    nperm = null_permutation(st)
    nchrm = null_chrm(ev, params, st)
    sc = []
    base = units[~reserved & units.biotype.isin(STABLE)]
    for nt in ("swap", "window", "swap, certified only"):
        neg_ok = (base.tier == "negative") & (base.neg_type == nt.split(",")[0])
        if "certified" in nt:
            neg_ok &= base.certified.astype(bool)
        u = base[base.tier.isin(["gold", "silver"]) | neg_ok].copy()
        u["y"] = (u.tier != "negative").astype(int)
        u = u.reset_index(drop=True)
        r = S.evaluate(u, S.features(u))
        sc.append(r.assign(negatives=nt))
    sc = pd.concat(sc, ignore_index=True)
    sc.to_csv(REPORT / "shortcuts.tsv", sep="\t", index=False, float_format="%.4g")
    json.dump({"params": params, "null_permutation": nperm, "null_chrm": nchrm, "mrna": mr_info},
              open(REPORT / "model.json", "w"), indent=1, default=float)
    report(units, bs, params, nperm, nchrm, sc, mr_info)
    print(open(REPORT / "REPORT.md").read())


def _fmt(x, d=2):
    return "-" if pd.isna(x) else f"{x:.{d}f}"


def report(units, bs, params, nperm, nchrm, sc, mr_info):
    o = ["# Phase 3: labels, negatives and splits", "",
         "Generated by `pickpocket.label.build`; do not edit by hand. Rules: module text of `pickpocket/label/build.py` "
         "(tiers, gate), `negatives.py`, `splits.py`, `shortcuts.py`. U3 is excluded. A unit is a guide family x target site "
         "(adjacent 50-nt bins merged); the target window is the site centre +- 100 nt.", "",
         "## 1. Units", ""]
    t = units.assign(n=1).pivot_table(index=["cls", "biotype"], columns="tier", values="n", aggfunc="sum", fill_value=0)
    o += ["| class | target | " + " | ".join(t.columns) + " |", "|---|---|" + "---|" * len(t.columns)]
    o += [f"| {c} | {b} | " + " | ".join(f"{int(v):,}" for v in r) + " |" for (c, b), r in t.iterrows()]
    pos = units[units.label.eq(1) & ~units.tier.eq("reserved")]
    fams = pos.groupby("cls").fam.nunique().to_dict()
    o += ["", f"Labelled positive families: {fams}. Bronze weights: mean {pos[pos.tier == 'bronze'].weight.mean():.2f}. "
          f"Negatives: {units[units.tier == 'negative'].neg_type.value_counts().to_dict()}; certified "
          f"{units[(units.tier == 'negative')].certified.astype(bool).mean():.0%}; hard (longest complement at least the "
          f"positives' median) {units[units.tier == 'negative'].hard.astype(bool).mean():.0%}.", ""]
    stp = units[units.label.eq(1) & units.biotype.isin(STABLE) & (units.tier != "reserved")]
    stn = units[(units.tier == "negative") & (units.neg_type == "swap") & units.biotype.isin(STABLE)]
    fr = (stn.groupby(["cls", "fam"]).size() / stp.groupby(["cls", "fam"]).size()).reindex(stp.groupby(["cls", "fam"]).size().index).fillna(0)
    sk = stp.assign(k=stp.ref + ":" + stp.bin.astype(str)).groupby("k").size()
    sr = (stn.merge(units[["unit", "ref", "bin"]].rename(columns={"unit": "src_unit", "ref": "sref", "bin": "sbin"}), on="src_unit")
          .assign(k=lambda v: v.sref + ":" + v.sbin.astype(str)).groupby("k").size().reindex(sk.index).fillna(0) / sk)
    o += [f"Swap negatives per positive (target {RATIO_SWAP}): exactly {RATIO_SWAP} for {(fr == RATIO_SWAP).mean():.0%} of families "
          f"(range {fr.min():.1f}-{fr.max():.1f}) and {(sr == RATIO_SWAP).mean():.0%} of sites (range {sr.min():.1f}-{sr.max():.1f}).", ""]
    o += ["## 2. Label model (Dawid-Skene, per class)", "",
          "Rates are P(response | truth) per study, from all items of the class; `pi` is the prior per stratum (rRNA, snRNA).", "",
          "| class | study | P(strong given true) | P(weak given true) | P(strong given false) | P(weak given false) | LR strong |", "|---|---|---|---|---|---|---|"]
    for cls, p in params.items():
        th = np.array(p["theta"])
        for k, s in enumerate(E.STUDIES):
            o.append(f"| {cls} | {s} | {th[k, 1, 2]:.3f} | {th[k, 1, 1]:.3f} | {th[k, 0, 2]:.4f} | {th[k, 0, 1]:.4f} | {th[k, 1, 2] / th[k, 0, 2]:.0f} |")
    o += [""] + [f"- {cls}: pi rRNA {p['pi'][0]:.4f}" + (f", snRNA {p['pi'][1]:.4f}" if len(p['pi']) > 1 else "") +
                 f"; {p['items']:,} items, {p['anchors']} anchors." for cls, p in params.items()]
    o += ["", "## 3. Null controls (gate: Silver FDR <= 5%)", "",
          "| control | class | real Silver-like bins | null | FDR estimate |", "|---|---|---|---|---|"]
    for cls, r in nperm.items():
        f = r["permuted_mean"] / r["real"] if r["real"] else np.nan
        o.append(f"| responses permuted among free items (20x) | {cls} | {r['real']} | {r['permuted_mean']:.1f} (max {r['permuted_max']}) | {_fmt(100 * f, 1)}% |")
    for cls, r in nchrm.items():
        o.append(f"| chrM decoys, rRNA parameters | {cls} | {r['rrna_silver']} of {r['rrna_items']:,} | {r['decoy_silver']} of {r['decoy_items']:,} | {_fmt(100 * r['fdr'], 1)}% |")
    g = bs.merge(units[["unit", "tier", "cls"]], on="unit")
    hg = g[g.tier == "gold"]
    o += ["", "Curated sites of held-out families and targets, scored by a label model fitted without them:", "",
          "| class | sites | posterior >= 0.5 | posterior >= 0.95 | median |", "|---|---|---|---|---|"]
    for cls, v in hg.groupby("cls"):
        p = v.posterior.dropna()
        o.append(f"| {cls} | {len(p)} | {(p >= .5).mean():.0%} | {(p >= .95).mean():.0%} | {p.median():.2f} |")
    d = g[g.tier.isin(["silver", "bronze"])].merge(units[["unit", "posterior"]].rename(columns={"posterior": "full"}), on="unit")
    if len(d):
        o += ["", f"Silver and Bronze units refitted per split: median absolute change in posterior {np.median(np.abs(d.posterior - d.full)):.3f}, "
              f"tier changes in {((d.posterior >= SILVER) != (d.full >= SILVER)).mean():.1%} of unit x split rows at the Silver threshold."]
    o += ["", "## 4. Shortcut baselines (gate: AUROC <= 0.60 for every shortcut, swap negatives)", "",
          "Double-grouped: trained without the test family fold and target fold, pooled over 25 splits; intervals resample guide groups.", "",
          "| negatives | features | tested | positives | prevalence | AUROC (95% CI) | AUPRC (95% CI) |", "|---|---|---|---|---|---|---|"]
    for r in sc.itertuples():
        o.append(f"| {r.negatives} | {r.features} | {r.tested:,} | {r.positives} | {r.prevalence:.3f} | {r.auroc:.2f} ({r.auroc_lo:.2f}-{r.auroc_hi:.2f}) | {r.auprc:.2f} ({r.auprc_lo:.2f}-{r.auprc_hi:.2f}) |")
    o += ["", "`swap, certified only` is for information: certified negatives exist only where some assay had power, so they are "
          "not balanced per family and site, and abundance is expected to predict the label there.", "", "## 5. Splits", ""]
    nr = units[units.fam_fold >= 0]
    for side, col in (("family", "fam_fold"), ("target", "tgt_fold")):
        t = nr.assign(pos=nr.label.eq(1)).groupby([col, "cls"]).pos.sum().unstack(fill_value=0)
        o.append(f"- positives per {side} fold: " + "; ".join(f"{k}: " + ", ".join(f"{c} {int(v)}" for c, v in r.items()) for k, r in t.iterrows()))
    leak_g = nr.groupby("group").fam_fold.nunique().max()
    leak_t = nr.groupby("tgt_block").tgt_fold.nunique().max()
    o += [f"- guide groups: {nr.group.nunique()} (cd-hit-est 80% plus name families); target blocks: {nr.tgt_block.nunique()}. "
          f"Largest number of folds per group: {leak_g}; per block: {leak_t} (1 = no leakage).",
          f"- reserved families (never in training or anchors): {', '.join(sorted(P.RESERVED))}; units: {int((units.tier == 'reserved').sum())}."]
    if mr_info:
        o += ["", "## 6. C/D mRNA (genomic gate passed)", ""]
        o += [f"- {k}: {v['observed']} shared pairs, {v['expected']:.1f} expected; weight {v['weight']:.2f}." for k, v in mr_info.items()]
    perm_ok = all(r["real"] == 0 or r["permuted_mean"] / r["real"] <= .05 for r in nperm.values())
    chrm_ok = all(pd.isna(r["fdr"]) or r["fdr"] <= .05 for r in nchrm.values())
    sw = sc[(sc.negatives == "swap") & sc.features.isin(S.SHORTCUTS)]
    short_ok = bool(len(sw)) and (sw.auroc <= S.LIMIT).all()
    win = sc[(sc.negatives == "window") & sc.features.isin(S.SHORTCUTS)]
    o += ["", "## 7. Gate", "",
          f"- Silver FDR by permutation <= 5%: {'yes' if perm_ok else 'NO'}",
          f"- Silver FDR by chrM decoys <= 5%: {'yes' if chrm_ok else 'NO'}",
          f"- shortcuts near chance with swap negatives: {'yes' if short_ok else 'NO'}",
          f"- window negatives usable (same test): {'yes' if len(win) and (win.auroc <= S.LIMIT).all() else 'no'}",
          f"- **Phase 3 gate: {'PASS' if perm_ok and chrm_ok and short_ok else 'FAIL'}**"]
    (REPORT / "REPORT.md").write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
