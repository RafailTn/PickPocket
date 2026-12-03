"""QC across assays: the genomic gate, and how far rRNA sites agree.

    python -m pickpocket.qc.cross_assay                # results/qc/cross_assay/REPORT.md

Genomic gate (fixed 2026-12-01, before any snoKARR result). A stratum supplies label candidates only if
  floor       its longest-complement probability exceeds that of chrM in the same dataset (95% interval of the
              difference above 0, resampling guides) in at least one dataset, and is below chrM in none;
  recurrence  guide family x 100-nt locus pairs recur between two assays of different studies beyond what the
              popularity of guides and loci predicts (p < 0.05, Bonferroni over the assay pairs tested), with
              observed/expected above that of chrM for the same pair where chrM can be tested.
U3 is excluded. Targets within 200 kb of the guide's own family are already removed by the caller.
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, poisson

from ..paths import DATA, RESULTS
from . import calls as C
from . import duplex as D
from .run_dataset import load

STRATA = ("mRNA_exonic", "lncRNA_exonic", "intronic")
FLOOR = "chrM"
BIN = 100
MIN_PAIRS = 50          # fewer distinct guide-locus pairs in a dataset: not tested
U3 = "SNORD3"
SLACK = 1.05            # the null is up to 2% low in simulations (test_qc), so p is against 1.05 x expected


def datasets():
    """name -> (study, calls). Duplicated PARIS2 deposits are left out."""
    dup = pd.read_csv(DATA / "manifests" / "paris2_duplicates.tsv", sep="\t").run.tolist()
    spec = {"CLASH": ("GSE114825", "PRJNA472770", "CLASH", ()), "FLASH": ("GSE114825", "PRJNA472770", "FLASH", ()),
            "PARIS2": ("PARIS2", "PRJNA628878,PRJNA982110,paris2_merged", None, dup),
            "eCLIP": ("GSE277414", "phd_eclip", None, ()), "snoKARR": ("GSE261702", "PRJNA1088448", None, ())}
    out = {}
    for k, (study, projects, pattern, drop) in spec.items():
        if not any(list((DATA / "processed" / p).glob("*.usable.tsv.gz")) for p in projects.split(",")):
            continue
        d = load(projects, pattern, drop=drop)
        if len(d):
            out[k] = (study, d)
    return out


def stratum(d, cls, biotype):
    x = d[(d.cls == cls) & (d.biotype == biotype) & (d.n_guides == 1)]
    x = x.assign(fam=[C.family(g) for g in x.guide])
    return x[x.fam != U3]


# ---- floor

def floor_difference(a, b, n_boot=2000, seed=0):
    """Mean score of `a` minus mean score of `b` (tables with guide and score), with a 95% interval over guides."""
    guides = sorted(set(a.guide) | set(b.guide))
    code = {g: i for i, g in enumerate(guides)}
    w = []
    for t in (a, b):
        i = t.guide.map(code).to_numpy()
        w.append((np.bincount(i, t.score.to_numpy(), len(guides)), np.bincount(i, minlength=len(guides)).astype(float)))
    ix = np.random.default_rng(seed).integers(0, len(guides), (n_boot, len(guides)))
    m = [s[ix].sum(1) / np.maximum(n[ix].sum(1), 1e-9) for s, n in w]
    ok = np.all([n[ix].sum(1) > 0 for _, n in w], axis=0)
    lo, hi = np.percentile((m[0] - m[1])[ok], [2.5, 97.5])
    return a.score.mean() - b.score.mean(), lo, hi


def floor_table(data, seqs):
    rows = []
    for name, (_, d) in data.items():
        for cls in ("C/D", "H/ACA"):
            score = {b: D.compare(D.sites(stratum(d, cls, b)), seqs, per_site=True) for b in (*STRATA, FLOOR)}
            base = score[FLOOR]
            for b in STRATA:
                r = score[b]
                if r is None:
                    continue
                row = {"dataset": name, "cls": cls, "biotype": b, "sites": r["sites"], "guides": r["guides"],
                       "score": r["lc_swap"], "lo": r["lc_swap_lo"], "hi": r["lc_swap_hi"], "shuffle": r["lc_shuffle"]}
                if base is not None:
                    dif, lo, hi = floor_difference(r["per_site"], base["per_site"])
                    row |= {"chrM": base["lc_swap"], "chrM_sites": base["sites"], "diff": dif, "diff_lo": lo, "diff_hi": hi}
                rows.append(row)
    return pd.DataFrame(rows)


# ---- recurrence

def pairs(x):
    """Distinct guide family x locus pairs: family, locus."""
    loc = x.ref.astype(str) + ":" + x.strand.astype(str) + ":" + ((x.start + x.end) // 2 // BIN).astype(str)
    return pd.DataFrame({"fam": x.fam.to_numpy(), "loc": loc.to_numpy()}).drop_duplicates(ignore_index=True)


def presence(f, l, iters=400, tol=1e-5):
    """P(pair seen) = 1 - exp(-x_f * y_l), fitted so that every family and every locus has its number of partners.

    That is what calls give when they depend only on how popular guide and locus are. Loci with the same number of
    partners share y, so the result is (families x distinct partner counts, partner count of each locus -> column).
    """
    kf, kl = np.bincount(f).astype(float), np.bincount(l)
    ks, n_of = np.unique(kl, return_counts=True)
    x, y = kf / np.sqrt(kf.sum()), ks / np.sqrt(kf.sum())
    for _ in range(iters):
        x = x * kf / np.maximum(((1 - np.exp(-np.outer(x, y))) * n_of).sum(1), 1e-12)
        y = y * ks / np.maximum((1 - np.exp(-np.outer(x, y))).sum(0), 1e-12)
        x, y = np.minimum(x, 1e6), np.minimum(y, 1e6)
        if np.abs(((1 - np.exp(-np.outer(x, y))) * n_of).sum(1) / kf - 1).max() < tol:
            break
    return 1 - np.exp(-np.outer(x, y)), np.searchsorted(ks, kl)


def recurrence(a, b):
    """Do the pairs of `a` recur in `b`? a and b are tables from pairs(). Returns a dict, or None if too small.

    Expected overlap: sum over loci seen in both assays of P_a * P_b. The overlap is a sum of independent rare events,
    so the Poisson tail is slightly conservative; it is taken against SLACK x expected.
    """
    if min(len(a), len(b)) < MIN_PAIRS:
        return None
    P, at = [], []
    fams = pd.Index(pd.unique(pd.concat([a.fam, b.fam])))
    for t in (a, b):
        f, uf = pd.factorize(t.fam)
        l, ul = pd.factorize(t["loc"])
        p, col = presence(f, l)
        full = np.zeros((len(fams), p.shape[1]))
        full[fams.get_indexer(uf)] = p
        P.append(full)
        at.append(pd.Series(col, index=ul))
    both = at[0].index.intersection(at[1].index)
    n = pd.crosstab(at[0][both].to_numpy(), at[1][both].to_numpy()) if len(both) else pd.DataFrame()
    exp = sum(n.loc[i, j] * (P[0][:, i] * P[1][:, j]).sum() for i in n.index for j in n.columns) if len(both) else 0.0
    obs = len(a.merge(b))
    return {"pairs_a": len(a), "pairs_b": len(b), "shared_loci": len(both), "observed": obs, "expected": exp,
            "ratio": obs / max(exp, 1e-9), "p": poisson.sf(obs - 1, SLACK * exp)}


def recurrence_table(data):
    rows, shared = [], []
    for cls in ("C/D", "H/ACA"):
        for b in (*STRATA, FLOOR):
            x = {k: stratum(d, cls, b) for k, (_, d) in data.items()}
            p = {k: pairs(v) for k, v in x.items()}
            for m, n in itertools.combinations(p, 2):
                r = recurrence(p[m], p[n])
                if r is None:
                    continue
                rows.append({"cls": cls, "biotype": b, "a": m, "b": n, "independent": data[m][0] != data[n][0]} | r)
                if b != FLOOR:
                    shared.append(p[m].merge(p[n]).assign(cls=cls, biotype=b, a=m, b=n))
    return pd.DataFrame(rows), (pd.concat(shared, ignore_index=True) if shared else pd.DataFrame())


def verdict(fl, rc):
    """One row per stratum: floor and recurrence, as fixed in the module text."""
    rows = []
    for (cls, b), v in fl.groupby(["cls", "biotype"]) if len(fl) else []:
        t = v[v.diff_lo.notna()] if "diff_lo" in v else v.iloc[:0]
        above, below = t[t.diff_lo > 0].dataset.tolist(), t[t.diff_hi < 0].dataset.tolist()
        r = rc[(rc.cls == cls) & (rc.biotype == b) & rc.independent] if len(rc) else pd.DataFrame()
        win = []
        for x in r.itertuples():
            base = rc[(rc.cls == cls) & (rc.biotype == FLOOR) & (rc.a == x.a) & (rc.b == x.b)]
            if x.p < 0.05 / len(r) and (not len(base) or x.ratio > base.ratio.iloc[0]):
                win.append(f"{x.a} x {x.b}")
        rows.append({"cls": cls, "biotype": b, "floor_tested": len(t), "above": ", ".join(above), "below": ", ".join(below),
                     "pairs_tested": len(r), "recurs": ", ".join(win), "pass": bool(above and not below and win)})
    return pd.DataFrame(rows)


# ---- agreement of rRNA sites that chimeric eCLIP proposes

def site_overlap(names=("clash", "paris2", "flash", "snokarr"), group="q<.05"):
    """Are eCLIP's enriched unknown C/D sites confirmed by two assays more often than by chance?"""
    s = {}
    for n in names:
        f = RESULTS / "qc" / n / "replicated_sites.tsv"
        if f.exists():
            d = pd.read_csv(f, sep="\t")
            s[n] = d[(d.cls == "C/D") & (d.group == group)].assign(confirmed=lambda x: x.confirmed.astype(str).eq("True"))
    rows = []
    for a, b in itertools.combinations(s, 2):
        m = s[a].merge(s[b], on=["fam", "r", "start", "end"], suffixes=("_a", "_b"))
        if not len(m):
            continue
        ka, kb, k = int(m.confirmed_a.sum()), int(m.confirmed_b.sum()), m[m.confirmed_a & m.confirmed_b]
        rows.append({"a": a, "b": b, "sites": len(m), "confirmed_a": ka, "confirmed_b": kb, "both": len(k),
                     "expected": ka * kb / len(m), "p": hypergeom.sf(len(k) - 1, len(m), ka, kb), "families": ", ".join(sorted(set(k.fam)))})
    return pd.DataFrame(rows)


def report(data, fl, rc, shared, vd, ov, out):
    o = ["# Cross-assay QC and genomic gate", "",
         "Generated by `pickpocket.qc.cross_assay`; do not edit by hand. Datasets: "
         + ", ".join(f"{k} ({len(d):,} usable calls, {d.library.nunique()} libraries)" for k, (_, d) in data.items()) + ".", "",
         "## 1. Verdict", "", "| class | target | floor: datasets testable | above chrM | below chrM | independent assay pairs tested | recurs in | gate |",
         "|---|---|---|---|---|---|---|---|"]
    o += [f"| {r.cls} | {r.biotype} | {r.floor_tested} | {r.above or '-'} | {r.below or '-'} | {r.pairs_tested} | {r.recurs or '-'} "
          f"| {'PASS' if r._8 else 'no'} |" for r in vd.rename(columns={"pass": "_8"}).itertuples()] if len(vd) else []
    o += ["", "The rule is in the module text and in the plan (section 5). Passing makes only the recurring pairs label candidates.", "",
          "## 2. Floor: longest complement against guide swaps (0.50 = chance), without U3", "",
          "| dataset | class | target | sites | guides | score (95% CI) | vs shuffles | chrM | difference from chrM (95% CI) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in fl.itertuples():
        d = f"{r.diff:+.2f} ({r.diff_lo:+.2f} to {r.diff_hi:+.2f})" if pd.notna(getattr(r, "diff_lo", np.nan)) else "chrM: too few"
        o.append(f"| {r.dataset} | {r.cls} | {r.biotype} | {r.sites:,} | {r.guides} | {r.score:.2f} ({r.lo:.2f}-{r.hi:.2f}) | {r.shuffle:.2f} "
                 f"| {'' if pd.isna(getattr(r, 'chrM', np.nan)) else f'{r.chrM:.2f}'} | {d} |")
    o += ["", "## 3. Recurrence of guide family x 100-nt locus pairs, without U3", "",
          "`expected`: what the popularity of guides and loci in each assay predicts (every family and locus keeps its number of "
          "partners). Assays of one study are shown but do not count.", "",
          "| class | target | assays | pairs | loci in both | shared pairs | expected | ratio | p | independent |", "|---|---|---|---|---|---|---|---|---|---|"]
    o += [f"| {r.cls} | {r.biotype} | {r.a} x {r.b} | {r.pairs_a:,} / {r.pairs_b:,} | {r.shared_loci:,} | {r.observed} | {r.expected:.2f} | {r.ratio:.2f} "
          f"| {r.p:.3f} | {'yes' if r.independent else 'no'} |" for r in rc.itertuples()]
    o += ["", "## 4. Enriched unknown C/D rRNA sites of chimeric eCLIP, confirmed in two other assays", "",
          "| assays | sites testable in both | confirmed | in both | expected by chance | p (hypergeometric) | families |", "|---|---|---|---|---|---|---|"]
    o += [f"| {r.a} x {r.b} | {r.sites} | {r.confirmed_a} / {r.confirmed_b} | {r.both} | {r.expected:.1f} | {r.p:.3f} | {r.families} |" for r in ov.itertuples()]
    out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text("\n".join(o) + "\n")
    for n, t in (("floor", fl), ("recurrence", rc), ("shared_pairs", shared), ("verdict", vd), ("rrna_site_overlap", ov)):
        t.to_csv(out / f"{n}.tsv", sep="\t", index=False, float_format="%.4g")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args()
    data = datasets()
    fl = floor_table(data, C.read_fasta(DATA / "ref" / "sno.fa"))
    rc, shared = recurrence_table(data)
    report(data, fl, rc, shared, verdict(fl, rc), site_overlap(), RESULTS / "qc" / "cross_assay")


if __name__ == "__main__":
    main()
