"""The QC battery, identical for every dataset. `calls` uses the schema in calls.py (IP reads only)."""
import numpy as np
import pandas as pd

from . import abundance as A
from . import calls as C
from . import duplex as D
from . import known_sites as K

RRNA = "NR_146117.1-45S"
SMALL = ["rRNA", "snRNA", "tRNA"]
TESTED = ["rRNA", "snRNA", "chrM", "mRNA_exonic", "lncRNA_exonic", "intronic"]
GROUPS = ["known", "q<.05", "4x+ n.s.", "1-4x", "<1x"]


def known_table(ip, known, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for (lib, cls), c in ip[ip.biotype == "rRNA"].groupby(["library", "cls"]):
        r = K.enrichment(c, known, RRNA)
        if len(r) < 5:
            continue
        ratio, lo, hi = K.boot_ratio(r, rng)
        rows.append({"library": lib, "cls": cls, "guides": len(r), "calls": int(r.n.sum()),
                     "own_site": r.obs.sum() / r.n.sum(), "expected": r.expected.sum() / r.n.sum(),
                     "ratio": ratio, "ratio_lo": lo, "ratio_hi": hi,
                     "guides_pass": int(r["pass"].sum()), "guides_pass_share": r["pass"].mean()})
    d = pd.DataFrame(rows)
    return d.sort_values(["cls", "library"]) if len(d) else d


def drop_rrna_like(ip, rrna):
    """Genomic arms that carry an rRNA 20-mer cannot be told apart from rRNA: remove and count them."""
    genomic = ~ip.biotype.isin(SMALL)
    like = np.zeros(len(ip), bool)
    like[genomic.to_numpy()] = C.shares_kmer(ip.target_arm[genomic], rrna)
    share = ip.assign(like=like)[genomic].groupby(["cls", "biotype"]).like.agg(calls="size", like="mean").reset_index()
    return ip[~like], share


def duplex_table(x, known, seqs, seed=0):
    s = D.sites(x)
    own = [r.biotype in ("rRNA", "snRNA") and
           any(ref == r.ref and r.start - 10 <= q <= r.end + 10 for ref, q in known.get(r.guide, []))
           for r in s.itertuples()]
    s["known"] = np.where(own, "own known site", "not known")
    s["support"] = np.select([s.libs >= 2, s.reads >= 2], ["2+ libraries", "1 library, 2+ reads"], "singleton")
    rows = []
    for key, v in s[s.biotype.isin(TESTED + ["tRNA"])].groupby(["cls", "biotype", "known", "support"]):
        m = D.compare(v, seqs, seed=seed)
        if m:
            rows.append(dict(zip(["cls", "biotype", "known", "support"], key)) | {"all_sites": len(v)} | m)
    return pd.DataFrame(rows)


def all_cells(x, known, bin_nt=50, min_guide=20, min_site=20):
    """Every guide-family x site cell with its abundance tier and known flag, all strata."""
    kfam = {}
    for g, v in known.items():
        kfam.setdefault(C.family(g), []).extend(v)
    out = []
    for (cls, bt), c in x[(x.n_guides == 1) & (x.target_arm.str.len() >= 25)].groupby(["cls", "biotype"]):
        if bt not in TESTED:
            continue
        r, alpha = A.cells(c, bin_nt, min_guide, min_site)
        if not len(r):
            continue
        tier = A.tier(r)
        kn = np.array([any(ref == t.ref and t.start - 50 <= p <= t.end + 50 for ref, p in kfam.get(t.fam, []))
                       for t in r.itertuples()], bool)
        out.append(r.assign(cls=cls, biotype=bt, alpha=alpha, group=np.where(kn, "known", tier), tier=tier, library="pooled"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def tier_table(cells, seqs, seed=0):
    """Duplex rank test per abundance tier; chrM gets the same treatment as everything else."""
    rows = []
    if not len(cells):
        return pd.DataFrame(rows)
    for (cls, bt), r in cells.groupby(["cls", "biotype"]):
        pool = {"pooled": sorted(set(r.guide))}
        r = r[r.O >= 2]
        for grp in GROUPS:
            v = r[r.group == grp]
            m = D.compare(v, seqs, seed=seed, pool=pool) if len(v) >= 10 else None
            rows.append({"cls": cls, "biotype": bt, "tier": grp, "cells": len(v), "families": v.fam.nunique(),
                         "in_2plus_libs": (v.libs >= 2).mean() if len(v) else np.nan} | (m or {}))
    return pd.DataFrame(rows)


def run(ip, known, seqs, rrna, out, title, source, seed=0, min_guide=20, min_site=20):
    """Run everything and write the tables plus REPORT.md into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    ks = known_table(ip, known, seed)
    x, share = drop_rrna_like(ip, rrna)
    x = x[~(x.in_repeat & ~x.biotype.isin(SMALL))]
    dx = duplex_table(x, known, seqs, seed)
    cl = all_cells(x, known, min_guide=min_guide, min_site=min_site)
    ab = tier_table(cl, seqs, seed)
    for name, t in (("known_sites", ks), ("duplex", dx), ("abundance", ab), ("rrna_like", share)):
        t.to_csv(out / f"{name}.tsv", sep="\t", index=False, float_format="%.4g")
    cl.to_csv(out / "cells.tsv.gz", sep="\t", index=False, float_format="%.5g")
    report(ks, dx, ab, share, out / "REPORT.md", title, source)
    return cl


def pct(v):
    return f"{100 * v:.0f}%"


def _share(a, lo, hi):
    return "too few" if pd.isna(a) else f"{100*a:.1f}% ({100*lo:.1f}-{100*hi:.1f})"


def _auc(a, lo, hi):
    return "too few" if pd.isna(a) else f"{a:.2f} ({lo:.2f}-{hi:.2f})"


def report(ks, dx, ab, share, path, title, source):
    o = [f"# {title}: QC battery", "", f"Generated by `pickpocket.qc.battery`; do not edit by hand. {source} "
         "Comparisons are descriptive; intervals resample guides.", "",
         "## 1. Genomic calls that share a 20-mer with rRNA (removed from sections 3 and 4)", "",
         "| class | target | calls | rRNA-like |", "|---|---|---|---|"]
    o += [f"| {r.cls} | {r.biotype} | {int(r.calls):,} | {100*r.like:.1f}% |" for r in share.itertuples()]
    o += ["", "## 2. Calls on the guide's own known 45S site", "",
          "Expected: guides of other families, same library and class, that do not share the site. "
          "`guides passing`: at least 5-fold and 5 calls, Bonferroni p < 0.01.", ""]
    if len(ks):
        o += ["| class | library | guides | calls | own site | expected | ratio (95% CI) | guides passing |",
              "|---|---|---|---|---|---|---|---|"]
        o += [f"| {r.cls} | {r.library} | {r.guides} | {r.calls:,} | {100*r.own_site:.1f}% | {100*r.expected:.1f}% "
              f"| {r.ratio:.1f}x ({r.ratio_lo:.1f}-{r.ratio_hi:.1f}) | {r.guides_pass}/{r.guides} ({pct(r.guides_pass_share)}) |"
              for r in ks.itertuples()]
    else:
        o.append("Too few guides with 20 calls in any library.")
    o += ["", "## 3. Pairs enriched over guide abundance x site abundance", "",
          "Cells are guide family x 50-nt bin with 2 or more reads, all libraries pooled after a per-library null. "
          "`known`: within 50 nt of a known site of the family (any tier); the other tiers exclude those. `q<.05` also "
          "needs 3 reads. `beats swaps`: the real guide pairs more strongly than all 10 matched guides (chance 9.1%). "
          "`longest`: probability that the real guide has a longer uninterrupted complement than a swapped guide or a "
          "shuffled target (0.50 = chance). The enrichment does not use sequence, so for the tiers other than `known` "
          "pairing is independent evidence of pairing, but not of pairing inside cells: `chrM` is the floor, because "
          "guide and mitochondrial RNA are not expected to meet in a cell (no cause is tested here). Pairs outside "
          "q<.05 are unlabelled, not negative.", ""]
    if len(ab):
        o += ["| class | target | tier | cells | families | in 2+ libraries | tested | beats swaps (95% CI) | longest vs swaps (95% CI) | longest vs shuffles (95% CI) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        if "beats_swap" not in ab:
            ab = ab.assign(sites=np.nan, **{c: np.nan for c in (
                "beats_swap", "swap_lo", "swap_hi", "lc_swap", "lc_swap_lo", "lc_swap_hi", "lc_shuffle", "lc_shuffle_lo", "lc_shuffle_hi")})
        for r in ab[ab.cells > 0].itertuples():
            o.append(f"| {r.cls} | {r.biotype} | {r.tier} | {r.cells:,} | {r.families} | {pct(r.in_2plus_libs)} "
                     f"| {0 if pd.isna(r.sites) else int(r.sites):,} | {_share(r.beats_swap, r.swap_lo, r.swap_hi)} "
                     f"| {_auc(r.lc_swap, r.lc_swap_lo, r.lc_swap_hi)} | {_auc(r.lc_shuffle, r.lc_shuffle_lo, r.lc_shuffle_hi)} |")
    else:
        o.append("Too few calls for the abundance null.")
    o += ["", "## 4. Duplex strength at distinct sites, by read support", "",
          "Same tests by read support instead of enrichment. Support mostly follows abundance, so prefer section 3. "
          "Known sites were partly defined by complementarity: they are a positive control, not evidence.", ""]
    if len(dx):
        o += ["| class | target | site | support | sites tested (of all) | guides | beats swaps (95% CI) | longest vs swaps (95% CI) |",
              "|---|---|---|---|---|---|---|---|"]
        o += [f"| {r.cls} | {r.biotype} | {r.known} | {r.support} | {r.sites:,} of {r.all_sites:,} | {r.guides} "
              f"| {_share(r.beats_swap, r.swap_lo, r.swap_hi)} | {_auc(r.lc_swap, r.lc_swap_lo, r.lc_swap_hi)} |" for r in dx.itertuples()]
    else:
        o.append("Too few sites.")
    path.write_text("\n".join(o) + "\n")
