"""Stage 2 extension features (feature round of 2026-12-02, wave 1) for the pairs of a frozen label version.

    PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.extend --version v3

Needs data/processed/bench/<version>/pairs.tsv.gz (written by run.py). Writes
data/processed/bench/<version>/features_ext.tsv.gz (pid + every group of features.FEATURE_GROUPS except base) and
results/benchmark/localisation.tsv. The frozen features.tsv.gz is left as it is.

Every pair is scored at its site: index `off` of the site in the window (Gold: the curated nucleotide; otherwise the
bin midpoint; windows clipped at the ends of short RNAs are handled). Groups:
    pairmap      runs with GU, with one mismatch, number of runs >= 8 nt (core = off +- 50), best run outside the core
    hybrid       IntaRNA hybrid detail (tools.intarna2)
    cd_rule      C/D: duplex through the "+5" pair of box D / D' with the modified nucleotide within off +- 25; box quality
    haca_pocket  H/ACA: bipartite pocket match, Psi 12-16 nt upstream of box H / ACA, within off +- 25
    zscore       IntaRNA energy and longest complement against dinucleotide-shuffled targets and guides (tools.zscore)
    specificity  is this window the guide's best on its RNA (percentile among all 50-nt bins; genomic targets: +-2.5 kb),
                 and is this guide the best of its class at this window (percentile among the other catalogue families)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..label.build import Genome
from ..paths import DATA, RESULTS
from ..qc import calls as C
from . import pairing as G, tools as T
from .features import FEATURE_GROUPS
from .run import score

NEIGHBOURHOOD = 2500


def site_index(u):
    """Index of the site in each unit's window (minus-strand windows are reverse complemented)."""
    minus = (u.strand == "-").to_numpy()
    return np.where(minus, u.win_end - u.center, u.center - 1 - u.win_start).astype(int)


def per_pair(units, pairs):
    """One row per pid: site index, family, class, reference and centre of its first unit."""
    u = units.sort_values("unit").merge(pairs, left_on=["guide_seq", "target_seq", "cls"],
                                        right_on=["guide", "target", "cls"])
    u["off"] = site_index(u)
    return u.drop_duplicates("pid").set_index("pid")[["off", "fam", "cls", "ref", "strand", "center", "biotype"]]


def _sequence_groups(job):
    pid, g, t, cls, off = job
    r = {"pid": pid} | G.pairmap(g, t, off)
    if cls == "C/D":
        r |= G.cd_rule(g, t, off)
    else:
        r |= G.haca_pocket(g, t, off, T.h_box(g))
    return r


def _site_spec(job):
    g, ref, items = job
    rmax = G.run_max(g, ref)
    bins = G.bin_lcs(rmax)
    out = []
    for pid, site in items:
        own = G.window_lc(rmax, site - G.CORE, site + G.CORE)
        out.append({"pid": pid, "site_pct": ((bins < own).sum() + 0.5 * (bins == own).sum()) / len(bins),
                    "site_rank": int((bins > own).sum())})
    return out


def site_specificity(pp, pairs, workers):
    stable = C.read_fasta(DATA / "ref" / "stable.fa")
    genome = Genome(DATA / "ref" / "genome.fa")
    x = pp.join(pairs.set_index("pid")[["guide"]])
    jobs = []
    for (g, ref), v in x[x.ref.isin(stable)].groupby(["guide", "ref"]):
        jobs.append((g, stable[ref], [(pid, int(c) - 1) for pid, c in zip(v.index, v.center)]))
    for pid, r in x[~x.ref.isin(stable)].iterrows():
        c = int(r.center) - 1
        s, e = max(c - NEIGHBOURHOOD, 0), c + NEIGHBOURHOOD
        seq = genome.get(r.ref, s, e, r.strand)
        site = (s + len(seq) - 1 - c) if r.strand == "-" else c - s
        jobs.append((r.guide, seq, [(pid, site)]))
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for o in ex.map(_site_spec, jobs, chunksize=4):
            rows += o
    return pd.DataFrame(rows)


def _catalogue_lc(job):
    seq, concat, starts = job
    return np.maximum.reduceat(G.run_max(seq, concat), starts)


def guide_specificity(pp, pairs, workers):
    """Percentile of the pair's guide among the other catalogue families of its class (longest Watson-Crick run in
    the core), and the margin to the best of them."""
    seqs = C.read_fasta(DATA / "ref" / "sno.fa")
    cat = pd.read_csv(DATA / "ref" / "sno.tsv", sep="\t", keep_default_na=False)
    cat = cat[cat.guide.isin(seqs)].assign(fam=lambda d: d.guide.map(C.family))
    x = pp.join(pairs.set_index("pid")[["guide", "target"]])
    x["core"] = [G.core(t, int(o)) for t, o in zip(x.target, x.off)]
    rows = []
    for cls, v in x.groupby("cls"):
        cores = sorted(set(v.core))
        concat = "N".join(cores)
        starts = np.cumsum([0] + [len(c) + 1 for c in cores[:-1]])
        members = cat[cat.guide_type == cls]
        with ProcessPoolExecutor(workers) as ex:
            lc = list(ex.map(_catalogue_lc, [(seqs[k], concat, starts) for k in members.guide], chunksize=8))
        fam_lc = pd.DataFrame(np.vstack(lc), index=members.fam.to_numpy(), columns=cores).groupby(level=0).max()
        for pid, r in v.iterrows():
            own = G.longest(r.guide, r.core, gu=False)
            other = fam_lc.loc[fam_lc.index != r.fam, r.core].to_numpy()
            rows.append({"pid": pid, "guide_pct": (other < own).mean() + 0.5 * (other == own).mean(),
                         "guide_margin": own - other.max()})
    return pd.DataFrame(rows)


def localisation(units, seqf, pp):
    """Gold units: does the C/D rule or the pocket scanner put the modified nucleotide on the curated one?"""
    g = units[units.tier == "gold"].merge(pp[["off"]].reset_index().merge(seqf, on="pid"), left_on="pid", right_on="pid")
    rows = []
    for cls, col in (("C/D", "_cd_pos"), ("H/ACA", "_pocket_pos")):
        v = g[g.cls == cls]
        d = (v[col] - v.off).abs()
        if cls == "H/ACA":     # chance: a random U of the window within 1 nt of the site
            chance = np.mean([sum(t[k] == "T" for k in range(max(o - 1, 0), o + 2)) / max(t.count("T"), 1)
                              for t, o in zip(v.target_seq, v.off)])
        else:
            chance = np.mean([3 / len(t) for t in v.target_seq])
        rows.append({"class": cls, "gold_sites": len(v), "with_prediction": int(v[col].notna().sum()),
                     "exact": (d == 0).mean(), "within_1": (d <= 1).mean(), "within_5": (d <= 5).mean(),
                     "chance_within_1": chance})
    return pd.DataFrame(rows)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--version", default="v3")
    a.add_argument("--workers", type=int, default=32)
    a = a.parse_args()
    out = DATA / "processed" / "bench" / a.version
    units = pd.read_csv(DATA / "processed" / "labels" / a.version / "units.tsv.gz", sep="\t", keep_default_na=False,
                        na_values=[""])
    pairs = pd.read_csv(out / "pairs.tsv.gz", sep="\t")
    pp = per_pair(units, pairs)
    x = pairs.set_index("pid").join(pp[["off"]])
    with ProcessPoolExecutor(a.workers) as ex:
        seqf = pd.DataFrame(list(ex.map(_sequence_groups, zip(x.index, x.guide, x.target, x.cls, x.off.astype(int)),
                                        chunksize=32)))
    print("sequence groups done", flush=True)
    tools = score(pairs, a.workers, {"intarna2": T.intarna2, "zscore": T.zscore})
    print("IntaRNA groups done", flush=True)
    site = site_specificity(pp, pairs, a.workers)
    guide = guide_specificity(pp, pairs, a.workers)
    print("specificity done", flush=True)
    f = seqf.merge(tools, on="pid", how="left").merge(site, on="pid", how="left").merge(guide, on="pid", how="left")
    cols = [c for k, v in FEATURE_GROUPS.items() if k != "base" for c in v if c in f.columns]
    f[["pid"] + cols].sort_values("pid").to_csv(out / "features_ext.tsv.gz", sep="\t", index=False, float_format="%.5g")
    units = units.merge(pairs.rename(columns={"guide": "guide_seq", "target": "target_seq"}), on=["guide_seq", "target_seq", "cls"])
    loc = localisation(units, seqf[["pid", "_cd_pos", "_pocket_pos"]], pp)
    (RESULTS / "benchmark").mkdir(parents=True, exist_ok=True)
    loc.to_csv(RESULTS / "benchmark" / "localisation.tsv", sep="\t", index=False, float_format="%.3f")
    print(loc.to_string())
    print("wrote", out / "features_ext.tsv.gz", len(cols), "columns")


if __name__ == "__main__":
    main()
