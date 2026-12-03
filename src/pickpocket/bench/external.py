"""Published predictors run on the benchmark pairs (user approval 2026-12-02): RIsearch2, snoGloBe, RIME.

    PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.external --version v3 --tool risearch2

Each tool lives in its own folder deps/external/<tool>/ (sources, commits and checksums:
data/manifests/external_tools.tsv) and runs as a subprocess, never imported, with inputs passed as paths from a
working folder under data/work/tmp/external/. Writes
    data/processed/bench/<version>/external/<Tool>.tsv.gz             pid, score (higher = stronger): Stage 1 rows
    data/processed/bench/<version>/external_features/<tool>.tsv.gz    pid + feature columns
Site conventions as in extend.py: core = site +- 50 nt, "at the site" = +- 25 nt.
    RIsearch2 2.1  energy of the best duplex on the window as written (strand +), anywhere and overlapping the core;
                   seed 6, extension 20, t04, per-nucleotide penalty 30 dacal/mol (the authors' recommendation), -e -5
    snoGloBe       C/D only. Each window becomes a sequence with a one-gene GTF carrying its biotype (rRNA, snRNA,
                   protein_coding exon), as snoGloBe expects; windows of 13 nt, step 1, scores >= 0.2 reported;
                   best score overlapping the site, the core and the window, and windows >= 0.95 in the core
"""
import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..paths import DATA, DEPS
from .extend import per_pair
from .pairing import CORE, SITE

EXT = DEPS / "external"
RISEARCH = EXT / "risearch" / "RIsearch-2.1" / "bin" / "risearch2.x"
SNOGLOBE_PY = EXT / "snoglobe" / ".pixi" / "envs" / "default" / "bin"
SNOGLOBE = EXT / "snoglobe" / "src" / "bin" / "snoglobe.py"
BIOTYPE = {"rRNA": "rRNA", "snRNA": "snRNA", "mRNA_exonic": "protein_coding"}


def overlaps(s, e, lo, hi):
    """0-based half-open [s, e) intersects [lo, hi)."""
    return (s < hi) & (e > lo)


def ids(seqs, prefix):
    u = sorted(set(seqs))
    width = len(str(len(u)))
    return {s: f"{prefix}{k:0{width}d}" for k, s in enumerate(u)}


def risearch2(x, work, threads):
    win, gui = ids(x.target, "w"), ids(x.guide, "g")
    (work / "t.fa").write_text("".join(f">{k}\n{s}\n" for s, k in win.items()))
    (work / "q.fa").write_text("".join(f">{k}\n{s}\n" for s, k in gui.items()))
    subprocess.run([str(RISEARCH), "-c", "t.fa", "-o", "t.suf"], cwd=work, check=True, capture_output=True)
    subprocess.run([str(RISEARCH), "-q", "q.fa", "-i", "t.suf", "-s", "6", "-l", "20", "-z", "t04", "-d", "30",
                    "-e", "-5", "-t", str(threads)], cwd=work, check=True, capture_output=True)
    hits = []
    for k in gui.values():
        f = work / f"risearch_{k}.out.gz"
        if f.exists() and f.stat().st_size:
            hits.append(pd.read_csv(f, sep="\t", header=None, names=["g", "qs", "qe", "w", "ts", "te", "strand", "e"]))
    h = pd.concat(hits)
    h = h[h.strand == "+"]
    x = x.assign(g=x.guide.map(gui), w=x.target.map(win)).reset_index()
    m = x[["pid", "g", "w", "off"]].merge(h, on=["g", "w"])
    m["in_core"] = overlaps(m.ts - 1, m.te, m.off - CORE, m.off + CORE)
    f = x[["pid"]].copy()
    f["rs2_window"] = f.pid.map(m.groupby("pid").e.min()).fillna(0.0)
    f["rs2_core"] = f.pid.map(m[m.in_core].groupby("pid").e.min()).fillna(0.0)
    return f, f[["pid"]].assign(score=-f.rs2_core)


def _snoglobe_one(job):
    gid, guide, wids, work, threshold = job
    d = work / gid
    d.mkdir(exist_ok=True)
    (d / "sno.fa").write_text(f">{gid}\n{guide}\n")
    (d / "targets.txt").write_text("".join(f"{w}\n" for w in wids))
    env = dict(os.environ, PATH=f"{SNOGLOBE_PY}:{os.environ['PATH']}")
    r = subprocess.run([str(SNOGLOBE_PY / "python3"), str(SNOGLOBE), "sno.fa", "targets.txt", str(work / "windows.gtf"),
                        str(work / "chromo"), "out.tsv", "-t", str(threshold), "-n", "2"], cwd=d, env=env,
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"snoGloBe failed for {gid}: {r.stderr[-2000:]}")
    return gid, pd.read_csv(d / "out.tsv", sep="\t")


def snoglobe(x, work, jobs, threshold=0.2):
    x = x[x.cls == "C/D"]
    win, gui = ids(x.target, "win"), ids(x.guide, "sno")
    (work / "chromo").mkdir(exist_ok=True)
    (work / "chromo" / "windows.fa").write_text("".join(f">{k}\n{s}\n" for s, k in win.items()))
    bt = x.drop_duplicates("target").set_index("target").biotype.map(BIOTYPE)
    with open(work / "windows.gtf", "w") as fh:
        for s, k in win.items():
            a = f'gene_id "{k}"; transcript_id "{k}_t"; exon_id "{k}_e"; gene_biotype "{bt[s]}";'
            for feat in ("gene", "transcript", "exon"):
                fh.write(f"{k}\tpickpocket\t{feat}\t1\t{len(s)}\t.\t+\t.\t{a}\n")
    todo = [(gui[g], g, sorted({win[t] for t in v.target}), work, threshold) for g, v in x.groupby("guide")]
    out = []
    with ThreadPoolExecutor(jobs) as ex:
        for gid, r in ex.map(_snoglobe_one, todo):
            out.append(r.assign(g=gid))
    h = pd.concat(out).rename(columns={"target_id": "w", "target_window_start": "ws", "target_window_end": "we"})
    x = x.assign(g=x.guide.map(gui), w=x.target.map(win)).reset_index()
    m = x[["pid", "g", "w", "off"]].merge(h[["g", "w", "ws", "we", "score"]], on=["g", "w"])
    f = x[["pid"]].copy()
    site = overlaps(m.ws, m.we, m.off - SITE, m.off + SITE + 1)
    core = overlaps(m.ws, m.we, m.off - CORE, m.off + CORE)
    f["sg_site"] = f.pid.map(m[site].groupby("pid").score.max()).fillna(0.0)
    f["sg_core"] = f.pid.map(m[core].groupby("pid").score.max()).fillna(0.0)
    f["sg_window"] = f.pid.map(m.groupby("pid").score.max()).fillna(0.0)
    f["sg_n95_core"] = f.pid.map(m[core & (m.score >= 0.95)].groupby("pid").size()).fillna(0).astype(int)
    return f, f[["pid"]].assign(score=f.sg_core)


RIME_PY = EXT / "rime" / ".pixi" / "envs" / "default" / "bin" / "python"
RIME_CACHE = DATA / "processed" / "bench" / "cache" / "rime"


def rime(x, work, jobs, limit=None):
    """RIME (RIMEfull) through rime_driver.py in its own environment; embeddings cached by sequence."""
    p = x.reset_index()[["pid", "guide", "target"]]
    if limit:
        p = p.head(limit)
    p.to_csv(work / "pairs.tsv", sep="\t", index=False)
    env = dict(os.environ, RIME_THREADS=str(jobs))
    subprocess.run([str(RIME_PY), "-I", str(Path(__file__).with_name("rime_driver.py")), str(work / "pairs.tsv"),
                    str(work / "out.tsv"), str(RIME_CACHE)], check=True, env=env)
    f = pd.read_csv(work / "out.tsv", sep="\t")
    return f, f[["pid"]].assign(score=f.rime)


TOOLS = {"risearch2": ("RIsearch2", risearch2), "snoglobe": ("snoGloBe", snoglobe), "rime": ("RIME", rime)}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--version", default="v3")
    a.add_argument("--tool", choices=sorted(TOOLS), required=True)
    a.add_argument("--jobs", type=int, default=24)
    a = a.parse_args()
    out = DATA / "processed" / "bench" / a.version
    units = pd.read_csv(DATA / "processed" / "labels" / a.version / "units.tsv.gz", sep="\t", keep_default_na=False,
                        na_values=[""])
    pairs = pd.read_csv(out / "pairs.tsv.gz", sep="\t")
    pp = per_pair(units, pairs)
    x = pairs.set_index("pid").join(pp[["off", "biotype"]])
    work = DATA / "work" / "tmp" / "external" / a.version / a.tool
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    name, fn = TOOLS[a.tool]
    feats, stage1 = fn(x, work, a.jobs)
    for sub, df in (("external_features", feats), ("external", stage1)):
        (out / sub).mkdir(exist_ok=True)
        df.sort_values("pid").to_csv(out / sub / f"{a.tool if sub == 'external_features' else name}.tsv.gz", sep="\t",
                                     index=False, float_format="%.5g")
    print(feats.describe().round(3).to_string())
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
