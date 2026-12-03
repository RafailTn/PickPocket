"""Preprocess and call chimeras for every downloaded run of a project.

    PYTHONPATH=src python src/workflow/run_calls.py PRJNA472770 --kind clash
    PYTHONPATH=src python src/workflow/run_calls.py PRJNA1088448 --kind karr     # paired reads <run>_1, <run>_2
Writes data/processed/<project>/<run>.calls.tsv.gz, .usable.tsv.gz and .stats.json. Runs that are
already done or not yet downloaded are skipped.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickpocket.chimera import call as K
from pickpocket.chimera import preprocess as P
from pickpocket.paths import DATA

KINDS = {"clash": {"adapter": "TGGAATTCTCGGGTGCCAAGG", "barcode": True, "strip_t": 0},
         "paris": {"adapter": "AGATCGGAAGAGC", "barcode": False, "strip_t": 5},
         "karr": {"paired": True, "trim_front2": 3}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("project")
    p.add_argument("--kind", choices=list(KINDS), required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--min-arm", type=int, default=18)
    p.add_argument("--skip", default=None, help="regular expression: sample titles to leave out (e.g. Mouse)")
    p.add_argument("--merge", action="append", default=[], help="NAME=RUN1,RUN2: runs of the same material, called once as NAME")
    a = p.parse_args()
    out, kind = DATA / "processed" / a.project, KINDS[a.kind]
    out.mkdir(parents=True, exist_ok=True)
    merged = {}
    if a.merge and kind.get("paired"):
        p.error("--merge is for single-end runs")
    for spec in a.merge:
        name, runs = spec.split("=")
        merged[name] = runs.split(",")
    for name, runs in merged.items():
        if (out / f"{name}.stats.json").exists():
            continue
        parts = [next((DATA / "raw").glob(f"*/{r}.fastq.gz"), None) for r in runs]
        if None in parts:
            print("not downloaded yet, skipping group", name, flush=True)
            continue
        src = DATA / "work" / "calls" / name
        src.mkdir(parents=True, exist_ok=True)
        # the runs share reads (same material deposited twice), so they are concatenated and collapsed once
        with open(src / "merged.fastq.gz", "wb") as fh:
            for f in parts:
                with open(f, "rb") as g:
                    shutil.copyfileobj(g, fh)
        process(name, name + " (merged: " + ",".join(runs) + ")", src / "merged.fastq.gz", out, kind, a)
    inside = {r for v in merged.values() for r in v}
    man = pd.read_csv(DATA / "manifests" / f"files.{a.project}.tsv", sep="\t")
    for run, title in zip(man.run_accession, man.sample_title):
        fq = DATA / "raw" / a.project / f"{run}.fastq.gz"
        if kind.get("paired"):
            fq = tuple(DATA / "raw" / a.project / f"{run}_{m}.fastq.gz" for m in (1, 2))
        if run in inside or (a.skip and re.search(a.skip, str(title), re.I)):
            continue
        if not all(f.exists() for f in (fq if isinstance(fq, tuple) else (fq,))) or (out / f"{run}.stats.json").exists():
            continue
        process(run, title, fq, out, kind, a)


def process(run, title, fq, out, kind, a):
    tmp = DATA / "work" / "calls" / run
    tmp.mkdir(parents=True, exist_ok=True)
    st = {"run": run, "title": title}
    if kind.get("paired"):
        st |= P.merge_pairs(*fq, tmp / "mol.fa", trim_front2=kind["trim_front2"], min_len=2 * a.min_arm, threads=a.threads, tmp=tmp)
    else:
        bc = P.detect_barcode(fq) if kind["barcode"] else ""
        st["barcode"] = bc
        if kind["barcode"] and not bc:
            st["note"] = "no fixed barcode found; read without barcode removal"
        st["collapsed_sequences"] = P.preprocess(fq, tmp / "mol.fa", adapter=kind["adapter"], barcode=bc or None,
                                                 min_len=2 * a.min_arm, threads=a.threads, tmp=tmp, strip_t=kind["strip_t"])
    calls, s = K.call(tmp / "mol.fa", DATA / "ref", tmp / "w", threads=a.threads, min_guide=a.min_arm, min_arm=a.min_arm)
    st |= s
    if len(calls):
        if kind.get("paired"):                      # no UMI
            st["calls_before_dedup"] = len(calls)
            calls = K.dedup(calls)
        u = K.usable(calls)
        st["usable"] = len(u)
        st["usable_by_biotype"] = u.biotype.value_counts().to_dict()
        calls.to_csv(out / f"{run}.calls.tsv.gz", sep="\t", index=False)
        u.to_csv(out / f"{run}.usable.tsv.gz", sep="\t", index=False)
    (out / f"{run}.stats.json").write_text(json.dumps(st, indent=1))
    shutil.rmtree(tmp, ignore_errors=True)
    print(title, {k: v for k, v in st.items() if k not in ("run", "title")}, flush=True)


if __name__ == "__main__":
    main()
