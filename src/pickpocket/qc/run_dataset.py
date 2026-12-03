"""QC battery on our own calls for one project, and its overlap with chimeric eCLIP.

    python -m pickpocket.qc.run_dataset PRJNA472770 --title CLASH [--libs pattern]
"""
import argparse

import pandas as pd

from ..paths import DATA, RESULTS
from . import abundance as A
from . import battery
from . import calls as C


def load(projects, pattern=None, drop=()):
    out, titles, files = [], {}, []
    for project in projects.split(","):
        man = pd.read_csv(DATA / "manifests" / f"files.{project}.tsv", sep="\t")
        titles.update(zip(man.run_accession, man.sample_title))
        files += sorted((DATA / "processed" / project).glob("*.usable.tsv.gz"))
    for f in files:
        run = f.name.split(".")[0]
        if run in drop:
            continue
        t = str(titles.get(run, run))
        if pattern and not pd.Series([t]).str.contains(pattern, regex=True).any():
            continue
        d = pd.read_csv(f, sep="\t", keep_default_na=False)
        if len(d):
            out.append(d.assign(library=t, role="IP"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", help="one project, or several separated by commas")
    p.add_argument("--title", required=True)
    p.add_argument("--libs", default=None, help="regular expression on the sample title")
    p.add_argument("--name", default=None)
    p.add_argument("--no-replicate", action="store_true", help="skip section 5 (needed when the reads ARE chimeric eCLIP)")
    p.add_argument("--drop", default="", help="comma-separated runs to leave out (duplicated deposits)")
    a = p.parse_args()
    d = load(a.project, a.libs, drop=a.drop.split(","))
    if not len(d):
        raise SystemExit("no usable calls")
    known = C.load_known(DATA / "ref" / "sno.tsv")
    ref = C.read_fasta(DATA / "ref" / "stable.fa")
    rrna = [v for k, v in ref.items() if k.startswith(("NR_146117", "5S"))]
    out = RESULTS / "qc" / (a.name or a.project)
    battery.run(d, known, C.read_fasta(DATA / "ref" / "sno.fa"), rrna, out, a.title,
                f"Input: usable calls of {d.library.nunique()} libraries ({len(d):,} calls), pickpocket caller, GRCh38.")
    # do the chimeric eCLIP cells recur here, beyond this dataset's own abundance null?
    src = RESULTS / "qc" / "chimeric_eclip" / "cells.tsv.gz"
    rows, sites = [], []
    if src.exists() and not a.no_replicate:
        e = pd.read_csv(src, sep="\t")
        e = e[(e.biotype == "rRNA") & (e.O >= 2)]
        for cls, v in e.groupby("cls"):
            c = d[(d.cls == cls) & (d.biotype == "rRNA") & (d.n_guides == 1)]
            r, per = A.replicate(v, c, detail=True)
            rows += [{"cls": cls} | x for x in r.to_dict("records")]
            if len(per):
                per = per.assign(cls=cls, start=per.b0 * 50 + 1, end=per.b1 * 50 + 50)
                by = {f: v[["start", "library"]] for f, v in c.assign(fam=c.guide.map(C.family)).groupby("fam")}
                none = c.iloc[:0][["start", "library"]]
                per["libraries"] = [(lambda v: v[v.start.between(x.start - 50, x.end + 50)].library.nunique())(by.get(x.fam, none))
                                    for x in per.itertuples()]
                sites.append(per.drop(columns=["b0", "b1"]))
    if sites:
        pd.concat(sites).sort_values(["confirmed", "seen"], ascending=False).to_csv(
            out / "replicated_sites.tsv", sep="\t", index=False, float_format="%.4g")
    t = pd.DataFrame(rows)
    if len(t):
        t["group"] = pd.Categorical(t.group, battery.GROUPS)
        t = t.sort_values(["cls", "group"])
        t.to_csv(out / "replicates_chimeric_eclip.tsv", sep="\t", index=False, float_format="%.4g")
        o = ["", "## 5. Do chimeric eCLIP rRNA sites recur here?", "",
             "Sites are adjacent chimeric eCLIP guide x 50-nt rRNA cells with 2+ reads, by their tier THERE; cells next to a known or "
             "enriched cell of the same family are dropped. `confirmed`: 3+ calls here and Poisson p < 0.001 against THIS dataset's own "
             "guide and site abundance. `by abundance alone` is the share that null predicts; the weaker tiers show how much of the rest is "
             "over-dispersion. The two datasets share only the guide and rRNA references. Intervals resample families.", "",
             "| class | tier in chimeric eCLIP | sites | confirmed here (95% CI) | by abundance alone | families confirmed | obs/expected (95% CI) | without top family |",
             "|---|---|---|---|---|---|---|---|"]
        o += [f"| {r.cls} | {r.group} | {r.sites:,} | {r.confirmed}: {100*r.confirmed_share:.1f}% ({100*r.conf_lo:.1f}-{100*r.conf_hi:.1f}) "
              f"| {100*r.exp_confirmed:.1f}% | {r.families_confirmed} | {r.ratio:.1f} ({r.lo:.1f}-{r.hi:.1f}) | {r.ratio_without_top_family:.1f} |"
              for r in t.itertuples()]
        with (out / "REPORT.md").open("a") as fh:
            fh.write("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
