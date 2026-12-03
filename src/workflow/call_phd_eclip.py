"""Run OUR caller on the chimeric eCLIP reads of the phd project (read-only input).

    PYTHONPATH=src python src/workflow/call_phd_eclip.py [--threads 16]

The QC comparison of chimeric eCLIP with CLASH/FLASH otherwise mixes two callers. Input: reads already
trimmed by phd (10-nt UMI in the read name after the last "_"), sense-stranded. Molecule = UMI + sequence.
Writes data/processed/phd_eclip/<run>.* and data/manifests/files.phd_eclip.tsv, as run_calls.py does.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickpocket.chimera import call as K
from pickpocket.paths import DATA

PHD = Path("/mnt/raid1/rafail/phd")
RUNS = {"SRR30692558": ("FBL_HEK293T", "chimeric_chr25_FBL"), "SRR30692552": ("DKC1_HEK293T", "chimeric_chr25"),
        "SRR30692550": ("GAR1_HEK293T", "chimeric_chr25_GAR1")}


def collapse(fastq, out, tmp, min_len, threads):
    """FASTA of distinct sequences, named <n>_<molecules>; a molecule is UMI + sequence."""
    awk = ("awk -v m=%d 'NR%%4==1{n=split($1,a,\"_\");u=a[n]} NR%%4==2&&length($0)>=m&&$0!~/N/{print $0\"\\t\"u}'" % min_len)
    cmd = (f"zcat {fastq} | {awk} | LC_ALL=C sort -u -S 8G --parallel={threads} -T {tmp} | cut -f1 | uniq -c "
           f"| awk '{{print \">\"NR\"_\"$1\"\\n\"$2}}' > {out}")
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)
    return int(subprocess.run(f"grep -c '>' {out}", shell=True, capture_output=True, text=True).stdout or 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--min-arm", type=int, default=18)
    a = p.parse_args()
    out = DATA / "processed" / "phd_eclip"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([(r, t) for r, (t, _) in RUNS.items()], columns=["run_accession", "sample_title"]).to_csv(
        DATA / "manifests" / "files.phd_eclip.tsv", sep="\t", index=False)
    for run, (title, sub) in RUNS.items():
        if (out / f"{run}.stats.json").exists():
            continue
        fq = PHD / "results" / sub / "arm3_hg19_merged" / run / f"{run}.trim.fastq.gz"
        tmp = DATA / "work" / "calls" / run
        tmp.mkdir(parents=True, exist_ok=True)
        st = {"run": run, "title": title}
        st["collapsed_sequences"] = collapse(fq, tmp / "mol.fa", tmp, 2 * a.min_arm, a.threads)
        calls, s = K.call(tmp / "mol.fa", DATA / "ref", tmp / "w", threads=a.threads, min_guide=a.min_arm, min_arm=a.min_arm)
        st |= s
        if len(calls):
            u = K.usable(calls)
            st["usable"] = len(u)
            st["usable_by_biotype"] = u.biotype.value_counts().to_dict()
            calls.to_csv(out / f"{run}.calls.tsv.gz", sep="\t", index=False)
            u.to_csv(out / f"{run}.usable.tsv.gz", sep="\t", index=False)
        (out / f"{run}.stats.json").write_text(json.dumps(st, indent=1))
        shutil.rmtree(tmp)
        print(title, {k: v for k, v in st.items() if k not in ("run", "title")}, flush=True)


if __name__ == "__main__":
    main()
