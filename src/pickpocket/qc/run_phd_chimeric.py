"""QC battery on the chimeric eCLIP calls of the phd project (read-only input).

    python -m pickpocket.qc.run_phd_chimeric [--phd DIR] [--out DIR]
"""
import argparse
from pathlib import Path

from ..paths import RESULTS
from . import battery
from . import calls as C


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phd", type=Path, default=Path("/mnt/raid1/rafail/phd"))
    p.add_argument("--out", type=Path, default=RESULTS / "qc" / "chimeric_eclip")
    a = p.parse_args()
    d = C.load_phd(a.phd / "results/chimeric_crossbait/calls.tsv.gz")
    battery.run(d[d.role == "IP"], C.load_known(a.phd / "results/guide_table.tsv"),
                C.read_fasta(a.phd / "results/AluACA_snoRNA_merged_nr.fasta"),
                C.read_fasta(a.phd / "data/rRNA.fa").values(), a.out, "Chimeric eCLIP",
                "Input: usable IP calls of the phd project (hg19, Song et al. 2025).")


if __name__ == "__main__":
    main()
