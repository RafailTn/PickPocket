"""Spliced sequences of all multi-exon transcripts, to recognise ordinary spliced reads.

    python src/workflow/spliced_transcripts.py gencode.gtf.gz genome.fa out.fa

Single-exon transcripts are contiguous in the genome and left out; identical sequences are written once.
"""
import collections
import gzip
import re
import sys

import pysam

COMP = str.maketrans("ACGTN", "TGCAN")


def main():
    gtf, genome, out = sys.argv[1:4]
    exons, where = collections.defaultdict(list), {}
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if f[2] == "exon":
                k = re.search(r'transcript_id "([^"]+)"', f[8]).group(1)
                exons[k].append((int(f[3]) - 1, int(f[4])))
                where[k] = f[0], f[6]
    fa, seen = pysam.FastaFile(genome), set()
    with open(out, "w") as o:
        for k, ex in exons.items():
            if len(ex) < 2:
                continue
            c, strand = where[k]
            s = "".join(fa.fetch(c, a, b) for a, b in sorted(ex)).upper()
            s = s.translate(COMP)[::-1] if strand == "-" else s
            if s not in seen:
                seen.add(s)
                o.write(f">{k}\n{s}\n")
    print(len(seen), "spliced transcripts")


if __name__ == "__main__":
    main()
