#!/usr/bin/env bash
# Build data/ref from the phd reference files (read-only inputs; copied, never modified).
#   PHD=/mnt/raid1/rafail/phd THREADS=24 bash src/workflow/build_refs.sh
# rRNA, snRNA and tRNA are mapped before the genome, because GRCh38 carries rDNA copies.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PHD=${PHD:-/mnt/raid1/rafail/phd}; THREADS=${THREADS:-24}
BIN=$ROOT/deps/chimera/.pixi/envs/default/bin; R=$ROOT/data/ref
export PATH=$BIN:$PATH
mkdir -p "$R"; cd "$R"
python - "$PHD" <<'PY'
import sys
import pandas as pd
phd = sys.argv[1]
def fasta(p):
    d, k = {}, None
    for l in open(p):
        l = l.strip()
        if l.startswith(">"):
            k = l[1:].split()[0]; d[k] = []
        elif k:
            d[k].append(l.upper().replace("U", "T"))
    return {k: "".join(v) for k, v in d.items()}
g = pd.read_csv(f"{phd}/results/guide_table.tsv", sep="\t", dtype=str, keep_default_na=False)
g = g[(g.guide_class == "snoRNA") & g.guide_type.isin(["C/D", "H/ACA"])]
s = fasta(f"{phd}/results/AluACA_snoRNA_merged_nr.fasta")
g = g[g.guide.isin(list(s))]
with open("sno.fa", "w") as o:
    for x in g.guide: o.write(f">{x}\n{s[x]}\n")
g[["guide", "guide_type", "known_targets"]].to_csv("sno.tsv", sep="\t", index=False)
with open("stable.fa", "w") as o, open("stable.tsv", "w") as t:
    t.write("ref\tbiotype\n")
    for bt, p in (("rRNA", "rRNA.fa"), ("snRNA", "snRNA.fa"), ("tRNA", "tRNA.fa")):
        for k, v in fasta(f"{phd}/data/{p}").items():
            o.write(f">{k}\n{v}\n"); t.write(f"{k}\t{bt}\n")
    for x in g.guide:
        o.write(f">sno:{x}\n{s[x]}\n"); t.write(f"sno:{x}\tsnoRNA\n")
print(len(g), "guides", g.guide_type.value_counts().to_dict())
PY
ln -sfn "$PHD/data/GRCh38.primary_assembly.genome.fa" genome.fa
ln -sfn "$PHD/data/rmsk.hg38.bed" rmsk.bed
ln -sfn "$PHD/data/gencode.v47.primary_assembly.annotation.gtf.gz" gencode.gtf.gz
# gene features for annotating genomic targets
zcat gencode.gtf.gz | awk -F'\t' '$3=="exon"||$3=="gene"{match($9,/gene_id "[^"]+"/);id=substr($9,RSTART+9,RLENGTH-10);match($9,/gene_type "[^"]+"/);t=substr($9,RSTART+11,RLENGTH-12);match($9,/gene_name "[^"]+"/);n=substr($9,RSTART+11,RLENGTH-12);print $1"\t"$4-1"\t"$5"\t"n";"t";"id"\t0\t"$7 > ($3=="exon"?"exons.bed":"genes.bed")}'
# unique on the whole line: -u with sort keys would keep one feature per start position
for f in exons genes; do LC_ALL=C sort -u $f.bed | LC_ALL=C sort -k1,1 -k2,2n -k3,3n -k4,4 -o $f.bed; done
[ -s spliced.fa ] || python "$ROOT/src/workflow/spliced_transcripts.py" gencode.gtf.gz genome.fa spliced.fa
[ -s sno.1.bt2 ]    || bowtie2-build -q --threads "$THREADS" sno.fa sno
[ -s stable.1.bt2 ] || bowtie2-build -q --threads "$THREADS" stable.fa stable
[ -s spliced.rev.1.bt2 ] || bowtie2-build -q --threads "$THREADS" spliced.fa spliced
[ -s genome.rev.1.bt2 ] || bowtie2-build -q --threads "$THREADS" genome.fa genome
sha256sum sno.fa sno.tsv stable.fa stable.tsv spliced.fa genes.bed exons.bed genome.fa gencode.gtf.gz > checksums.sha256
echo done
