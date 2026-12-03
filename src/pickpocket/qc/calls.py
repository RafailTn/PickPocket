"""Chimera calls in one common schema, so every assay meets the same QC battery.

Columns: library, role (IP/input), cls (C/D, H/ACA), guide, n_guides, biotype, ref, start,
end (1-based inclusive), target_arm (DNA alphabet), in_repeat.
"""
import re
import numpy as np
import pandas as pd

USE = ["pair_id", "role", "cls", "guide", "n_guides", "target_class", "reference_target",
       "map_to_target_ref_start", "map_to_target_ref_stop", "target_arm", "target_in_repeat",
       "gene_type", "feature"]


# names for the same snoRNA, and families that share at least 30% of the smaller one's 20-mers
# (tested against data/ref/sno.fa in test_qc.py)
ALIASES = {"U3": "SNORD3", "ACEA_U3": "SNORD3", "AL589947.3": "SNORD3", "U8": "SNORD118", "SNOU13": "SNORD13",
           "SNOU18": "SNORD18", "SNOZ196": "SNORD51", "SNORD55": "SNORD39", "SCARNA15": "SCARNA4",
           "SNORA104": "SNORA86", "SNORA37": "SNORA30", "SNORA43": "SNORA17"}


def family(guide):
    """Name-based family, used so that a paralog never serves as a guide's swap control."""
    g = guide.split(".id")[0].split("|")[0].upper()
    m = re.match(r"(SNORD|SNORA|SCARNA)(\d+)", g)
    g = m.group(0) if m else g
    return ALIASES.get(g, g)


def read_fasta(path):
    d, k = {}, None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                k = line[1:].split()[0]
                d[k] = []
            elif k:
                d[k].append(line.upper().replace("U", "T"))
    return {k: "".join(v) for k, v in d.items()}


def biotype(r):
    if r.reference_target in ("chrM", "MT"):
        return "chrM"          # impossible in vivo: negative control
    if r.target_class in ("rRNA", "snRNA", "tRNA"):
        return r.target_class
    if r.gene_type == "protein_coding" and r.feature == "exonic":
        return "mRNA_exonic"
    if r.feature == "intronic":
        return "intronic"
    return "other"


def load_phd(path, classes=("C/D", "H/ACA")):
    """Adapter for phd/results/chimeric_crossbait/calls.tsv.gz (usable calls only, hg19)."""
    d = pd.read_csv(path, sep="\t", usecols=USE, dtype=str, keep_default_na=False)
    d = d[d.cls.isin(classes)].copy()
    a = d.map_to_target_ref_start.astype(int)
    b = d.map_to_target_ref_stop.astype(int)
    out = pd.DataFrame({
        "library": d.pair_id, "role": d.role, "cls": d.cls, "guide": d.guide,
        "n_guides": d.n_guides.astype(int), "biotype": [biotype(r) for r in d.itertuples()],
        "ref": d.reference_target, "start": a.where(a <= b, b), "end": b.where(a <= b, a),
        "target_arm": d.target_arm.str.upper().str.replace("U", "T"),
        "in_repeat": d.target_in_repeat.isin(["True", "1"])})
    return out.reset_index(drop=True)


def load_known(path):
    """guide -> [(reference, position)] from phd/results/guide_table.tsv."""
    g = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    known = {}
    for r in g.itertuples():
        for t in filter(None, r.known_targets.split(";")):
            ref, pos = t.rsplit(":", 1)
            known.setdefault(r.guide, []).append((ref, int(pos)))
    return known


def shares_kmer(arms, refs, k=20):
    """True where an arm contains a k-mer of any reference (sense strand)."""
    kmers = {r[i:i + k] for r in refs for i in range(len(r) - k + 1)}
    return np.array([any(a[i:i + k] in kmers for i in range(len(a) - k + 1)) for a in arms], bool)
