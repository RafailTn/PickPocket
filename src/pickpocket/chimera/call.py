"""Guide-first chimera caller, one procedure for every assay.

1. local alignment of each molecule to snoRNAs (>= min_guide nt); the rest of the read is the target arm
2. drop reads that align end to end, as one piece, to stable RNA, the genome or spliced transcripts; the same for guide
   and target arm alone, because a read with junk at one end is still one piece
3. target arm: rRNA/snRNA/tRNA/snoRNA first, then GRCh38 (unique best hit only)
4. artefact flags are columns; nothing is deleted after step 2, use `usable()`

n_guides counts distinct guide FAMILIES tied for best, so copies of one family stay usable.
"""
import re
import subprocess
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..qc.calls import family, read_fasta, shares_kmer

NEAR = 200_000      # a target this close to the guide's own gene is more likely pre-mRNA than a target
CIG = re.compile(r"(\d+)([MIDNSHP=X])")


def sam(index, fasta, args, threads):
    cmd = ["bowtie2", "-f", "-x", str(index), "-U", str(fasta), "-p", str(threads), "--no-unal", "--no-hd", "--quiet", *args]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        f = line.rstrip("\n").split("\t")
        yield f[0], int(f[1]), f[2], int(f[3]), f[5], int(f[11][5:])
    if p.wait():
        raise RuntimeError("bowtie2 failed: " + " ".join(cmd))


def query_span(cigar):
    """0-based query interval [a, b) covered, and reference length."""
    t = [(int(n), o) for n, o in CIG.findall(cigar)]
    a = t[0][0] if t[0][1] == "S" else 0
    qlen = sum(n for n, o in t if o in "MI=X")
    return a, a + qlen, sum(n for n, o in t if o in "MDN=X")


def write_fa(path, seqs):
    with open(path, "w") as fh:
        fh.writelines(f">{k}\n{v}\n" for k, v in seqs)


def best_hits(hits):
    """name -> list of best-scoring hits (flag, ref, pos, cigar, score)."""
    d = defaultdict(list)
    for n, *h in hits:
        if not d[n] or h[-1] > d[n][0][-1]:
            d[n] = [h]
        elif h[-1] == d[n][0][-1]:
            d[n].append(h)
    return d


def guide_loci(ref, threads=16):
    """Where the guides lie in the genome: {(family, chromosome): sorted starts} and a list of (chr, start0, end, strand)."""
    d, genes = defaultdict(list), set()
    for n, flag, r, pos, cg, sc in sam(ref / "genome", ref / "sno.fa", ["--end-to-end", "-a", "--score-min", "L,0,-0.3"], threads):
        d[family(n), r].append(pos)
        genes.add((r, pos - 1, pos - 1 + query_span(cg)[2], "-" if flag & 16 else "+"))
    return {k: sorted(set(v)) for k, v in d.items()}, sorted(genes)


def within(positions, pos, dist):
    """Is any of the sorted `positions` within `dist` of `pos`?"""
    i = bisect_left(positions, pos)
    return any(abs(p - pos) < dist for p in positions[max(i - 1, 0):i + 1])


def call(reads, ref, work, threads=16, min_guide=18, min_arm=18, min_genome_arm=25, sense=True):
    """`reads` is a collapsed FASTA, `ref` a directory made by build_refs.sh. Returns (calls, stats)."""
    ref, work = Path(ref), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    strand = ["--norc"] if sense else []
    # 1. guide arm
    loc = ["--local", "-k", "40", "-N", "0", "-L", "16", "-i", "C,3", "-D", "20", "-R", "2", "--ma", "2", "--mp", "6",
           "--rdg", "8,4", "--rfg", "8,4", "--score-min", f"C,{2 * min_guide}", *strand]
    g = {k: v for k, v in best_hits(sam(ref / "sno", reads, loc, threads)).items() if not v[0][0] & 4}
    stats = {"reads_with_snoRNA": len(g)}
    cand = {}
    if g:
        with open(reads) as fh:
            for head in fh:
                name, seq = head[1:].split()[0], next(fh).strip()
                if name not in g:
                    continue
                a, b, rl = query_span(g[name][0][3])
                left, right = a, len(seq) - b
                if max(left, right) < min_arm:
                    continue
                side = "3p" if right >= left else "5p"
                arm = seq[b:] if side == "3p" else seq[:a]
                cand[name] = (seq, a, b, rl, side, arm)
    stats["reads_with_free_arm"] = len(cand)
    if not cand:
        return pd.DataFrame(), stats
    # 2. contiguous reads
    write_fa(work / "cand.fa", [(k + x, s) for k, v in cand.items()
                                for x, s in (("/r", v[0]), ("/j", v[0][v[1]:] if v[4] == "3p" else v[0][:v[2]]))])
    e2e = ["--end-to-end", "-k", "1", "--score-min", "L,0,-0.36", "-L", "18", "-i", "C,6"]
    whole = {h[0][:-2] for ix in ("stable", "genome", "spliced") for h in sam(ref / ix, work / "cand.fa", e2e, threads)}
    stats["contiguous"] = len(whole)
    cand = {k: v for k, v in cand.items() if k not in whole}
    # 3. target arm
    write_fa(work / "arm.fa", ((k, v[5]) for k, v in cand.items()))
    arm_args = ["--end-to-end", "-L", "16", "-i", "C,4", "--score-min", "L,0,-0.3", "-k", "10"]
    st = best_hits(sam(ref / "stable", work / "arm.fa", arm_args + strand, threads))
    left = {k: v for k, v in cand.items() if k not in st and len(v[5]) >= min_genome_arm}
    write_fa(work / "arm2.fa", ((k, v[5]) for k, v in left.items()))
    ge = best_hits(sam(ref / "genome", work / "arm2.fa", arm_args, threads))
    # guide segments elsewhere: chance matches of rRNA, or of the target's own neighbourhood (splicing, flanks).
    # The segment may not align there (mismatches, indels), so the loci of the guide's family count as well
    both = [k for k in cand if k in st or k in ge]
    write_fa(work / "guide.fa", ((k, cand[k][0][cand[k][1]:cand[k][2]]) for k in both))
    ga = ["--end-to-end", "-L", "16", "-i", "C,4", "--score-min", "L,0,-0.2"]
    gst = best_hits(sam(ref / "stable", work / "guide.fa", ga + ["-k", "5", "--norc"], threads))
    ggen = defaultdict(list)
    for n, flag, r, pos, cg, sc in sam(ref / "genome", work / "guide.fa", ga + ["-k", "50"], threads):
        ggen[n].append((r, pos))
    own, genes = guide_loci(ref, threads)
    bio = dict(pd.read_csv(ref / "stable.tsv", sep="\t").itertuples(index=False, name=None))
    cls = dict(pd.read_csv(ref / "sno.tsv", sep="\t", dtype=str, keep_default_na=False)[["guide", "guide_type"]].itertuples(index=False, name=None))
    rows = []
    for k in both:
        seq, a, b, rl, side, arm = cand[k]
        ties = sorted({h[1] for h in g[k]})
        fams = {family(x) for x in ties}
        gh = min(g[k], key=lambda h: h[1])
        hits = st.get(k) or ge[k]
        loci = sorted({(h[1], h[2], "-" if h[0] & 16 else "+", query_span(h[3])[2]) for h in hits})
        # a tie between snoRNA and another stable class is reported as snoRNA, never as a target
        types = {bio[x[0]] for x in loci} if k in st else {"genome"}
        bt = "snoRNA" if "snoRNA" in types else sorted(types)[0]
        r, pos, strand_, n = next(x for x in loci if bt == "genome" or bio[x[0]] == bt)
        rows.append({"read": k, "molecules": int(k.rsplit("_", 1)[1]), "cls": cls[gh[1]], "guide": gh[1],
                     "n_guides": len(fams), "guide_start": gh[2], "guide_end": gh[2] + rl - 1,
                     "guide_arm": seq[a:b], "side": side, "biotype": bt, "ref": r, "start": pos, "end": pos + n - 1,
                     "strand": strand_, "n_targets": len(loci) if k in ge and k not in st else 1, "target_arm": arm,
                     "guide_in_stable": any(not h[1].startswith("sno:") for h in gst.get(k, [])),
                     "guide_near_target": bt == "genome" and (
                         any(q == r and abs(p - pos) < NEAR for q, p in ggen.get(k, []))
                         or any(within(own.get((f, r), []), pos, NEAR) for f in fams))})
    d = pd.DataFrame(rows)
    stats["chimeras_both_arms"] = len(d)
    return (annotate(d, ref, work, genes) if len(d) else d), stats


def beside_own_copy(d, ref, k=15, window=200):
    """Stable-RNA calls whose guide arm shares a k-mer, in sense, with the target RNA within `window` nt of the target arm.

    Such a read is one piece of the target RNA whose other part looks like a snoRNA (SNORA95 holds 20 nt of 18S).
    Guide and target pair as complements, so a real pair does not share sense sequence.
    """
    z = pd.Series(False, index=d.index)
    s = d[d.biotype.isin(["rRNA", "snRNA", "tRNA"])]
    if len(s):
        seqs = read_fasta(ref / "stable.fa")
        for r in s.itertuples():
            near = seqs[r.ref][max(r.start - 1 - window, 0):r.end + window]
            z[r.Index] = any(r.guide_arm[i:i + k] in near for i in range(len(r.guide_arm) - k + 1))
    return z


def annotate(d, ref, work, genes=(), flank=20):
    """Biotype of genomic targets, repeats, rRNA-like arms, low complexity.

    `genes` are the guides' own loci: a target on one of them (or within `flank` nt) is snoRNA, whatever the annotation says.
    """
    d["guide_near_target"] |= beside_own_copy(d, ref)
    ge = d[d.biotype == "genome"]
    d["gene"], d["in_repeat"] = "", False
    if len(ge):
        bed = work / "t.bed"
        pd.DataFrame({"c": ge.ref, "s": ge.start - 1, "e": ge.end, "n": ge.index, "x": 0, "st": ge.strand}).to_csv(
            bed, sep="\t", header=False, index=False)

        def over(features, *a):
            p = subprocess.run(["bedtools", "intersect", "-a", str(bed), "-b", str(features), "-wa", "-wb", *a],
                               capture_output=True, text=True, check=True).stdout
            z = defaultdict(list)
            for line in p.splitlines():
                f = line.split("\t")
                z[int(f[3])].append(f[9] if len(f) > 9 else "")
            return z
        ex, gn = over(ref / "exons.bed", "-s"), over(ref / "genes.bed", "-s")
        (work / "sno.bed").write_text("".join(f"{c}\t{max(a - flank, 0)}\t{b + flank}\tsno\t0\t{s}\n" for c, a, b, s in genes))
        sno = set(over(work / "sno.bed", "-s")) if genes else set()
        rep = set(over(ref / "rmsk.bed")) if (ref / "rmsk.bed").exists() else set()
        for i in ge.index:
            t = [x.split(";") for x in ex.get(i, [])]
            types, names = {x[1] for x in t}, [x[0] for x in t]
            if d.at[i, "ref"] in ("chrM", "MT"):
                bt = "chrM"
            elif i in sno or types & {"snoRNA", "scaRNA"}:
                bt = "snoRNA"
            elif "protein_coding" in types:
                bt = "mRNA_exonic"
            elif "lncRNA" in types:
                bt = "lncRNA_exonic"
            elif types:
                bt = "other"
            elif gn.get(i):
                bt, names = "intronic", [x.split(";")[0] for x in gn[i]]
            else:
                bt = "other"
            d.at[i, "biotype"] = bt
            d.at[i, "gene"] = ",".join(sorted(set(names)))
            d.at[i, "in_repeat"] = i in rep
    rr = [s for k, s in read_fasta(ref / "stable.fa").items() if k.startswith(("NR_146117", "5S"))]
    genomic = ~d.biotype.isin(["rRNA", "snRNA", "tRNA"])
    d["rrna_like"] = False
    d.loc[genomic, "rrna_like"] = shares_kmer(d.target_arm[genomic], rr)
    d["low_complexity"] = d.target_arm.str.contains(r"A{8}|C{8}|G{8}|T{8}") | d.guide_arm.str.contains(r"A{8}|C{8}|G{8}|T{8}")
    return d


def usable(d):
    """Calls without artefact flags."""
    small = d.biotype.isin(["rRNA", "snRNA", "tRNA"])
    return d[(d.n_targets == 1) & ~d.guide_in_stable & ~d.guide_near_target & ~d.rrna_like & ~d.low_complexity
             & (d.biotype != "snoRNA") & (small | ~d.in_repeat)]


def dedup(d):
    """One call per set of arm coordinates, for reads without a UMI (independent molecules rarely share all four ends)."""
    return d.drop_duplicates(["guide", "guide_start", "guide_end", "ref", "start", "end", "strand", "side"])
