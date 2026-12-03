"""Raw FASTQ to collapsed molecules (FASTA, name = <n>_<molecules>).

CLASH/FLASH reads are  NNN + fixed barcode + insert + 3' adapter; the barcode is detected per
library and the NNN serves as a short UMI. PARIS2 reads from ENA are already trimmed and collapsed.
snoKARR-seq (SMARTer stranded pico v2) is paired: read 2 is the sense strand behind 3 kit bases, no UMI.
"""
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path


def detect_barcode(fastq, n=50000, umi=3, skip=20000, min_frac=0.85, max_len=14):
    """Longest run of fixed bases right after the UMI; '' if there is none."""
    cols = [Counter() for _ in range(umi + max_len)]
    with gzip.open(fastq, "rt") as fh:
        for i, line in enumerate(fh):
            if i % 4 != 1 or i < 4 * skip:
                continue
            if i >= 4 * (skip + n):
                break
            for j, ch in enumerate(line[:umi + max_len]):
                cols[j][ch] += 1
    if not cols[0]:
        return detect_barcode(fastq, n, umi, 0, min_frac, max_len) if skip else ""
    out = ""
    for c in cols[umi:]:
        b, k = c.most_common(1)[0]
        if k < min_frac * sum(c.values()):
            break
        out += b
    return out if len(out) >= 4 else ""


def preprocess(fastq, out, adapter=None, barcode=None, umi=3, min_len=36, threads=8, tmp=None, strip_t=0):
    """Trim, take the UMI, collapse identical molecules. Returns the number of distinct sequences.

    `strip_t` removes up to that many leading T (PARIS2 reads carry 1-5 untemplated bases there).
    """
    tmp = Path(tmp or Path(out).parent)
    steps, src = [], str(fastq)
    if barcode:
        steps.append(["cutadapt", "-j", str(threads), "-g", "^" + "N" * umi + barcode, "-e", "0.1", "--no-indels",
                      "--discard-untrimmed", "--rename", "{id}_{match_sequence}", "--quiet"])
    trim = ["cutadapt", "-j", str(threads), "-q", "20", "-m", str(min_len), "--max-n", "0", "--fasta", "--quiet"]
    if adapter:
        trim += ["-a", adapter, "-O", "6", "-e", "0.1"]
    steps.append(trim)
    procs, last = [], None
    for i, s in enumerate(steps):
        p = subprocess.Popen(s + [src if i == 0 else "-"], stdin=last, stdout=subprocess.PIPE)
        if last:
            last.close()
        procs.append(p)
        last = p.stdout
    # molecule = UMI + sequence; then count distinct molecules per sequence
    awk = (r'''awk -v u=%d -v x=%d -v m=%d '/^>/{n=split($1,a,"_");t=substr(a[n],1,u);next}{s=$0;for(i=0;i<x && substr(s,1,1)=="T";i++)s=substr(s,2);if(length(s)>=m)print s"\t"t}' ''' % (umi if barcode else 0, strip_t, min_len))
    cmd = (f"{awk} | LC_ALL=C sort -u -S 8G --parallel={threads} -T {tmp} | cut -f1 | uniq -c "
           f"| awk '{{print \">\"NR\"_\"$1\"\\n\"$2}}' > {out}")
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], stdin=last, check=True)
    for p in procs:
        if p.wait():
            raise RuntimeError("cutadapt failed")
    n = subprocess.run(f"grep -c '>' {out}", shell=True, capture_output=True, text=True).stdout
    return int(n or 0)


def merge_pairs(fq1, fq2, out, trim_front2=0, min_len=36, threads=8, tmp=None, end=16):
    """Merge overlapping pairs into the sense insert and collapse PCR copies. Returns counts.

    Pairs that do not overlap are dropped: their middle is unseen, so a junction cannot be placed. The overlap
    must be 30 nt with at most 10% mismatches, because a chance overlap would make a fake chimera. Without a
    UMI, a molecule is a fragment with the same first and last `end` nt and the same length; its commonest
    sequence is kept, so a sequencing error inside a PCR copy is not a new molecule.
    """
    out = Path(out)
    tmp = Path(tmp or out.parent)
    rep = tmp / "fastp.json"
    fp = subprocess.Popen(["fastp", "-i", str(fq1), "-I", str(fq2), "--trim_front1", "0", "--trim_front2", str(trim_front2),
                           "-g", "-c", "-l", str(min_len), "--merge", "--stdout", "--overlap_len_require", "30",
                           "--overlap_diff_limit", "5", "--overlap_diff_percent_limit", "10", "-w", str(min(threads, 16)),
                           "-j", str(rep), "-h", str(tmp / "fastp.html")], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    # reverse complement (read 1 is antisense); key = ends + length; count copies; keep the commonest sequence per key
    cmd = (r"""LC_ALL=C awk 'NR%%4==2&&length($0)>=%d&&$0!~/N/' | rev | tr ACGT TGCA """
           r"""| LC_ALL=C sort -S 8G --parallel=%d -T %s | uniq -c """
           r"""| LC_ALL=C awk '{s=$2;n=length(s);print substr(s,1,%d) substr(s,n-%d+1) n"\t"$1"\t"s}' """
           r"""| LC_ALL=C sort -k1,1 -k2,2nr -k3,3 -S 8G --parallel=%d -T %s """
           r"""| LC_ALL=C awk '$1!=k{k=$1;print ">"(++i)"_1\n"$3}' > %s""" % (min_len, threads, tmp, end, end, threads, tmp, out))
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], stdin=fp.stdout, check=True)
    fp.stdout.close()
    if fp.wait():
        raise RuntimeError("fastp failed")
    j = json.loads(rep.read_text())
    n = subprocess.run(f"grep -c '>' {out}", shell=True, capture_output=True, text=True).stdout
    return {"pairs": j["summary"]["before_filtering"]["total_reads"] // 2,
            "merged_pairs": j["merged_and_filtered"]["total_reads"], "collapsed_sequences": int(n or 0)}
