"""Wave 2 of the feature round of 2026-12-02: pair-level co-conservation across an amniote panel.

    PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.conservation --version v3

For each pair: is the human duplex (the longest Watson-Crick/GU run between the guide and the core, site +- 50 nt)
still formed between the guide's ortholog and the target's ortholog in each species of the panel?
Orthologs:
  guides, snRNA genes, mRNA windows  human locus (bowtie2 on the GRCh38 index in data/ref; mRNA windows have their
                                     coordinates) -> Ensembl REST alignment/region, Mercator-Pecan amniotes; the
                                     human row maps every guide or target position to the species nucleotide
  rRNA                               18S, 5.8S, 28S of each species from NCBI nuccore (RefSeq/INSDC records chosen
                                     by title and length; accessions in data/manifests/orthologs.tsv), aligned
                                     to the human region of NR_146117.1 with MAFFT (deps/align)
Downloads are cached under data/raw/conservation/ (JSON and FASTA, parsed as data). Requests carry a generic
User-Agent and no personal details; Ensembl <= 15 requests/s, NCBI <= 3/s.
Features (pair-level; NaN without orthologs on both sides):
  cons_n          species with both orthologs
  cons_pairkeep   mean over species of the fraction of the human duplex's base pairs still paired (WC/GU)
  cons_keep80     species keeping >= 80% of those pairs
  cons_cov        covarying pairs (both nucleotides changed, still paired), summed over species
  cons_lc_ratio   mean over species of longest complement (ortholog guide x ortholog core) / human
Single-side counts for the shortcut checks only: cons_n_guide, cons_n_target.
Caveat fixed in advance: curated sites were partly assigned from complementarity conserved across species, so these
features favour Gold; the tiers that matter are Silver and Bronze.
"""
import argparse
import json
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import DATA, DEPS
from ..qc import calls as C
from . import pairing as G
from .extend import per_pair

PANEL = ["mus_musculus", "oryctolagus_cuniculus", "sus_scrofa", "canis_lupus_familiaris", "equus_caballus",
         "loxodonta_africana", "anas_platyrhynchos_platyrhynchos", "anolis_carolinensis"]
ORGANISM = {"mus_musculus": "Mus musculus", "oryctolagus_cuniculus": "Oryctolagus cuniculus", "sus_scrofa": "Sus scrofa",
            "canis_lupus_familiaris": "Canis lupus familiaris", "equus_caballus": "Equus caballus",
            "loxodonta_africana": "Loxodonta africana", "anas_platyrhynchos_platyrhynchos": "Anas platyrhynchos",
            "anolis_carolinensis": "Anolis carolinensis"}
HUMAN_RRNA = {"18S": "NR_003286.4", "5.8S": "NR_003285.3", "28S": "NR_003287.4"}
RRNA_LEN = {"18S": (1700, 2000), "5.8S": (150, 165), "28S": (3500, 5500)}
RAW = DATA / "raw" / "conservation"
BOWTIE2 = DEPS / "chimera" / ".pixi" / "envs" / "default" / "bin" / "bowtie2"
MAFFT = DEPS / "align" / ".pixi" / "envs" / "default" / "bin" / "mafft"
AGENT = {"User-Agent": "pickpocket-research-client"}
COMP = str.maketrans("ACGTN", "TGCAN")
FEATS = ["cons_n", "cons_pairkeep", "cons_keep80", "cons_cov", "cons_lc_ratio"]
SINGLE = ["cons_n_guide", "cons_n_target"]


def _get(url, accept="application/json", tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=AGENT | {"Content-Type": accept, "Accept": accept})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode()
        except Exception as e:                       # rate limit or transient error: back off
            if getattr(e, "code", None) == 400:
                return None
            time.sleep(2 * (k + 1))
    return None


# ---- human loci ------------------------------------------------------------------------------------------------

def map_loci(seqs):
    """name -> (chrom, start1, end1, strand) of the best end-to-end hit with <= 2 mismatches (bowtie2)."""
    with tempfile.TemporaryDirectory(dir=DATA / "work" / "tmp") as d:
        q = Path(d) / "q.fa"
        q.write_text("".join(f">{k}\n{s}\n" for k, s in seqs.items()))
        sam = subprocess.run([str(BOWTIE2), "-f", "-x", str(DATA / "ref" / "genome"), "-U", str(q), "--end-to-end",
                              "--very-sensitive", "--no-unal", "--no-hd", "-p", "16"], capture_output=True, text=True,
                             check=True).stdout
    out = {}
    for line in sam.splitlines():
        f = line.split("\t")
        if int(f[1]) & 256 or f[0] in out:
            continue
        nm = next((int(t[5:]) for t in f[11:] if t.startswith("NM:i:")), 99)
        if nm > 2:
            continue
        span = _ref_span(f[5])
        out[f[0]] = (f[2], int(f[3]), int(f[3]) + span - 1, "-" if int(f[1]) & 16 else "+")
    return out


def _ref_span(cigar):
    import re
    return sum(int(n) for n, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar) if op in "MDN=X")


# ---- Ensembl alignments ------------------------------------------------------------------------------------------

def ensembl(chrom, s, e, strand):
    """Mercator-Pecan amniote alignment of a human region (1-based inclusive) in the orientation of `strand`;
    returns {species: (human_row, species_row)} from the block with most human sequence."""
    c = chrom.replace("chr", "")
    key = f"{c}_{s}_{e}_{strand}"
    f = RAW / "ensembl" / f"{key}.json"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        url = (f"https://rest.ensembl.org/alignment/region/homo_sapiens/{c}:{s}-{e}:{1 if strand == '+' else -1}"
               "?method=PECAN;species_set_group=amniotes")
        txt = _get(url)
        if txt is None:                                  # failed request: not cached, no orthologs this run
            return {}
        f.write_text(txt)
    blocks = json.loads(f.read_text() or "[]")
    best, rows = -1, {}
    for b in blocks if isinstance(blocks, list) else []:
        al = {}
        for x in b.get("alignments", []):
            al.setdefault(x["species"], x["seq"].upper())
        h = al.get("homo_sapiens")
        if h is None:
            continue
        n = sum(ch != "-" for ch in h)
        if n > best:
            best, rows = n, {sp: (h, al[sp]) for sp in PANEL if sp in al}
    return rows


def prefetch(loci, threads=6):
    """Fetch alignments in parallel (6 threads, under Ensembl's 15 requests/s)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda l: ensembl(*l), sorted(set(loci))))


def column_map(h, sp):
    """For each human (ungapped) position: the species nucleotide aligned to it, or None (gap)."""
    return [None if b == "-" else b for a, b in zip(h, sp) if a != "-"]


# ---- rRNA from NCBI ----------------------------------------------------------------------------------------------

def efetch(acc):
    f = RAW / "ncbi" / f"{acc}.fa"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        txt = _get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={acc}&rettype=fasta"
                   "&retmode=text&tool=pickpocket", accept="text/plain")
        f.write_text(txt or "")
        time.sleep(0.4)
    lines = f.read_text().splitlines()
    return "".join(lines[1:]).upper().replace("U", "T") if lines else ""


def find_rrna(sp, region):
    """Accession of one rRNA record of a species: title names the region, length in range; RefSeq first."""
    org = ORGANISM[sp]
    lo, hi = RRNA_LEN[region]
    for extra in (" AND refseq[filter]", ""):
        term = f'"{org}"[orgn] AND "{region} ribosomal RNA"[title] AND {lo}:{hi}[slen]{extra}'
        txt = _get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=nuccore&retmode=json&retmax=1"
                   f"&sort=relevance&tool=pickpocket&term={urllib.parse.quote(term)}")
        time.sleep(0.4)
        ids = json.loads(txt)["esearchresult"]["idlist"] if txt else []
        if ids:
            return ids[0]
    return None


def mafft_map(human, other):
    """Column map human -> species after a global MAFFT alignment of the two sequences."""
    with tempfile.TemporaryDirectory(dir=DATA / "work" / "tmp") as d:
        p = Path(d) / "two.fa"
        p.write_text(f">h\n{human}\n>s\n{other}\n")
        out = subprocess.run([str(MAFFT), "--quiet", "--globalpair", "--maxiterate", "100", str(p)],
                             capture_output=True, text=True, check=True).stdout
    seqs, k = {}, None
    for line in out.splitlines():
        if line.startswith(">"):
            k = line[1:].strip()
            seqs[k] = ""
        else:
            seqs[k] += line.strip().upper()
    return column_map(seqs["h"], seqs["s"])


def rrna_maps(ref45):
    """{species: list over 45S positions of the species nucleotide or None}, and the manifest rows."""
    maps, manifest = {sp: [None] * len(ref45) for sp in PANEL}, []
    for region, acc in HUMAN_RRNA.items():
        r = efetch(acc)
        at, end = ref45.find(r[:25]), ref45.find(r[-25:])   # the region in NR_146117.1, by its two ends
        if at < 0 or end < at:
            raise RuntimeError(f"human {region} {acc} not placed in NR_146117.1")
        h = ref45[at:end + 25]                              # species are aligned to the 45S itself
        for sp in PANEL:
            uid = find_rrna(sp, region)
            if not uid:
                manifest.append({"species": sp, "region": region, "record": "", "length": 0})
                continue
            s = efetch(uid)
            m = mafft_map(h, s)
            for k, b in enumerate(m):
                maps[sp][at + k] = b
            manifest.append({"species": sp, "region": region, "record": uid, "length": len(s),
                             "aligned_fraction": np.mean([b is not None for b in m])})
    return maps, manifest


# ---- features ----------------------------------------------------------------------------------------------------

def best_duplex(g, core):
    """Base pairs (guide index, core index) of the longest WC/GU run between guide and core."""
    if not g or not core:
        return []
    D = G.down(G.pmat(g, core))
    i, j = np.unravel_index(D.argmax(), D.shape)
    n = D[i, j]
    return [(i - k, j + k) for k in range(n)]


def paired(a, b):
    return a is not None and b is not None and {a, b} in ({"A", "T"}, {"G", "C"}, {"G", "T"})


def pair_features(job):
    pid, g, core, gmaps, tmaps = job
    pairs = best_duplex(g, core)
    lc_h = G.longest(g, core, gu=False)
    keep, cov, ratio = [], 0, []
    for sp in PANEL:
        gm, tm = gmaps.get(sp), tmaps.get(sp)
        if gm is None or tm is None or not pairs:
            continue
        k = [paired(gm[i], tm[j]) for i, j in pairs]
        keep.append(np.mean(k))
        cov += sum(kk and gm[i] != g[i] and tm[j] != core[j] for kk, (i, j) in zip(k, pairs))
        gs = "".join(b for b in gm if b)
        ts = "".join(b for b in tm if b)
        ratio.append(G.longest(gs, ts, gu=False) / max(lc_h, 1))
    n = len(keep)
    return {"pid": pid, "cons_n": n, "cons_pairkeep": np.mean(keep) if n else np.nan,
            "cons_keep80": int(sum(x >= 0.8 for x in keep)) if n else np.nan, "cons_cov": cov if n else np.nan,
            "cons_lc_ratio": np.mean(ratio) if n else np.nan,
            "cons_n_guide": sum(gmaps.get(sp) is not None for sp in PANEL),
            "cons_n_target": sum(tmaps.get(sp) is not None for sp in PANEL)}


def guide_maps(loc, seq, min_aligned=0.7):
    rows = ensembl(*loc)
    out = {}
    for sp, (h, s) in rows.items():
        if h.replace("-", "") != seq:
            return {}                                   # orientation or locus mismatch: no orthologs
        m = column_map(h, s)
        if np.mean([b is not None for b in m]) >= min_aligned:
            out[sp] = m
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--version", default="v3")
    a.add_argument("--workers", type=int, default=32)
    a = a.parse_args()
    out = DATA / "processed" / "bench" / a.version
    units = pd.read_csv(DATA / "processed" / "labels" / a.version / "units.tsv.gz", sep="\t", keep_default_na=False,
                        na_values=[""])
    pairs = pd.read_csv(out / "pairs.tsv.gz", sep="\t")
    pp = per_pair(units, pairs)
    x = pairs.set_index("pid").join(pp.drop(columns="cls"))
    x["core_start"] = (x.off - G.CORE).clip(lower=0)
    x["core"] = [G.core(t, int(o)) for t, o in zip(x.target, x.off)]
    stable = C.read_fasta(DATA / "ref" / "stable.fa")

    # guides
    gid = {s: f"g{k}" for k, s in enumerate(sorted(set(x.guide)))}
    gloc = map_loci({v: k for k, v in gid.items()})
    snr = sorted(set(x.ref[x.biotype == "snRNA"]))
    sloc = map_loci({r: stable[r] for r in snr})
    mrna = x[x.biotype == "mRNA_exonic"]
    prefetch(list(gloc.values()) + list(sloc.values()) +
             [(r.ref, int(r.center) - 100, int(r.center) + 99, r.strand) for r in mrna.itertuples()])
    gm = {s: (guide_maps(gloc[k], s) if k in gloc else {}) for s, k in gid.items()}
    print(f"guides: {len(gloc)} of {len(gid)} mapped, {sum(bool(v) for v in gm.values())} with orthologs", flush=True)

    # targets: one column map per (reference, species), over the reference's own coordinates
    ref45 = stable["NR_146117.1-45S"]
    rmaps, manifest = rrna_maps(ref45)
    smaps = {r: guide_maps(sloc[r], stable[r]) if r in sloc else {} for r in snr}
    print(f"snRNA: {len(sloc)} of {len(snr)} mapped, {sum(bool(v) for v in smaps.values())} with orthologs", flush=True)

    jobs = []
    for pid, r in x.iterrows():
        c0 = int(r.core_start)
        idx = range(c0, c0 + len(r.core))
        if r.ref == "NR_146117.1-45S":                 # window index -> 45S position: center-1-off+index
            shift = int(r.center) - 1 - int(r.off)
            tm = {sp: [m[shift + k] for k in idx] for sp, m in rmaps.items() if any(m[shift + k] for k in idx)}
        elif r.biotype == "snRNA":
            shift = int(r.center) - 1 - int(r.off)
            tm = {sp: [m[shift + k] if 0 <= shift + k < len(m) else None for k in idx] for sp, m in smaps[r.ref].items()}
        elif r.biotype == "mRNA_exonic":
            c = int(r.center) - 1
            s, e = c - 100, c + 100                        # the window as built in label/build.py
            rows = ensembl(r.ref, s + 1, e, r.strand)
            tm = {}
            for sp, (h, sq) in rows.items():
                if h.replace("-", "") != r.target:
                    tm = {}
                    break
                m = column_map(h, sq)
                tm[sp] = [m[k] for k in idx]
        else:
            tm = {}
        jobs.append((pid, r.guide, r.core, gm.get(r.guide, {}), tm))
    with ProcessPoolExecutor(a.workers) as ex:
        f = pd.DataFrame(list(ex.map(pair_features, jobs, chunksize=16)))
    f.sort_values("pid").to_csv(out / "features_cons.tsv.gz", sep="\t", index=False, float_format="%.5g")
    pd.DataFrame(manifest).to_csv(DATA / "manifests" / "orthologs.tsv", sep="\t", index=False, float_format="%.3f")
    print(f[FEATS + SINGLE].describe().round(3).to_string())


if __name__ == "__main__":
    main()
