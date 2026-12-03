"""Stage 1 baselines: published interaction predictors run on (guide, target window) pairs.

Each function takes a table of unique pairs (columns pid, guide, target; DNA alphabet) and returns pid -> score
columns. Energies are in kcal/mol (lower = stronger); missing means no interaction reported.
    duplex   RNAduplex (ViennaRNA python): hybridisation only
    up       RNAup -b: hybridisation plus the cost of opening both partners (interaction length <= 25)
    plex     RNAplex: fast hybridisation with an interaction-length limit
    intarna  IntaRNA 3: accessibility of both partners, seed constraint; also the region and accessibility terms
    snoop    RNAsnoop (H/ACA only): pocket-aware duplex; the guide is split at its H box into its two hairpins;
             snoop = best in the window, snoop_site = best with the pseudouridine within SITE nt of the centre
"""
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import DEPS

VIENNA = DEPS / "core" / ".pixi" / "envs" / "default" / "bin"
INTARNA = DEPS / "predict" / ".pixi" / "envs" / "default" / "bin" / "IntaRNA"
ENERGY = re.compile(r"\(\s*(-?\d+\.\d+)")


def rna(s):
    return s.replace("T", "U")


def _duplex(pair):
    import RNA
    return RNA.duplexfold(rna(pair[0]), rna(pair[1])).energy


def duplex(p, workers=32):
    with ProcessPoolExecutor(workers) as ex:
        e = list(ex.map(_duplex, zip(p.guide, p.target), chunksize=64))
    return pd.DataFrame({"pid": p.pid.to_numpy(), "duplex": e})


def _up(job):
    """One guide against many targets: RNAup compares every later input with the first sequence of the first pair."""
    guide, targets = job
    inp = f"{rna(guide)}&{rna(targets[0][1])}\n" + "".join(f"{rna(t)}\n" for _, t in targets[1:])
    with tempfile.TemporaryDirectory() as d:
        out = subprocess.run([str(VIENNA / "RNAup"), "-b", "--no_output_file"], input=inp, capture_output=True,
                             text=True, check=True, cwd=d).stdout.splitlines()
    e = [float(m.group(1)) for line in out if "&" in line and "=" in line and (m := ENERGY.search(line))]
    if len(e) != len(targets):
        raise RuntimeError(f"RNAup returned {len(e)} energies for {len(targets)} targets")
    return dict(zip((pid for pid, _ in targets), e))


def up(p, workers=32):
    jobs = [(g, list(zip(v.pid.astype(str), v.target))) for g, v in p.groupby("guide")]
    best = {}
    with ProcessPoolExecutor(workers) as ex:
        for b in ex.map(_up, jobs):
            best.update(b)
    return pd.DataFrame({"pid": p.pid.to_numpy(), "up": [best.get(str(x), np.nan) for x in p.pid]})


def _plex(job):
    guide, targets = job
    with tempfile.TemporaryDirectory() as d:
        q, t = Path(d) / "q.fa", Path(d) / "t.fa"
        q.write_text(f">q\n{rna(guide)}\n")
        t.write_text("".join(f">{pid}\n{rna(s)}\n" for pid, s in targets))
        out = subprocess.run([str(VIENNA / "RNAplex"), "-q", q, "-t", t], capture_output=True, text=True, check=True, cwd=d).stdout
    best, cur = {}, None
    for line in out.splitlines():
        if line.startswith(">") and line[1:] != "q":
            cur = line[1:]
        elif cur and "&" in line and (m := ENERGY.search(line)):
            best[cur] = min(best.get(cur, 0.0), float(m.group(1)))
    return best


def plex(p, workers=32):
    jobs = [(g, list(zip(v.pid.astype(str), v.target))) for g, v in p.groupby("guide")]
    best = {}
    with ProcessPoolExecutor(workers) as ex:
        for b in ex.map(_plex, jobs):
            best.update(b)
    return pd.DataFrame({"pid": p.pid.to_numpy(), "plex": [best.get(str(x), np.nan) for x in p.pid]})


INTA_COLS = "id1,E,ED1,ED2,Pu1,Pu2,E_hybrid,start1,end1,start2,end2"


def _intarna(job):
    guide, targets = job
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "t.fa"
        t.write_text("".join(f">{pid}\n{rna(s)}\n" for pid, s in targets))
        out = subprocess.run([str(INTARNA), "-q", rna(guide), "-t", str(t), "--outMode", "C", "--outNumber", "1",
                              "--outCsvCols", INTA_COLS, "--threads", "1", "--outSep", "\t"],
                             capture_output=True, text=True, check=True, cwd=d).stdout
    rows = [line.split("\t") for line in out.splitlines()[1:] if line.strip()]
    return rows


def intarna(p, workers=32):
    """IntaRNA convention: sequence 1 is the target, sequence 2 the query (here the guide)."""
    jobs = [(g, list(zip(v.pid.astype(str), v.target))) for g, v in p.groupby("guide")]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_intarna, jobs):
            rows += r
    cols = INTA_COLS.split(",")
    d = pd.DataFrame(rows, columns=cols)
    # IntaRNA numbers the target 1 and the query 2: id1 is our pair id, ED1/Pu1/start1 are on the target window
    d = d.rename(columns={"id1": "pid", "E": "intarna", "ED1": "ed_target", "ED2": "ed_guide", "Pu1": "pu_target",
                          "Pu2": "pu_guide", "E_hybrid": "intarna_hybrid", "start1": "t_start", "end1": "t_end",
                          "start2": "g_start", "end2": "g_end"})
    for c in d.columns[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.drop_duplicates("pid")


def h_box(seq):
    """Start of the H box (ANANNA) nearest the middle of an H/ACA snoRNA, or None."""
    n = len(seq)
    hits = [m.start() for m in re.finditer(r"(?=A.A..A)", seq) if 0.3 * n <= m.start() <= 0.7 * n]
    return min(hits, key=lambda i: abs(i - n / 2)) if hits else None


def hairpins(seq):
    """The two hairpins of an H/ACA guide, each ending with its box (H or ACA), as RNAsnoop expects."""
    h = h_box(seq)
    cut = (h + 6) if h is not None else len(seq) // 2
    return [seq[:cut], seq[cut:]]


SNOOP = re.compile(r"(\d+),(\d+)\s*;\s*(\d+)\s*:\s*(\d+),(\d+)\s+\(\s*(-?\d+\.\d+)")
SITE = 5         # snoop_site: pseudouridine predicted within this many nt of the window centre (the site tested)


def _snoop(job):
    """RNAsnoop with target accessibility from RNAplfold opening energies (-O; RNAsnoop -P reads <name>_openen), as
    its authors recommend. snoop: best energy in the window; snoop_site: best energy with the predicted pseudouridine
    within SITE nt of the centre. 0 = no hit. On 400 curated sites against their swap negatives, every variant tried
    (tolerance 0-100 nt, with and without accessibility) gave AUROC 0.45-0.58."""
    guide, targets = job
    hps = [h for h in hairpins(guide) if len(h) >= 30]
    best = {}
    with tempfile.TemporaryDirectory() as d:
        for k, hp in enumerate(hps):
            (Path(d) / f"q{k}.fa").write_text(f">q\n{rna(hp)}\n")
        for pid, s in targets:
            c = len(s) // 2 + 1
            (Path(d) / "t.fa").write_text(f">t\n{rna(s)}\n")
            subprocess.run([str(VIENNA / "RNAplfold"), "-W", "80", "-L", "40", "-u", "30", "-O"], input=f">t\n{rna(s)}\n",
                           text=True, cwd=d, check=True, capture_output=True)
            a = best.setdefault(pid, [0.0, 0.0])
            for k in range(len(hps)):
                r = subprocess.run([str(VIENNA / "RNAsnoop"), "-s", f"q{k}.fa", "-t", "t.fa", "-P", d + "/", "-e", "30"],
                                   capture_output=True, text=True, cwd=d)
                for m in filter(None, map(SNOOP.search, r.stdout.splitlines())):
                    e = float(m.group(6))
                    a[0] = min(a[0], e)
                    if abs(int(m.group(3)) - c) <= SITE:
                        a[1] = min(a[1], e)
    return best


def snoop(p, workers=32):
    jobs = [(g, list(zip(v.pid.astype(str), v.target))) for g, v in p.groupby("guide")]
    best = {}
    with ProcessPoolExecutor(workers) as ex:
        for b in ex.map(_snoop, jobs):
            best.update(b)
    nan = [np.nan, np.nan]
    return pd.DataFrame({"pid": p.pid.to_numpy(), "snoop": [best.get(str(x), nan)[0] for x in p.pid],
                         "snoop_site": [best.get(str(x), nan)[1] for x in p.pid]})


# ---- feature round 2026-12-02: extra IntaRNA outputs and shuffled backgrounds (own cache files; v3 caches unchanged)

INTA2_COLS = "id1,E,hybridDP,subseq1,subseq2,seedE,E_loops,Eall,P_E"
HYB = ["hyb_bp", "hyb_gu", "hyb_unp_t", "hyb_unp_g", "hyb_loops", "seed_e", "e_loops", "inta_eall", "inta_pe",
       "inta_e2", "inta_n10"]


def hybrid_stats(dp, s1, s2):
    """Base pairs, GU pairs, unpaired nt and loops of an IntaRNA hybrid (dot-bracket of target & query)."""
    a, b = dp.split("&")
    i1 = [k for k, c in enumerate(a) if c == "("]
    i2 = [k for k, c in enumerate(b) if c == ")"][::-1]
    gu = sum({s1[x], s2[y]} == {"G", "U"} for x, y in zip(i1, i2))
    loops = len(re.findall(r"\.+", a.strip("."))) + len(re.findall(r"\.+", b.strip(".")))
    return {"hyb_bp": len(i1), "hyb_gu": gu, "hyb_unp_t": a.strip(".").count("."), "hyb_unp_g": b.strip(".").count("."),
            "hyb_loops": loops}


def _intarna2(job):
    guide, targets = job
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "t.fa"
        t.write_text("".join(f">{pid}\n{rna(s)}\n" for pid, s in targets))
        out = subprocess.run([str(INTARNA), "-q", rna(guide), "-t", str(t), "--outMode", "C", "--outNumber", "3",
                              "--outOverlap", "N", "--outCsvCols", INTA2_COLS, "--threads", "1", "--outSep", "\t"],
                             capture_output=True, text=True, check=True, cwd=d).stdout
    by = {}
    for line in out.splitlines()[1:]:
        f = line.split("\t")
        if len(f) == 9:
            by.setdefault(f[0], []).append(f)
    rows = []
    for pid, _ in targets:
        hits = sorted(by.get(pid, []), key=lambda f: float(f[1]))
        r = {"pid": pid, **{k: 0.0 for k in HYB}, "inta_pe": np.nan}
        if hits:
            f = hits[0]
            r |= hybrid_stats(f[2], f[3], f[4])
            r |= {"seed_e": min(float(x) for x in f[5].split(":")), "e_loops": float(f[6]), "inta_eall": float(f[7]),
                  "inta_pe": float(f[8]), "inta_e2": float(hits[1][1]) if len(hits) > 1 else 0.0,
                  "inta_n10": sum(float(h[1]) <= -10 for h in hits)}
        rows.append(r)
    return rows


def intarna2(p, workers=32):
    """IntaRNA hybrid detail: pairs, GU pairs, loops, seed energy, ensemble energy (Eall) and probability of the best
    interaction (P_E), energy of the second-best non-overlapping site and the number of sites <= -10 kcal/mol."""
    jobs = [(g, list(zip(v.pid.astype(str), v.target))) for g, v in p.groupby("guide")]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_intarna2, jobs):
            rows += r
    d = pd.DataFrame(rows)
    d["pid"] = d.pid.astype(int)
    return d


N_SHUFFLE = 20
ZS = ["z_inta_t", "z_inta_g", "z_lc_t", "z_lc_g"]


def _seed(*parts):
    import hashlib
    return int(hashlib.md5("|".join(parts).encode()).hexdigest()[:12], 16)


def _inta_energy(guide, targets, d):
    """Best IntaRNA energy per target id (0 where none is reported)."""
    t = Path(d) / "s.fa"
    t.write_text("".join(f">{k}\n{rna(s)}\n" for k, s in targets))
    out = subprocess.run([str(INTARNA), "-q", rna(guide), "-t", str(t), "--outMode", "C", "--outNumber", "1",
                          "--outCsvCols", "id1,E", "--threads", "1", "--outSep", "\t"],
                         capture_output=True, text=True, check=True, cwd=d).stdout
    e = {k: 0.0 for k, _ in targets}
    for line in out.splitlines()[1:]:
        f = line.split("\t")
        if len(f) == 2:
            e[f[0]] = min(e[f[0]], float(f[1]))
    return e


def _z(x, bg):
    bg = np.asarray(bg, float)
    return (x - bg.mean()) / max(bg.std(), 1e-6)


def _zscore(job):
    import random
    from ..qc.shuffle import dinuc_shuffle
    from .pairing import longest
    guide, targets = job
    tsh = {pid: [dinuc_shuffle(s, random.Random(_seed(s, "t", str(k)))) for k in range(N_SHUFFLE)] for pid, s in targets}
    gsh = [dinuc_shuffle(guide, random.Random(_seed(guide, "g", str(k)))) for k in range(N_SHUFFLE)]
    with tempfile.TemporaryDirectory() as d:
        real = _inta_energy(guide, targets, d)
        et = _inta_energy(guide, [(f"{pid}_{k}", s) for pid, v in tsh.items() for k, s in enumerate(v)], d)
        eg = [_inta_energy(g, targets, d) for g in gsh]
    rows = []
    for pid, s in targets:
        lc = longest(guide, s, gu=False)
        rows.append({"pid": pid,
                     "z_inta_t": _z(real[pid], [et[f"{pid}_{k}"] for k in range(N_SHUFFLE)]),
                     "z_inta_g": _z(real[pid], [e[pid] for e in eg]),
                     "z_lc_t": _z(lc, [longest(guide, x, gu=False) for x in tsh[pid]]),
                     "z_lc_g": _z(lc, [longest(x, s, gu=False) for x in gsh])})
    return rows


def zscore(p, workers=32):
    """z-scores of the IntaRNA energy and of the longest Watson-Crick complement (whole window) against 20
    dinucleotide shuffles of the target and, separately, 20 of the guide. Shuffles are seeded by the sequence, so a
    pair gets the same background in any batch. Energy z-scores are negative for strong pairs."""
    jobs = [(g, list(zip(v.pid.astype(str), v.target))) for g, v in p.groupby("guide")]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_zscore, jobs):
            rows += r
    d = pd.DataFrame(rows)
    d["pid"] = d.pid.astype(int)
    return d
