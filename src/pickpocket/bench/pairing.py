"""Pairing helpers for the Stage 2 extension features (feature round of 2026-12-02, wave 1). numpy only.

Conventions. Guide g and target t are DNA strings, 5'->3'. Pairing is antiparallel: guide position i pairs with target
position j, and a duplex continues to (i+1, j-1). `off` is the index of the site in the target window: the curated
modified nucleotide for Gold, the bin midpoint for everything else. Nothing here reads the nucleotide at `off`, and
every "at the site" test allows at least +-25 nt (SITE), so Gold's exact centring cannot leak into a feature.
"""
import re

import numpy as np

CORE = 50                        # core: off +- 50 nt, as the base feature lc_core
SITE = 25                        # "at the site": the predicted modified nucleotide within off +- 25 nt
_LUT = np.full(256, 4, np.int8)
for _k, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _k
PAIR = np.zeros((5, 5), np.int8)                     # PAIR[guide nt, target nt]: 2 Watson-Crick, 1 GU, 0 none
for _a, _b in ("AT", "TA", "GC", "CG"):
    PAIR[_LUT[ord(_a)], _LUT[ord(_b)]] = 2
for _a, _b in ("GT", "TG"):
    PAIR[_LUT[ord(_a)], _LUT[ord(_b)]] = 1


def enc(s):
    return _LUT[np.frombuffer(s.encode(), np.uint8)]


def pmat(g, t, gu=True):
    """Boolean pairing matrix, guide x target."""
    return PAIR[enc(g)[:, None], enc(t)[None, :]] >= (1 if gu else 2)


def down(P):
    """D[i, j]: length of the paired run (i, j), (i-1, j+1), (i-2, j+2), ... Its target span is j .. j+D-1."""
    D = np.zeros(P.shape, np.int32)
    if not P.size:
        return D
    D[0] = P[0]
    for i in range(1, P.shape[0]):
        D[i, :-1] = P[i, :-1] * (D[i - 1, 1:] + 1)
        D[i, -1] = P[i, -1]
    return D


def up(P):
    """U[i, j]: length of the paired run (i, j), (i+1, j-1), (i+2, j-2), ..."""
    U = np.zeros(P.shape, np.int32)
    if not P.size:
        return U
    U[-1] = P[-1]
    for i in range(P.shape[0] - 2, -1, -1):
        U[i, 1:] = P[i, 1:] * (U[i + 1, :-1] + 1)
        U[i, 0] = P[i, 0]
    return U


def core(t, off, half=CORE):
    return t[max(off - half, 0):off + half]


def masked_core(t, off, half=CORE):
    s, e = max(off - half, 0), off + half
    return t[:s] + "N" * (min(e, len(t)) - s) + t[e:]


def longest(g, t, gu=True):
    """Longest uninterrupted complement (with gu=False this equals qc.duplex.longest)."""
    if not g or not t:
        return 0
    return int(down(pmat(g, t, gu)).max())


def longest_mm1(g, t, gu=True):
    """Most paired nucleotides in one antiparallel stretch with at most one interior mismatch."""
    if not g or not t:
        return 0
    P = pmat(g, t, gu)
    D, U = down(P), up(P)
    best = int(D.max())
    # mismatch at (i, j): run below ends at (i-1, j+1) (counted by D), run above starts at (i+1, j-1) (counted by U)
    a = D[:-2, 2:]                      # D at (i-1, j+1) for i = 1..n-2, j = 1..m-2
    b = U[2:, :-2]                      # U at (i+1, j-1)
    mm = ~P[1:-1, 1:-1]
    if a.size:
        s = np.where(mm & (a > 0) & (b > 0), a + b, 0)
        best = max(best, int(s.max()))
    return best


def n_runs(g, t, k=8, gu=True):
    """Number of maximal paired runs of at least k nt."""
    if not g or not t:
        return 0
    P = pmat(g, t, gu)
    D = down(P)
    nxt = np.zeros(P.shape, bool)                     # does the run continue to (i+1, j-1)?
    nxt[:-1, 1:] = P[1:, :-1]
    return int(((D >= k) & ~nxt).sum())


def pairmap(g, t, off):
    c = core(t, off)
    return {"lc_gu_core": longest(g, c), "lc_mm1_core": longest_mm1(g, c), "n_runs8_core": n_runs(g, c),
            "lc_flank": longest(g, masked_core(t, off))}


# --- box C/D: the modified nucleotide pairs with the guide nucleotide 5 nt upstream of box D or D' -----------------

def motif_mm(seq, motif, lo, hi):
    """(fewest mismatches, start) of `motif` (R = A/G) starting in [lo, hi)."""
    best, at = len(motif), None
    for i in range(max(lo, 0), min(hi, len(seq) - len(motif) + 1)):
        mm = sum(not (m == s or (m == "R" and s in "AG")) for m, s in zip(motif, seq[i:i + len(motif)]))
        if mm < best:
            best, at = mm, i
    return best, at


def cd_boxes(g):
    """Box starts and match quality of a C/D guide. D: CTGA in the last 12 nt (exact, else best with 1 mismatch);
    D': best CTGA in 30-75% of the length (as features.boxes); C: RTGATGA in the first 25 nt; C': TGATGA in 30-85%."""
    n = len(g)
    d_mm, d = motif_mm(g, "CTGA", n - 12, n)
    dp_mm, dp = motif_mm(g, "CTGA", int(0.3 * n), int(0.75 * n))
    c_mm, _ = motif_mm(g, "RTGATGA", 0, 25)
    cp_mm, _ = motif_mm(g, "TGATGA", int(0.3 * n), int(0.85 * n))
    return {"D": (d if d_mm <= 1 else None), "Dp": (dp if dp_mm <= 1 else None),
            "box_d_mm": d_mm, "box_dp_mm": dp_mm, "box_c_mm": c_mm, "box_cp_mm": cp_mm}


def plus5(g, t, box, ase=21):
    """For every target position j: length of the duplex that contains the pair (box-5, j) and stays inside the
    antisense element (the `ase` nt upstream of the box); 0 where that pair is not formed."""
    p = box - 5
    lo = max(box - ase, 0)
    if p < lo:
        return np.zeros(len(t), int)
    P = pmat(g, t)
    D, U = down(P), up(P)
    dn = np.minimum(D[p], p - lo + 1)                  # toward the 5' end of the guide
    upr = np.minimum(U[p], box - p)                    # toward the box
    return np.where(P[p], dn + upr - 1, 0)


def mm_upstream(g, t, box, j, span=10):
    """Unpaired positions among the `span` guide nt upstream of the box, on the diagonal through (box-5, j)."""
    P = pmat(g, t)
    k = (box - 5) + j
    n = 0
    for i in range(max(box - span, 0), box):
        jj = k - i
        n += not (0 <= jj < len(t) and P[i, jj])
    return n


def cd_rule(g, t, off):
    b = cd_boxes(g)
    out = {k: b[k] for k in ("box_d_mm", "box_dp_mm", "box_c_mm", "box_cp_mm")}
    lo, hi = max(off - SITE, 0), min(off + SITE + 1, len(t))
    best_core, best_win, at, pos = 0, 0, None, None
    for name in ("D", "Dp"):
        box = b[name]
        if box is None:
            out[f"cd_plus5_{name}"] = 0
            continue
        r = plus5(g, t, box)
        c = int(r[lo:hi].max()) if hi > lo else 0
        out[f"cd_plus5_{name}"] = c
        if c > best_core:
            best_core, at = c, (box, lo + int(r[lo:hi].argmax()))
        if r.max() > best_win:
            best_win, pos = int(r.max()), int(r.argmax())
    out["cd_plus5_core"], out["cd_plus5_window"] = best_core, best_win
    out["cd_mm10"] = mm_upstream(g, t, *at) if at else 10
    out["_cd_pos"] = pos                                # predicted modified nucleotide (whole window): diagnostics
    return out


# --- box H/ACA: the pseudouridylation pocket ----------------------------------------------------------------------

def aca_box(g):
    """Start of the ACA box: the last ACA within the final 8 nt, else 3 nt from the end."""
    hits = [m.start() for m in re.finditer("(?=ACA)", g) if m.start() >= len(g) - 8]
    return hits[-1] if hits else len(g) - 3


def pocket_scores(g, t, box, lo_guide, dist=(12, 16), gap=(8, 50), cap=10):
    """Bipartite pocket match for one hairpin whose box starts at `box`. For every target position j (a U), the
    target 5' of j pairs with the pocket's 3' strand, starting at guide q (box - q in `dist`) and running toward the
    box; the target 3' of j+1 pairs with the 5' strand, ending at guide r (q - r in `gap`) and running 5'-ward. j and
    j+1 stay unpaired. Returns (x, y) per j: the two arm lengths (each capped at `cap`)."""
    m = len(t)
    x, y = np.zeros(m, int), np.zeros(m, int)
    qs = [q for q in range(box - dist[1], box - dist[0] + 1) if lo_guide <= q < box]
    if not qs or m < 4:
        return x, y
    P = pmat(g, t)
    D, U = down(P), up(P)
    # arm X: pairs (q, j-1), (q+1, j-2), ... = U[q, j-1], capped so it stays upstream of the box
    for q in qs:
        ax = np.minimum(U[q, :m - 1], box - q)
        x[1:] = np.maximum(x[1:], ax)
    # arm Y: pairs (r, j+2), (r-1, j+3), ... = D[r, j+2]
    rs = range(max(min(qs) - gap[1], lo_guide), max(qs) - gap[0] + 1)
    for r in rs:
        if r < 0:
            continue
        y[:m - 2] = np.maximum(y[:m - 2], D[r, 2:])
    tu = enc(t) == 3
    return np.minimum(x, cap) * tu, np.minimum(y, cap) * tu


def haca_pocket(g, t, off, h_box):
    """Best pocket match of both hairpins: total arm length (each arm >= 3), shorter arm, hits with total >= 8;
    at the site (off +- SITE) and anywhere in the window."""
    m = len(t)
    tot = np.zeros(m, int)
    mn = np.zeros(m, int)
    boxes = [(h_box, 0)] if h_box is not None else []
    boxes.append((aca_box(g), (h_box + 6) if h_box is not None else len(g) // 2))
    for box, lo_g in boxes:
        x, y = pocket_scores(g, t, box, lo_g)
        s = np.where((x >= 3) & (y >= 3), x + y, 0)
        better = s > tot
        tot = np.where(better, s, tot)
        mn = np.where(better, np.minimum(x, y), mn)
    lo, hi = max(off - SITE, 0), min(off + SITE + 1, m)
    c = tot[lo:hi]
    k = lo + int(c.argmax()) if len(c) else None
    return {"pocket_core": int(c.max()) if len(c) else 0, "pocket_minarm_core": int(mn[k]) if k is not None else 0,
            "pocket_hits_core": int((c >= 8).sum()), "pocket_window": int(tot.max()) if m else 0,
            "_pocket_pos": int(tot.argmax()) if tot.max() > 0 else None}


# --- specificity: runs scanned along a long sequence --------------------------------------------------------------

def run_max(g, t):
    """For each target position j: the longest Watson-Crick run whose lowest target position is j."""
    if not g or not t:
        return np.zeros(len(t), int)
    return down(pmat(g, t, gu=False)).max(axis=0)


def window_lc(rmax, s, e):
    """Longest Watson-Crick run inside target [s, e), from run_max (runs that cross e are truncated)."""
    s, e = max(s, 0), min(e, len(rmax))
    if e <= s:
        return 0
    return int(np.minimum(rmax[s:e], e - np.arange(s, e)).max())


def bin_lcs(rmax, bin_nt=50, half=CORE):
    """Longest run in the core (midpoint +- half) of every bin of a sequence."""
    mids = np.arange(bin_nt // 2, len(rmax), bin_nt)
    return np.array([window_lc(rmax, c - half, c + half) for c in mids])
