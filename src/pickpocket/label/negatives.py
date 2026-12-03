"""Negatives (plan 2.4, with the user's rule of 2026-12-02).

Rule: a negative matched to curated positives may come from any evidence-free pair (`free`), because curated sites
exist whether or not an assay could see them. A negative matched to data-derived positives (Silver, Bronze, C/D mRNA)
must be `certified`: testable and silent, because those positives exist only where an assay had power. No negative lies
within HALO bins of a curated site of its own family (`near`).

pool    family x bin with no weak or strong response in any study, none within 2 bins for that family, and a `none`
        response (enough power) in at least one study other than chimeric eCLIP, which may not certify negatives.
        These negatives are `certified`.
free    every family x bin of stable RNA with no weak or strong response within 2 bins and no curated site of the
        family within 2 bins, whatever the power. Needed because curated positives exist where no assay has power:
        drawing negatives only where there is power would leave weakly expressed families and sites with positives
        only, and abundance would predict the label (seen in the first Phase 3 run: AUROC 0.72).
swap    degree-preserving: each round permutes the target sites of the positives among their guides, so every family
        and every site keeps exactly its number of positives as negatives. Same site, other snoRNA; same snoRNA,
        other site. Neither identity nor abundance of either side can predict the label.
window  same family, another bin of the same target RNA, window GC within `gc_tol` of the positive's. This set
        asks whether the model can find the site, so the target side is not balanced; the shortcut test decides
        whether it may be used.
"""
import numpy as np
import pandas as pd

from .evidence import STUDIES

HALO = 2


def near(keys, halo=HALO):
    """(cls, fam, ref, bin) keys widened by halo bins on each side."""
    return {(c, f, r, b + d) for c, f, r, b in keys for d in range(-halo, halo + 1)}


def pool(ev):
    """Items that may serve as negatives: (cls, fam, ref, bin) set."""
    others = [s for s in STUDIES if s != "eCLIP"]
    seen = (ev[STUDIES] > 0).any(axis=1)
    hot = ev[seen]
    near = set()
    for r in hot.itertuples():
        for b in range(r.bin - HALO, r.bin + HALO + 1):
            near.add((r.cls, r.fam, r.ref, b))
    ok = ~seen & (ev[others] == 0).any(axis=1) & (ev.biotype != "chrM")
    v = ev[ok]
    return {k for k in zip(v.cls, v.fam, v.ref, v.bin) if k not in near}


def evidence_free(ev, fams, ref_len, curated=()):
    """(cls, fam, ref, bin) for the given families (cls -> families) on stable references (ref -> number of bins)
    with no weak or strong response, in any study, and no curated site of the family within HALO bins."""
    hot = ev[(ev[STUDIES] > 0).any(axis=1)]
    near = set()
    for c, f, r, b in list(zip(hot.cls, hot.fam, hot.ref, hot.bin)) + list(curated):
        for d in range(-HALO, HALO + 1):
            near.add((c, f, r, b + d))
    return {(c, f, r, b) for c, fs in fams.items() for f in fs for r, n in ref_len.items() for b in range(n)
            if (c, f, r, b) not in near}


def swap(pos, eligible, rounds, group_of, seed=0, tries=200, exclude=()):
    """pos: positives with cls, fam, ref, bin (one row each). eligible: set of (cls, fam, ref, bin).
    exclude: further (fam, ref, bin) never to return (e.g. positives drawn in another call).

    Returns negatives (cls, fam, ref, bin, src) where src indexes the positive whose site was borrowed.
    Pairs whose guide group equals that of the site's own guide are refused (paralogs).
    """
    rng = np.random.default_rng(seed)
    out = []
    for cls, p in pos.groupby("cls"):
        idx = p.index.to_numpy()
        fam, ref, b = p.fam.to_numpy(), p.ref.to_numpy(), p.bin.to_numpy()
        grp = np.array([group_of.get(f, f) for f in fam])
        taken = set(zip(fam, ref, b)) | set(exclude)
        n = len(p)
        for _ in range(rounds):
            perm = rng.permutation(n)

            def pair(i):
                return fam[i], ref[perm[i]], b[perm[i]]

            def valid(i, j):
                return grp[i] != grp[j] and (cls, fam[i], ref[j], b[j]) in eligible and (fam[i], ref[j], b[j]) not in taken
            for _ in range(tries):
                seen, bad = {}, []
                for i in range(n):
                    if not valid(i, perm[i]) or pair(i) in seen:
                        bad.append(i)
                    else:
                        seen[pair(i)] = i
                if not bad:
                    break
                for i in bad:
                    # swap sites with a random partner if both new pairs are valid and new
                    for t in rng.integers(0, n, 20):
                        if t == i:
                            continue
                        new_i, new_t = (fam[i], ref[perm[t]], b[perm[t]]), (fam[t], ref[perm[i]], b[perm[i]])
                        if (valid(i, perm[t]) and valid(t, perm[i]) and new_i != new_t
                                and seen.get(new_i, t) == t and seen.get(new_t, t) == t):
                            if seen.get(pair(t)) == t:
                                del seen[pair(t)]
                            perm[i], perm[t] = perm[t], perm[i]
                            seen[pair(i)], seen[pair(t)] = i, t
                            break
            done = set()
            for i in range(n):
                k = pair(i)
                if valid(i, perm[i]) and k not in done:
                    done.add(k)
                    out.append((cls, fam[i], ref[perm[i]], b[perm[i]], idx[perm[i]]))
            taken |= done
    return pd.DataFrame(out, columns=["cls", "fam", "ref", "bin", "src"])


def gc(s):
    return (s.count("G") + s.count("C")) / max(len(s), 1)


def window(pos, eligible, seqs, n, half, gc_tol=0.05, seed=0, min_gap=3, used=None):
    """n negatives per positive: same family and target RNA, at least `min_gap` bins away, GC-matched windows.
    used: (fam, ref, bin) already taken, shared between calls and updated in place."""
    rng = np.random.default_rng(seed)
    by = {}
    for c, f, r, b in sorted(eligible):          # sorted: set order changes with Python's hash seed
        by.setdefault((c, f, r), []).append(b)
    gcache = {}

    def wgc(r, b):
        if (r, b) not in gcache:
            s = seqs[r]
            c = b * 50 + 25
            gcache[(r, b)] = gc(s[max(c - half, 0):c + half])
        return gcache[(r, b)]
    out = []
    used = set() if used is None else used
    for i, p in pos.iterrows():
        cand = [b for b in by.get((p.cls, p.fam, p.ref), []) if abs(b - p.bin) >= min_gap and (p.fam, p.ref, b) not in used]
        if not cand:
            continue
        g0 = gc(p.target_seq)
        for tol in (gc_tol, 2 * gc_tol):
            close = [b for b in cand if abs(wgc(p.ref, b) - g0) <= tol]
            if len(close) >= n:
                break
        pick = rng.choice(close, min(n, len(close)), replace=False) if close else []
        for b in pick:
            used.add((p.fam, p.ref, int(b)))
            out.append((p.cls, p.fam, p.ref, int(b), i))
    return pd.DataFrame(out, columns=["cls", "fam", "ref", "bin", "src"])
