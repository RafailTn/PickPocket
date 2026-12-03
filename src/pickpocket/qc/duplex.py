"""QC 2: are guide and target complementary beyond matched controls?

swap:    the target against K other guides of the same stratum and library, different family,
         length within 8 nt.
shuffle: the guide against K dinucleotide-shuffled copies of the target arm.

The statistic is the share of sites whose real pairing is stronger than all K alternatives.
A second statistic, the longest
uninterrupted complement, is more sensitive to a short antisense element; it is reported as the
probability that the real pair is longer (0.5 = chance). Chance for the first is 1/(K+1) for any length or composition, so no energy cutoff is needed: random
80 x 40 nt pairs already reach about -20 kcal/mol. Intervals resample guides.
"""
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .calls import family
from .shuffle import dinuc_shuffle


def _fold(pair):
    import RNA
    return RNA.duplexfold(pair[0], pair[1]).energy


COMP = str.maketrans("ACGTN", "TGCAX")


def longest(pair):
    """Longest uninterrupted Watson-Crick complement between guide and target (DNA alphabet)."""
    g, t = pair[0], pair[1].translate(COMP)[::-1]
    best, prev = 0, [0] * (len(t) + 1)
    for a in g:
        cur = [0] * (len(t) + 1)
        for j, b in enumerate(t, 1):
            if a == b:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def lengths(pairs, workers=32):
    if len(pairs) < 2000:
        return np.array([longest(p) for p in pairs])
    with ProcessPoolExecutor(workers) as ex:
        return np.array(list(ex.map(longest, pairs, chunksize=256)))


def energies(pairs, workers=32):
    if len(pairs) < 2000:
        return np.array([_fold(p) for p in pairs])
    with ProcessPoolExecutor(workers) as ex:
        return np.array(list(ex.map(_fold, pairs, chunksize=256)))


def sites(calls, bin_nt=100, min_arm=25):
    """Distinct guide x target-bin sites with read and library support."""
    c = calls[(calls.n_guides == 1) & (calls.target_arm.str.len() >= min_arm)]
    c = c.assign(bin=c.start // bin_nt)
    k = c.groupby(["cls", "biotype", "guide", "ref", "bin"], sort=True)
    return k.agg(reads=("guide", "size"), libs=("library", "nunique"), library=("library", "first"),
                 target=("target_arm", "first"), start=("start", "min"), end=("end", "max")).reset_index()


def compare(s, seqs, k=10, max_sites=1500, seed=0, n_boot=1000, pool=None, per_site=False):
    """Rank test for one stratum of sites. Returns a dict, or None if too small.

    With `per_site`, the dict also holds the guide and the longest-complement score against swaps of every site.

    `pool` maps library -> guides to swap in; by default the guides seen in the stratum.
    """
    rng = random.Random(seed)
    s = s[s.guide.isin(list(seqs))]
    if len(s) > max_sites:
        s = s.sample(max_sites, random_state=seed)
    # unique guides, so an abundant guide is not its own null many times over
    if pool is None:
        pool = {lib: sorted(set(x)) for lib, x in s.groupby("library").guide}
    g, t, swaps = [], [], []
    for r in s.itertuples():
        ln, fam = len(seqs[r.guide]), family(r.guide)
        cand = [h for h in pool[r.library] if family(h) != fam and abs(len(seqs[h]) - ln) <= 8]
        if len(cand) >= k:
            g.append(r.guide)
            t.append(r.target)
            swaps.append(rng.sample(cand, k))
    n = len(g)
    if n < 25:
        return None
    pairs = [(seqs[a], b) for a, b in zip(g, t)]
    pairs += [(seqs[h], b) for hs, b in zip(swaps, t) for h in hs]
    pairs += [(seqs[a], dinuc_shuffle(b, rng)) for a, b in zip(g, t) for _ in range(k)]
    e = energies(pairs)
    lc = lengths(pairs)
    l_obs, l_null = lc[:n], {"swap": lc[n:n + n * k].reshape(n, k), "shuffle": lc[n + n * k:].reshape(n, k)}
    obs, sw, sh = e[:n], e[n:n + n * k].reshape(n, k), e[n + n * k:].reshape(n, k)
    codes, u = pd.factorize(pd.Series(g))
    by = [np.flatnonzero(codes == i) for i in range(len(u))]
    npr = np.random.default_rng(seed)
    draws = [np.concatenate([by[i] for i in npr.integers(0, len(u), len(u))]) for _ in range(n_boot)]
    out = {"sites": n, "guides": len(u), "chance": 1 / (k + 1), "median_obs": np.median(obs),
           "median_swap": np.median(sw), "median_shuffle": np.median(sh)}
    for name, null in (("swap", sw), ("shuffle", sh)):
        # ties share the win, which keeps chance at exactly 1/(k+1)
        best = null.min(1)
        win = np.where(obs < best, 1.0, np.where(obs == best, 1 / (1 + (null == best[:, None]).sum(1)), 0.0))
        lo, hi = np.percentile([win[d].mean() for d in draws], [2.5, 97.5])
        out |= {f"beats_{name}": win.mean(), f"{name}_lo": lo, f"{name}_hi": hi}
        # longest complement: probability that the real pair is longer (0.5 = chance, ties half)
        z = l_null[name]
        au = ((l_obs[:, None] > z) + 0.5 * (l_obs[:, None] == z)).mean(1)
        lo, hi = np.percentile([au[d].mean() for d in draws], [2.5, 97.5])
        out |= {f"lc_{name}": au.mean(), f"lc_{name}_lo": lo, f"lc_{name}_hi": hi}
        if per_site and name == "swap":
            out["per_site"] = pd.DataFrame({"guide": g, "score": au})
    return out
