import random

import numpy as np
import pytest

from pickpocket.bench import pairing as G, tools as T
from pickpocket.qc.duplex import longest as wc_longest

COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s):
    return s.translate(COMP)[::-1]


def rand(n, rng, alphabet="ACGT"):
    return "".join(rng.choice(alphabet) for _ in range(n))


def paired(a, b, gu=True):
    return {a, b} in ({"A", "T"}, {"G", "C"}) or (gu and {a, b} == {"G", "T"})


def brute_mm1(g, t):
    """Most paired nt on one antiparallel diagonal with at most one interior mismatch, by enumeration."""
    best = 0
    for k in range(len(g) + len(t)):
        cells = [paired(g[i], t[k - i]) for i in range(len(g)) if 0 <= k - i < len(t)]
        for s in range(len(cells)):
            mm = 0
            for e in range(s, len(cells)):
                mm += not cells[e]
                if mm > 1:
                    break
                if cells[s] and cells[e]:
                    best = max(best, sum(cells[s:e + 1]))
    return best


def test_run_finders_match_brute_force():
    rng = random.Random(1)
    for _ in range(40):
        g, t = rand(rng.randint(5, 25), rng), rand(rng.randint(5, 40), rng)
        assert G.longest(g, t, gu=False) == wc_longest((g, t))
        assert G.longest_mm1(g, t) == brute_mm1(g, t)


def test_window_lc_equals_longest_on_the_substring():
    rng = random.Random(2)
    g, t = rand(40, rng), rand(300, rng)
    rmax = G.run_max(g, t)
    for s, e in ((0, 100), (37, 137), (250, 300), (120, 125)):
        assert G.window_lc(rmax, s, e) == G.longest(g, t[s:e], gu=False)


def test_planted_site_is_the_best_bin():
    rng = random.Random(3)
    g = rand(60, rng)
    t = list(rand(2000, rng))
    t[1210:1230] = revcomp(g[20:40])
    t = "".join(t)
    bins = G.bin_lcs(G.run_max(g, t))
    assert bins.argmax() == 1220 // 50 and bins.max() == 20


def test_cd_rule_finds_the_planted_methylation_site():
    rng = random.Random(4)
    g = rand(70, rng, "CGT")
    g = "TGATGA" + g[6:60] + "CTGA" + g[64:]                 # box C at the start, box D at 60 (last 12 nt)
    box = 60
    ase = g[box - 12:box]                                    # guide nt box-12 .. box-1; the +5 nt is box-5
    t = list(rand(200, rng))
    off = 100                                                # the target nt that pairs with guide box-5
    # pair (box-5, off): guide i pairs target off + (box-5) - i, so the ASE pairs target off-4 .. off+7
    for i in range(box - 12, box):
        t[off + (box - 5) - i] = ase[i - (box - 12)].translate(COMP)
    t = "".join(t)
    f = G.cd_rule(g, t, off)
    assert f["_cd_pos"] == off and f["cd_plus5_D"] >= 12 and f["cd_plus5_core"] >= 12 and f["cd_mm10"] == 0
    shifted = G.cd_rule(g, t, off + 60)                      # the site is outside off +- 25: not "at the site"
    assert shifted["cd_plus5_core"] < 12


def test_pocket_scanner_finds_the_planted_pseudouridine():
    rng = random.Random(5)
    g = list(rand(130, rng, "CGT"))                          # no A: only the planted boxes match
    g[60:66] = "AGAGAA"                                      # box H
    g[124:127] = "ACA"
    g = "".join(g)
    h = T.h_box(g)
    assert h == 60
    q, r = h - 14, h - 14 - 20                               # 3' pocket strand starts at q, 5' strand ends at r
    t = list(rand(200, rng))
    j = 103                                                  # the planted pseudouridine
    for k in range(8):
        t[j - 1 - k] = g[q + k].translate(COMP)              # arm X: (q+k, j-1-k)
        t[j + 2 + k] = g[r - k].translate(COMP)              # arm Y: (r-k, j+2+k)
    t[j] = "T"
    t = "".join(t)
    f = G.haca_pocket(g, t, 100, h)
    assert f["_pocket_pos"] == j and f["pocket_core"] >= 16 and f["pocket_minarm_core"] >= 8
    assert G.haca_pocket(g, t, 160, h)["pocket_core"] < 16   # site 57 nt away: not at the site


def test_hybrid_stats_parse():
    # target ACGU..A pairs query U.CGU: pairs A-U, C-G, G-C, U-G(GU)
    s = T.hybrid_stats("((((&))))", "ACGU", "GCGU")
    assert s["hyb_bp"] == 4 and s["hyb_gu"] == 1 and s["hyb_loops"] == 0
    s = T.hybrid_stats("((.((&))))", "ACAGU", "GCGU")
    assert s["hyb_unp_t"] == 1 and s["hyb_loops"] == 1


@pytest.mark.skipif(not T.INTARNA.exists(), reason="IntaRNA not installed")
def test_zscores_are_reproducible(monkeypatch):
    import pandas as pd
    monkeypatch.setattr(T, "N_SHUFFLE", 3)
    rng = random.Random(6)
    g = rand(60, rng)
    p = pd.DataFrame({"pid": [0, 1], "guide": [g, g], "target": [rand(200, rng), revcomp(g[10:40]).join(["A" * 80, "C" * 90])]})
    a, b = T.zscore(p, 1), T.zscore(p, 1)
    assert np.allclose(a[T.ZS].to_numpy(), b[T.ZS].to_numpy())
    assert a.z_lc_t[1] > a.z_lc_t[0]                         # a planted 30-nt complement stands out


def test_column_map_through_a_gapped_alignment():
    from pickpocket.bench.conservation import column_map
    #        human  A C - G T T -
    #        other  A - C G A T G
    assert column_map("AC-GTT-", "A-CGATG") == ["A", None, "G", "A", "T"]


def test_conserved_duplex_is_kept_and_a_broken_one_is_not():
    from pickpocket.bench.conservation import PANEL, best_duplex, pair_features
    g = "ACGTACGTACGTTT"
    core = "GG" + revcomp(g[2:12]) + "GG"
    same = {sp: list(g) for sp in PANEL[:2]}
    keep = pair_features((0, g, core, same, {sp: list(core) for sp in PANEL[:2]}))
    assert keep["cons_n"] == 2 and keep["cons_pairkeep"] == 1 and keep["cons_cov"] == 0
    broken = list(core)
    for i, j in best_duplex(g, core):
        broken[j] = g[i]                                           # identical nucleotides never pair
    lose = pair_features((0, g, core, same, {sp: broken for sp in PANEL[:2]}))
    assert lose["cons_pairkeep"] == 0 and lose["cons_keep80"] == 0


def test_fast_metrics_equal_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    from pickpocket.bench.protocol import fast_aps, fast_auroc
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = rng.integers(5, 300)
        y = rng.integers(0, 2, n)
        if y.min() == y.max():
            continue
        s = np.round(rng.random(n), rng.integers(1, 4))          # rounding makes ties
        assert np.isclose(fast_aps(y, s), average_precision_score(y, s))
        assert np.isclose(fast_auroc(y, s), roc_auc_score(y, s))
