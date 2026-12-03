import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from pickpocket.label import ds, evidence as E, negatives as N, splits as P


def simulate(n=6000, pi=0.05, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.random(n) < pi
    # P(response | truth) for 4 studies: rows truth 0/1, columns none/weak/strong
    th = np.array([[[.97, .025, .005], [.3, .2, .5]], [[.9, .08, .02], [.5, .2, .3]],
                   [[.95, .04, .01], [.4, .3, .3]], [[.85, .1, .05], [.2, .2, .6]]])
    R = np.stack([[rng.choice(3, p=th[k, int(t)]) for t in z] for k in range(4)], 1)
    R[rng.random(R.shape) < .2] = -1
    return z, R, th


def test_dawid_skene_recovers_rates_and_truth():
    z, R, th = simulate()
    anchors = z & (np.random.default_rng(1).random(len(z)) < .3)
    q, pi, theta = ds.fit(R, anchors)
    assert abs(pi[0] - z[~anchors].mean()) < .01
    assert np.abs(theta[:, 1, 2] - th[:, 1, 2]).max() < .08
    assert np.abs(theta[:, 0, 2] - th[:, 0, 2]).max() < .01
    free = ~anchors
    # posterior ranks true items above false ones and is roughly calibrated
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(z[free], q[free]) > .9
    hi = free & (q > .9)
    assert z[hi].mean() > .8


def test_fixed_parameters_only_score():
    z, R, _ = simulate(n=500)
    q, pi, theta = ds.fit(R, np.zeros(len(z), bool))
    q2, _, _ = ds.fit(R, np.zeros(len(z), bool), theta=theta, pi=pi)
    assert np.allclose(q, q2, atol=1e-5)


def test_need_is_the_smallest_strong_count():
    for alpha in (0.0, 0.3):
        for m in (0.2, 1.0, 7.5):
            p_crit = 1e-4
            k = int(E._need(np.array([m]), alpha, p_crit)[0])
            assert k >= E.LEAST
            assert E._sf(k, m, alpha) <= p_crit
            if k > E.LEAST:
                assert E._sf(k - 1, m, alpha) > p_crit


def test_swap_keeps_every_family_and_site_count():
    rng = np.random.default_rng(0)
    fams = [f"F{i}" for i in range(30)]
    rows = []
    for f in fams:
        for b in rng.choice(200, rng.integers(1, 5), replace=False):
            rows.append(("C/D", f, "R", int(b)))
    pos = pd.DataFrame(rows, columns=["cls", "fam", "ref", "bin"])
    taken = set(zip(pos.fam, pos.ref, pos.bin))
    elig = {("C/D", f, "R", b) for f in fams for b in range(200) if (f, "R", b) not in taken}
    group = {"F0": "G", "F1": "G"}               # F0 and F1 are paralogs: never swapped onto each other
    neg = N.swap(pos, elig, 3, group, seed=1)
    assert not set(zip(neg.fam, neg.ref, neg.bin)) & taken
    assert not neg.duplicated(["fam", "ref", "bin"]).any()
    assert (neg.groupby("fam").size().reindex(fams, fill_value=0) == 3 * pos.groupby("fam").size().reindex(fams)).all()
    site = pos.assign(k=pos.ref + ":" + pos.bin.astype(str)).groupby("k").size()
    nsite = neg.assign(k=neg.ref + ":" + neg.bin.astype(str)).groupby("k").size().reindex(site.index, fill_value=0)
    assert (nsite == 3 * site).all()
    src_fam = pos.loc[neg.src, "fam"].to_numpy()
    assert not any({a, b} == {"F0", "F1"} for a, b in zip(neg.fam, src_fam))


def test_pool_needs_power_outside_eclip_and_keeps_away_from_signal():
    ev = pd.DataFrame({"cls": "C/D", "biotype": "rRNA", "fam": "F", "ref": "R", "bin": [10, 11, 12, 20, 30],
                       "GSE114825": [2, 0, 0, 0, -1], "PARIS2": [-1, -1, 0, -1, -1], "eCLIP": [-1, -1, -1, -1, 0],
                       "snoKARR": [-1, -1, -1, 0, -1]})
    p = N.pool(ev)
    assert ("C/D", "F", "R", 20) in p                 # testable and silent
    assert ("C/D", "F", "R", 11) not in p and ("C/D", "F", "R", 12) not in p      # within 2 bins of a strong response
    assert ("C/D", "F", "R", 30) not in p             # only chimeric eCLIP had power


def test_groups_and_folds():
    sno = {"SNORD1A.id1": "A", "SNORD1B.id2": "A", "SNORD2.id3": "C", "SNORD9.id4": "D", "SNORA5.id5": "E"}
    clusters = {"SNORD1A.id1": 0, "SNORD1B.id2": 0, "SNORD2.id3": 1, "SNORD9.id4": 1, "SNORA5.id5": 2}
    g = P.guide_groups(sno, clusters)
    assert g["SNORD2"] == g["SNORD9"] != g["SNORD1"]
    groups = [f"g{i}" for i in range(20) for _ in range(3)]
    cls = ["C/D" if i % 2 else "H/ACA" for i in range(20) for _ in range(3)]
    f = P.assign_folds(groups, cls, np.ones(len(groups)), k=5)
    assert set(f.values()) == set(range(5))
    load = pd.Series(groups).map(f).value_counts()
    assert load.max() - load.min() <= 6
    assert P.target_block("NR_146117.1-45S", 1499, {}) == "45S:2"
    assert P.target_block("RNU1-2.x", 10, {"RNU1-2.x": 3}) == "stable:3"


def test_window_negatives_do_not_depend_on_the_hash_seed():
    """The label table must be reproducible: set iteration order changes with PYTHONHASHSEED."""
    import os
    import subprocess
    import sys
    code = ("import pandas as pd; from pickpocket.label import negatives as N;"
            "seq = {'R': 'ACGT' * 400};"
            "pos = pd.DataFrame({'cls': ['C/D'] * 3, 'fam': ['Fa', 'Fb', 'Fc'], 'ref': 'R', 'bin': [5, 12, 20],"
            " 'target_seq': ['ACGT' * 50] * 3});"
            "el = {('C/D', f, 'R', b) for f in ('Fa', 'Fb', 'Fc') for b in range(32)};"
            "print(N.window(pos, el, seq, 4, 100).to_csv(index=False))")
    out = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=os.path.join(os.path.dirname(__file__), ".."))
        out.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    assert out[0] == out[1] and out[0].count("\n") > 3


def test_negatives_respect_exclusions_across_calls():
    """Curated and data-derived positives are drawn in separate calls: neither may return a positive of the other,
    and window negatives may not repeat across calls."""
    from pickpocket.label import negatives as N
    pos = pd.DataFrame({"cls": "C/D", "fam": [f"F{i}" for i in range(8)], "ref": "R", "bin": range(0, 40, 5),
                        "target_seq": ["ACGT" * 50] * 8})
    el = {("C/D", f"F{i}", "R", b) for i in range(8) for b in range(40)}
    every = set(zip(pos.fam, pos.ref, pos.bin)) | {("F0", "R", 5), ("F1", "R", 10)}
    a = N.swap(pos.iloc[:4], el, 2, {}, seed=0, exclude=every)
    b = N.swap(pos.iloc[4:], el, 2, {}, seed=0, exclude=every)
    got = set(zip(a.fam, a.ref, a.bin)) | set(zip(b.fam, b.ref, b.bin))
    assert len(got) and not got & every
    used = set()
    seq = {"R": "ACGT" * 600}
    w1 = N.window(pos.iloc[:4].assign(fam="F0"), el, seq, 3, 100, used=used)
    w2 = N.window(pos.iloc[4:].assign(fam="F0"), el, seq, 3, 100, used=used)
    k1, k2 = set(zip(w1.fam, w1.bin)), set(zip(w2.fam, w2.bin))
    assert len(k1) == len(w1) and len(k2) == len(w2) and not k1 & k2


def test_near_widens_by_halo():
    from pickpocket.label import negatives as N
    assert N.near([("C/D", "F", "R", 10)], 2) == {("C/D", "F", "R", b) for b in range(8, 13)}
