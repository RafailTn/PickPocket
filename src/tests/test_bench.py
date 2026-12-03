import numpy as np
import pandas as pd
import pytest

from pickpocket.bench import protocol as R, tools as T

G = "ATGCTGATCAGTTCGATCGTTAGCTAGGCTAGCTTGATCGACTGATCGTAGCT"
T1 = "TTTAGCTAGCCTAGCTAACGATCGAACTGATCAGCATTTTGGGCCCAAATTT"
T2 = "GGGGCCCCAAAATTTTGGGGCCCC"


@pytest.mark.skipif(not (T.VIENNA / "RNAup").exists(), reason="ViennaRNA not installed")
def test_rnaup_batch_matches_single_runs():
    """RNAup compares every later input with the first sequence: one call per guide must equal one call per pair."""
    batch = T._up((G, [("a", T1), ("b", T2), ("c", T1)]))
    single = {k: T._up((G, [(k, t)]))[k] for k, t in (("a", T1), ("b", T2))}
    assert batch["a"] == single["a"] == batch["c"] and batch["b"] == single["b"]


def toy_units(n=200, seed=0):
    rng = np.random.default_rng(seed)
    tier = rng.choice(["gold", "silver", "bronze", "negative"], n, p=[.2, .1, .1, .6])
    return pd.DataFrame({"unit": np.arange(n), "tier": tier, "biotype": "rRNA", "fam_fold": rng.integers(0, 5, n),
                         "tgt_fold": rng.integers(0, 5, n), "posterior": rng.uniform(.5, 1, n),
                         "posterior_no_snokarr": rng.uniform(0, 1, n), "n_strong": rng.integers(0, 3, n),
                         "GSE114825": 0, "PARIS2": 2, "eCLIP": 0})


def test_double_grouped_splits_share_no_family_or_target_fold():
    u = toy_units()
    cells = list(R.splits(u, "double"))
    assert len(cells) == 25
    for i, j, tr, te in cells:
        assert not set(u.fam_fold[tr]) & set(u.fam_fold[te]) and not set(u.tgt_fold[tr]) & set(u.tgt_fold[te])
    covered = np.zeros(len(u), int)
    for *_, te in cells:
        covered += te.to_numpy()
    assert (covered == 1).all()                      # every unit is tested exactly once


def test_label_weights():
    u = toy_units()
    y, w = R.labels(u, {})
    assert (y[u.tier == "gold"] == 1).all() and (w[u.tier == "gold"] == 1).all()
    assert (y[u.tier == "negative"] == 0).all()
    data = u.tier.isin(["silver", "bronze"])
    full = data & (u.posterior >= R.SILVER) & (u.n_strong >= 2)
    assert (w[full] == 1).all() and np.allclose(w[data & ~full], u.posterior[data & ~full])
