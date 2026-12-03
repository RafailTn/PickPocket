"""The QC tests must find planted signal and must find nothing in random ligation."""
import random
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from pickpocket.paths import DATA
from pickpocket.qc import abundance as A
from pickpocket.qc import calls as C
from pickpocket.qc import cross_assay as X
from pickpocket.qc import duplex as D
from pickpocket.qc import known_sites as K
from pickpocket.qc import shared_calls as S
from pickpocket.qc.calls import family, shares_kmer
from pickpocket.qc.shuffle import dinuc_shuffle

COMP = str.maketrans("ACGT", "TGCA")


def rnd(n, r):
    return "".join(r.choice("ACGT") for _ in range(n))


def dinucs(s):
    return Counter(zip(s, s[1:]))


@pytest.mark.parametrize("seed", range(20))
def test_shuffle_keeps_dinucleotides(seed):
    r = random.Random(seed)
    s = rnd(60, r)
    t = dinuc_shuffle(s, r)
    assert dinucs(s) == dinucs(t) and len(s) == len(t)


def test_family_merges_every_close_pair_in_the_reference():
    """No two families share >= 30% of the smaller one's 20-mers (U3 is SNORD3, U8 is SNORD118, ...)."""
    fa = DATA / "ref" / "sno.fa"
    if not fa.exists():
        pytest.skip("no data/ref/sno.fa")
    kmers = {}
    for g, s in C.read_fasta(fa).items():
        kmers.setdefault(C.family(g), set()).update(s[i:i + 20] for i in range(len(s) - 19))
    owners = {}
    for f, ks in kmers.items():
        for x in ks:
            owners.setdefault(x, set()).add(f)
    shared = {}
    for fs in owners.values():
        for a in fs:
            for b in fs:
                if a < b:
                    shared[a, b] = shared.get((a, b), 0) + 1
    close = {p: n / min(len(kmers[p[0]]), len(kmers[p[1]])) for p, n in shared.items()}
    assert not {p: round(v, 2) for p, v in close.items() if v >= 0.30}


def test_family():
    assert family("SNORD116-12.id1714") == family("SNORD116-3.id9") == "SNORD116"
    assert family("SNORD11.id1") != family("SNORD116-1.id2")


def calls(signal, seed=0, guides=20, n=100):
    r = np.random.default_rng(seed)
    rows, known = [], {}
    for i in range(guides):
        g = f"SNORD{500 + i}.id{i}"
        site = 500 + 400 * i
        known[g] = [("R", site)]
        for _ in range(n):
            st = site - 20 if r.random() < signal else int(r.integers(1, 13000))
            rows.append((g, "R", st, st + 40))
    return pd.DataFrame(rows, columns=["guide", "ref", "start", "end"]), known


def test_known_sites_finds_planted_signal():
    c, known = calls(0.3)
    r = K.enrichment(c, known, "R")
    assert len(r) == 20 and r["pass"].mean() > 0.9
    assert K.boot_ratio(r, np.random.default_rng(0))[1] > 5


def test_known_sites_quiet_on_random_ligation():
    c, known = calls(0.0)
    r = K.enrichment(c, known, "R")
    assert r["pass"].sum() == 0
    ratio, lo, hi = K.boot_ratio(r, np.random.default_rng(0))
    assert lo < 1.3 and hi > 0.7


def test_known_sites_ignores_hot_site_shared_by_all_guides():
    """A sticky target position must not count as guide-specific signal."""
    c, known = calls(0.0)
    known = {g: [("R", 7000)] for g in list(known)[:1]}
    hot = c.copy()
    m = np.random.default_rng(1).random(len(hot)) < 0.4
    hot.loc[m, ["start", "end"]] = [6980, 7020]
    r = K.enrichment(hot, known, "R")
    assert not r["pass"].any()


def duplex_sites(paired, seed=0, n=300):
    r = random.Random(seed)
    seqs = {f"SNORD{700 + i}.id{i}": rnd(80, r) for i in range(30)}
    rows = []
    for k in range(n):
        g = r.choice(list(seqs))
        t = rnd(40, r)
        if r.random() < paired:
            t = t[:10] + seqs[g][30:48].translate(COMP)[::-1] + t[28:]
        rows.append((g, "L", t))
    return pd.DataFrame(rows, columns=["guide", "library", "target"]), seqs


def test_duplex_finds_planted_pairing():
    s, seqs = duplex_sites(0.5)
    m = D.compare(s, seqs, n_boot=200)
    assert m["swap_lo"] > 0.35 and m["shuffle_lo"] > 0.35
    assert m["lc_swap_lo"] > 0.65


def test_duplex_quiet_on_random_pairs():
    s, seqs = duplex_sites(0.0)
    m = D.compare(s, seqs, n_boot=200)
    assert m["swap_lo"] < m["chance"] < m["swap_hi"]
    assert m["shuffle_lo"] < m["chance"] < m["shuffle_hi"]
    assert m["lc_swap_lo"] < 0.53 and m["lc_shuffle_lo"] < 0.53


def abundance_calls(planted, seed=0, n=40000, guides=60, sites=120):
    r = np.random.default_rng(seed)
    g = r.choice(guides, n, p=(w := r.pareto(1.2, guides) + 0.05) / w.sum())
    t = r.choice(sites, n, p=(w := r.pareto(1.2, sites) + 0.05) / w.sum())
    lib = r.integers(0, 4, n)
    for i in range(planted):
        g, t = np.append(g, [i] * 40), np.append(t, [(i * 7) % sites] * 40)
        lib = np.append(lib, r.integers(0, 4, 40))
    return pd.DataFrame({"guide": [f"SNORD{800 + i}.id{i}" for i in g], "library": lib.astype(str), "ref": "R",
                         "start": t * 50 + 5, "end": t * 50 + 45, "target_arm": "A" * 40})


def test_abundance_null_is_quiet():
    """Popular guides on popular sites give many multi-read cells but no enrichment."""
    r, _ = A.cells(abundance_calls(0))
    assert (r.O >= 2).sum() > 300
    assert ((r.q < .05) & (r.O >= 3)).sum() <= 0.005 * len(r)


def test_abundance_finds_planted_pairs():
    r, _ = A.cells(abundance_calls(20))
    hit = r[(r.q < .05) & (r.O >= 3)]
    planted = {(f"SNORD{800 + i}", f"R:{(i * 7) % 120}") for i in range(20)}
    found = set(zip(hit.fam, hit.site))
    assert len(found & planted) >= 14
    assert len(found - planted) <= 3


def test_shares_kmer():
    ref = rnd(200, random.Random(1))
    assert list(shares_kmer([ref[50:90], rnd(40, random.Random(2))], [ref])) == [True, False]


def test_longest_complement():
    g = "AAAA" + "GATTACAGATTACA" + "AAAA"
    t = "CC" + "GATTACAGATTACA".translate(COMP)[::-1] + "CC"
    assert D.longest((g, t)) >= 14
    assert D.longest(("AAAA", "CCCC")) == 0


def two_assays(shared, seed=0):
    """Two assays with different popularity; `shared` pairs are enriched in both."""
    a = abundance_calls(shared, seed, n=30000)
    b = abundance_calls(shared, seed + 100, n=8000)
    return a, b


def test_replication_sees_shared_pairs_and_ignores_popularity():
    a, b = two_assays(20)
    r, _ = A.cells(a)
    t = r[r.O >= 2].assign(group=lambda x: A.tier(x))
    z = A.replicate(t, b).set_index("group")
    assert z.loc["q<.05", "confirmed_share"] > 0.6 and z.loc["q<.05", "conf_lo"] > 0.4
    assert z.loc["q<.05", "ratio_without_top_family"] > 2
    assert z.loc["<1x", "confirmed_share"] < 0.05


def test_replication_is_quiet_without_shared_pairs():
    a, b = two_assays(0)
    r, _ = A.cells(a)
    z = A.replicate(r[r.O >= 2].assign(group=lambda x: A.tier(x)), b).set_index("group")
    for g in ("1-4x", "<1x"):
        assert abs(z.loc[g, "ratio"] - 1) < 0.35 and z.loc[g, "confirmed_share"] < 0.03


def test_replication_detail_is_always_a_pair():
    a, b = two_assays(5)
    r, _ = A.cells(a)
    t = r[r.O >= 2].assign(group=lambda x: A.tier(x))
    s, per = A.replicate(t, b, detail=True)
    assert len(per) == s.sites.sum() and per.confirmed.sum() == s.confirmed.sum()
    s, per = A.replicate(t, b.iloc[:0], detail=True)
    assert not len(s) and not len(per)


def test_sites_are_counted_once():
    t = pd.DataFrame({"fam": "F", "site": ["R:4", "R:5", "R:6", "R:7", "R:20"], "group": ["q<.05", "q<.05", "q<.05", "1-4x", "1-4x"]})
    m = A.merge_sites(t)
    assert len(m[m.group == "q<.05"]) == 1
    assert list(m[m.group == "1-4x"].b0) == [20]      # bin 7 is the halo of the enriched site


def test_battery_runs_end_to_end(tmp_path):
    from pickpocket.qc import battery
    r = random.Random(3)
    c = abundance_calls(10, n=6000)
    c = c.assign(cls="C/D", role="IP", n_guides=1, biotype="rRNA", in_repeat=False, ref="NR_146117.1-45S",
                 target_arm=[rnd(40, r) for _ in range(len(c))])
    seqs = {g: rnd(80, r) for g in c.guide.unique()}
    known = {f"SNORD{800 + i}.id{i}": [("NR_146117.1-45S", ((i * 7) % 120) * 50 + 25)] for i in range(5)}
    cl = battery.run(c, known, seqs, [rnd(3000, r)], tmp_path, "test", "synthetic.")
    text = (tmp_path / "REPORT.md").read_text()
    assert "## 3." in text and len(cl) and set(cl.group) & {"known", "q<.05"}


def bipartite(seed, n=3000, fams=60, loci=800, planted=()):
    """Guide-locus pairs driven only by how popular the guide and the locus are, plus `planted` pairs."""
    pop = np.random.default_rng(0)                        # the same popularity in every assay
    wf, wl = pop.pareto(1.0, fams) + 0.05, pop.pareto(0.8, loci) + 0.02
    r = np.random.default_rng(seed)
    f, l = r.choice(fams, n, p=wf / wf.sum()), r.choice(loci, n, p=wl / wl.sum())
    f, l = np.append(f, [x[0] for x in planted]), np.append(l, [x[1] for x in planted])
    return pd.DataFrame({"fam": [f"F{i}" for i in f.astype(int)], "loc": [f"c:+:{i}" for i in l.astype(int)]}).drop_duplicates(ignore_index=True)


def test_recurrence_ignores_popular_guides_and_loci():
    ps, ratios = [], []
    for s in range(20):
        r = X.recurrence(bipartite(2 * s + 1), bipartite(2 * s + 2))
        assert r["observed"] > 20                        # popularity alone does make pairs recur
        ps.append(r["p"])
        ratios.append(r["ratio"])
    assert 0.9 < np.mean(ratios) < 1.1
    assert sum(p < 0.05 for p in ps) <= 3 and np.mean(ps) > 0.3


def test_recurrence_finds_planted_pairs():
    r = np.random.default_rng(5)
    pl = [(int(a), int(b)) for a, b in zip(r.integers(0, 60, 60), r.integers(400, 800, 60))]
    x = X.recurrence(bipartite(1, planted=pl), bipartite(2, planted=pl))
    assert x["p"] < 0.01 and x["ratio"] > 1.3


def test_recurrence_needs_enough_pairs():
    assert X.recurrence(bipartite(1).head(20), bipartite(2)) is None


def test_presence_matches_partner_counts():
    b = bipartite(3, n=20000)
    f, l = pd.factorize(b.fam)[0], pd.factorize(b["loc"])[0]
    P, col = X.presence(f, l)
    assert ((P >= 0) & (P <= 1)).all()
    assert np.allclose(P[:, col].sum(1), np.bincount(f), rtol=0.02)
    assert np.allclose(P[:, col].sum(0), np.bincount(l), rtol=0.02)


def test_floor_difference():
    r = np.random.default_rng(2)
    def tab(mu, n):
        g = r.integers(0, 40, n)
        return pd.DataFrame({"guide": [f"G{i}" for i in g], "score": np.clip(r.normal(mu, .3, n), 0, 1)})
    d, lo, hi = X.floor_difference(tab(.7, 400), tab(.55, 400))
    assert lo > 0.05 and d > 0.1
    wrong = sum(not lo < 0 < hi for _, lo, hi in (X.floor_difference(tab(.6, 300), tab(.6, 300)) for _ in range(40)))
    assert wrong <= 6


def gate_tables(diff=(0.05, 0.15), p=0.001, ratio=3.0, independent=True, base=1.2):
    fl = pd.DataFrame([{"dataset": "A", "cls": "C/D", "biotype": "mRNA_exonic", "diff": sum(diff) / 2, "diff_lo": diff[0], "diff_hi": diff[1]}])
    row = {"cls": "C/D", "a": "A", "b": "B", "independent": independent}
    rc = pd.DataFrame([row | {"biotype": "mRNA_exonic", "p": p, "ratio": ratio}, row | {"biotype": "chrM", "p": .5, "ratio": base}])
    return fl, rc


def test_gate_needs_floor_and_independent_recurrence():
    ok = lambda *a, **k: bool(X.verdict(*gate_tables(*a, **k))["pass"].iloc[0])
    assert ok()
    assert not ok(diff=(-0.02, 0.1))                     # not clearly above chrM
    assert not ok(diff=(-0.2, -0.05))                    # below chrM
    assert not ok(p=0.2)                                 # no recurrence
    assert not ok(independent=False)                     # same study only
    assert not ok(base=4.0)                              # chrM recurs as strongly


def test_gate_is_strict_about_the_number_of_pairs_tested():
    fl, rc = gate_tables(p=0.03)
    assert X.verdict(fl, rc)["pass"].iloc[0]
    more = pd.concat([rc, rc.iloc[:1].assign(b="C", p=0.6), rc.iloc[:1].assign(b="D", p=0.7)])
    assert not X.verdict(fl, more)["pass"].iloc[0]


def test_shared_calls_spots_a_copied_library():
    r = np.random.default_rng(0)
    lib = lambda n: {tuple(x) for x in r.integers(0, 10**6, (n, 4))}
    a, b = lib(500), lib(400)
    t = S.table({"a": a, "b": b, "copy": set(list(a)[:200]), "tiny": lib(5)})
    assert t.iloc[0].share == 1 and {t.iloc[0].a, t.iloc[0].b} == {"a", "copy"}
    assert (t.share.iloc[1:] < 0.01).all() and "tiny" not in set(t.a) | set(t.b)


def test_annotation_keeps_features_that_share_a_start():
    """`sort -u` on chromosome and start alone once dropped a quarter of the exons."""
    f = DATA / "ref" / "exons.bed"
    if not f.exists():
        pytest.skip("needs data/ref")
    starts, n, seen = Counter(), 0, False
    with f.open() as fh:
        for line in fh:
            c, s, _, name = line.split("\t")[:4]
            starts[c, s] += 1
            n += 1
            seen |= name.startswith("SCARNA2;scaRNA")
    assert seen and n > 900_000 and sum(v > 1 for v in starts.values()) > 100_000


def test_shared_calls_loads_a_library_without_genomic_calls(tmp_path, monkeypatch):
    (tmp_path / "manifests").mkdir()
    (tmp_path / "processed" / "P").mkdir(parents=True)
    pd.DataFrame({"run_accession": ["r1", "r2"], "sample_title": ["only rRNA", "one mRNA"]}).to_csv(
        tmp_path / "manifests" / "files.P.tsv", sep="\t", index=False)
    row = {"guide": "SNORD14A_x", "guide_start": 0, "guide_end": 20, "ref": "chr1", "start": 5, "end": 40, "strand": "+"}
    pd.DataFrame([row | {"biotype": "rRNA"}]).to_csv(tmp_path / "processed" / "P" / "r1.usable.tsv.gz", sep="\t", index=False)
    pd.DataFrame([row | {"biotype": "mRNA_exonic"}, row | {"biotype": "mRNA_exonic", "guide": "SNORD3A_x"}]).to_csv(
        tmp_path / "processed" / "P" / "r2.usable.tsv.gz", sep="\t", index=False)
    monkeypatch.setattr(S, "DATA", tmp_path)
    assert {k: len(v) for k, v in S.load("P").items()} == {"r1 only rRNA": 0, "r2 one mRNA": 1}
