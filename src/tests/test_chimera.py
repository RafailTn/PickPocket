"""Caller on synthetic reads: true chimeras are found, look-alikes are not."""
import gzip
import random
import shutil
import subprocess

import pytest

if not shutil.which("bowtie2"):
    pytest.skip("needs deps/chimera", allow_module_level=True)

from pickpocket.chimera import call as K
from pickpocket.chimera import preprocess as P

COMP = str.maketrans("ACGT", "TGCA")


def rnd(n, r):
    return "".join(r.choice("ACGT") for _ in range(n))


def rc(s):
    return s.translate(COMP)[::-1]


def mutate(s, rate, r):
    return "".join(r.choice("ACGT") if r.random() < rate else c for c in s)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("ref")
    r = random.Random(7)
    sno = {f"SNORD{200 + i}.id{i}": rnd(90, r) for i in range(40)}
    rrna, trna = rnd(6000, r), rnd(75, r)
    chrom = list(rnd(400000, r))
    # every snoRNA sits in an intron; one gene on each strand, exons 1 kb every 5 kb
    for i, s in enumerate(sno.values()):
        chrom[3000 + i * 5000:3000 + i * 5000 + 90] = s
    chrom = "".join(chrom)
    far = rnd(400000, r)                                 # targets far from any snoRNA gene
    mt = rnd(16000, r)
    (d / "sno.fa").write_text("".join(f">{k}\n{v}\n" for k, v in sno.items()))
    (d / "sno.tsv").write_text("guide\tguide_type\tknown_targets\n" + "".join(f"{k}\tC/D\t\n" for k in sno))
    st = {"NR_146117.1-45S": (rrna, "rRNA"), "tRNA1": (trna, "tRNA")} | {f"sno:{k}": (v, "snoRNA") for k, v in sno.items()}
    (d / "stable.fa").write_text("".join(f">{k}\n{v[0]}\n" for k, v in st.items()))
    (d / "stable.tsv").write_text("ref\tbiotype\n" + "".join(f"{k}\t{v[1]}\n" for k, v in st.items()))
    (d / "genome.fa").write_text(f">chr1\n{chrom}\n>chr2\n{far}\n>chrM\n{mt}\n")
    (d / "genes.bed").write_text("chr1\t0\t200000\tG1;protein_coding;E1\t0\t+\nchr1\t200000\t400000\tG2;protein_coding;E2\t0\t-\n"
                                 "chr2\t0\t200000\tH1;protein_coding;E3\t0\t+\nchr2\t200000\t400000\tH2;protein_coding;E4\t0\t-\n")
    ex = [f"chr1\t{i}\t{i + 1000}\tG1;protein_coding;E1\t0\t+" for i in range(0, 200000, 5000)]
    ex += [f"chr1\t{i}\t{i + 1000}\tG2;protein_coding;E2\t0\t-" for i in range(200000, 400000, 5000)]
    ex += [e.replace("chr1", "chr2").replace("G1", "H1").replace("G2", "H2") for e in ex]
    ex += [f"chr1\t{3000 + i * 5000}\t{3090 + i * 5000}\t{k};snoRNA;S{i}\t0\t+" for i, k in enumerate(sno) if i < 20]
    (d / "exons.bed").write_text("\n".join(sorted(ex, key=lambda x: (x.split("\t")[0], int(x.split("\t")[1])))) + "\n")
    # spliced transcripts: all exons of each gene joined
    def spliced(c, a, b):
        return "".join(c[i:i + 1000] for i in range(a, b, 5000))
    (d / "spliced.fa").write_text(f">G1\n{spliced(chrom, 0, 200000)}\n>G2\n{rc(spliced(chrom, 200000, 400000))}\n"
                                  f">H1\n{spliced(far, 0, 200000)}\n>H2\n{rc(spliced(far, 200000, 400000))}\n")
    for x in ("sno", "stable", "genome", "spliced"):
        subprocess.run(["bowtie2-build", "-q", str(d / f"{x}.fa"), str(d / x)], check=True)
    return d, sno, rrna, chrom, mt, far


def run(world, reads, tmp_path):
    f = tmp_path / "r.fa"
    f.write_text("".join(f">{n}_1\n{s}\n" for n, s in reads))
    return K.call(f, world[0], tmp_path / "w", threads=4)


def test_finds_true_chimeras(world, tmp_path):
    d, sno, rrna, chrom, mt, far = world
    r = random.Random(1)
    reads, truth = [], {}
    names = list(sno)
    for i in range(600):
        g = r.choice(names)
        n = r.randint(24, 40)
        a = r.randint(0, 90 - n)
        ga = mutate(sno[g][a:a + n], 0.01, r)
        m = r.randint(30, 45)
        kind = ("rRNA", "mRNA_exonic", "intronic", "chrM")[i % 4]
        if kind == "rRNA":
            p = r.randint(0, 5900); t = rrna[p:p + m]; loc = ("NR_146117.1-45S", p + 1)
        elif kind == "mRNA_exonic":
            p = r.randrange(0, 200000, 5000) + r.randint(0, 900); t = far[p:p + m]; loc = ("chr2", p + 1)
            if r.random() < .5:
                p = r.randrange(200000, 400000, 5000) + r.randint(0, 900); t = rc(far[p:p + m]); loc = ("chr2", p + 1)
        elif kind == "intronic":
            p = r.randrange(0, 200000, 5000) + r.randint(1200, 2800); t = far[p:p + m]; loc = ("chr2", p + 1)
        else:
            p = r.randint(0, 15900); t = mt[p:p + m]; loc = ("chrM", p + 1)
        t = mutate(t, 0.005, r)
        reads.append((f"c{i}", ga + t if r.random() < .5 else t + ga))
        truth[f"c{i}_1"] = (g, kind, *loc)
    c, st = run(world, reads, tmp_path)
    u = K.usable(c)
    ok = [x for x in u.itertuples() if truth[x.read][0] == x.guide and truth[x.read][1] == x.biotype
          and truth[x.read][2] == x.ref and abs(truth[x.read][3] - x.start) <= 6]
    assert len(ok) / len(reads) > 0.80      # recall
    assert len(ok) / len(u) > 0.98          # precision of guide, class and position
    for kind in ("rRNA", "chrM"):
        assert sum(truth[x.read][1] == kind for x in ok) / 150 > 0.9


def test_flags_targets_beside_the_guide_gene(world, tmp_path):
    """Pre-mRNA around the snoRNA's own gene is the commonest fake target."""
    d, sno, rrna, chrom, mt, far = world
    s = 3000 + 5 * 5000
    c, _ = run(world, [("x", chrom[s + 20:s + 55] + chrom[s + 900:s + 940])], tmp_path)
    assert len(c) == 1 and c.guide_near_target.all() and not len(K.usable(c))


def test_flags_own_gene_whatever_the_guide_arm_looks_like(world, tmp_path):
    """The flag must not depend on the guide segment itself aligning to the genome (mismatches, indels, paralogs)."""
    d, sno, rrna, chrom, mt, far = world
    r = random.Random(11)
    reads = []
    for i in range(40):
        s = 3000 + i * 5000
        g = chrom[s + 2:s + 86]
        q = list(g)
        for j in (20, 38, 55, 70):                       # 4 substitutions: more than the guide-arm search allows
            q[j] = {"A": "C", "C": "G", "G": "T", "T": "A"}[q[j]]
        q = "".join(q)
        if i % 2:
            q = g[:30] + g[31:60] + g[61:]               # two deletions
        t = chrom[s + 900:s + 940]
        reads.append((f"own{i}", q + t if i % 4 < 2 else t + q))
    # the same reads with a far target must stay usable
    reads += [(f"far{i}", reads[i][1].replace(chrom[3000 + i * 5000 + 900:3000 + i * 5000 + 940], far[1500 + i * 5000:1540 + i * 5000]))
              for i in range(40)]
    c, _ = run(world, reads, tmp_path)
    own = c[c.read.str.startswith("own")]
    assert len(own) >= 30 and own.guide_near_target.all(), own[~own.guide_near_target].read.tolist()
    f = c[c.read.str.startswith("far")]
    assert len(f) >= 30 and not f.guide_near_target.any()


def test_rejects_look_alikes(world, tmp_path):
    d, sno, rrna, chrom, mt, far = world
    r = random.Random(2)
    reads = []
    names = list(sno)
    for i in range(300):
        p = r.randint(0, 399900); reads.append((f"gen{i}", mutate(chrom[p:p + 70], .01, r)))
        p = r.randint(0, 5900); reads.append((f"rr{i}", mutate(rrna[p:p + 70], .01, r)))
        k = r.randrange(40); s = 3000 + k * 5000          # snoRNA end running into its own intron
        reads.append((f"flank{i}", mutate(chrom[s + 50:s + 120] if r.random() < .5 else chrom[s - 30:s + 40], .01, r)))
        a = r.randrange(0, 190000, 5000) + 1000            # exon-exon junction
        reads.append((f"spl{i}", chrom[a - 35:a] + chrom[a + 4000:a + 4035]))
        reads.append((f"sno{i}", mutate(sno[r.choice(names)][:70], .02, r)))
        g, h = r.sample(names, 2)
        reads.append((f"dimer{i}", sno[g][20:50] + sno[h][10:45]))      # snoRNA-snoRNA
        reads.append((f"junk{i}", sno[r.choice(names)][:30] + rnd(30, r)))
    c, st = run(world, reads, tmp_path)
    u = K.usable(c) if len(c) else c
    assert len(u) <= 3, u.read.tolist()[:10]


def test_rejects_long_look_alikes(world, tmp_path):
    """150-280 nt reads, as merged pairs give: more room for a chance snoRNA match inside one RNA."""
    d, sno, rrna, chrom, mt, far = world
    r = random.Random(12)
    reads, names = [], list(sno)
    for i in range(200):
        n = r.randint(150, 280)
        p = r.randint(0, 5700); reads.append((f"rr{i}", mutate(rrna[p:p + n], .01, r)))
        p = r.randint(0, 399700); reads.append((f"gen{i}", mutate(chrom[p:p + n], .01, r)))
        k = r.randrange(38); s = 3000 + k * 5000
        reads.append((f"pre{i}", mutate(chrom[s - 60:s + 200], .01, r)))                  # unspliced host pre-mRNA
        reads.append((f"lariat{i}", chrom[s:s + 90] + chrom[s + 1500:s + 1600]))           # snoRNA joined to its own host gene
        a = r.randrange(0, 180000, 5000) + 1000
        reads.append((f"spl{i}", far[a - 90:a] + far[a + 4000:a + 4120]))                   # spliced, no snoRNA
    c, st = run(world, reads, tmp_path)
    u = K.usable(c) if len(c) else c
    assert len(u) <= 3, u.read.tolist()[:10]


def test_rejects_spliced_mrna_with_a_chance_guide_match(world, tmp_path):
    """A spliced read whose exon junction happens to spell 20 nt of a snoRNA is plain mRNA (seen: SNORA40 and CANX)."""
    d, sno, rrna, chrom, mt, far = world
    # plant snoRNA pieces across two junctions of H1, then rebuild the references that hold them
    import pathlib
    w = tmp_path / "ref"
    shutil.copytree(d, w)
    f = list(far)
    for k in (3, 7):
        g = list(sno.values())[k]
        a = k * 5000 + 1000                                          # end of exon k
        f[a - 12:a], f[a + 4000:a + 4008] = g[30:42], g[42:50]        # 12 nt before, 8 nt after the junction
    f = "".join(f)
    sp = lambda c, a, b: "".join(c[i:i + 1000] for i in range(a, b, 5000))
    (w / "genome.fa").write_text(f">chr1\n{chrom}\n>chr2\n{f}\n>chrM\n{mt}\n")
    (w / "spliced.fa").write_text(f">H1\n{sp(f, 0, 200000)}\n>G1\n{sp(chrom, 0, 200000)}\n")
    for x in ("genome", "spliced"):
        subprocess.run(["bowtie2-build", "-q", str(w / f"{x}.fa"), str(w / x)], check=True)
    reads = []
    for k in (3, 7):
        a = k * 5000 + 1000
        for n, (l, r) in enumerate(((60, 10), (14, 60), (50, 50), (90, 120))):
            reads.append((f"s{k}_{n}", f[a - 12 - l:a] + f[a + 4000:a + 4008 + r]))
            reads.append((f"j{k}_{n}", "TGCATGG" + f[a - 12 - l:a] + f[a + 4000:a + 4008 + r]))    # with junk at one end
    (tmp_path / "r.fa").write_text("".join(f">{n}_1\n{s}\n" for n, s in reads))
    c, st = K.call(tmp_path / "r.fa", w, tmp_path / "w", threads=4)
    assert st["reads_with_free_arm"] >= 12
    assert not len(c) or not len(K.usable(c))


def test_targets_on_other_snorna_genes_are_not_exonic(world, tmp_path):
    """snoRNA precursor ends leave the snoRNA reference; annotated (i < 20) or not, they are snoRNA, not mRNA."""
    d, sno, rrna, chrom, mt, far = world
    reads = []
    names = list(sno)
    for i in (2, 6, 25, 33):
        g = sno[names[(i + 9) % 40]][20:55]
        s = 3000 + i * 5000
        reads.append((f"pre{i}", g + chrom[s + 60:s + 105]))          # 30 nt of the other snoRNA and 15 nt of its flank
    reads.append(("real", sno[names[1]][20:55] + far[20300:20345]))   # a true exonic target
    c, _ = run(world, reads, tmp_path)
    assert (c[c.read.str.startswith("pre")].biotype == "snoRNA").all() and (c.read.str.startswith("pre")).sum() == 4
    assert c[c.read == "real_1"].biotype.item() == "mRNA_exonic"


def test_chance_guide_match_in_rrna_or_exon(world, tmp_path):
    """A fragment of another RNA that merely looks like a guide must be flagged, not called."""
    d, sno, rrna, chrom, mt, far = world
    c, st = run(world, [("x", rrna[100:130] + rrna[3000:3035])], tmp_path)
    assert not len(c) or not len(K.usable(c))


def test_flags_rrna_next_to_a_guide_like_stretch(world, tmp_path):
    """SNORA95 holds 20 nt of 18S: one mismatch hid the copy from `guide_in_stable`."""
    (d, sno, rrna, *_) = world
    import pandas as pd
    arm = rrna[1001:1021] + "ACGT"[("ACGT".index(rrna[1021]) + 1) % 4]
    row = {"biotype": "rRNA", "ref": "NR_146117.1-45S", "strand": "+"}
    c = pd.DataFrame([row | {"guide_arm": arm, "start": 1023, "end": 1060},            # right after its own copy
                      row | {"guide_arm": arm, "start": 3000, "end": 3040},            # far away: an ordinary chimera
                      row | {"guide_arm": rc(rrna[1000:1021]), "start": 1000, "end": 1021},   # complement: a real pair
                      row | {"guide_arm": arm, "start": 1023, "end": 1060, "biotype": "genome", "ref": "chr1"}])
    assert K.beside_own_copy(c, d).tolist() == [True, False, False, False]


def test_preprocess_barcode_umi_and_collapse(tmp_path):
    r = random.Random(3)
    ad, bc = "TGGAATTCTCGGGTGCCAAGG", "TCTCTAGC"
    inserts = [rnd(50, r) for _ in range(40)]
    recs = []
    for s in inserts:
        for umi in ("ACG", "TTT"):
            recs += [umi + bc + s + ad + "A" * 10] * 3      # two molecules, three PCR copies each
    recs += ["ACG" + "GGGGGGGG" + rnd(60, r)] * 5           # wrong barcode
    r.shuffle(recs)
    fq = tmp_path / "x.fastq.gz"
    with gzip.open(fq, "wt") as fh:
        fh.writelines(f"@r{i} c\n{s}\n+\n{'I' * len(s)}\n" for i, s in enumerate(recs))
    assert P.detect_barcode(fq) == bc
    out = tmp_path / "o.fa"
    assert P.preprocess(fq, out, adapter=ad, barcode=bc, threads=2) == 40
    lines = out.read_text().split()
    assert all(x.endswith("_2") for x in lines[::2]) and set(lines[1::2]) == set(inserts)


def test_preprocess_strips_leading_t(tmp_path):
    r = random.Random(4)
    ins = ["ACG" + rnd(50, r) for _ in range(20)]
    fq = tmp_path / "x.fastq.gz"
    with gzip.open(fq, "wt") as fh:
        fh.writelines(f"@r{i}\n{'T' * (i % 5) + s}\n+\n{'I' * (len(s) + i % 5)}\n" for i, s in enumerate(ins))
    out = tmp_path / "o.fa"
    P.preprocess(fq, out, strip_t=5, threads=1)
    assert set(out.read_text().split()[1::2]) == set(ins)


def pair(insert, r, n=100, front="GGG", err=0.0):
    """2 x n reads of a SMARTer pico v2 fragment: read 2 = kit bases + sense RNA, read 1 = its reverse complement."""
    a1, a2 = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC", "AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT"
    frag = front + insert
    r1 = (rc(frag) + a1 + "ACGT" * 60)[:n]
    r2 = (frag + a2 + "TGCA" * 60)[:n]
    return mutate(r1, err, r), mutate(r2, err, r)


def write_pairs(tmp_path, pairs):
    out = []
    for m in (0, 1):
        f = tmp_path / f"p_{m + 1}.fastq.gz"
        with gzip.open(f, "wt") as fh:
            fh.writelines(f"@r{i}/{m + 1}\n{p[m]}\n+\n{'F' * len(p[m])}\n" for i, p in enumerate(pairs))
        out.append(f)
    return out


def test_merge_pairs_gives_the_sense_insert(tmp_path):
    r = random.Random(5)
    short = [rnd(r.randint(45, 95), r) for _ in range(150)]          # both reads run into the adapter
    mid = [rnd(r.randint(105, 160), r) for _ in range(150)]          # reads overlap
    long = [rnd(r.randint(200, 400), r) for _ in range(150)]         # no overlap: must not be merged
    f1, f2 = write_pairs(tmp_path, [pair(s, r) for s in short + mid + long])
    out = tmp_path / "o.fa"
    st = P.merge_pairs(f1, f2, out, trim_front2=3, threads=2)
    got = out.read_text().split()[1::2]
    assert set(got) == set(short + mid) and len(got) == len(set(got)) == st["collapsed_sequences"]
    assert st["pairs"] == 450 and st["merged_pairs"] == 300


def test_merge_pairs_collapses_pcr_copies_with_errors(tmp_path):
    """Copies of one molecule share both ends and the length; a sequencing error inside must not make a new molecule."""
    r = random.Random(6)
    ins = [rnd(120, r) for _ in range(50)]
    pairs = []
    for s in ins:
        for _ in range(8):
            q = list(s)
            for j in range(22, 98):                                   # errors in the interior only
                if r.random() < 0.01:
                    q[j] = r.choice("ACGT")
            pairs.append(pair("".join(q), r))
    other = [s[:119] for s in ins[:10]] + [s[3:] for s in ins[10:20]]  # a different end is a different molecule
    pairs += [pair(s, r) for s in other]
    r.shuffle(pairs)
    f1, f2 = write_pairs(tmp_path, pairs)
    out = tmp_path / "o.fa"
    P.merge_pairs(f1, f2, out, trim_front2=3, threads=2)
    got = out.read_text().split()[1::2]
    assert len(got) == 70
    assert len(set(got) & set(ins + other)) >= 68                     # the commonest copy is kept


def test_merge_pairs_rejects_chance_overlaps(tmp_path):
    """Unrelated reads joined by a short chance overlap would be fake chimeras."""
    r = random.Random(8)
    pairs = []
    for _ in range(400):
        k = r.randint(8, 22)
        o = rnd(k, r)
        left, right = rnd(100 - k, r) + o, o + rnd(100 - k, r)        # ends share only k nt
        pairs.append((rc(right), left))
    f1, f2 = write_pairs(tmp_path, pairs)
    st = P.merge_pairs(f1, f2, tmp_path / "o.fa", trim_front2=3, threads=2)
    assert st["merged_pairs"] == 0


def test_dedup_by_coordinates(world, tmp_path):
    d, sno, rrna, chrom, mt, far = world
    g = list(sno)[3]
    a = sno[g][10:50] + rrna[500:540]
    b = a[:60] + {"A": "C", "C": "G", "G": "T", "T": "A"}[a[60]] + a[61:]     # same molecule, one error
    e = sno[g][10:50] + rrna[500:545]                                           # another end
    c, _ = run(world, [("a", a), ("b", b), ("e", e)], tmp_path)
    assert len(c) == 3 and len(K.dedup(c)) == 2


def test_pairs_to_calls(world, tmp_path):
    """Read pairs through merging and calling: both arm orders, true guide, target and strand."""
    d, sno, rrna, chrom, mt, far = world
    r = random.Random(9)
    pairs, truth = [], {}
    for i in range(200):
        g = r.choice(list(sno))
        n, m = r.randint(26, 50), r.randint(30, 60)
        a, p = r.randint(0, 90 - n), r.randint(0, 5900)
        ga, t = sno[g][a:a + n], rrna[p:p + m]
        s = ga + t if i % 2 else t + ga
        truth[s] = (g, p + 1)
        pairs.append(pair(s, r, err=0.002))
    f1, f2 = write_pairs(tmp_path, pairs)
    out = tmp_path / "o.fa"
    P.merge_pairs(f1, f2, out, trim_front2=3, threads=2)
    c, _ = K.call(out, d, tmp_path / "w", threads=4)
    u = K.usable(c)
    u = u[u.biotype == "rRNA"]
    by = {}
    for s, v in truth.items():
        by.setdefault(v[0], []).append(v[1])
    ok = [x for x in u.itertuples() if any(abs(p - x.start) <= 6 for p in by.get(x.guide, []))]
    assert len(ok) / 200 > 0.8 and len(ok) / len(u) > 0.97 and (u.strand == "+").all()
