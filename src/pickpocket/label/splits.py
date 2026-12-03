"""Groups and folds for the double-grouped split (plan 2.5).

Guide side: name family (`qc.calls.family`, which already merges aliases and families sharing 30% of 20-mers), joined
with every family that has a sequence at >= 80% identity (cd-hit-est, sense strand). Target side: the 45S is cut into
500-nt blocks; the other stable RNAs are clustered at 80% identity (snRNA variants become one block); mRNA loci are
grouped by gene. Each group goes to one of K folds, largest first, into the fold with the fewest positives of its class.
Families reserved for independent tests (plan 2.3, section 4) get fold -1 and are never in training or label anchors.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..qc.calls import family

K = 5
BLOCK = 500
RRNA = "NR_146117.1-45S"
# SNORD89/101: RiboMeth-seq after knockout (GSE277419) and SNORD89 KD (GSE277413); SNORD113/114/116: RibOxi-seq2
# deletions (PRJNA1348454); SNORD126: knockdown RNA-seq (GSE184173). U3 is excluded everywhere.
RESERVED = {"SNORD89", "SNORD101", "SNORD113", "SNORD114", "SNORD116", "SNORD126"}


def cdhit_clusters(seqs, identity=0.8, threads=8, binary="cd-hit-est"):
    """name -> cluster number, from cd-hit-est on the given sequences (sense strand only)."""
    if not shutil.which(binary):
        raise SystemExit(f"{binary} not on PATH (it is in deps/chimera)")
    with tempfile.TemporaryDirectory() as t:
        fa, out = Path(t) / "in.fa", Path(t) / "out"
        fa.write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items() if len(v) >= 11))
        subprocess.run([binary, "-i", fa, "-o", out, "-c", str(identity), "-n", "5", "-d", "0", "-M", "0", "-T", str(threads),
                        "-r", "0", "-l", "10"], check=True, capture_output=True)
        cl, cur = {}, -1
        for line in open(str(out) + ".clstr"):
            if line.startswith(">Cluster"):
                cur = int(line.split()[1])
            else:
                cl[line.split(">", 1)[1].split("...", 1)[0]] = cur
    nxt = max(cl.values(), default=-1) + 1
    for k in seqs:                      # too short for cd-hit: own cluster
        if k not in cl:
            cl[k], nxt = nxt, nxt + 1
    return cl


def _union(pairs):
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in pairs:
        parent[find(a)] = find(b)
    return {a: find(a) for a in parent}


def guide_groups(sno, clusters):
    """family -> group name: families joined when any of their sequences share a cd-hit cluster."""
    fam = {g: family(g.removeprefix("sno:")) for g in sno}
    pairs = [(f, f) for f in fam.values()]
    by = {}
    for g, c in clusters.items():
        by.setdefault(c, set()).add(fam[g])
    for fs in by.values():
        fs = sorted(fs)
        pairs += [(fs[0], f) for f in fs[1:]]
    root = _union(pairs)
    members = {}
    for f, r in root.items():
        members.setdefault(r, []).append(f)
    name = {r: "+".join(sorted(m)) for r, m in members.items()}
    return {f: name[r] for f, r in root.items()}


def target_block(ref, center, ref_cluster):
    """Block of a stable-RNA target: 500-nt piece of the 45S, else the identity cluster of the reference."""
    if ref == RRNA:
        return f"45S:{int(center) // BLOCK}"
    return f"stable:{ref_cluster.get(ref, ref)}"


def assign_folds(groups, cls, positive, k=K, seed=0):
    """groups, cls, positive: one entry per unit. Returns group -> fold, balancing positives per class."""
    t = pd.DataFrame({"g": groups, "cls": cls, "pos": np.asarray(positive, float)})
    load = t.pivot_table(index="g", columns="cls", values="pos", aggfunc="sum", fill_value=0)
    size = t.groupby("g").size().reindex(load.index)
    total = load.sum().replace(0, 1)
    rng = np.random.default_rng(seed)
    order = sorted(load.index, key=lambda g: (-load.loc[g].sum(), -size[g], rng.random()))
    fold_load = np.zeros((k, load.shape[1]))
    fold_size = np.zeros(k)
    out = {}
    for g in order:
        x = load.loc[g].to_numpy() / total.to_numpy()
        cost = (fold_load + x).max(1) + 1e-9 * (fold_size + size[g])
        f = int(np.argmin(cost))
        out[g] = f
        fold_load[f] += x
        fold_size[f] += size[g]
    return out
