"""Dinucleotide-preserving shuffle (Altschul-Erikson).

Adapted from mreseeker src/gluon/shuffle_background.py.
"""
from collections import defaultdict


def _reaches(start, target, last_edge):
    seen, node = set(), start
    while node != target:
        if node in seen or node not in last_edge:
            return False
        seen.add(node)
        node = last_edge[node]
    return True


def dinuc_shuffle(seq, rng):
    """Shuffle `seq` keeping its dinucleotide counts. `rng` is a random.Random."""
    if len(seq) < 4:
        return seq
    last, edges = seq[-1], defaultdict(list)
    for a, b in zip(seq, seq[1:]):
        edges[a].append(b)
    for _ in range(1000):
        last_edge = {v: rng.choice(edges[v]) for v in edges if v != last}
        if all(_reaches(v, last, last_edge) for v in last_edge):
            break
    else:
        return seq
    order = {}
    for v in edges:
        rest = list(edges[v])
        if v in last_edge:
            rest.remove(last_edge[v])
        rng.shuffle(rest)
        order[v] = rest + ([last_edge[v]] if v in last_edge else [])
    out, pos, cur = [seq[0]], defaultdict(int), seq[0]
    for _ in range(len(seq) - 1):
        nxt = order[cur][pos[cur]]
        pos[cur] += 1
        out.append(nxt)
        cur = nxt
    return "".join(out)
