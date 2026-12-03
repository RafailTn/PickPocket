"""Stage 2 features: sequence only (no abundance, no position inside the window, which is centred on positives).

Energies of the Stage 1 tools; IntaRNA's accessibility terms and interaction length; longest complement over the whole
window and its centre; C/D box geometry as a soft prior (plan 3): the antisense elements are the 21 nt upstream of
box D and of box D', and the guide-side interaction of IntaRNA is scored by its overlap with them and its distance to
the box (the modified nucleotide pairs 5 nt upstream of the box in the canonical rule, which many sites break).
"""
import re

import numpy as np
import pandas as pd

from ..qc.duplex import longest

ASE = 21


def boxes(seq):
    """(D' start, D start) of a C/D guide, None where not found. D: CTGA in the last 12 nt; D': best CTGA match
    (at most one mismatch) in 30-75% of the length."""
    n = len(seq)
    d = [m.start() for m in re.finditer("(?=CTGA)", seq) if m.start() >= n - 12]
    dd = None
    best = 2
    for i in range(int(0.3 * n), min(int(0.75 * n), n - 4)):
        mm = sum(a != b for a, b in zip(seq[i:i + 4], "CTGA"))
        if mm < best:
            best, dd = mm, i
    return dd, (d[-1] if d else None)


def geometry(guide, target, g_start, g_end, cls):
    out = {"ase_lc": np.nan, "ase_overlap": np.nan, "box_distance": np.nan}
    if cls != "C/D":
        return out
    dd, d = boxes(guide)
    core = target[max(len(target) // 2 - 50, 0):len(target) // 2 + 50]
    ases = [(max(b - ASE, 0), b) for b in (dd, d) if b is not None]
    if not ases:
        return out
    out["ase_lc"] = max(longest((guide[s:e], core)) for s, e in ases)
    if not np.isnan(g_start):
        gs, ge = int(g_start) - 1, int(g_end)                 # 1-based inclusive -> 0-based half-open
        out["ase_overlap"] = max(max(0, min(ge, e) - max(gs, s)) for s, e in ases) / max(ge - gs, 1)
        out["box_distance"] = min(abs(b - ge) for _, b in ases)
    return out


def build(pairs, scores):
    """pairs: pid, guide, target, cls. scores: pid -> tool outputs. Returns the feature table (pid first)."""
    x = pairs.merge(scores, on="pid", how="left")
    core = [t[max(len(t) // 2 - 50, 0):len(t) // 2 + 50] for t in x.target]
    f = pd.DataFrame({"pid": x.pid,
                      "is_cd": (x.cls == "C/D").astype(int),
                      "guide_len": x.guide.str.len(),
                      "duplex": x.duplex, "up": x.up, "plex": x.plex, "snoop": x.snoop, "snoop_site": x.snoop_site,
                      "intarna": x.intarna, "intarna_hybrid": x.intarna_hybrid, "ed_target": x.ed_target,
                      "ed_guide": x.ed_guide, "pu_target": x.pu_target, "pu_guide": x.pu_guide,
                      "inter_len": x.t_end - x.t_start + 1,
                      "lc_window": [longest((g, t)) for g, t in zip(x.guide, x.target)],
                      "lc_core": [longest((g, c)) for g, c in zip(x.guide, core)]})
    geo = pd.DataFrame([geometry(g, t, a, b, c) for g, t, a, b, c in zip(x.guide, x.target, x.g_start, x.g_end, x.cls)])
    return pd.concat([f, geo], axis=1)


FEATURES = ["is_cd", "guide_len", "duplex", "up", "plex", "snoop", "snoop_site", "intarna", "intarna_hybrid", "ed_target", "ed_guide",
            "pu_target", "pu_guide", "inter_len", "lc_window", "lc_core", "ase_lc", "ase_overlap", "box_distance"]

# Feature round of 2026-12-02 (bench/extend.py writes these to features_ext.tsv.gz; base stays in features.tsv.gz).
FEATURE_GROUPS = {
    "base": FEATURES,
    "pairmap": ["lc_gu_core", "lc_mm1_core", "n_runs8_core", "lc_flank"],
    "hybrid": ["hyb_bp", "hyb_gu", "hyb_unp_t", "hyb_unp_g", "hyb_loops", "seed_e", "e_loops", "inta_eall", "inta_pe",
               "inta_e2", "inta_n10"],
    "cd_rule": ["cd_plus5_core", "cd_plus5_window", "cd_plus5_D", "cd_plus5_Dp", "cd_mm10",
                "box_d_mm", "box_dp_mm", "box_c_mm", "box_cp_mm"],
    "haca_pocket": ["pocket_core", "pocket_minarm_core", "pocket_hits_core", "pocket_window"],
    "zscore": ["z_inta_t", "z_inta_g", "z_lc_t", "z_lc_g"],
    "specificity": ["site_pct", "site_rank", "guide_pct", "guide_margin"],
}
# features that read one partner only: checked against the shortcut limit, never assumed harmless
SINGLE_SIDE = {"guide only": ["box_d_mm", "box_dp_mm", "box_c_mm", "box_cp_mm", "guide_len"]}
