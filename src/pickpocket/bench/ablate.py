"""Feature round of 2026-12-02: the new feature groups tested with Stage 2 LightGBM under the frozen benchmark protocol.

    PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.ablate --version v3

Needs run.py, extend.py and external.py outputs for the version. Same rows, labels, weights, splits and metrics as
Stage 2 LightGBM in run.py (protocol.py, run.cross_fit). Rules fixed before any result was seen:
1. Confirmatory test: LightGBM `all` against LightGBM `base` (the 19 features of run.py), paired APS on the swap set
   (primary), then C/D, H/ACA and window negatives.
2. A group enters `all` when its single-side features (one partner only) pass the shortcut limit (AUROC <= 0.60 on the
   swap set, double-grouped), never because of its test results. Add-one and drop-one results are descriptive.
3. A gain on Gold that does not appear on Silver/Bronze is flagged as possible curation bias.
4. The Phase 5 bar becomes the best Stage 2 model; it can only rise.
`external` = RIsearch2 and RIME (no snoRNA or rRNA pairs in their training); snoGloBe trained on snoRNABase sites,
i.e. our Gold, so it is a Stage 1 baseline only. A centre-nucleotide control shows how much the exact centring of
Gold windows alone could give on window negatives (swap negatives share their positive's window).
Writes results/benchmark/{FEATURES.md, features_ablation.tsv, features_paired.tsv, features_all.txt} and
data/processed/bench/<version>/stage2/LightGBM_all.tsv.gz (reported by run.py next to the other Stage 2 models).
"""
import argparse

import numpy as np
import pandas as pd

from ..label.shortcuts import LIMIT
from ..paths import DATA, RESULTS
from .conservation import FEATS as CONS, SINGLE as CONS_SINGLE
from .extend import site_index
from .features import FEATURE_GROUPS, SINGLE_SIDE
from .protocol import FEATURE_TOOLS, eval_sets, load, load_ext, metric, paired
from .run import cross_fit

EXTERNAL = {"risearch2": ["rs2_core", "rs2_window"], "rime": ["rime"]}
PAIRED_SETS = ["swap", "swap, C/D", "swap, H/ACA", "window", "tier gold", "tier silver", "tier bronze"]


def evaluate(w, preds):
    rows = []
    for sname, mask in eval_sets(w).items():
        m = mask.to_numpy()
        y = (w.tier[m] != "negative").to_numpy().astype(int)
        for model, s in preds.items():
            r = metric(y, np.asarray(s)[m], w.group[m].to_numpy())
            if r:
                rows.append({"set": sname, "model": model} | r)
    return pd.DataFrame(rows)


def compare(w, preds, ref="base"):
    rows, sets = [], eval_sets(w)
    for model, s in preds.items():
        if model == ref:
            continue
        for sname in PAIRED_SETS:
            m = sets[sname].to_numpy()
            y = (w.tier[m] != "negative").to_numpy().astype(int)
            if len(set(y)) < 2:
                continue
            rows.append({"set": sname, "model": model} | paired(y, np.asarray(s)[m], np.asarray(preds[ref])[m],
                                                                w.group[m].to_numpy()))
    return pd.DataFrame(rows)


def centre_control(w):
    """One-hot nucleotide at the exact window centre (and +-1): a feature no model may use."""
    off = site_index(w)
    cols = {}
    for d in (-1, 0, 1):
        nt = np.array([t[o + d] if 0 <= o + d < len(t) else "N" for t, o in zip(w.target_seq, off)])
        for b in "ACGT":
            cols[f"c{d}{b}"] = (nt == b).astype(float)
    return pd.DataFrame(cols).to_numpy()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--version", default="v3")
    a = a.parse_args()
    w, post = load(a.version)
    w = load_ext(w, a.version)
    groups = {k: v for k, v in FEATURE_GROUPS.items() if k != "base"}
    groups["external"] = [c for t in FEATURE_TOOLS for c in EXTERNAL[t] if c in w.columns]
    base = FEATURE_GROUPS["base"]
    X = lambda cols: w[cols].to_numpy(float)
    sets = eval_sets(w)

    # shortcut checks (rule 2): single-side features of each group, and the centre control
    checks = []
    for side, cols in SINGLE_SIDE.items():
        for g, gc in list(groups.items()) + [("base", base)]:
            sc = [c for c in cols if c in gc]
            if not sc:
                continue
            p, _ = cross_fit(w, X(sc), post)
            m = sets["swap"].to_numpy()
            r = metric((w.tier[m] != "negative").to_numpy().astype(int), p[m], w.group[m].to_numpy(), n_boot=200)
            checks.append({"group": g, "check": f"{side}: {', '.join(sc)}", "set": "swap", "auroc": r["auroc"],
                           "passes": r["auroc"] <= LIMIT})
    pc, _ = cross_fit(w, centre_control(w), post)
    for sname in ("swap", "window", "window, H/ACA", "window, C/D"):
        m = sets[sname].to_numpy()
        r = metric((w.tier[m] != "negative").to_numpy().astype(int), pc[m], w.group[m].to_numpy(), n_boot=200)
        checks.append({"group": "(control)", "check": "nucleotide at the exact centre +-1", "set": sname,
                       "auroc": r["auroc"], "passes": np.nan})
    checks = pd.DataFrame(checks)
    failed = set(checks[checks.passes == False].group)            # noqa: E712 (NaN rows are controls)
    use = [g for g in groups if g not in failed and groups[g]]
    all_cols = base + [c for g in use for c in groups[g]]

    preds, imp_all = {}, None
    preds["base"], _ = cross_fit(w, X(base), post)
    for g in groups:
        if groups[g]:
            preds[f"base + {g}"], _ = cross_fit(w, X(base + groups[g]), post)
    preds["all"], imp = cross_fit(w, X(all_cols), post)
    imp_all = pd.Series(imp, index=all_cols).sort_values(ascending=False)
    for g in use:
        preds[f"all - {g}"], _ = cross_fit(w, X([c for c in all_cols if c not in groups[g]]), post)
    preds["all, labels shuffled"], _ = cross_fit(w, X(all_cols), post, shuffle=True)
    cons_cols = None
    if all(c in w.columns for c in CONS):                        # wave 2: all + cocons, tested against all
        for side, cols in (("guide only", ["cons_n_guide"]), ("target only", ["cons_n_target"])):
            p, _ = cross_fit(w, X(cols), post)
            m = sets["swap"].to_numpy()
            r = metric((w.tier[m] != "negative").to_numpy().astype(int), p[m], w.group[m].to_numpy(), n_boot=200)
            checks = pd.concat([checks, pd.DataFrame([{"group": "cocons", "check": f"{side}: {cols[0]}", "set": "swap",
                                                       "auroc": r["auroc"], "passes": r["auroc"] <= LIMIT}])])
        if not (checks[checks.group == "cocons"].passes == False).any():   # noqa: E712
            cons_cols = all_cols + CONS
            preds["all + cocons"], _ = cross_fit(w, X(cons_cols), post)
            preds["base + cocons"], _ = cross_fit(w, X(base + CONS), post)

    M = evaluate(w, preds)
    C = compare(w, preds)
    if "all + cocons" in preds:
        C = pd.concat([C, compare(w, {"all": preds["all"], "all + cocons (vs all)": preds["all + cocons"]}, ref="all")])
        (RESULTS / "benchmark" / "features_all_cocons.txt").write_text("\n".join(cons_cols) + "\n")
    rep = RESULTS / "benchmark"
    M.to_csv(rep / "features_ablation.tsv", sep="\t", index=False, float_format="%.4g")
    C.to_csv(rep / "features_paired.tsv", sep="\t", index=False, float_format="%.4g")
    (rep / "features_all.txt").write_text("\n".join(all_cols) + "\n")
    out = DATA / "processed" / "bench" / a.version / "stage2"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"unit": w.unit, "score": preds["all"]}).to_csv(out / "LightGBM_all.tsv.gz", sep="\t", index=False,
                                                                 float_format="%.5g")
    if cons_cols:
        groups["cocons"] = CONS
    report(rep, a.version, groups, use, checks, M, C, imp_all)
    print((rep / "FEATURES.md").read_text())


def report(rep, version, groups, use, checks, M, C, imp):
    def ci(r, k):
        return f"{r[k]:.2f} ({r[k + '_lo']:.2f}-{r[k + '_hi']:.2f})"

    o = [f"# Stage 2 feature round (labels {version})", "",
         "Generated by `pickpocket.bench.ablate`; do not edit by hand. Rules, fixed before any result, are in the module "
         "text: `all` vs `base` is the confirmatory test; groups enter `all` by the shortcut checks only.", "",
         "## 1. Groups", ""]
    o += [f"- `{g}`{'' if g in use else (' (wave 2: tested as all + cocons against all, section 3b)' if g == 'cocons' else ' (left out of all: shortcut check failed)')}: {', '.join(c)}" for g, c in groups.items()]
    o += ["", "## 2. Shortcut checks (LightGBM on the named features only, double-grouped; limit AUROC <= "
          f"{LIMIT:.2f} on swap)", "", "| group | features | set | AUROC | passes |", "|---|---|---|---|---|"]
    o += [f"| {r.group} | {r.check} | {r.set} | {r.auroc:.3f} | {'' if pd.isna(r.passes) else ('yes' if r.passes else 'NO')} |"
          for r in checks.itertuples()]
    o += ["", "## 3. Confirmatory: all against base (paired APS difference, guide-group resampling)", "",
          "| set | APS base | APS all | difference (95% CI) | resamples <= 0 |", "|---|---|---|---|---|"]
    for s in PAIRED_SETS:
        b, x = M[(M.set == s) & (M.model == "base")], M[(M.set == s) & (M.model == "all")]
        c = C[(C.set == s) & (C.model == "all")]
        if len(b) and len(x) and len(c):
            c = c.iloc[0]
            o.append(f"| {s} | {ci(b.iloc[0], 'aps')} | {ci(x.iloc[0], 'aps')} | {c['diff']:+.3f} ({c.lo:+.3f} to "
                     f"{c.hi:+.3f}) | {c.p_le_0:.3f} |")
    v = C[C.model == "all + cocons (vs all)"]
    if len(v):
        o += ["", "## 3b. Wave 2: all + cocons against all (paired APS difference)", "",
              "| set | difference (95% CI) | resamples <= 0 |", "|---|---|---|"]
        o += [f"| {r.set} | {r.diff:+.3f} ({r.lo:+.3f} to {r.hi:+.3f}) | {r.p_le_0:.3f} |" for r in v.itertuples()]
    o += ["", "## 4. Add one group to base, drop one group from all (descriptive)", "",
          "| model | swap APS | C/D | H/ACA | window | gain on swap vs base (95% CI) |", "|---|---|---|---|---|---|"]
    for model in M.model.unique():
        r = {s: M[(M.set == s) & (M.model == model)] for s in ("swap", "swap, C/D", "swap, H/ACA", "window")}
        c = C[(C.set == "swap") & (C.model == model)]
        g = f"{c.iloc[0]['diff']:+.3f} ({c.iloc[0].lo:+.3f} to {c.iloc[0].hi:+.3f})" if len(c) else ""
        o.append(f"| {model} | " + " | ".join(f"{r[s].iloc[0].aps:.3f}" if len(r[s]) else "" for s in r) + f" | {g} |")
    o += ["", "## 5. By tier and held-out sets (base, all)", "", "| set | model | units | positives | APS (95% CI) | AUROC |",
          "|---|---|---|---|---|---|"]
    for s in ("tier gold", "tier silver", "tier bronze", "needs snoKARR", "C/D mRNA (held out)"):
        for model in ("base", "all"):
            v = M[(M.set == s) & (M.model == model)]
            if len(v):
                r = v.iloc[0]
                o.append(f"| {s} | {model} | {r.n:,} | {r.positives} | {ci(r, 'aps')} | {r.auroc:.2f} |")
    o += ["", "## 6. Importance in `all` (share of gain, mean over the 25 splits)", "",
          ", ".join(f"{k} {v:.3f}" for k, v in imp.items()), ""]
    loc = rep / "localisation.tsv"
    if loc.exists():
        L = pd.read_csv(loc, sep="\t")
        o += ["## 7. Localisation on Gold sites (where the C/D rule and the pocket scanner put the modified nucleotide)",
              "", "```", L.to_string(index=False, float_format=lambda v: f"{v:.3f}"), "```", ""]
    (rep / "FEATURES.md").write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
