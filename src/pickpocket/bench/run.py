"""Phase 4 benchmark: Stage 0 shortcuts, Stage 1 published predictors, Stage 2 LightGBM, on one frozen label version.

    PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.run [--version v1]

Writes data/processed/bench/<version>/{pairs,scores,features,predictions}.tsv.gz and results/benchmark/REPORT.md.
Scores of tools run elsewhere (snoGloBe, RIME, ...) are picked up from data/processed/bench/<version>/external/*.tsv.gz
(columns pid, score; higher = stronger interaction).

Protocol (plan 4). Primary: stable RNA, Gold + Silver against swap negatives; APS and AUROC pooled over the 25
double-grouped test cells (family fold i AND target fold j), intervals from resampling guide groups. Unsupervised tools
need no training, so their pooled score covers the same units. Supervised models are trained on the training cell
of each split with that split's labels (posteriors refitted without the test families' and targets' anchors; Bronze
weighted by its posterior) and score only their test cell. Secondary: window negatives, each tier on its own,
unseen family only, unseen target only, the held-out assay (labels without snoKARR, tested on the units that need it),
and the held-out biotype (C/D mRNA, never trained on). Curated sites were partly assigned by complementarity, so
complementarity tools have an edge on Gold that Silver and Bronze do not give them.
"""
import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss

from ..label import shortcuts as SC
from ..paths import DATA, RESULTS
from . import features as F, tools as T
from .protocol import STABLE, eval_sets, labels, metric, paired, prepare, splits

TOOLS = {"RNAduplex": "duplex", "RNAup": "up", "RNAplex": "plex", "IntaRNA": "intarna",
         "RNAsnoop at site (H/ACA)": "snoop_site", "RNAsnoop, best in window (H/ACA)": "snoop",
         "longest complement": "lc_core"}
CACHE = DATA / "processed" / "bench" / "cache"
RUNNERS = {"duplex": T.duplex, "up": T.up, "plex": T.plex, "intarna": T.intarna, "snoop": T.snoop}
SHORTCUTS = SC.SHORTCUTS


def lgbm(seed=0):
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1,
                          deterministic=True, force_row_wise=True, n_jobs=8)    # same predictions on every run


def cross_fit(u, X, post, setting="double", variant="full", shuffle=False, seed=0):
    """Out-of-fold predictions for every non-reserved unit, and mean gain importance."""
    pred = np.full(len(u), np.nan)
    imp = np.zeros(X.shape[1])
    rng = np.random.default_rng(seed)
    for i, j, tr, te in splits(u, setting):
        y, w = labels(u, post, i, j, variant)
        tr = (tr & y.notna() & u.biotype.isin(STABLE)).to_numpy()
        te = te.to_numpy()
        if not te.any() or y[tr].nunique() < 2:
            continue
        yt = y[tr].to_numpy()
        if shuffle:
            yt = rng.permutation(yt)
        m = lgbm(seed)
        m.fit(X[tr], yt, sample_weight=w[tr].to_numpy())
        pred[te] = m.predict_proba(X[te])[:, 1]
        imp += m.booster_.feature_importance("gain")
    return pred, imp / max(imp.sum(), 1e-9)


def score(pairs, workers, runners=RUNNERS):
    """Tool outputs per pair, cached by (guide, target) across label versions in data/processed/bench/cache/<tool>.tsv.gz.
    A pair the tool ran on but reported nothing for is kept with NaN, so it is not rerun."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = pairs[["pid"]].copy()
    for tool, fn in runners.items():
        todo = pairs[pairs.cls == "H/ACA"] if tool == "snoop" else pairs
        todo = todo[["pid", "guide", "target"]]
        f = CACHE / f"{tool}.tsv.gz"
        old = pd.read_csv(f, sep="\t") if f.exists() else pd.DataFrame(columns=["guide", "target"])
        new = todo.merge(old[["guide", "target"]], on=["guide", "target"], how="left", indicator=True)
        new = todo[(new._merge == "left_only").to_numpy()]
        if len(new):
            r = fn(new, workers)
            r["pid"] = r.pid.astype(int)
            old = pd.concat([old, new.merge(r, on="pid", how="left").drop(columns="pid")], ignore_index=True)
            old.to_csv(f, sep="\t", index=False, float_format="%.5g")
            print(f"{tool}: {len(new)} pairs scored", flush=True)
        out = out.merge(todo.merge(old, on=["guide", "target"], how="left").drop(columns=["guide", "target"]), on="pid", how="left")
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--version", default="v1")
    a.add_argument("--workers", type=int, default=32)
    a = a.parse_args()
    lab = DATA / "processed" / "labels" / a.version
    out = DATA / "processed" / "bench" / a.version
    rep = RESULTS / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    u = pd.read_csv(lab / "units.tsv.gz", sep="\t", keep_default_na=False, na_values=[""])
    bs = pd.read_csv(lab / "posteriors_by_split.tsv.gz", sep="\t")
    pairs = u[["guide_seq", "target_seq", "cls"]].drop_duplicates().reset_index(drop=True)
    pairs["pid"] = np.arange(len(pairs))
    pairs = pairs.rename(columns={"guide_seq": "guide", "target_seq": "target"})
    u = u.merge(pairs.rename(columns={"guide": "guide_seq", "target": "target_seq"}), on=["guide_seq", "target_seq", "cls"], how="left")
    pairs.to_csv(out / "pairs.tsv.gz", sep="\t", index=False)
    scores = score(pairs, a.workers)
    scores.to_csv(out / "scores.tsv.gz", sep="\t", index=False, float_format="%.5g")
    F.build(pairs, scores).to_csv(out / "features.tsv.gz", sep="\t", index=False, float_format="%.5g")
    feats = pd.read_csv(out / "features.tsv.gz", sep="\t")      # as written: every Stage 2 runner sees the same values
    u = u.merge(feats, on="pid", how="left")
    ext = {f.name.split(".")[0]: pd.read_csv(f, sep="\t") for f in sorted((out / "external").glob("*.tsv.gz"))}
    for name, e in ext.items():
        u[f"ext_{name}"] = u.pid.map(e.set_index("pid").score)

    w, post = prepare(u, bs)
    X = w[F.FEATURES].to_numpy(float)
    pred = {}
    for setting in ("double", "family", "target"):
        pred[f"Stage 2 LightGBM [{setting}]"], imp = cross_fit(w, X, post, setting)
        if setting == "double":
            importance = pd.Series(imp, index=F.FEATURES).sort_values(ascending=False)
    pred["Stage 2 LightGBM, labels shuffled"], _ = cross_fit(w, X, post, "double", shuffle=True)
    pred["Stage 2 LightGBM, labels without snoKARR"], _ = cross_fit(w, X, post, "double", variant="no_snokarr")
    sf = SC.features(w)
    for name in SHORTCUTS:
        pred[f"Stage 0 {name}"], _ = cross_fit(w, sf[name], post, "double")
    for name, col in TOOLS.items():
        v = w[col].astype(float)
        if col == "intarna":
            v = v.fillna(0.0)                                   # no interaction reported (no seed): 0 kcal/mol
        elif col.startswith("snoop"):
            v = v.where(w.cls != "H/ACA", v.fillna(0.0))        # H/ACA tool: C/D pairs stay unscored
        pred[f"Stage 1 {name}"] = (v if col == "lc_core" else -v).to_numpy()
    for name in ext:
        pred[f"Stage 1 {name}"] = w[f"ext_{name}"].to_numpy(float)
    # other Stage 2 models trained under the same protocol elsewhere (automl.py): out-of-fold scores per unit
    stage2 = sorted((out / "stage2").glob("*.tsv.gz"))
    for f in stage2:
        e = pd.read_csv(f, sep="\t")
        pred[f"Stage 2 {f.name.split('.')[0]} [double]"] = w.unit.map(e.set_index("unit").score).to_numpy(float)
    P = pd.DataFrame(pred)
    pd.concat([w[["unit", "pid"]], P], axis=1).to_csv(out / "predictions.tsv.gz", sep="\t", index=False, float_format="%.5g")

    rows = []
    for sname, mask in eval_sets(w).items():
        m = mask.to_numpy()
        y = (w.tier[m] != "negative").to_numpy().astype(int)
        g = w.group[m].to_numpy()
        for model, s in pred.items():
            r = metric(y, np.asarray(s)[m], g)
            if r:
                rows.append({"set": sname, "model": model} | r)
    M = pd.DataFrame(rows)
    comp = []
    sets = eval_sets(w)
    for sname in ("swap", "swap, C/D", "swap, H/ACA", "window"):
        m = sets[sname].to_numpy()
        y = (w.tier[m] != "negative").to_numpy().astype(int)
        full = M[(M.set == sname) & M.model.str.startswith("Stage 1")]
        full = full[full.n == m.sum()]                          # tools that score every unit of the set (not snoGloBe)
        s1 = full.sort_values("aps").model.iloc[-1]
        r = paired(y, np.asarray(pred["Stage 2 LightGBM [double]"])[m], np.asarray(pred[s1])[m], w.group[m].to_numpy())
        comp.append({"set": sname, "best Stage 1": s1} | r)
    comp = pd.DataFrame(comp)
    comp.to_csv(rep / "stage2_vs_stage1.tsv", sep="\t", index=False, float_format="%.4g")
    others = []
    for f in stage2:
        name = f"Stage 2 {f.name.split('.')[0]} [double]"
        for sname in ("swap", "swap, C/D", "swap, H/ACA", "window"):
            m = sets[sname].to_numpy()
            y = (w.tier[m] != "negative").to_numpy().astype(int)
            r = paired(y, np.asarray(pred[name])[m], np.asarray(pred["Stage 2 LightGBM [double]"])[m], w.group[m].to_numpy())
            others.append({"set": sname, "model": name} | r)
    others = pd.DataFrame(others)
    if len(others):
        others.to_csv(rep / "stage2_vs_lightgbm.tsv", sep="\t", index=False, float_format="%.4g")
    M.to_csv(rep / "metrics.tsv", sep="\t", index=False, float_format="%.4g")
    importance.to_csv(rep / "importance.tsv", sep="\t", header=["gain_share"], float_format="%.4g")
    m = eval_sets(w)["swap"].to_numpy()
    p2 = pred["Stage 2 LightGBM [double]"][m]
    y2 = (w.tier[m] != "negative").to_numpy().astype(int)
    ok = ~np.isnan(p2)
    cal = {"brier": brier_score_loss(y2[ok], p2[ok]), "mean_pred": p2[ok].mean(), "prevalence": y2[ok].mean()}
    report(M, importance, cal, rep, a.version, sorted(ext), comp, others)
    print(open(rep / "REPORT.md").read())


def _ci(r, k):
    return f"{r[k]:.2f} ({r[k + '_lo']:.2f}-{r[k + '_hi']:.2f})"


def report(M, importance, cal, rep, version, ext, comp, others):
    o = [f"# Phase 4 benchmark (labels {version})", "",
         "Generated by `pickpocket.bench.run`; do not edit by hand. Protocol: module text of `pickpocket/bench/run.py`. "
         "APS = average precision (primary), AUROC; intervals resample guide groups; `recall at 5% FDR` is the largest recall "
         "with precision >= 0.95.", ""]

    def table(sets, models=None, title=""):
        v = M[M.set.isin(sets)]
        if models:
            v = v[v.model.isin(models)]
        o.extend([title, "", "| set | model | units | positives | prevalence | APS (95% CI) | AUROC (95% CI) | recall at 5% FDR |",
                  "|---|---|---|---|---|---|---|---|"])
        for r in v.itertuples():
            d = r._asdict()
            o.append(f"| {r.set} | {r.model} | {r.n:,} | {r.positives} | {r.prevalence:.3f} | {_ci(d, 'aps')} | {_ci(d, 'auroc')} | {r.recall_at_5fdr:.2f} |")
        o.append("")
    main_models = [m for m in M.model.unique() if "[family]" not in m and "[target]" not in m and "without snoKARR" not in m]
    table(["swap"], main_models, "## 1. Primary: Gold + Silver against swap negatives, double-grouped")
    o += ["Stage 2 against the best Stage 1 model of each set (chosen after the fact, which favours Stage 1); paired "
          "resampling of guide groups:", "", "| set | best Stage 1 | APS difference (95% CI) | resamples with difference <= 0 |",
          "|---|---|---|---|"]
    o += [f"| {r.set} | {r.best_stage_1} | {r.diff:+.3f} ({r.lo:+.3f} to {r.hi:+.3f}) | {r.p_le_0:.3f} |"
          for r in comp.rename(columns={"best Stage 1": "best_stage_1"}).itertuples()] + [""]
    if len(others):
        o += ["Other Stage 2 models against Stage 2 LightGBM, paired as above:", "",
              "| set | model | APS difference (95% CI) | resamples with difference <= 0 |", "|---|---|---|---|"]
        o += [f"| {r.set} | {r.model} | {r.diff:+.3f} ({r.lo:+.3f} to {r.hi:+.3f}) | {r.p_le_0:.3f} |" for r in others.itertuples()]
        o += [""]
    table(["swap, C/D", "swap, H/ACA"], main_models, "## 2. By class")
    table(["window"], main_models, "## 3. Window negatives (other GC-matched windows of the same RNA)")
    best = ["Stage 2 LightGBM [double]"] + [m for m in M.model.unique() if m.startswith("Stage 2 ") and "LightGBM" not in m] + ["Stage 1 IntaRNA", "Stage 1 RNAup", "Stage 1 longest complement",
            "Stage 1 RNAsnoop at site (H/ACA)"] + \
           [f"Stage 1 {e}" for e in ext]
    table(["tier gold", "tier silver", "tier bronze"], best, "## 4. Each tier against the negatives made from its own sites")
    table(["swap"], [m for m in M.model.unique() if m.startswith("Stage 2 LightGBM [")], "## 5. Unseen family, unseen target, both")
    table(["needs snoKARR"], best + ["Stage 2 LightGBM, labels without snoKARR"],
          "## 6. Held-out assay: units whose label needs snoKARR (posterior < 0.5 without it)")
    table(["C/D mRNA (held out)"], best, "## 7. Held-out biotype: C/D mRNA candidates (Bronze, weights ignored) against their swap negatives")
    o += ["## 8. Stage 2 feature importance (share of gain, mean over the 25 splits)", "",
          ", ".join(f"{k} {v:.2f}" for k, v in importance.items()), "",
          f"Calibration on the primary set: Brier {cal['brier']:.3f}; mean prediction {cal['mean_pred']:.3f} against prevalence "
          f"{cal['prevalence']:.3f}.", "",
          "## 9. How the tools were run", "",
          "- Every tool sees the same pair: the whole guide against the 201-nt target window. Energies are scored as "
          "-energy (higher = stronger); IntaRNA pairs without a seed are scored 0 kcal/mol.",
          "- RNAup `-b` (default maximal interaction length 25); RNAplex defaults; RNAduplex through the ViennaRNA Python "
          "API; IntaRNA 3 defaults (seed 7 bp, accessibility of both partners).",
          "- RNAsnoop: the guide is cut after its H box (ANANNA nearest the middle) into two hairpins, each ending with its "
          "box; target accessibility from RNAplfold (-W 80 -L 40 -u 30 -O), as its authors recommend. `at site` = best hit "
          "with the predicted pseudouridine within 5 nt of the window centre (the curated site; swap negatives share the "
          "window); `best in window` ignores the position. On 400 curated sites against their swap negatives, tolerances "
          "0-100 nt with and without accessibility gave AUROC 0.45-0.58.",
          "- Longest complement: longest uninterrupted Watson-Crick run (no GU) between the guide and the central 100 nt.",
          "- Curated sites were partly assigned from complementarity, so complementarity scores have an edge on Gold.",
          "- Published predictors run here (user approval 2026-12-02; `bench/external.py`, sources and checksums in "
          "`data/manifests/external_tools.tsv`): RIsearch2 2.1 (best duplex energy overlapping the central 100 nt), "
          "snoGloBe (C/D only; best 13-nt window score overlapping the central 100 nt) and RIME (RIMEfull, best guide "
          "window probability). snoGloBe was trained on snoRNABase rRNA/snRNA interactions, which are our Gold, so its "
          "row is optimistic and it is not used as a feature; it is also left out of the best-Stage-1 comparison, which "
          "takes only tools that score every unit of the set. RIME scores pairs at chance here.",
          "- Not run: PLEXY (download site failed TLS verification).",
          "- Stage 2 `_all` models use the 58 features of the 2026-12-02 feature round (`results/benchmark/FEATURES.md`).", ""]
    (rep / "REPORT.md").write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
