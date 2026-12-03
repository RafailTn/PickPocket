"""Stage 2 AutoML baseline: AutoGluon tabular on the Stage 2 features, under the benchmark protocol.

    PYTHONPATH=src deps/automl/.pixi/envs/default/bin/python -m pickpocket.bench.automl --version v3
    (then rerun pickpocket.bench.run, which reports it next to LightGBM)

Same rows, labels, weights, features and 25 double-grouped splits as Stage 2 LightGBM (`protocol.py`); needs the
features run.py wrote for the version. Inside each training cell AutoGluon bags and stacks over the training cell's
four family folds (`groups`, leave-one-group-out), so its own validation also holds out families; dynamic stacking is
off because its hold-out is a random split. The test cell is never seen. Weights are rescaled to sum to the number of
rows, as AutoGluon expects; evaluation inside AutoGluon is unweighted average precision.

Writes data/processed/bench/<version>/stage2/AutoGluon.tsv.gz (unit, score) and results/benchmark/autogluon_models.tsv
(leaderboard of every split). Not bit-reproducible: fitting is threaded and bounded by a time limit.
"""
import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from ..paths import DATA, RESULTS
from .features import FEATURES
from .protocol import STABLE, labels, load, load_ext, splits


def fit_split(w, post, i, j, tr, te, args, tmp, cols=FEATURES):
    y, wt = labels(w, post, i, j)
    tr = (tr & y.notna() & w.biotype.isin(STABLE)).to_numpy()
    te = te.to_numpy()
    d = w.loc[tr, cols].copy()
    d["y"] = y[tr].astype(int).to_numpy()
    d["weight"] = wt[tr].to_numpy() * tr.sum() / wt[tr].sum()
    d["fold"] = w.fam_fold[tr].to_numpy()
    path = tmp / f"{i}_{j}"
    m = TabularPredictor(label="y", problem_type="binary", eval_metric="average_precision", sample_weight="weight",
                         groups="fold", path=str(path), verbosity=args.verbosity)
    m.fit(d, presets=args.presets, time_limit=args.time_limit, dynamic_stacking=False, num_cpus=args.cpus, num_gpus=0)
    p = m.predict_proba(w.loc[te, cols])[m.positive_class].to_numpy()
    lb = m.leaderboard(silent=True)[["model", "score_val", "fit_time", "stack_level"]].assign(fam_fold=i, tgt_fold=j)
    shutil.rmtree(path, ignore_errors=True)
    return te, p, lb


def short_ray_tmp():
    """Ray keeps Unix sockets in its temp dir and their paths may not exceed 107 bytes, which the RAID temp path does.
    Point Ray at a short /tmp symlink to a RAID folder, so nothing large lands on the small root volume."""
    real = DATA / "work" / "tmp" / "ray"
    real.mkdir(parents=True, exist_ok=True)
    link = Path(f"/tmp/ray_{os.getuid()}_pp")
    if not link.is_symlink():
        link.symlink_to(real)
    os.environ["RAY_TMPDIR"] = str(link)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--version", default="v3")
    a.add_argument("--presets", default="best_quality")
    a.add_argument("--time-limit", type=float, default=600, help="seconds per split")
    a.add_argument("--cpus", type=int, default=48)
    a.add_argument("--only", default="", help="test one split, e.g. 0,0 (nothing is written)")
    a.add_argument("--verbosity", type=int, default=1)
    a.add_argument("--features", default="", help="file with one feature per line (ablate.py writes results/benchmark/features_all.txt); default: the 19 base features")
    a.add_argument("--name", default="AutoGluon", help="output name: stage2/<name>.tsv.gz")
    a = a.parse_args()
    short_ray_tmp()
    w, post = load(a.version)
    cols = FEATURES
    if a.features:
        w = load_ext(w, a.version)
        cols = Path(a.features).read_text().split()
    tmp = DATA / "work" / "tmp" / "autogluon" / a.version / a.name
    tmp.mkdir(parents=True, exist_ok=True)
    pred, boards = np.full(len(w), np.nan), []
    for i, j, tr, te in splits(w, "double"):
        if a.only and (i, j) != tuple(int(x) for x in a.only.split(",")):
            continue
        t0 = time.time()
        idx, p, lb = fit_split(w, post, i, j, tr, te, a, tmp, cols)
        pred[idx] = p
        boards.append(lb)
        kinds = sorted(set(lb.model.str.split("_").str[0]))
        print(f"split {i},{j}: {idx.sum()} test units, {time.time() - t0:.0f} s, best {lb.model.iloc[0]} "
              f"(validation APS {lb.score_val.iloc[0]:.3f}); {len(lb)} models: {', '.join(kinds)}", flush=True)
    if a.only:
        print(boards[0].head(15).to_string())
        return
    out = DATA / "processed" / "bench" / a.version / "stage2"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"unit": w.unit, "score": pred}).to_csv(out / f"{a.name}.tsv.gz", sep="\t", index=False, float_format="%.5g")
    (RESULTS / "benchmark").mkdir(parents=True, exist_ok=True)
    pd.concat(boards).to_csv(RESULTS / "benchmark" / ("autogluon_models.tsv" if a.name == "AutoGluon" else f"autogluon_models_{a.name}.tsv"), sep="\t", index=False, float_format="%.4g")
    print("wrote", out / f"{a.name}.tsv.gz")


if __name__ == "__main__":
    main()
