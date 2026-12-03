"""RIME on given pairs, in RIME's own environment (deps/external/rime); called by external.py, never imported.

    deps/external/rime/.pixi/envs/default/bin/python src/pickpocket/bench/rime_driver.py pairs.tsv out.tsv workdir

Uses RIME's code unchanged: Nucleotide Transformer 2B5_multi_species embeddings from layer 32 (their
download_embeddings.py settings) and the RIMEfull classifier (their run_inference.py), on CPU. As in their pipeline the
query (here the guide) is cut into 200-nt windows with a 100-nt step; the 200-nt target window is one window; a pair's
score is the best window probability. Only the listed pairs are scored (their wrapper scores every query x target).
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RIME = Path(__file__).resolve().parents[3] / "deps" / "external" / "rime" / "src"
sys.path[:0] = [str(RIME), str(RIME / "NT_dependencies")]


def windows(n, size=200, step=100):
    if n <= size:
        return [(0, n)]
    out = [(s, min(s + size, n)) for s in range(0, n - size + step, step)]
    return [w for w in out if w[1] - w[0] >= 12]


def embed(seqs, emb_dir, batch):
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from nucleotide_transformer.mypretrained import get_pretrained_model
    todo = [(k, s) for k, s in seqs.items() if not (emb_dir / f"{k}.npy").exists()]
    if not todo:
        return
    params, fwd, tok, _ = get_pretrained_model(model_name="2B5_multi_species", mixed_precision=False,
                                               embeddings_layers_to_save=(32,), attention_maps_to_save=(),
                                               max_positions=1000, chkpt_dir=str(RIME / "NT_dependencies" / "checkpoints"))
    fwd = hk.transform(fwd)
    apply = jax.jit(fwd.apply)
    key = jax.random.PRNGKey(0)
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        t = tok.batch_tokenize([s for _, s in part])
        ids = jnp.asarray([b[1] for b in t], dtype=jnp.int32)
        e = np.asarray(apply(params, key, ids)["embeddings_32"])[:, 1:, :]
        mask = np.asarray(ids[:, 1:] != tok.pad_token_id)
        for (k, _), x, m in zip(part, e, mask):
            np.save(emb_dir / f"{k}.npy", x[m])
        print(f"embedded {i + len(part)} / {len(todo)}", flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("pairs")
    a.add_argument("out")
    a.add_argument("work")
    a.add_argument("--batch", type=int, default=8)
    a = a.parse_args()
    import torch
    from models.nt_classifier import build as build_model
    p = pd.read_csv(a.pairs, sep="\t")
    work = Path(a.work)
    emb = work / "embeddings"
    emb.mkdir(parents=True, exist_ok=True)
    names = {s: f"s{k}" for k, s in enumerate(sorted(set(p.guide) | set(p.target)))}
    embed({v: k for k, v in names.items()}, emb, a.batch)
    ckpt = RIME / "checkpoints" / "RIMEfull"
    with open(ckpt / "args.pkl", "rb") as f:
        args = argparse.Namespace(**pickle.load(f))
    args.device = "cpu"
    model = build_model(args)
    model.load_state_dict(torch.load(ckpt / "best_model.pth", map_location="cpu")["model"])
    model.eval()
    torch.set_num_threads(int(os.environ.get("RIME_THREADS", "16")))
    cache = {}
    rows = []
    with torch.no_grad():
        for r in p.itertuples():
            for s in (r.guide, r.target):
                if s not in cache:
                    cache[s] = np.load(emb / f"{names[s]}.npy")
            best = np.nan
            y1, y2 = 0, len(r.target)
            for x1, x2 in windows(len(r.guide)):
                e1 = cache[r.guide][x1 // 6:x2 // 6]
                e2 = cache[r.target][y1 // 6:y2 // 6]
                t1 = torch.as_tensor(e1).unsqueeze(0).transpose(1, 2)
                t2 = torch.as_tensor(e2).unsqueeze(0).transpose(1, 2)
                prob = model(t1, t2).softmax(-1)[0, 1].item()
                best = prob if np.isnan(best) else max(best, prob)
            rows.append({"pid": r.pid, "rime": best})
    pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
