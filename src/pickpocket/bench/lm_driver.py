"""RNA language-model embeddings in their own environment (deps/external/rnalm); never imported by pickpocket.

    HF_HOME=deps/external/rnalm/hf deps/external/rnalm/.pixi/envs/default/bin/python -I \
        src/pickpocket/bench/lm_driver.py seqs.tsv outdir --model rnafm [--save] [--threads 24]

seqs.tsv: columns name, seq (DNA or RNA). Models are the MultiMolecule ports on Hugging Face (multimolecule/<model>).
Prints load time and per-sequence embedding time; with --save writes <outdir>/<model>/<name>.npy (last hidden
layer, one row per nucleotide, special tokens removed).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    a = argparse.ArgumentParser()
    a.add_argument("seqs")
    a.add_argument("out")
    a.add_argument("--model", required=True, help="rnafm, ernierna or rinalmo-giga")
    a.add_argument("--threads", type=int, default=24)
    a.add_argument("--save", action="store_true")
    a = a.parse_args()
    import torch
    import multimolecule  # noqa: F401  (registers the model classes with transformers)
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(a.threads)
    t0 = time.time()
    name = f"multimolecule/{a.model}"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    load = time.time() - t0
    n_par = sum(p.numel() for p in model.parameters())
    s = pd.read_csv(a.seqs, sep="\t")
    out = Path(a.out) / a.model
    if a.save:
        out.mkdir(parents=True, exist_ok=True)
    times, lens = [], []
    with torch.inference_mode():
        for r in s.itertuples():
            seq = r.seq.upper().replace("T", "U")
            t = time.time()
            x = tok(seq, return_tensors="pt")
            h = model(**x).last_hidden_state[0]
            times.append(time.time() - t)
            lens.append(len(seq))
            if a.save:
                core = h[1:1 + len(seq)].float().numpy()            # drop <cls>, keep one row per nucleotide
                np.save(out / f"{r.name}.npy", core.astype(np.float16))
    t = np.array(times)
    print(f"{a.model}\tparams {n_par / 1e6:.0f}M\tload {load:.1f} s\tn {len(t)}\tmean length {np.mean(lens):.0f} nt"
          f"\tper sequence {t[1:].mean():.3f} s (first {t[0]:.2f} s)\ttotal {t.sum():.1f} s\thidden {h.shape[-1]}",
          flush=True)


if __name__ == "__main__":
    main()
