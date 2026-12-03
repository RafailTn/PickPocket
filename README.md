# PickPocket

Predict the RNA targets of box C/D and H/ACA snoRNAs, with binding site and (later) modification. Public data only.

| folder | holds |
|---|---|
| `deps/` | pixi manifests, one per tool set: `deps/core` (pandas, scipy, ViennaRNA, pytest), `deps/chimera` (bowtie2, samtools, bedtools, cutadapt, fastp) |
| `src/` | `pickpocket/` package, `workflow/` scripts, `tests/` |
| `data/` | inputs; only `data/manifests/` is tracked |
| `results/` | generated outputs; only `REPORT.md` files are tracked, never edited by hand |

## Run

```bash
cd deps/core && pixi run test                                   # QC tests (the caller tests skip here)
# caller tests, from the repo root:
PATH=$PWD/deps/chimera/.pixi/envs/default/bin:$PATH PYTHONPATH=src python -m pytest -q src/tests/test_chimera.py -p no:cacheprovider
```

Data, from the repo root (the chimera environment must be on `PATH` for the last two):

```bash
deps/core/.pixi/envs/default/bin/python src/workflow/fetch_runinfo.py                 # data/manifests/runs.tsv
deps/core/.pixi/envs/default/bin/python src/workflow/download_ena.py PRJNA472770 ...   # resumable, MD5-checked
bash src/workflow/build_refs.sh                                                        # data/ref, with checksums
PYTHONPATH=src python src/workflow/run_calls.py PRJNA472770 --kind clash               # CLASH/FLASH
PYTHONPATH=src python src/workflow/run_calls.py PRJNA628878 --kind paris --skip Mouse  # PARIS2
deps/core/.pixi/envs/default/bin/python src/workflow/download_ena.py PRJNA1088448 --runs <runs of data/manifests/snokarr_batch1.tsv>
PYTHONPATH=src python src/workflow/run_calls.py PRJNA1088448 --kind karr               # snoKARR-seq, paired reads
```

Reports, from the repo root with `deps/core` python:

```bash
PYTHONPATH=src python -m pickpocket.qc.run_phd_chimeric                                # results/qc/chimeric_eclip
PYTHONPATH=src python src/workflow/call_phd_eclip.py                                   # our caller on phd's eCLIP reads (read-only)
PYTHONPATH=src python -m pickpocket.qc.run_dataset phd_eclip --title "..." --name chimeric_eclip_our_caller --no-replicate
PYTHONPATH=src python -m pickpocket.qc.run_dataset PRJNA472770 --libs CLASH --title "..." --name clash      # UV only
PYTHONPATH=src python -m pickpocket.qc.run_dataset PRJNA472770 --libs FLASH --title "..." --name flash      # formaldehyde
# PARIS2: several deposits are the same reads (data/manifests/paris2_duplicates.tsv), so drop them and use the merged library
PYTHONPATH=src python src/workflow/run_calls.py paris2_merged --kind paris --merge HEK293_PARIS2_snoRNA_mRNA=SRR11624589,SRR11951629,SRR24883908
PYTHONPATH=src python -m pickpocket.qc.run_dataset PRJNA628878,PRJNA982110,paris2_merged --drop <runs marked drop or merge> --title "..." --name paris2
```

After any of the batteries, the checks across assays:

```bash
PYTHONPATH=src python -m pickpocket.qc.cross_assay                                     # genomic gate, results/qc/cross_assay
PYTHONPATH=src python -m pickpocket.qc.shared_calls PRJNA472770 PRJNA628878,PRJNA982110 PRJNA1088448   # re-deposited libraries
```

## The caller

`pickpocket/chimera`: guide-first. Local alignment to snoRNAs (at least 18 nt) splits each molecule; reads that are one piece
of stable RNA, the genome or a spliced transcript are dropped, judged on the whole read and on the two arms joined. The other
arm goes to rRNA/snRNA/tRNA/snoRNA first, then GRCh38 (unique hits, at least 25 nt). Artefact flags are columns and `usable()`
filters on them. `n_guides` counts distinct guide families tied for best. `guide_near_target` marks a genomic target within
200 kb of any locus of the guide's family (pre-mRNA), and a stable-RNA target with a copy of the guide arm, in sense, within
200 nt (SNORA95 holds 20 nt of 18S). Targets on any snoRNA or scaRNA gene are `snoRNA`, not mRNA or lncRNA.

Paired reads (snoKARR-seq) are merged with fastp (30 nt overlap, at most 10% mismatches) into the sense insert; pairs that do
not overlap are dropped. There is no UMI, so fragments with the same ends and length are one molecule, and calls with the same
arm coordinates are one call. Reads made of three or more ligated pieces are lost, because the target arm must align as one piece.

## QC battery

Every dataset is judged by guide class x target biotype before its calls become labels (`pickpocket/qc`):
1. calls on the guide's own known site, against guides of other families (`known_sites.py`);
2. pairs enriched over a per-library null of guide abundance x site abundance (`abundance.py`). Read count and recurrence
   follow abundance and are never a label. Pairs that are not enriched are unlabelled, not negative;
3. pairing by enrichment tier: duplex rank test and longest-complement test against matched guide swaps and dinucleotide
   shuffles (`duplex.py`). There is no energy cutoff: random 80 x 40 nt pairs already reach about -20 kcal/mol;
4. `chrM` targets as the empirical floor. Guide and mitochondrial RNA are not expected to meet in a cell, but the cause of
   chrM chimeras is not tested here;
5. replication: do sites enriched in one assay recur in another beyond the second assay's own abundance null?

Genomic target arms that share a 20-mer with rRNA are removed first. Chimeric eCLIP (from the phd project, read-only) is a
reference and not a source of labels. Current numbers: `results/qc/*/REPORT.md`. The phd-caller and our-caller eCLIP reports agree on the own-site share and duplex scores. `clash` and `flash` are separate because
FLASH (formaldehyde) behaves like chimeric eCLIP.

## Labels (Phase 3)

```bash
PATH=$PWD/deps/chimera/.pixi/envs/default/bin:$PATH PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.label.build
```

`pickpocket/label` turns the five datasets into one table of guide family x target site units
(`data/processed/labels/units.tsv.gz`, report `results/labels/REPORT.md`):
1. `evidence.py`: one response per study and family x 50-nt bin (strong, weak, none, or missing when the assay had no
   power to see a 4-fold pair), against each assay's own abundance null. CLASH and FLASH are one study.
2. `ds.py`: Dawid-Skene label model, one confusion matrix per study, curated sites as anchors. Gold = curated; Silver =
   posterior >= 0.95 and strong in two studies; Bronze = posterior >= 0.5, weighted. Refitted for every split with anchors
   from training families and targets only (`posteriors_by_split.tsv.gz`).
3. `negatives.py`: swap negatives keep every family and site at 5 negatives per positive; window negatives are GC-matched
   windows of the same RNA. Negatives of curated positives come from all evidence-free pairs; negatives of Silver,
   Bronze and C/D mRNA positives only from `certified` pairs, ones an assay other than chimeric eCLIP could have seen
   and did not (user's rule, 2026-12-02). No negative lies within 100 nt of its own family's curated site.
4. `splits.py`: guide groups (name family plus cd-hit-est 80%) and target blocks (500 nt of 45S, snRNA clusters, genes),
   5 folds each; reserved test families never enter training.
5. `shortcuts.py`: abundance, GC and k-mer baselines on the double-grouped split must stay at AUROC <= 0.60.

Freeze a version before anything reads it (`src/workflow/freeze_labels.py v2`; `--check` rebuilds nothing, it compares
the current build with the frozen one). Versions are never overwritten. v1 is superseded: which windows became window
negatives depended on Python's hash seed (1,237 of 2,175 differ from v2; positives, swap negatives and posteriors do
not); a test checks the window draw under two seeds. v2 is superseded by v3, which applies the negatives rule above and
was rebuilt under a second hash seed with identical outputs. Read v3.

## Benchmark (Phase 4)

```bash
PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.run --version v3
```

`pickpocket/bench` reads only a frozen label version and writes `results/benchmark/{REPORT.md,metrics.tsv,importance.tsv}`:
- `tools.py`: Stage 1 predictors on (whole guide, 201-nt window): RNAduplex, RNAup, RNAplex, IntaRNA and RNAsnoop
  (H/ACA, with RNAplfold accessibility). Outputs are cached by sequence pair in `data/processed/bench/cache/`.
- `features.py`: Stage 2 features (energies, IntaRNA accessibility and region, longest complement, C/D antisense-element
  geometry). No abundance and no position inside the window.
- `run.py`: Stage 0 shortcut models, Stage 1 scores and Stage 2 LightGBM. Each supervised model is trained once per
  double-grouped split, with that split's refitted labels. Metrics are APS and AUROC with intervals over guide groups,
  by class, negative type and tier, plus the held-out assay (snoKARR) and biotype (C/D mRNA) sets.
- Tools run elsewhere (snoGloBe, RIME, ...) are added as `data/processed/bench/<version>/external/<name>.tsv.gz` (pid, score).
- `protocol.py`: what every Stage 2 runner shares (training rows, per-split labels and weights, splits, metrics).
- `automl.py`: AutoGluon (`best_quality`, 10 min per split, its own environment `deps/automl`) under the same protocol;
  its internal bagging holds out families. Run it after `run.py`, then rerun `run.py` to report it next to LightGBM:
  ```bash
  PYTHONPATH=src deps/automl/.pixi/envs/default/bin/python -m pickpocket.bench.automl --version v3
  ```
  On v3 (2026-12-02, about 4 h on 48 cores) it beat LightGBM by +0.020 APS (+0.004 to +0.037, paired) on the primary
  set: 0.59 vs 0.57. The leaderboards are in `results/benchmark/autogluon_models.tsv`. Its predictions are not
  bit-reproducible (threaded fitting under a time limit).

### Feature round (2026-12-02)

New Stage 2 features, published predictors and co-conservation, tested under the same protocol. The frozen
`features.tsv.gz` is not changed; new columns go to separate files joined by pair id.
```bash
PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.extend --version v3        # wave 1 groups
PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.external --version v3 --tool risearch2   # also snoglobe, rime
PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.conservation --version v3  # wave 2
PYTHONPATH=src deps/core/.pixi/envs/default/bin/python -m pickpocket.bench.ablate --version v3        # LightGBM tests
PYTHONPATH=src deps/automl/.pixi/envs/default/bin/python -m pickpocket.bench.automl --version v3 \
    --features results/benchmark/features_all.txt --name AutoGluon_all
```
- `pairing.py`, `extend.py`: runs with GU and one mismatch; IntaRNA hybrid detail; the C/D "+5" rule (duplex through
  the guide nucleotide 5 nt upstream of box D/D'); an H/ACA pocket scanner (pseudouridine 12-16 nt upstream of box
  H/ACA, two arms); z-scores against dinucleotide shuffles; specificity of the site on its RNA and of the guide among the
  catalogue. Sites are scored at the true site position, with at least +-25 nt tolerance, because Gold windows are
  centred on the curated nucleotide and all others on bin midpoints.
- `external.py`, `rime_driver.py`: RIsearch2 2.1 (built from the authors' source), snoGloBe and RIME, each in
  `deps/external/<tool>/` with its own environment; sources, commits and checksums in
  `data/manifests/external_tools.tsv`. snoGloBe trained on snoRNABase rRNA/snRNA sites (our Gold), so it is reported as
  a Stage 1 baseline only. RIME's NT checkpoint comes from InstaDeep's Hugging Face repository (its S3 endpoint is
  unreachable from this server); SHA-256 checked against the repository.
- `conservation.py`: is the human duplex kept between the guide's and the target's orthologs in 8 amniotes (Ensembl
  Mercator-Pecan alignments; rRNA from NCBI aligned with MAFFT in `deps/align`)? Downloads cached in
  `data/raw/conservation/`; rRNA records in `data/manifests/orthologs.tsv`.
- `ablate.py`: the confirmatory test (`all` vs `base`, fixed before results) and descriptive add-one/drop-one runs;
  `results/benchmark/FEATURES.md`.

Results (labels v3, primary set Gold + Silver vs swap negatives; paired APS differences with guide-group resampling):

| Model | APS | C/D | H/ACA | window |
|---|---|---|---|---|
| LightGBM base (19 features) | 0.57 | 0.73 | 0.32 | 0.59 |
| AutoGluon base | 0.59 | 0.74 | 0.35 | 0.62 |
| LightGBM all (58 features) | 0.62 | 0.76 | 0.42 | 0.67 |
| **AutoGluon all** | **0.63** | 0.77 | 0.41 | 0.68 |

- Confirmatory test, LightGBM all vs base: +0.054 (+0.028 to +0.079); C/D +0.033, H/ACA +0.093 (+0.030 to +0.157).
- AutoGluon all vs LightGBM all: +0.008 (-0.007 to +0.022), no clear difference. AutoGluon all vs AutoGluon base: +0.041.
- Curation-bias flag (rule fixed in advance): the gain holds on Gold (+0.055) and is similar but uncertain on Silver
  (+0.052, 20 positives), and absent on Bronze (LightGBM -0.020; AutoGluon all vs base -0.044, -0.085 to -0.002).
- Every group adds a little; largest single additions: H/ACA pocket +0.027, specificity +0.021, C/D +5 rule +0.020,
  published tools +0.017. Specificity (`site_rank`, `guide_pct`) leads the importance.
- Co-conservation adds nothing: all + cocons vs all -0.003 (-0.014 to +0.008).
- Published tools on their own: RIsearch2 0.21 (AUROC 0.64), RIME at chance (0.14, AUROC 0.50), snoGloBe on C/D 0.56
  (longest complement 0.69 on the same units), despite having trained on our Gold.
- Phase 5 bar: AutoGluon all, APS 0.63 (C/D 0.77, H/ACA 0.41).
- Embedding features: deferred to Phase 5 on the GPU host (user decision 2026-12-03).
