"""Write data/manifests/runs.tsv: one row per SRA run of the pilot projects (NCBI E-utilities)."""
import csv, io, json, time, urllib.request
from pathlib import Path

B = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PROJECTS = {"PRJNA472770": "CLASH/FLASH (RNA Biol 2025)", "PRJNA628878": "PARIS2 (GSE149493)",
            "PRJNA982110": "PARIS2 snoRNA-tRNA (GSE234598)", "PRJNA1088448": "snoKARR-seq (GSE261702)"}
KEEP = ["Run", "Experiment", "SampleName", "LibraryLayout", "spots", "avgLength", "size_MB", "ScientificName"]


def get(u):
    return urllib.request.urlopen(u, timeout=90).read().decode("utf8", "replace")


rows = []
for prj, label in PROJECTS.items():
    ids = json.loads(get(f"{B}esearch.fcgi?db=sra&retmax=500&retmode=json&term={prj}"))["esearchresult"]["idlist"]
    time.sleep(0.5)
    for r in csv.DictReader(io.StringIO(get(f"{B}efetch.fcgi?db=sra&rettype=runinfo&retmode=text&id={','.join(ids)}"))):
        if r.get("Run", "").startswith(("SRR", "ERR", "DRR")):
            rows.append({"project": prj, "dataset": label} | {k: r[k] for k in KEEP})
    time.sleep(0.5)
out = Path(__file__).resolve().parents[2] / "data" / "manifests" / "runs.tsv"
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
    w.writeheader()
    w.writerows(rows)
print(len(rows), "runs,", round(sum(int(r["size_MB"] or 0) for r in rows) / 1024, 1), "GB")
