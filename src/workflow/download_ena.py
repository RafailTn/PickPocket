"""Download FASTQ files from ENA, resumable and MD5-checked.

    python src/workflow/download_ena.py PRJNA472770 [PRJNA...] [--jobs 4] [--runs SRR1,SRR2]

`--runs` limits the download to those runs, fetched in that order. Paired runs are <run>_1 and <run>_2.
Writes data/raw/<project>/<run>.fastq.gz and data/manifests/files.<project>.tsv. A file gets its
final name only after its MD5 matches, so a finished name is always a verified file.
"""
import argparse
import csv
import hashlib
import io
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIELDS = "run_accession,experiment_accession,sample_alias,sample_title,library_layout,instrument_model,read_count,fastq_ftp,fastq_bytes,fastq_md5"
URL = "https://www.ebi.ac.uk/ena/portal/api/filereport?accession={}&result=read_run&fields={}&format=tsv"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def listing(project):
    text = urllib.request.urlopen(URL.format(project, FIELDS), timeout=120).read().decode()
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    out = ROOT / "data/manifests" / f"files.{project}.tsv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["run_accession"]))
    return rows


def fetch(job):
    url, want, size, dest = job
    if dest.exists():
        return dest, "present"
    part = dest.with_suffix(dest.suffix + ".part")
    for _ in range(12):
        subprocess.run(["curl", "-sS", "-f", "-L", "--retry", "5", "--retry-delay", "10", "-C", "-",
                        "-o", str(part), "https://" + url], check=False)
        if part.exists() and part.stat().st_size < size:
            continue                     # dropped connection: resume
        if part.exists() and md5(part) == want:
            part.rename(dest)
            return dest, "ok"
        if part.exists():
            part.unlink()
    return dest, "FAILED"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("projects", nargs="+")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--runs", default="")
    a = p.parse_args()
    want = [r for r in a.runs.split(",") if r]
    jobs, seen = [], set()
    for prj in a.projects:
        d = ROOT / "data/raw" / prj
        d.mkdir(parents=True, exist_ok=True)
        rows = listing(prj)
        if want:
            rows = sorted((r for r in rows if r["run_accession"] in want), key=lambda r: want.index(r["run_accession"]))
        seen |= {r["run_accession"] for r in rows}
        for r in rows:
            if not r["fastq_ftp"]:
                print("no FASTQ at ENA:", prj, r["run_accession"], flush=True)
                continue
            for u, m, b in zip(r["fastq_ftp"].split(";"), r["fastq_md5"].split(";"), r["fastq_bytes"].split(";")):
                jobs.append((u, m, int(b), d / u.rsplit("/", 1)[1]))
    if set(want) - seen:
        sys.exit("runs not in these projects: " + ", ".join(sorted(set(want) - seen)))
    bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for i, (dest, st) in enumerate(ex.map(fetch, jobs), 1):
            bad += st == "FAILED"
            print(f"[{i}/{len(jobs)}] {st} {dest.relative_to(ROOT)}", flush=True)
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
