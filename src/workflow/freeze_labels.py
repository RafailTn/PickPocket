"""Freeze the Phase 3 label table as a version: copies plus a manifest of checksums of outputs, code and inputs.

    PYTHONPATH=src python src/workflow/freeze_labels.py v1            # data/processed/labels/v1/
    PYTHONPATH=src python src/workflow/freeze_labels.py v1 --check    # compare the current build with the frozen one

Phase 4 and later read only a frozen version, never the working files.
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickpocket.paths import DATA, SRC

LABELS = DATA / "processed" / "labels"
OUTPUTS = ["units.tsv.gz", "evidence.tsv.gz", "posteriors_by_split.tsv.gz"]
INPUTS = ["ref/sno.tsv", "ref/sno.fa", "ref/stable.fa", "ref/stable.tsv", "manifests/paris2_duplicates.tsv"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def content(p):
    """Checksum of the decompressed table: gzip headers carry a timestamp, so the .gz bytes change on every build."""
    import gzip
    h = hashlib.sha256()
    with gzip.open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest():
    code = sorted((SRC / "pickpocket").rglob("*.py"))
    usable = sorted((DATA / "processed").glob("*/*.usable.tsv.gz"))
    return {"date": date.today().isoformat(),
            "outputs": {f: content(LABELS / f) for f in OUTPUTS},
            "code": {str(p.relative_to(SRC)): sha(p) for p in code},
            "inputs": {f: sha(DATA / f) for f in INPUTS},
            "usable_calls": {str(p.relative_to(DATA)): sha(p) for p in usable}}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("version")
    a.add_argument("--check", action="store_true")
    a = a.parse_args()
    dst = LABELS / a.version
    if a.check:
        old = json.loads((dst / "MANIFEST.json").read_text())
        new = manifest()
        bad = [f for f in OUTPUTS if old["outputs"][f] != new["outputs"][f]]
        code = [f for f in set(old["code"]) | set(new["code"]) if old["code"].get(f) != new["code"].get(f)]
        print("outputs identical" if not bad else f"outputs DIFFER: {bad}")
        print("code unchanged" if not code else f"code changed since freeze: {sorted(code)}")
        sys.exit(1 if bad else 0)
    if dst.exists():
        sys.exit(f"{dst} exists; versions are never overwritten")
    dst.mkdir(parents=True)
    for f in OUTPUTS:
        shutil.copy2(LABELS / f, dst / f)
    (dst / "MANIFEST.json").write_text(json.dumps(manifest(), indent=1))
    for f in ("REPORT.md", "shortcuts.tsv", "model.json"):
        src = DATA.parent / "results" / "labels" / f
        if src.exists():
            shutil.copy2(src, dst / f)
    print("frozen", dst)


if __name__ == "__main__":
    main()
