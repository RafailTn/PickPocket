"""Project paths. Everything resolves from the repository root, never from the cwd."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("PICKPOCKET_ROOT", Path(__file__).resolve().parents[2]))
DEPS, SRC, DATA, RESULTS = (ROOT / d for d in ("deps", "src", "data", "results"))
