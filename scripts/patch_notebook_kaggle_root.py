"""Keep the published notebook portable across repo and Kaggle dataset mounts."""

from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path("notebooks/solana_sniper_end_to_end.ipynb")
OLD = '''RUN_MODE = os.environ.get("SOLANA_RUN_MODE", "demo")  # "demo" or "full"
ROOT = Path(os.environ.get("SOLANA_SNIPER_ROOT", Path.cwd()))
if not (ROOT / "scripts").exists() and (ROOT.parent / "scripts").exists():
    ROOT = ROOT.parent
assert RUN_MODE in {"demo", "full"}
print({"run_mode": RUN_MODE, "root": str(ROOT.resolve())})
'''
NEW = '''from pathlib import Path
import json, os, subprocess, sys
import pandas as pd

RUN_MODE = os.environ.get("SOLANA_RUN_MODE", "demo")  # "demo" or "full"

ARTIFACT_DATASET = "chengxixixi/the-sniper-remembers-reproduction-artifacts"

def discover_root():
    explicit = os.environ.get("SOLANA_SNIPER_ROOT")
    candidates = [Path(explicit)] if explicit else []
    candidates += [Path.cwd(), Path.cwd().parent]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates += list(kaggle_input.glob("*/repository_bundle"))
        candidates += list(kaggle_input.glob("*"))
    for candidate in candidates:
        if (candidate / "scripts").exists() and (candidate / "artifacts").exists():
            return candidate
    # Public Kaggle runs can fetch the small, versioned artifact dataset even
    # when the UI attachment is temporarily unavailable to the worker.
    if Path("/kaggle/working").exists():
        import zipfile
        from urllib.request import urlretrieve
        dataset_archive = Path("/kaggle/working/reproduction_artifacts.zip")
        target = Path("/kaggle/working/repository_bundle")
        url = (
            "https://www.kaggle.com/api/v1/datasets/download/"
            + ARTIFACT_DATASET
            + "?datasetVersionNumber=6"
        )
        urlretrieve(url, dataset_archive)
        with zipfile.ZipFile(dataset_archive) as dataset:
            members = [name for name in dataset.namelist() if name.startswith("repository_bundle/")]
            if not members:
                raise FileNotFoundError("Public artifact archive lacks repository_bundle/")
            dataset.extractall(Path("/kaggle/working"), members=members)
        if (target / "scripts").exists() and (target / "artifacts").exists():
            return target
    return Path.cwd()

ROOT = discover_root()
assert RUN_MODE in {"demo", "full"}
print({"run_mode": RUN_MODE, "root": str(ROOT.resolve())})
'''


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][1]["source"])
    if OLD in source:
        source = source.replace(OLD, NEW)
    elif 'ARTIFACT_DATASET = "chengxixixi/the-sniper-remembers-reproduction-artifacts"' in source:
        source = NEW
    elif "def discover_root():" in source:
        source = NEW
    else:
        raise RuntimeError("Notebook bootstrap cell changed unexpectedly")
    notebook["cells"][1]["source"] = source.splitlines(keepends=True)
    # Stable cell IDs avoid nbformat's future MissingIDField hard error.
    for index, cell in enumerate(notebook["cells"]):
        cell.setdefault("id", f"solana-{index:02d}")
    NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
