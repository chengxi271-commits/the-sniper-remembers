"""Assemble the human handoff without copying competition data.

The bundle is intentionally local.  Publishing the repository/notebook and
submitting the Kaggle Writeup remain explicit human actions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_NOTEBOOK_URL = (
    "https://www.kaggle.com/code/chengxixixi/the-sniper-remembers-end-to-end"
)
PUBLIC_ARTIFACT_DATASET_URL = (
    "https://www.kaggle.com/datasets/chengxixixi/"
    "the-sniper-remembers-reproduction-artifacts"
)

PUBLIC_GITIGNORE = """# Local dependencies and competition data
.tools/
.cache/
.venv/
data/
external/
metadata/
kaggle_logs/
kaggle_publish/

# Python caches
__pycache__/
*.py[cod]
"""

REPOSITORY_PATHS = [
    Path(".gitignore"),
    Path("README.md"),
    Path("LICENSE"),
    Path("requirements.txt"),
    Path("competition"),
    Path("notebooks"),
    Path("reports"),
    Path("scripts"),
]

COMPACT_ARTIFACTS = [
    Path("artifacts/part1/metrics.json"),
    Path("artifacts/part1/01_entry_size_distribution.png"),
    Path("artifacts/part1/02_deployment_to_buy_latency.png"),
    Path("artifacts/part1/06_realized_equity_and_drawdown.png"),
    Path("artifacts/part1/jito_position_summary.json"),
    Path("artifacts/part1/07_jito_position.png"),
    Path("artifacts/models/memory_baseline/metrics.json"),
    Path("artifacts/models/intrinsic_residual/metrics.json"),
    Path("artifacts/models/intrinsic_residual/frozen_candidate.json"),
    Path("artifacts/models/intrinsic_residual/may_model_split_gain_importance.csv"),
    Path("artifacts/models/gated_ensemble/metrics.json"),
    Path("artifacts/part2/permutation_importance_top10.png"),
    Path("artifacts/part2/intrinsic_split_gain_top10.png"),
    Path("artifacts/part3/summary.json"),
    Path("artifacts/part3_replica/summary.json"),
    Path("artifacts/part3_replica/head_to_head_delay.png"),
    Path("artifacts/part3_trade_replay/summary.json"),
    Path("artifacts/part3_trade_replay/replay_metrics.csv"),
    Path("artifacts/part3_trade_replay/literal_slot_replay.png"),
]


def copy_item(source: Path, destination: Path) -> None:
    if source.is_dir():
        shutil.copytree(
            source,
            destination,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "current_state.md"),
        )
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "submission")
    parser.add_argument("--allow-placeholders", action="store_true")
    args = parser.parse_args()

    output = args.output.resolve()
    writeup = output / "writeup.md"
    text = writeup.read_text(encoding="utf-8")
    placeholders = [
        marker
        for marker in ("[PUBLIC_REPOSITORY_URL]", "[PUBLIC_NOTEBOOK_URL]")
        if marker in text
    ]
    if placeholders and not args.allow_placeholders:
        raise RuntimeError(
            "Publication URLs are unresolved: " + ", ".join(placeholders)
        )

    repo = output / "repository"
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)

    copied: list[str] = []
    for relative in REPOSITORY_PATHS:
        source = ROOT / relative
        if not source.exists():
            raise FileNotFoundError(source)
        copy_item(source, repo / relative)
        if source.is_file():
            copied.append(relative.as_posix())

    # Compact, non-data artifacts are intentional public notebook inputs.  The
    # workspace ignore file excludes all generated artifacts, so replace it in
    # the publication copy rather than silently dropping the demo payload when
    # the human initializes the public repository.
    (repo / ".gitignore").write_text(PUBLIC_GITIGNORE, encoding="utf-8")

    for relative in COMPACT_ARTIFACTS:
        source = ROOT / relative
        if not source.exists():
            # Literal-slot replay artifacts are added late; only declared
            # existing artifacts enter the bundle.
            continue
        copy_item(source, repo / relative)
        copied.append(relative.as_posix())

    notebook_copy = output / "solana_sniper_end_to_end.ipynb"
    shutil.copy2(ROOT / "notebooks/solana_sniper_end_to_end.ipynb", notebook_copy)

    archive = output / "repository_bundle.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(repo.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(repo).as_posix())

    manifest = {
        "writeup": "writeup.md",
        "notebook": notebook_copy.name,
        "public_notebook_url": PUBLIC_NOTEBOOK_URL,
        "public_notebook_status": "complete",
        "public_artifact_dataset_url": PUBLIC_ARTIFACT_DATASET_URL,
        "repository_archive": archive.name,
        "repository_archive_bytes": archive.stat().st_size,
        "publication_placeholders": placeholders,
        "competition_data_included": False,
        "compact_artifacts": copied,
    }
    (output / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
