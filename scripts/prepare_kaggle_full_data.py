"""Prepare the writable data layout used by the full Kaggle notebook.

The competition mount supplies the positive deployment transaction/index and
the public processed dataset supplies the complete labeled index.  The three
target-wallet files and June candles remain on the organizer's public host.
This helper copies or downloads only missing inputs; raw competition data is
never added to the repository or the compact reproduction dataset.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request


WALLET_BASE = "http://154.12.118.112:48114"
REMOTE_INPUTS = {
    "wallet/5brv79e_activity.parquet": (
        f"{WALLET_BASE}/5brv79e_activity.parquet"
    ),
    "wallet/5brv79e_activity_txs.jsonl.gz": (
        f"{WALLET_BASE}/5brv79e_activity_txs.jsonl.gz"
    ),
    "wallet/5brv79e_activity_txs_index.parquet": (
        f"{WALLET_BASE}/5brv79e_activity_txs_index.parquet"
    ),
    "supplements/mcap_candles.parquet": (
        "http://154.12.118.112:48113/mcap_candles.parquet"
    ),
}
CHUNK_BYTES = 8 * 1024 * 1024


def find_mounted_file(
    input_root: Path,
    name: str,
    *,
    parent_hint: str | None = None,
) -> Path | None:
    """Return the first deterministic exact-name match in Kaggle inputs."""

    if not input_root.exists():
        return None
    candidates = sorted(
        path
        for path in input_root.rglob(name)
        if path.is_file()
        and (parent_hint is None or parent_hint in path.as_posix())
    )
    return candidates[0] if candidates else None


def copy_missing(source: Path, destination: Path) -> str:
    if destination.exists():
        return "existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with source.open("rb") as src, partial.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=CHUNK_BYTES)
    os.replace(partial, destination)
    return "copied"


def gzip_missing(source: Path, destination: Path) -> str:
    if destination.exists():
        return "existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with source.open("rb") as src, gzip.open(partial, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, length=CHUNK_BYTES)
    os.replace(partial, destination)
    return "compressed_from_competition_mount"


def download_missing(url: str, destination: Path) -> str:
    if destination.exists():
        return "existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "solana-sniper-reproduction/1"}
    )
    started = time.monotonic()
    copied = 0
    with urllib.request.urlopen(request, timeout=180) as response:
        expected = int(response.headers.get("Content-Length", "0"))
        with partial.open("wb") as output:
            while True:
                block = response.read(CHUNK_BYTES)
                if not block:
                    break
                output.write(block)
                copied += len(block)
        if expected and copied != expected:
            raise EOFError(
                f"Incomplete download for {destination.name}: "
                f"{copied}/{expected} bytes"
            )
    os.replace(partial, destination)
    print(
        f"downloaded {destination.name}: {copied / 2**30:.2f} GiB "
        f"in {(time.monotonic() - started) / 60:.1f} min",
        flush=True,
    )
    return "downloaded"


def prepare(root: Path, input_root: Path) -> dict[str, object]:
    data = root / "data"
    actions: dict[str, str] = {}

    positive_index_destination = data / "core/bought_deploy_txs_index.parquet"
    positive_index = find_mounted_file(
        input_root, "bought_deploy_txs_index.parquet"
    )
    if positive_index_destination.exists():
        actions["core/bought_deploy_txs_index.parquet"] = "existing"
    elif positive_index is not None:
        actions["core/bought_deploy_txs_index.parquet"] = copy_missing(
            positive_index, positive_index_destination
        )
    else:
        raise FileNotFoundError(
            "Competition mount lacks bought_deploy_txs_index.parquet; "
            "attach solana-sniper-bot-reverse-engineering."
        )

    positive_gzip = find_mounted_file(
        input_root, "bought_deploy_txs.jsonl.gz"
    )
    positive_jsonl = find_mounted_file(
        input_root, "deploy_txs.jsonl", parent_hint="bought_deploy_txs"
    )
    positive_destination = data / "core/bought_deploy_txs.jsonl.gz"
    if positive_destination.exists():
        actions["core/bought_deploy_txs.jsonl.gz"] = "existing"
    elif positive_gzip is not None:
        actions["core/bought_deploy_txs.jsonl.gz"] = copy_missing(
            positive_gzip, positive_destination
        )
    elif positive_jsonl is not None:
        actions["core/bought_deploy_txs.jsonl.gz"] = gzip_missing(
            positive_jsonl, positive_destination
        )
    else:
        raise FileNotFoundError(
            "Competition mount lacks bought_deploy_txs JSONL; attach the "
            "competition source before selecting full mode."
        )

    combined_index = find_mounted_file(input_root, "combined_index.parquet")
    if combined_index is None:
        local_combined = data / "public_processed/combined_index.parquet"
        combined_index = local_combined if local_combined.exists() else None
    if combined_index is None:
        raise FileNotFoundError(
            "combined_index.parquet is missing; attach Kaggle dataset "
            "raghavparasher/solana-sniper-bot-processed."
        )

    for relative, url in REMOTE_INPUTS.items():
        actions[relative] = download_missing(url, data / relative)

    report: dict[str, object] = {
        "root": str(root.resolve()),
        "input_root": str(input_root.resolve()),
        "combined_index": str(combined_index.resolve()),
        "actions": actions,
        "competition_data_redistributed": False,
        "post_deployment_inputs": {
            "mcap_candles": "outcome/backtest only",
            "selected_june_trades": (
                "not prepared here; streamed after the 5,077-token selector "
                "is frozen"
            ),
        },
    }
    report_path = root / "reports/full_mode_data_manifest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    args = parser.parse_args()
    prepare(args.root.resolve(), args.input_root.resolve())


if __name__ == "__main__":
    main()
