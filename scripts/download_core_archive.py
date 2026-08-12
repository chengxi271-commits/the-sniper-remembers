"""Stream the organizer's core tar and retain only requested members.

The source host ignores HTTP ranges, so resuming requires rescanning from byte
zero.  Completed early members are drained without rewriting; requested
members are written atomically.  The large negative raw JSONL can optionally be
piped to a feature extractor in a later phase instead of being stored.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import tarfile
import time
import urllib.request


CHUNK = 8 * 1024 * 1024
DEFAULT_URL = "http://65.21.203.147:48102/half_year_dataset.tar"
DEFAULT_KEEP = {
    "bought_deploy_txs.jsonl.gz",
    "bought_deploy_txs_index.parquet",
    "bought_deployers_activity.parquet",
    "not_bought_deploy_txs_index.parquet",
    "not_bought_deployers_activity.parquet",
}


def consume(source, size: int, target, name: str, action: str) -> None:
    copied = 0
    started = time.monotonic()
    next_report = 512 * 1024 * 1024
    while copied < size:
        block = source.read(min(CHUNK, size - copied))
        if not block:
            raise EOFError(f"unexpected EOF for {name}: {copied}/{size}")
        if target is not None:
            target.write(block)
        copied += len(block)
        if copied >= next_report or copied == size:
            elapsed = max(time.monotonic() - started, 1e-9)
            print(
                f"{action} {name}: {copied / 2**30:.2f}/{size / 2**30:.2f} GiB "
                f"({100 * copied / size:.1f}%, {copied / 2**20 / elapsed:.1f} MiB/s)",
                flush=True,
            )
            next_report += 512 * 1024 * 1024


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--keep", nargs="*", default=sorted(DEFAULT_KEEP))
    parser.add_argument("--stop-after", default="not_bought_deployers_activity.parquet")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    wanted = set(args.keep)
    request = urllib.request.Request(
        args.url, headers={"User-Agent": "codex-kaggle-worker/1"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = pathlib.PurePosixPath(member.name).name
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"could not open {member.name}")
                destination = output / name
                complete = destination.exists() and destination.stat().st_size == member.size
                if name in wanted and not complete:
                    partial = destination.with_name(destination.name + ".part")
                    with partial.open("wb") as target:
                        consume(source, member.size, target, name, "extract")
                        target.flush()
                        os.fsync(target.fileno())
                    partial.replace(destination)
                    print(f"complete {destination}", flush=True)
                else:
                    reason = "already complete" if complete else "not retained"
                    consume(source, member.size, None, name, f"scan ({reason})")
                if name == args.stop_after:
                    print(f"stop after {name}", flush=True)
                    return


if __name__ == "__main__":
    main()
