"""One-pass remote-tar splitter with restart-safe completed members.

Unlike :mod:`download_streaming_tar`, this helper accepts include/skip lists.
It is useful for the competition archive because the HTTP host does not support
range requests: a resumed request must scan from byte zero, but already
completed leading members need not be written again.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import tarfile
import time
import urllib.request


CHUNK = 8 * 1024 * 1024


def drain(source, size: int, label: str, target=None) -> None:
    copied = 0
    started = time.monotonic()
    next_report = 512 * 1024 * 1024
    while copied < size:
        block = source.read(min(CHUNK, size - copied))
        if not block:
            raise EOFError(f"unexpected EOF in {label}: {copied}/{size}")
        if target is not None:
            target.write(block)
        copied += len(block)
        if copied >= next_report or copied == size:
            elapsed = max(time.monotonic() - started, 1e-9)
            verb = "extract" if target is not None else "scan"
            print(
                f"{verb} {label}: {copied / 2**30:.2f}/{size / 2**30:.2f} GiB "
                f"({100 * copied / size:.1f}%, {copied / 2**20 / elapsed:.1f} MiB/s)",
                flush=True,
            )
            next_report += 512 * 1024 * 1024


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("--include", nargs="*", default=[])
    parser.add_argument("--stop-after")
    args = parser.parse_args()
    wanted = set(args.include)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(args.url, headers={"User-Agent": "codex-kaggle-worker/1"})
    with urllib.request.urlopen(request, timeout=180) as response:
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = pathlib.PurePosixPath(member.name).name
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"could not read {member.name}")
                destination = output_dir / name
                should_write = not wanted or name in wanted
                already_complete = destination.exists() and destination.stat().st_size == member.size
                if should_write and not already_complete:
                    partial = destination.with_name(destination.name + ".part")
                    with partial.open("wb") as target:
                        drain(source, member.size, name, target)
                        target.flush()
                        os.fsync(target.fileno())
                    partial.replace(destination)
                    print(f"complete {destination}", flush=True)
                else:
                    reason = "complete" if already_complete else "not requested"
                    print(f"scan through {name} ({reason})", flush=True)
                    drain(source, member.size, name)
                if args.stop_after == name:
                    print(f"stop after {name}", flush=True)
                    return


if __name__ == "__main__":
    main()
