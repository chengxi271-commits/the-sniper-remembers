"""Stream a remote tar archive to disk without retaining the tar itself.

The competition's core archive is an uncompressed 41.5 GB tar served by a
minimal HTTP server without byte-range support.  Streaming extraction keeps
disk use bounded and writes each member atomically through a ``.part`` file.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import tarfile
import time
import urllib.request


CHUNK = 8 * 1024 * 1024


def copy_member(src, dst, size: int, label: str) -> None:
    copied = 0
    started = time.monotonic()
    next_report = 256 * 1024 * 1024
    while copied < size:
        block = src.read(min(CHUNK, size - copied))
        if not block:
            raise EOFError(f"unexpected EOF while reading {label}: {copied}/{size}")
        dst.write(block)
        copied += len(block)
        if copied >= next_report or copied == size:
            elapsed = max(time.monotonic() - started, 1e-9)
            mib_s = copied / 2**20 / elapsed
            print(
                f"{label}: {copied / 2**30:.2f}/{size / 2**30:.2f} GiB "
                f"({100 * copied / size:.1f}%, {mib_s:.1f} MiB/s)",
                flush=True,
            )
            next_report += 256 * 1024 * 1024


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output_dir", type=pathlib.Path)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(args.url, headers={"User-Agent": "codex-kaggle-worker/1"})
    with urllib.request.urlopen(request, timeout=180) as response:
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                # The published archive contains only flat filenames.  Strip
                # any path component so an unexpected header cannot escape the
                # requested output directory.
                name = pathlib.PurePosixPath(member.name).name
                destination = output_dir / name
                partial = destination.with_name(destination.name + ".part")
                if destination.exists() and destination.stat().st_size == member.size:
                    print(f"skip complete {name} ({member.size} bytes)", flush=True)
                    continue
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"could not open tar member {member.name}")
                print(f"extract {name} ({member.size} bytes)", flush=True)
                with partial.open("wb") as target:
                    copy_member(source, target, member.size, name)
                    target.flush()
                    os.fsync(target.fileno())
                partial.replace(destination)
                print(f"complete {destination}", flush=True)


if __name__ == "__main__":
    main()
