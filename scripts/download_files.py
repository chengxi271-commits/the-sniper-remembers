"""Download one or more HTTP files atomically with lightweight progress."""

from __future__ import annotations

import argparse
import os
import pathlib
import time
import urllib.parse
import urllib.request


CHUNK = 8 * 1024 * 1024


def download(url: str, output_dir: pathlib.Path) -> None:
    name = pathlib.PurePosixPath(urllib.parse.urlparse(url).path).name
    if not name:
        raise ValueError(f"URL has no filename: {url}")
    destination = output_dir / name
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "codex-kaggle-worker/1"})
    with urllib.request.urlopen(request, timeout=180) as response:
        size = int(response.headers.get("Content-Length", "0"))
        if destination.exists() and size and destination.stat().st_size == size:
            print(f"skip complete {destination} ({size} bytes)", flush=True)
            return
        copied = 0
        started = time.monotonic()
        next_report = 256 * 1024 * 1024
        with partial.open("wb") as target:
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                target.write(block)
                copied += len(block)
                if copied >= next_report or (size and copied == size):
                    elapsed = max(time.monotonic() - started, 1e-9)
                    print(
                        f"{name}: {copied / 2**30:.2f}"
                        f"/{size / 2**30:.2f} GiB "
                        f"({100 * copied / size:.1f}%" if size else "",
                        f", {copied / 2**20 / elapsed:.1f} MiB/s)",
                        flush=True,
                    )
                    next_report += 256 * 1024 * 1024
            if size and copied != size:
                raise EOFError(f"unexpected EOF for {url}: {copied}/{size}")
            target.flush()
            os.fsync(target.fileno())
        partial.replace(destination)
        print(f"complete {destination} ({copied} bytes)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("urls", nargs="+")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for url in args.urls:
        download(url, output_dir)


if __name__ == "__main__":
    main()
