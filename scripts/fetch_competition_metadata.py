"""Fetch public competition pages and API metadata without persisting credentials."""

from __future__ import annotations

import argparse
import json
import os
import pathlib

from kaggle.api.kaggle_api_extended import KaggleApi


def jsonable(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return {
            key: jsonable(item)
            for key, item in value.__dict__.items()
            if not key.startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("competition")
    parser.add_argument("output_dir", type=pathlib.Path)
    args = parser.parse_args()
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise SystemExit("KAGGLE_API_TOKEN must be set for this process")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()

    matches = api.competitions_list(search=args.competition)
    pages = api.competition_list_pages(args.competition)
    files = api.competition_list_files(args.competition)

    payloads = {
        "competition.json": jsonable(matches),
        "pages.json": jsonable(pages),
        "files.json": jsonable(files),
    }
    for filename, payload in payloads.items():
        path = output_dir / filename
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        print(path)


if __name__ == "__main__":
    main()
