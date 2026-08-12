"""Count Kaggle Writeup words and unresolved publication placeholders."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "submission/writeup.md"
DEFAULT_OUTPUT = ROOT / "submission/word_count.json"
WORD = re.compile(r"\b[\w]+(?:[’'-][\w]+)*\b", flags=re.UNICODE)
PLACEHOLDER = re.compile(r"\[(?:REPLACE_[A-Z_]+|PUBLIC_[A-Z_]+)\]")


def visible_markdown(text: str) -> str:
    """Drop URLs, image targets and code fences before counting prose."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--final", action="store_true", help="also fail on placeholders")
    args = parser.parse_args()
    raw = args.input.read_text(encoding="utf-8")
    words = WORD.findall(visible_markdown(raw))
    placeholders = sorted(set(PLACEHOLDER.findall(raw)))
    result = {
        "file": args.input.name,
        "word_count": len(words),
        "competition_limit": 3000,
        "under_limit": len(words) < 3000,
        "remaining_words": 3000 - len(words),
        "unresolved_placeholders": placeholders,
        "count_policy": (
            "Unicode word tokens after removing URLs, link targets and fenced code; "
            "image alt text and table text are included."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["under_limit"]:
        raise SystemExit("writeup word limit exceeded")
    if args.final and placeholders:
        raise SystemExit("final writeup still has publication placeholders")


if __name__ == "__main__":
    main()
