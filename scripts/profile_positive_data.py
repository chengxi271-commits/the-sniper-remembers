"""Lightweight, bounded profile of the competition's positive-class files."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "core"
WALLET = ROOT / "data" / "wallet"
OUT = ROOT / "reports" / "positive_data_profile.json"


def short_value(value, limit: int = 240, depth: int = 0):
    if depth >= 3:
        return f"<{type(value).__name__}>"
    if isinstance(value, dict):
        keys = list(value)[:12]
        return {key: short_value(value[key], limit=100, depth=depth + 1) for key in keys}
    if isinstance(value, list):
        return [short_value(item, limit=100, depth=depth + 1) for item in value[:3]]
    text = value if isinstance(value, (str, int, float, bool)) or value is None else repr(value)
    if isinstance(text, str) and len(text) > limit:
        return text[:limit] + "..."
    return text


def parquet_profile(path: Path, sample_rows: int = 3) -> dict:
    pf = pq.ParquetFile(path)
    metadata = pf.metadata
    fields = [
        {"name": field.name, "type": str(field.type), "nullable": field.nullable}
        for field in pf.schema_arrow
    ]
    # Read only the first row group and slice it; no full-table scan.
    sample = pf.read_row_group(0).slice(0, sample_rows).to_pylist() if metadata.num_row_groups else []
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "rows": metadata.num_rows,
        "row_groups": metadata.num_row_groups,
        "columns": metadata.num_columns,
        "schema": fields,
        "sample": [short_value(row) for row in sample],
    }


def jsonl_gzip_profile(path: Path, sample_rows: int = 3) -> dict:
    rows = []
    top_keys: Counter[str] = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if isinstance(row, dict):
                top_keys.update(row.keys())
            rows.append(short_value(row))
            if line_number >= sample_rows:
                break
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "format": "gzip-compressed JSON Lines",
        "sampled_rows": len(rows),
        "top_level_keys_in_sample": sorted(top_keys),
        "sample": rows,
    }


def main() -> None:
    files = {
        "deployment_index": parquet_profile(DATA / "bought_deploy_txs_index.parquet"),
        "deployer_activity": parquet_profile(DATA / "bought_deployers_activity.parquet"),
        "deployment_transactions": jsonl_gzip_profile(DATA / "bought_deploy_txs.jsonl.gz"),
        "target_wallet_activity": parquet_profile(WALLET / "5brv79e_activity.parquet"),
        "target_wallet_transaction_index": parquet_profile(
            WALLET / "5brv79e_activity_txs_index.parquet"
        ),
        "target_wallet_transactions": jsonl_gzip_profile(
            WALLET / "5brv79e_activity_txs.jsonl.gz"
        ),
    }
    payload = {
        "scope": "positive class only; bounded metadata and first-three-row samples",
        "files": files,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
