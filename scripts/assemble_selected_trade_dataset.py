"""Rebind extracted provider events to a frozen selector without networking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]


def qpath(value: str | Path) -> str:
    return str(Path(value).resolve()).replace("'", "''")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--latency",
        type=Path,
        default=ROOT / "artifacts/part1/latency_matches.parquet",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    if temporary.exists():
        temporary.unlink()

    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET memory_limit='16GB'")
    sources = ", ".join(f"'{qpath(path)}'" for path in args.sources)
    con.execute(
        f"""
        CREATE TEMP TABLE selector AS
        WITH ranked AS (
          SELECT token_address, label, probability, selected_online_threshold,
                 selected_top4195, selected_top5077,
                 row_number() OVER (
                   ORDER BY probability DESC, token_address ASC
                 ) AS score_rank
          FROM read_parquet('{qpath(args.predictions)}')
        )
        SELECT * FROM ranked
        WHERE selected_online_threshold OR score_rank <= 5077
        """
    )
    selector_stats = con.execute(
        """
        SELECT count(*), count(DISTINCT token_address),
               count(*) FILTER (WHERE selected_online_threshold),
               count(*) FILTER (WHERE selected_top4195 != (score_rank <= 4195)),
               count(*) FILTER (WHERE selected_top5077 != (score_rank <= 5077))
        FROM selector
        """
    ).fetchone()
    if selector_stats[0] != selector_stats[1] or any(selector_stats[i] for i in (3, 4)):
        raise RuntimeError(f"Selector contract changed: {selector_stats}")

    columns = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet([{sources}], union_by_name=true)"
    ).fetch_df()["column_name"].tolist()
    model_columns = {
        "target_bot_bought",
        "replica_probability",
        "replica_score_rank",
        "selected_top_may_positive_budget",
        "selected_online_threshold",
        "selected_top5077_diagnostic",
        "target_first_buy_tx_hash",
        "target_first_buy_slot",
        "target_first_buy_tx_index",
    }
    provider_columns = [column for column in columns if column not in model_columns]
    projection = ",\n            ".join(
        f'p."{column.replace(chr(34), chr(34) * 2)}"'
        for column in provider_columns
    )
    con.execute(
        f"""
        COPY (
          WITH events AS (
            SELECT *
            FROM read_parquet([{sources}], union_by_name=true)
            QUALIFY row_number() OVER (
              PARTITION BY token_address, block_slot, tx_index, event_index
              ORDER BY token_address
            ) = 1
          )
          SELECT
            {projection},
            s.label AS target_bot_bought,
            s.probability AS replica_probability,
            s.score_rank AS replica_score_rank,
            s.selected_online_threshold,
            s.selected_top5077 AS selected_top5077_diagnostic,
            l.tx_hash AS target_first_buy_tx_hash,
            l.blockSlot_raw AS target_first_buy_slot,
            l.transaction_index AS target_first_buy_tx_index
          FROM events p
          INNER JOIN selector s USING (token_address)
          LEFT JOIN read_parquet('{qpath(args.latency)}') l
            ON p.token_address = l.token_address
        ) TO '{qpath(temporary)}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )
    audit = con.execute(
        f"""
        WITH covered AS (
          SELECT DISTINCT token_address FROM read_parquet('{qpath(temporary)}')
        ), events AS (
          SELECT count(*) AS rows, count(DISTINCT token_address) AS tokens,
                 count(DISTINCT tx_hash) AS transactions,
                 count(*) - count(DISTINCT (
                   token_address, block_slot, tx_index, event_index
                 )) AS duplicate_event_keys
          FROM read_parquet('{qpath(temporary)}')
        )
        SELECT e.rows, e.tokens, e.transactions, e.duplicate_event_keys,
               count(*) FILTER (WHERE s.selected_online_threshold) AS online_selected,
               count(*) FILTER (
                 WHERE s.selected_online_threshold AND c.token_address IS NOT NULL
               ) AS online_covered,
               count(*) FILTER (WHERE s.score_rank <= 4195) AS top4195_selected,
               count(*) FILTER (
                 WHERE s.score_rank <= 4195 AND c.token_address IS NOT NULL
               ) AS top4195_covered,
               count(*) AS top5077_selected,
               count(*) FILTER (WHERE c.token_address IS NOT NULL) AS top5077_covered
        FROM selector s
        LEFT JOIN covered c USING (token_address)
        CROSS JOIN events e
        GROUP BY e.rows, e.tokens, e.transactions, e.duplicate_event_keys
        """
    ).fetchone()
    if audit[3] != 0:
        raise RuntimeError(f"Duplicate provider events after assembly: {audit}")
    temporary.replace(args.output)
    payload = {
        "predictions": str(args.predictions),
        "sources": [str(path) for path in args.sources],
        "selected_union_tokens": int(selector_stats[0]),
        "online_selected_tokens": int(selector_stats[2]),
        "rows": int(audit[0]),
        "covered_tokens": int(audit[1]),
        "transactions": int(audit[2]),
        "duplicate_event_keys": int(audit[3]),
        "coverage": {
            "online_may_threshold": {
                "selected": int(audit[4]),
                "covered": int(audit[5]),
            },
            "top4195_diagnostic": {
                "selected": int(audit[6]),
                "covered": int(audit[7]),
            },
            "top5077_diagnostic": {
                "selected": int(audit[8]),
                "covered": int(audit[9]),
            },
        },
        "feature_boundary": (
            "Provider trades are evaluation-only; selector membership was frozen "
            "before this dataset was assembled"
        ),
    }
    if args.manifest:
        args.manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
