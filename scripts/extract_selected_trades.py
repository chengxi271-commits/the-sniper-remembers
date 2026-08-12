"""Stream only June trades needed for the frozen Part 3 selectors.

This is evaluation-only: the token set is fixed by the pre-decision model
before the remote post-deployment trade table is opened.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import duckdb


DEFAULT_URL = "http://154.12.118.112:48112/pumpfun_trades.parquet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        default="artifacts/models/memory_baseline/june_frozen_predictions.parquet",
    )
    parser.add_argument(
        "--latency", default="artifacts/part1/latency_matches.parquet"
    )
    parser.add_argument("--trades-url", default=DEFAULT_URL)
    parser.add_argument(
        "--output", default="data/supplements/selected_june_trades.parquet"
    )
    parser.add_argument(
        "--manifest", default="artifacts/part3_trade_replay/extraction_manifest.json"
    )
    args = parser.parse_args()

    output = Path(args.output)
    manifest = Path(args.manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output.with_suffix(output.suffix + ".part")

    con = duckdb.connect()
    con.execute(
        f"""
        CREATE TEMP TABLE selected AS
        SELECT
            token_address,
            label,
            probability,
            row_number() OVER (
                ORDER BY probability DESC, token_address ASC
            ) AS score_rank,
            selected_top_may_positive_budget
        FROM read_parquet('{Path(args.predictions).as_posix()}')
        QUALIFY score_rank <= 5077 OR selected_top_may_positive_budget
        """
    )
    selected_rows, selected_tokens = con.execute(
        "SELECT count(*), count(DISTINCT token_address) FROM selected"
    ).fetchone()
    if selected_rows != 5077 or selected_tokens != 5077:
        raise RuntimeError(
            f"Frozen selector contract changed: rows={selected_rows}, "
            f"tokens={selected_tokens}"
        )

    started = time.time()
    con.execute(
        f"""
        COPY (
            SELECT
                p.*,
                s.label AS target_bot_bought,
                s.probability AS replica_probability,
                s.score_rank AS replica_score_rank,
                s.selected_top_may_positive_budget,
                l.tx_hash AS target_first_buy_tx_hash,
                l.blockSlot_raw AS target_first_buy_slot,
                l.transaction_index AS target_first_buy_tx_index
            FROM read_parquet('{args.trades_url}') AS p
            INNER JOIN selected AS s USING (token_address)
            LEFT JOIN read_parquet('{Path(args.latency).as_posix()}') AS l
              ON p.token_address = l.token_address
        ) TO '{temp_output.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )

    stats = con.execute(
        f"""
        SELECT
            count(*) AS rows,
            count(DISTINCT token_address) AS tokens,
            count(DISTINCT tx_hash) AS transactions,
            min(block_time) AS min_block_time,
            max(block_time) AS max_block_time
        FROM read_parquet('{temp_output.as_posix()}')
        """
    ).fetchone()
    if stats[1] < 5000:
        raise RuntimeError(f"Unexpected selected-token coverage: {stats}")
    temp_output.replace(output)
    payload = {
        "source": args.trades_url,
        "selection_contract": (
            "Frozen June predictions; union of the top-5,077 score rank and "
            "May-derived operating point before post-deployment trades are read"
        ),
        "selected_tokens": selected_tokens,
        "rows": stats[0],
        "covered_tokens": stats[1],
        "transactions": stats[2],
        "min_block_time": stats[3],
        "max_block_time": stats[4],
        "elapsed_seconds": round(time.time() - started, 3),
        "feature_boundary": (
            "The extracted trade data is outcome/backtest evidence only and is "
            "never joined into Part 2 features or score computation."
        ),
    }
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
