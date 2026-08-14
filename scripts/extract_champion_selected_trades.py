"""Fetch only provider trades missing from the frozen champion selectors.

The previous extract already contains the old top-5,077 cohort.  This script
builds the union of the fixed-May online selector and the full-month top-5,077
diagnostic, subtracts tokens already present locally, and opens the remote
parquet only for that difference.  Post-deployment trades remain evaluation-
only and are never joined back into the Part 2 model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import duckdb


DEFAULT_URL = "http://154.12.118.112:48112/pumpfun_trades.parquet"
JUNE_START = 1_780_272_000
JULY_START = 1_782_864_000


def qpath(value: str | Path) -> str:
    return str(Path(value).resolve()).replace("'", "''")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        default="artifacts/models/selection_model/june_predictions.parquet",
    )
    parser.add_argument(
        "--existing", default="data/supplements/selected_june_trades.parquet"
    )
    parser.add_argument(
        "--latency", default="artifacts/part1/latency_matches.parquet"
    )
    parser.add_argument("--trades-url", default=DEFAULT_URL)
    parser.add_argument(
        "--delta-output",
        default="data/supplements/champion_selected_june_trades_delta.parquet",
    )
    parser.add_argument(
        "--combined-output",
        default="data/supplements/champion_selected_june_trades.parquet",
    )
    parser.add_argument(
        "--manifest",
        default="artifacts/part3_champion/trade_extraction_manifest.json",
    )
    parser.add_argument(
        "--refresh-delta",
        action="store_true",
        help="Ignore a complete local delta parquet and stream it again",
    )
    args = parser.parse_args()

    delta_output = Path(args.delta_output)
    combined_output = Path(args.combined_output)
    manifest = Path(args.manifest)
    for path in (delta_output, combined_output, manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
    delta_part = delta_output.with_suffix(delta_output.suffix + ".part")
    combined_part = combined_output.with_suffix(combined_output.suffix + ".part")

    con = duckdb.connect()
    extension_dir = Path(".cache/duckdb_extensions").resolve()
    extension_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET extension_directory='{qpath(extension_dir)}'")
    con.execute("SET threads=8")
    con.execute("SET memory_limit='16GB'")
    con.execute("SET TimeZone='UTC'")
    con.execute(
        f"""
        CREATE TEMP TABLE champion AS
        SELECT token_address, label, probability, selected_online_threshold,
               row_number() OVER (
                 ORDER BY probability DESC, token_address ASC
               ) AS score_rank,
               selected_top4195, selected_top5077
        FROM read_parquet('{qpath(args.predictions)}')
        QUALIFY selected_online_threshold OR score_rank <= 5077
        """
    )
    champion_stats = con.execute(
        """
        SELECT count(*), sum(label), count(DISTINCT token_address),
               count(*) FILTER (WHERE selected_online_threshold),
               count(*) FILTER (WHERE selected_top4195 != (score_rank <= 4195)),
               count(*) FILTER (WHERE selected_top5077 != (score_rank <= 5077))
        FROM champion
        """
    ).fetchone()
    if champion_stats[0] != champion_stats[2] or champion_stats[3] == 0 or any(
        champion_stats[i] for i in (4, 5)
    ):
        raise RuntimeError(f"Champion selector contract changed: {champion_stats}")

    existing_path = Path(args.existing)
    existing_available = existing_path.is_file()
    if existing_available:
        con.execute(
            f"""
            CREATE TEMP TABLE existing_tokens AS
            SELECT DISTINCT token_address
            FROM read_parquet('{qpath(existing_path)}')
            """
        )
    else:
        # A clean public/full-mode run has no private cached extract.  Treat the
        # whole already-frozen selector union as the extraction delta.
        con.execute(
            "CREATE TEMP TABLE existing_tokens AS "
            "SELECT token_address FROM champion WHERE FALSE"
        )
    con.execute(
        """
        CREATE TEMP TABLE delta_tokens AS
        SELECT c.*
        FROM champion c
        ANTI JOIN existing_tokens e USING (token_address)
        """
    )
    delta_selected = con.execute("SELECT count(*) FROM delta_tokens").fetchone()[0]

    reusable_delta = False
    if delta_selected and delta_output.exists() and not args.refresh_delta:
        reusable = con.execute(
            f"""
            SELECT count(*) AS rows,
                   count(DISTINCT d.token_address) AS covered_tokens,
                   count(*) FILTER (WHERE s.token_address IS NULL) AS rows_outside_delta
            FROM read_parquet('{qpath(delta_output)}') d
            LEFT JOIN delta_tokens s USING (token_address)
            """
        ).fetchone()
        reusable_delta = reusable[0] > 0 and reusable[1] > 0 and reusable[2] == 0
        if not existing_available:
            prior = None
            if manifest.exists():
                try:
                    prior = json.loads(manifest.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    prior = None
            reusable_delta = bool(
                reusable_delta
                and prior
                and prior.get("existing_extract_available") is False
                and int(prior.get("delta_selected_tokens", -1)) == int(delta_selected)
            )

    started = time.time()
    if delta_selected and not reusable_delta:
        con.execute(
            f"""
            COPY (
              SELECT
                p.*,
                d.label AS target_bot_bought,
                d.probability AS replica_probability,
                d.score_rank AS replica_score_rank,
                d.selected_online_threshold AS selected_online_threshold,
                d.selected_top5077 AS selected_top5077_diagnostic,
                l.tx_hash AS target_first_buy_tx_hash,
                l.blockSlot_raw AS target_first_buy_slot,
                l.transaction_index AS target_first_buy_tx_index
              FROM read_parquet('{args.trades_url}') p
              INNER JOIN delta_tokens d USING (token_address)
              LEFT JOIN read_parquet('{qpath(args.latency)}') l
                ON p.token_address = l.token_address
              WHERE p.block_time >= {JUNE_START}
                AND p.block_time < {JULY_START}
            ) TO '{qpath(delta_part)}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
            """
        )
        delta_part.replace(delta_output)

    parquet_sources = [qpath(existing_path)] if existing_available else []
    if delta_selected:
        parquet_sources.append(qpath(delta_output))
    if not parquet_sources:
        raise RuntimeError("No provider trade source is available for assembly")
    source_sql = ", ".join(f"'{path}'" for path in parquet_sources)

    base_columns = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet([{source_sql}], union_by_name=true)"
    ).fetch_df()["column_name"].tolist()
    model_metadata_columns = {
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
    provider_columns = [name for name in base_columns if name not in model_metadata_columns]
    provider_projection = ",\n            ".join(
        f"p.\"{name.replace(chr(34), chr(34) * 2)}\"" for name in provider_columns
    )

    # Rebind all model metadata to the champion selection union.  The old and
    # delta cohorts are disjoint by construction.
    con.execute(
        f"""
        COPY (
          SELECT
            {provider_projection},
            c.label AS target_bot_bought,
            c.probability AS replica_probability,
            c.score_rank AS replica_score_rank,
            c.selected_online_threshold AS selected_online_threshold,
            c.selected_top5077 AS selected_top5077_diagnostic,
            l.tx_hash AS target_first_buy_tx_hash,
            l.blockSlot_raw AS target_first_buy_slot,
            l.transaction_index AS target_first_buy_tx_index
          FROM read_parquet([{source_sql}], union_by_name=true) p
          INNER JOIN champion c USING (token_address)
          LEFT JOIN read_parquet('{qpath(args.latency)}') l
            ON p.token_address = l.token_address
        ) TO '{qpath(combined_part)}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )
    combined_part.replace(combined_output)

    delta_stats = (
        con.execute(
            f"""
            SELECT count(*), count(DISTINCT token_address), count(DISTINCT tx_hash),
                   min(block_time), max(block_time)
            FROM read_parquet('{qpath(delta_output)}')
            """
        ).fetchone()
        if delta_selected
        else (0, 0, 0, None, None)
    )
    combined_stats = con.execute(
        f"""
        SELECT count(*), count(DISTINCT token_address), count(DISTINCT tx_hash),
               min(block_time), max(block_time),
               count(*) - count(DISTINCT (
                 token_address, block_slot, tx_index, event_index
               )) AS duplicate_event_keys
        FROM read_parquet('{qpath(combined_output)}')
        """
    ).fetchone()
    if combined_stats[5] != 0:
        raise RuntimeError(f"Duplicate provider events after merge: {combined_stats}")

    coverage = con.execute(
        f"""
        WITH covered AS (
          SELECT DISTINCT token_address
          FROM read_parquet('{qpath(combined_output)}')
        )
        SELECT
          count(*) FILTER (WHERE selected_online_threshold) AS selected_online,
          count(*) FILTER (
            WHERE selected_online_threshold AND x.token_address IS NOT NULL
          ) AS covered_online,
          count(*) FILTER (WHERE score_rank <= 4195) AS selected_4195,
          count(*) FILTER (WHERE score_rank <= 4195 AND x.token_address IS NOT NULL)
            AS covered_4195,
          count(*) FILTER (WHERE score_rank <= 5077) AS selected_5077,
          count(*) FILTER (WHERE score_rank <= 5077 AND x.token_address IS NOT NULL)
            AS covered_5077
        FROM champion c
        LEFT JOIN covered x USING (token_address)
        """
    ).fetchone()
    payload = {
        "source": args.trades_url,
        "selection_contract": (
            "Fixed-May online threshold is the primary selector; full-month top "
            "4,195 and top 5,077 are budget diagnostics; all memberships were "
            "fixed before provider trades were opened"
        ),
        "selected_union_tokens": int(champion_stats[0]),
        "selected_union_true_positives": int(champion_stats[1]),
        "online_selected_tokens": int(champion_stats[3]),
        "existing_extract": args.existing,
        "existing_extract_available": existing_available,
        "extraction_mode": "incremental" if existing_available else "full_frozen_union",
        "delta_selected_tokens": int(delta_selected),
        "reused_existing_delta": bool(reusable_delta),
        "delta_rows": int(delta_stats[0]),
        "delta_covered_tokens": int(delta_stats[1]),
        "delta_transactions": int(delta_stats[2]),
        "combined_rows": int(combined_stats[0]),
        "combined_covered_tokens": int(combined_stats[1]),
        "combined_transactions": int(combined_stats[2]),
        "min_block_time": int(combined_stats[3]) if combined_stats[3] is not None else None,
        "max_block_time": int(combined_stats[4]) if combined_stats[4] is not None else None,
        "coverage": {
            "online_may_threshold": {
                "selected": int(coverage[0]), "covered": int(coverage[1])
            },
            "top4195_diagnostic": {
                "selected": int(coverage[2]), "covered": int(coverage[3])
            },
            "top5077_diagnostic": {
                "selected": int(coverage[4]), "covered": int(coverage[5])
            },
        },
        "elapsed_seconds": round(time.time() - started, 3),
        "feature_boundary": (
            "Provider trades are outcome/backtest evidence only and are never "
            "joined into Part 2 features or score computation"
        ),
    }
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
