"""Classify target entries using exact deployment/buy Jito bundle pairs.

The June Jito mapping is coverage evidence, not a universal non-bundle oracle.
For every target entry this script looks up *both* the deployment transaction
and the first-buy transaction and reports five mutually exclusive states:
same bundle, both mapped with no shared bundle ID, deploy only mapped, buy only
mapped, or neither mapped.  In particular, an unmapped transaction is never
renamed "non-bundled".  Overlapping bundle IDs for one transaction are retained
rather than collapsed.

The mapping file is scanned once by DuckDB and semi-joined to only the roughly
8k relevant signatures.  Pair status is crossed with exact transaction-index
position (same transaction / next transaction / later in slot / later slot).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solana_jito_mpl"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
JUNE_START = 1_780_272_000
JULY_START = 1_782_864_000


def sql_literal(value: str | Path) -> str:
    return "'" + str(Path(value).resolve()).replace("'", "''") + "'"


def json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, "item"):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def table_counts(con: duckdb.DuckDBPyConnection, column: str) -> dict[str, int]:
    rows = con.execute(
        f"SELECT {column}, count(*) FROM result GROUP BY 1 ORDER BY 2 DESC, 1"
    ).fetchall()
    return {str(key): int(count) for key, count in rows}


def cross_counts(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, int]]:
    rows = con.execute(
        """
        SELECT bundle_pair_status, transaction_position, count(*)
        FROM result
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).fetchall()
    result: dict[str, dict[str, int]] = {}
    for bundle_status, position, count in rows:
        result.setdefault(str(bundle_status), {})[str(position)] = int(count)
    return result


def scalar_row(con: duckdb.DuckDBPyConnection, query: str) -> dict[str, Any]:
    cursor = con.execute(query)
    names = [item[0] for item in cursor.description]
    values = cursor.fetchone()
    if values is None:
        return {}
    return dict(zip(names, values, strict=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--deploy-index",
        type=Path,
        default=ROOT / "data" / "core" / "bought_deploy_txs_index.parquet",
    )
    parser.add_argument(
        "--latency",
        type=Path,
        default=ROOT / "artifacts" / "part1" / "latency_matches.parquet",
    )
    parser.add_argument(
        "--jito-transactions",
        type=Path,
        default=ROOT / "data" / "supplements" / "jito_bundle_transactions.parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "part1" / "jito_position_per_entry.parquet",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "artifacts" / "part1" / "jito_position_summary.json",
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=ROOT / "artifacts" / "part1" / "07_jito_position.png",
    )
    parser.add_argument("--start-time", type=int, default=JUNE_START)
    parser.add_argument("--end-time", type=int, default=JULY_START)
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def plot_summary(summary: dict[str, Any], output: Path) -> None:
    total = int(summary["entries"])
    status = summary["bundle_pair_status_counts"]
    mapping_rows = [
        ("Both mapped, shared ID", status["same_bundle"]),
        ("Both mapped, no shared ID", status["both_mapped_no_shared_bundle"]),
        ("Exactly one hash mapped", status["deploy_only_mapped"] + status["buy_only_mapped"]),
        ("Neither hash mapped", status["neither_mapped"]),
    ]
    position = summary["transaction_position_counts"]
    position_rows = [
        ("Same transaction", position["same_transaction"]),
        ("Next transaction", position["next_transaction"]),
        ("Later in same slot", position["later_same_slot"]),
        ("Later slot", position["later_slot"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), sharex=True)
    colors = ["#7B2CBF", "#2676B8", "#38A3A5", "#A0AEC0"]
    for ax, rows, title in (
        (axes[0], position_rows, "Buy position relative to deployment"),
        (axes[1], mapping_rows, "Exact deployment/buy Jito mapping"),
    ):
        labels = [label for label, _ in rows][::-1]
        values = [100 * count / total for _, count in rows][::-1]
        counts = [count for _, count in rows][::-1]
        bars = ax.barh(labels, values, color=colors[::-1], height=0.62)
        ax.set_title(title, fontsize=14, weight="bold", color="#13213C", pad=12)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of 4,195 June entries (%)")
        ax.grid(axis="x", alpha=0.25)
        for bar, value, count in zip(bars, values, counts, strict=True):
            x = min(value + 1.0, 87.0)
            ax.text(x, bar.get_y() + bar.get_height() / 2, f"{count:,}  ({value:.1f}%)", va="center", fontsize=10.5)
    fig.suptitle("Zero-block usually means later in the slot, not the same mapped Jito bundle", fontsize=17, weight="bold", color="#13213C")
    fig.text(0.5, 0.015, "Neither mapped means absent from the supplied normalized mapping, not proven non-bundled.", ha="center", color="#4A5568", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    for path in (args.deploy_index, args.latency, args.jito_transactions):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"missing or empty input: {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.figure.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={max(args.threads, 1)}")
    con.execute("SET preserve_insertion_order=false")

    # Use the official positive deployment index as the identity authority and
    # latency_matches only for the actual first-buy transaction and positions.
    con.execute(
        f"""
        CREATE TEMP TABLE entries AS
        SELECT
            d.token_address,
            d.tx_hash AS deploy_tx_hash,
            l.tx_hash AS buy_tx_hash,
            d.blockTime AS deploy_time,
            d.blockSlot AS deploy_slot,
            l.timestamp AS buy_time,
            l.blockSlot_raw AS buy_slot,
            l.deploy_transaction_index,
            l.transaction_index AS buy_transaction_index,
            l.transaction_index_delta,
            l.latency_seconds,
            l.latency_slots
        FROM read_parquet({sql_literal(args.deploy_index)}) AS d
        INNER JOIN read_parquet({sql_literal(args.latency)}) AS l
          ON d.token_address = l.token_address
         AND d.tx_hash = l.deploy_tx_hash
        WHERE d.blockTime >= {int(args.start_time)}
          AND d.blockTime < {int(args.end_time)}
        """
    )
    # Transaction indices restart in every slot, so a negative raw index delta
    # is meaningful only when deployment and buy are in the same slot.
    entry_check = scalar_row(
        con,
        """
        SELECT
            count(*) AS entries,
            count(DISTINCT token_address) AS unique_tokens,
            count(DISTINCT deploy_tx_hash) AS unique_deploy_txs,
            count(*) FILTER (WHERE deploy_tx_hash IS NULL OR buy_tx_hash IS NULL) AS missing_hashes,
            count(*) FILTER (
                WHERE latency_slots < 0
                   OR (latency_slots = 0 AND transaction_index_delta < 0)
            ) AS negative_order
        FROM entries
        """,
    )
    if not entry_check or entry_check["entries"] == 0:
        raise ValueError("no target entries in requested time window")
    if entry_check["entries"] != entry_check["unique_tokens"]:
        raise ValueError("deployment/latency join is not one row per token")
    if entry_check["missing_hashes"] or entry_check["negative_order"]:
        raise ValueError(f"invalid entry transaction alignment: {entry_check}")

    con.execute(
        """
        CREATE TEMP TABLE requested_hashes AS
        SELECT deploy_tx_hash AS tx_signature FROM entries
        UNION
        SELECT buy_tx_hash AS tx_signature FROM entries
        """
    )
    # Read only the four mapping columns and retain requested signatures.  The
    # supplied mapping can assign one transaction to multiple overlapping
    # bundle IDs.  Preserve that many-to-many relation and classify a pair as
    # same-bundle whenever the two exact transaction hashes share at least one
    # bundle ID.
    con.execute(
        f"""
        CREATE TEMP TABLE relevant_bundle_rows AS
        SELECT
            bt.tx_signature,
            bt.bundle_id,
            bt.slot,
            bt.tx_signature_index
        FROM read_parquet({sql_literal(args.jito_transactions)}) AS bt
        INNER JOIN requested_hashes AS r USING (tx_signature)
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE bundle_tx AS
        SELECT
            tx_signature,
            bundle_id,
            min(slot) AS bundle_slot,
            min(tx_signature_index) AS bundle_tx_index,
            count(*) AS mapping_rows
        FROM relevant_bundle_rows
        GROUP BY 1, 2
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE bundle_map AS
        SELECT
            tx_signature,
            count(*) AS bundle_count,
            min(bundle_id) AS representative_bundle_id,
            min(bundle_slot) AS min_bundle_slot,
            max(bundle_slot) AS max_bundle_slot
        FROM bundle_tx
        GROUP BY 1
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE shared_bundle_candidates AS
        SELECT
            e.token_address,
            dm.bundle_id,
            dm.bundle_slot AS deploy_bundle_slot,
            bm.bundle_slot AS buy_bundle_slot,
            dm.bundle_tx_index AS deploy_bundle_tx_index,
            bm.bundle_tx_index AS buy_bundle_tx_index
        FROM entries AS e
        INNER JOIN bundle_tx AS dm ON e.deploy_tx_hash = dm.tx_signature
        INNER JOIN bundle_tx AS bm
          ON e.buy_tx_hash = bm.tx_signature
         AND dm.bundle_id = bm.bundle_id
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE shared_bundle AS
        SELECT
            token_address,
            count(*) AS shared_bundle_count,
            min(bundle_id) AS same_bundle_id,
            arg_min(deploy_bundle_slot, bundle_id) AS deploy_bundle_slot,
            arg_min(buy_bundle_slot, bundle_id) AS buy_bundle_slot,
            arg_min(deploy_bundle_tx_index, bundle_id) AS deploy_bundle_tx_index,
            arg_min(buy_bundle_tx_index, bundle_id) AS buy_bundle_tx_index
        FROM shared_bundle_candidates
        GROUP BY 1
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE result AS
        SELECT
            e.*,
            dm.representative_bundle_id AS deploy_bundle_id,
            bm.representative_bundle_id AS buy_bundle_id,
            dm.bundle_count AS deploy_bundle_count,
            bm.bundle_count AS buy_bundle_count,
            dm.min_bundle_slot AS deploy_mapping_slot_min,
            dm.max_bundle_slot AS deploy_mapping_slot_max,
            bm.min_bundle_slot AS buy_mapping_slot_min,
            bm.max_bundle_slot AS buy_mapping_slot_max,
            sp.same_bundle_id,
            sp.shared_bundle_count,
            sp.deploy_bundle_slot,
            sp.buy_bundle_slot,
            sp.deploy_bundle_tx_index,
            sp.buy_bundle_tx_index,
            CASE
                WHEN sp.same_bundle_id IS NOT NULL THEN 'same_bundle'
                WHEN dm.bundle_count > 0 AND bm.bundle_count > 0
                     THEN 'both_mapped_no_shared_bundle'
                WHEN dm.bundle_count > 0 THEN 'deploy_only_mapped'
                WHEN bm.bundle_count > 0 THEN 'buy_only_mapped'
                ELSE 'neither_mapped'
            END AS bundle_pair_status,
            CASE
                WHEN e.deploy_tx_hash = e.buy_tx_hash
                    THEN 'same_transaction'
                WHEN e.latency_slots = 0 AND e.transaction_index_delta = 1
                    THEN 'next_transaction'
                WHEN e.latency_slots = 0 AND e.transaction_index_delta > 1
                    THEN 'later_same_slot'
                ELSE 'later_slot'
            END AS transaction_position,
            CASE
                WHEN sp.same_bundle_id IS NOT NULL
                    THEN sp.buy_bundle_tx_index - sp.deploy_bundle_tx_index
                ELSE NULL
            END AS same_bundle_index_delta
        FROM entries AS e
        LEFT JOIN bundle_map AS dm ON e.deploy_tx_hash = dm.tx_signature
        LEFT JOIN bundle_map AS bm ON e.buy_tx_hash = bm.tx_signature
        LEFT JOIN shared_bundle AS sp USING (token_address)
        """
    )

    partial_output = args.output.with_name(args.output.name + ".part")
    con.execute(
        f"COPY result TO {sql_literal(partial_output)} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    os.replace(partial_output, args.output)

    total = int(entry_check["entries"])
    observed_status_counts = table_counts(con, "bundle_pair_status")
    status_counts = {
        key: observed_status_counts.get(key, 0)
        for key in (
            "same_bundle",
            "both_mapped_no_shared_bundle",
            "deploy_only_mapped",
            "buy_only_mapped",
            "neither_mapped",
        )
    }
    status_shares = {key: value / total for key, value in status_counts.items()}
    observed_position_counts = table_counts(con, "transaction_position")
    position_counts = {
        key: observed_position_counts.get(key, 0)
        for key in (
            "same_transaction",
            "next_transaction",
            "later_same_slot",
            "later_slot",
        )
    }
    mapping = scalar_row(
        con,
        """
        SELECT
            count(*) FILTER (WHERE deploy_bundle_id IS NOT NULL) AS deploy_mapped,
            count(*) FILTER (WHERE buy_bundle_id IS NOT NULL) AS buy_mapped,
            count(*) FILTER (
                WHERE deploy_bundle_id IS NOT NULL AND buy_bundle_id IS NOT NULL
            ) AS both_mapped,
            count(*) FILTER (
                WHERE (deploy_bundle_id IS NULL) <> (buy_bundle_id IS NULL)
            ) AS exactly_one_mapped,
            count(*) FILTER (
                WHERE deploy_bundle_id IS NULL AND buy_bundle_id IS NULL
            ) AS neither_mapped,
            count(*) FILTER (
                WHERE deploy_bundle_id IS NOT NULL
                  AND (
                      deploy_mapping_slot_min <> deploy_slot
                      OR deploy_mapping_slot_max <> deploy_slot
                  )
            ) AS deploy_mapping_slot_mismatches,
            count(*) FILTER (
                WHERE buy_bundle_id IS NOT NULL
                  AND (
                      buy_mapping_slot_min <> buy_slot
                      OR buy_mapping_slot_max <> buy_slot
                  )
            ) AS buy_mapping_slot_mismatches,
            count(*) FILTER (WHERE deploy_bundle_count > 1) AS deploy_multi_bundle,
            count(*) FILTER (WHERE buy_bundle_count > 1) AS buy_multi_bundle,
            count(*) FILTER (WHERE shared_bundle_count > 1) AS pair_multi_shared_bundle
        FROM result
        """,
    )
    same_bundle = scalar_row(
        con,
        """
        SELECT
            count(*) AS entries,
            count(*) FILTER (WHERE transaction_position = 'same_transaction') AS same_transaction,
            count(*) FILTER (WHERE transaction_position = 'next_transaction') AS next_transaction,
            count(*) FILTER (WHERE transaction_position = 'later_same_slot') AS later_same_slot,
            count(*) FILTER (WHERE transaction_position = 'later_slot') AS later_slot,
            median(transaction_index_delta) AS median_block_transaction_gap,
            median(same_bundle_index_delta) AS median_bundle_index_gap,
            min(same_bundle_index_delta) AS min_bundle_index_gap,
            max(same_bundle_index_delta) AS max_bundle_index_gap
        FROM result
        WHERE bundle_pair_status = 'same_bundle'
        """,
    )
    summary = {
        "time_window": {
            "start_unix": int(args.start_time),
            "end_exclusive_unix": int(args.end_time),
        },
        "entries": total,
        "entry_alignment": entry_check,
        "bundle_pair_status_counts": status_counts,
        "bundle_pair_status_shares": status_shares,
        "mapping_coverage": mapping,
        "transaction_position_counts": position_counts,
        "bundle_status_by_transaction_position": cross_counts(con),
        "same_bundle_detail": same_bundle,
        "semantics": {
            "same_bundle": "both hashes occur under the same bundle_id in the supplied June Jito mapping",
            "both_mapped_no_shared_bundle": "both hashes are mapped but their bundle_id sets have no intersection",
            "only_one_mapped": "exactly one hash is present; retained as deploy-only or buy-only in the detailed table",
            "neither_mapped": "neither hash appears in the supplied mapping; this is missing mapping evidence, not proof of non-bundled/private execution",
            "position": "next_transaction/later use exact full-block transaction indexes; same-bundle is established only by a shared bundle_id",
        },
        "source_scope": (
            "jito_bundle_transactions.parquet covers normalized Jito bundles in June "
            "blocks containing pump.fun deployments; absence is not a universal non-bundle label"
        ),
        "per_entry_output": (
            args.output.resolve().relative_to(ROOT).as_posix()
            if args.output.resolve().is_relative_to(ROOT)
            else str(args.output.resolve())
        ),
    }
    partial_summary = args.summary.with_name(args.summary.name + ".part")
    partial_summary.write_text(
        json.dumps(json_value(summary), indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(partial_summary, args.summary)
    plot_summary(summary, args.figure)
    print(json.dumps(json_value(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
