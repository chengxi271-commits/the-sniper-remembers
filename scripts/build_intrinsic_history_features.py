"""Build strictly pre-decision intrinsic and identity-history features.

This stage combines the deployment-transaction records extracted by
``extract_intrinsic_from_archive.py`` with the target-memory table.  It never
uses instructions, logs, balances, metadata, or labels observed after the
deployment transaction.

The history contract is deliberately conservative: rows are aggregated by
identity and second, and every ASOF join uses ``candidate_time > event_time``.
Consequently no deployment (or target buy) at the candidate's own second is
visible, even when ``transaction_index`` happens to be available.  This keeps
the feature semantics valid for the full universe, where within-second order
is not uniformly recoverable.

No full-population or contemporaneous label encoding is produced.  Historical
target-buy counts become available strictly at their buy seconds.  The raw
values remain in the output for audit and optional train-only categorical
handling.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import duckdb


TRAIN_START = 1_773_305_601  # first indexed target deployment
TEST_END = 1_782_864_000  # 2026-07-01 00:00:00 UTC


KEY_SPECS = (
    ("creator", "creator_key"),
    ("create_user", "create_user_key"),
    ("fee_payer", "fee_payer_key"),
    ("uri_host", "uri_host_key"),
    ("uri_provider", "uri_provider_key"),
    ("name", "name_key"),
    ("symbol", "symbol_key"),
)


def sql_path(path: pathlib.Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def normalized_key_sql(alias: str = "i") -> dict[str, str]:
    """Canonicalize only distinctions that are reliably observable in tx data."""

    return {
        "creator_key": f"nullif(trim({alias}.creator_address), '')",
        "create_user_key": f"nullif(trim({alias}.create_user_address), '')",
        "fee_payer_key": f"nullif(trim({alias}.fee_payer_address), '')",
        "uri_host_key": f"nullif(lower(trim({alias}.uri_host)), '')",
        "uri_provider_key": (
            f"nullif(lower(trim({alias}.uri_host_registered)), '')"
        ),
        "name_key": (
            "nullif(regexp_replace(lower(trim("
            f"{alias}.name)), '\\s+', ' ', 'g'), '')"
        ),
        "symbol_key": (
            "nullif(regexp_replace(lower(trim("
            f"{alias}.symbol)), '\\s+', ' ', 'g'), '')"
        ),
    }


def create_history_state(
    con: duckdb.DuckDBPyConnection,
    *,
    table_name: str,
    source_name: str,
    key_column: str,
    time_column: str,
) -> None:
    """Create one row per key/second with a through-that-second count."""

    con.execute(
        f"""
        CREATE TEMP TABLE {table_name} AS
        WITH per_second AS (
          SELECT
            {key_column} AS history_key,
            {time_column}::BIGINT AS event_time,
            count(*)::BIGINT AS events_at_second
          FROM {source_name}
          WHERE {key_column} IS NOT NULL AND {time_column} IS NOT NULL
          GROUP BY {key_column}, {time_column}
        )
        SELECT
          history_key,
          event_time,
          events_at_second,
          sum(events_at_second) OVER (
            PARTITION BY history_key ORDER BY event_time
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
          )::BIGINT AS cumulative_events,
          lag(event_time) OVER (
            PARTITION BY history_key ORDER BY event_time
          )::BIGINT AS previous_event_time
        FROM per_second
        """
    )


def scalar_row(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    cursor = con.execute(sql)
    columns = [item[0] for item in cursor.description]
    return dict(zip(columns, cursor.fetchone()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--positive",
        type=pathlib.Path,
        default=pathlib.Path("data/features/positive_intrinsic.parquet"),
    )
    parser.add_argument(
        "--negative",
        type=pathlib.Path,
        default=pathlib.Path("data/features/negative_intrinsic.parquet"),
    )
    parser.add_argument(
        "--memory",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/target_memory_features.parquet"),
    )
    parser.add_argument(
        "--target-events",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/target_memory_events.parquet"),
        help="First target buy per positive token, with decision-time availability.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(
            "artifacts/features/intrinsic_history_features.parquet"
        ),
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=pathlib.Path("reports/intrinsic_history_feature_audit.json"),
    )
    parser.add_argument("--start", type=int, default=TRAIN_START)
    parser.add_argument("--end", type=int, default=TEST_END)
    parser.add_argument("--memory-limit", default="12GB")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    required = (args.positive, args.negative, args.memory, args.target_events)
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    if args.start >= args.end:
        raise ValueError("--start must be before --end")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.parent / "duckdb_intrinsic_history_tmp"
    temp.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET TimeZone='UTC'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory={sql_path(temp)}")

    intrinsic_paths = f"[{sql_path(args.positive)}, {sql_path(args.negative)}]"
    con.execute(
        f"""
        CREATE TEMP VIEW intrinsic_extracted AS
        SELECT *
        FROM read_parquet({intrinsic_paths}, union_by_name=true)
        WHERE block_time >= {args.start} AND block_time < {args.end}
        """
    )

    con.execute(
        f"""
        CREATE TEMP VIEW memory_slice AS
        SELECT *
        FROM read_parquet({sql_path(args.memory)})
        WHERE t_decision >= {args.start} AND t_decision < {args.end}
        """
    )

    # A small number of indexed transactions contain two Pump deployments.
    # The archive extractor materializes one CreateEvent per transaction, so
    # the second token is absent even though its transaction is present.  Use
    # that same-transaction row only for genuinely transaction-local fields;
    # identities observable in the official index come from memory_slice and
    # token-specific metadata/dev-buy fields remain unknown.  This preserves
    # the exact decision universe without copying the sibling token's name,
    # symbol, URI, bonding curve, or CreateEvent payload.
    con.execute(
        """
        CREATE TEMP VIEW intrinsic_missing_fallback AS
        WITH missing AS (
          SELECT m.*
          FROM memory_slice m
          ANTI JOIN intrinsic_extracted i USING (token_address)
        )
        SELECT i.* REPLACE (
          m.tx_hash AS tx_hash,
          m.token_address AS token_address,
          NULL::VARCHAR AS bonding_curve_address,
          m.deployer AS fee_payer_address,
          m.deployer AS create_user_address,
          m.deployer AS creator_address,
          m.label::TINYINT AS label,
          m.t_decision::BIGINT AS block_time,
          m.deploy_slot::BIGINT AS slot,
          'memory_index_fallback'::VARCHAR AS creator_source,
          NULL::TINYINT AS token_is_signer,
          0::TINYINT AS has_dev_buy,
          NULL::VARCHAR AS dev_buy_kind,
          NULL::HUGEINT AS dev_buy_arg0,
          NULL::HUGEINT AS dev_buy_arg1,
          NULL::DOUBLE AS dev_buy_max_sol,
          NULL::DOUBLE AS dev_buy_token_amount,
          0::TINYINT AS dev_buy_args_decoded,
          NULL::VARCHAR AS name,
          NULL::VARCHAR AS symbol,
          NULL::VARCHAR AS uri,
          0::TINYINT AS metadata_decoded,
          NULL::TINYINT AS metadata_discriminator_count,
          NULL::SMALLINT AS name_length,
          NULL::SMALLINT AS symbol_length,
          NULL::SMALLINT AS uri_length,
          NULL::SMALLINT AS name_byte_length,
          NULL::SMALLINT AS symbol_byte_length,
          NULL::FLOAT AS name_digit_share,
          NULL::FLOAT AS symbol_digit_share,
          NULL::FLOAT AS name_upper_share,
          NULL::FLOAT AS symbol_upper_share,
          NULL::SMALLINT AS name_space_count,
          NULL::SMALLINT AS symbol_non_alnum_count,
          NULL::TINYINT AS name_equals_symbol,
          NULL::VARCHAR AS uri_scheme,
          NULL::VARCHAR AS uri_host,
          NULL::VARCHAR AS uri_host_registered,
          NULL::SMALLINT AS uri_path_depth,
          NULL::SMALLINT AS uri_query_count,
          NULL::TINYINT AS uri_is_https,
          NULL::TINYINT AS uri_is_ipfs,
          NULL::TINYINT AS uri_has_raw_ip
        )
        FROM missing m
        JOIN intrinsic_extracted i USING (tx_hash)
        QUALIFY row_number() OVER (
          PARTITION BY m.token_address ORDER BY i.token_address
        ) = 1
        """
    )

    fallback_audit = scalar_row(
        con,
        """
        SELECT
          (SELECT count(*) FROM memory_slice m
             ANTI JOIN intrinsic_extracted i USING (token_address))::BIGINT
            AS missing_extracted_rows,
          (SELECT count(*) FROM intrinsic_missing_fallback)::BIGINT
            AS recovered_same_tx_rows,
          (SELECT count(*) FROM memory_slice m
             ANTI JOIN intrinsic_extracted i USING (token_address)
             WHERE NOT EXISTS (
               SELECT 1 FROM intrinsic_extracted s WHERE s.tx_hash = m.tx_hash
             ))::BIGINT AS missing_without_same_tx_source
        """,
    )
    if (
        fallback_audit["missing_extracted_rows"]
        != fallback_audit["recovered_same_tx_rows"]
        or fallback_audit["missing_without_same_tx_source"]
    ):
        raise ValueError(
            "Intrinsic fallback could not recover the exact universe: "
            f"{fallback_audit}"
        )

    con.execute(
        """
        CREATE TEMP VIEW intrinsic_source AS
        SELECT * FROM intrinsic_extracted
        UNION ALL BY NAME
        SELECT * FROM intrinsic_missing_fallback
        """
    )

    # Duplicate tokens would make every history count ambiguous.  Report and
    # stop rather than silently choosing a transaction for a token.
    input_audit = scalar_row(
        con,
        """
        SELECT
          count(*)::BIGINT AS rows,
          count(DISTINCT token_address)::BIGINT AS unique_tokens,
          sum(cast(label = 1 AS BIGINT))::BIGINT AS positives,
          min(block_time)::BIGINT AS min_block_time,
          max(block_time)::BIGINT AS max_block_time
        FROM intrinsic_source
        """,
    )
    if input_audit["rows"] != input_audit["unique_tokens"]:
        raise ValueError(
            "Intrinsic inputs contain duplicate token_address rows: "
            f"{input_audit['rows'] - input_audit['unique_tokens']} duplicates"
        )

    key_expr = normalized_key_sql("i")
    key_projection = ",\n          ".join(
        f"{expression} AS {name}" for name, expression in key_expr.items()
    )
    # This compact table avoids materializing all raw strings/balances twice.
    con.execute(
        f"""
        CREATE TEMP TABLE key_rows AS
        SELECT
          i.token_address,
          i.block_time::BIGINT AS block_time,
          {key_projection}
        FROM intrinsic_source i
        """
    )

    # Compute all exact deployment histories into one token-keyed table.  The
    # RANGE upper bound of one second before the candidate excludes its entire
    # same-second peer group.  This avoids retaining seven multi-million-row
    # state tables and building seven large equality joins in the final query.
    deployment_projection: list[str] = []
    for prefix, key_column in KEY_SPECS:
        history_window = (
            f"PARTITION BY ({key_column} IS NULL), "
            f"coalesce({key_column}, token_address) ORDER BY block_time "
            "RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
        )
        deployment_projection.extend(
            [
                (
                    f"CASE WHEN {key_column} IS NULL THEN 0 ELSE count(*) "
                    f"OVER ({history_window}) END::BIGINT "
                    f"AS {prefix}_prior_deployments"
                ),
                (
                    f"CASE WHEN {key_column} IS NOT NULL THEN block_time - "
                    f"max(block_time) OVER ({history_window}) END::BIGINT "
                    f"AS seconds_since_{prefix}_deployment"
                ),
                (
                    f"CASE WHEN {key_column} IS NOT NULL THEN max(block_time) "
                    f"OVER ({history_window}) END::BIGINT "
                    f"AS {prefix}_deployment_history_max_timestamp"
                ),
            ]
        )
    con.execute(
        f"""
        CREATE TEMP TABLE deployment_features AS
        SELECT
          token_address,
          {', '.join(deployment_projection)}
        FROM key_rows
        """
    )

    # Attach true identities/metadata to known target buys.  This creates
    # target-memory histories for aliases that the official index cannot see
    # (notably true creator and create user), while buy_time remains the only
    # time at which a positive becomes observable.
    positive_key_expr = normalized_key_sql("p")
    positive_key_projection = ",\n          ".join(
        f"{expression} AS {name}"
        for name, expression in positive_key_expr.items()
    )
    con.execute(
        f"""
        CREATE TEMP TABLE target_event_keys AS
        SELECT
          e.token_address,
          e.buy_time::BIGINT AS buy_time,
          {positive_key_projection}
        FROM read_parquet({sql_path(args.positive)}) p
        JOIN read_parquet({sql_path(args.target_events)}) e USING (token_address)
        WHERE e.buy_time IS NOT NULL
        QUALIFY row_number() OVER (
          PARTITION BY e.token_address
          ORDER BY e.buy_time, e.buy_tx_hash
        ) = 1
        """
    )
    for prefix, key_column in KEY_SPECS:
        create_history_state(
            con,
            table_name=f"target_history_{prefix}",
            source_name="target_event_keys",
            key_column=key_column,
            time_column="buy_time",
        )

    memory_columns = [
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({sql_path(args.memory)})"
        ).fetchall()
        if row[0] not in {"tx_hash", "token_address", "label"}
    ]
    memory_projection = ",\n          ".join(
        f"m.{column}" for column in memory_columns
    )

    join_clauses: list[str] = []
    history_projection: list[str] = []
    normalized_projection = [
        f"k.{key_column} AS normalized_{prefix}"
        for prefix, key_column in KEY_SPECS
    ]
    for prefix, key_column in KEY_SPECS:
        target_alias = f"th_{prefix}"
        join_clauses.append(
            f"""ASOF LEFT JOIN target_history_{prefix} {target_alias}
                  ON k.{key_column} = {target_alias}.history_key
                 AND i.block_time > {target_alias}.event_time"""
        )
        history_projection.extend(
            [
                (
                    f"df.{prefix}_prior_deployments "
                    f"AS {prefix}_prior_deployments"
                ),
                (
                    f"df.seconds_since_{prefix}_deployment "
                    f"AS seconds_since_{prefix}_deployment"
                ),
                (
                    f"df.{prefix}_deployment_history_max_timestamp "
                    f"AS {prefix}_deployment_history_max_timestamp"
                ),
                (
                    f"coalesce({target_alias}.cumulative_events, 0)::BIGINT "
                    f"AS {prefix}_target_prior_buys"
                ),
                (
                    f"CASE WHEN {target_alias}.event_time IS NOT NULL THEN "
                    f"i.block_time - {target_alias}.event_time END::BIGINT "
                    f"AS seconds_since_{prefix}_target_buy"
                ),
                (
                    f"{target_alias}.event_time::BIGINT "
                    f"AS {prefix}_target_history_max_timestamp"
                ),
            ]
        )

    extra_projection = ",\n          ".join(
        normalized_projection + history_projection
    )
    joins = "\n        ".join(join_clauses)
    join_audit = scalar_row(
        con,
        f"""
        SELECT
          count(i.token_address)::BIGINT AS intrinsic_rows,
          count(m.token_address)::BIGINT AS memory_rows,
          sum(cast(i.token_address IS NOT NULL AND m.token_address IS NULL AS BIGINT))::BIGINT
            AS missing_memory_rows,
          sum(cast(i.token_address IS NULL AND m.token_address IS NOT NULL AS BIGINT))::BIGINT
            AS missing_intrinsic_rows,
          sum(cast(m.token_address IS NOT NULL AND i.label != m.label AS BIGINT))::BIGINT
            AS label_mismatches,
          sum(cast(m.token_address IS NOT NULL AND i.block_time != m.t_decision AS BIGINT))::BIGINT
            AS decision_time_mismatches
        FROM intrinsic_source i
        FULL OUTER JOIN memory_slice m USING (token_address)
        """,
    )
    if any(
        join_audit[name]
        for name in (
            "missing_memory_rows",
            "missing_intrinsic_rows",
            "label_mismatches",
            "decision_time_mismatches",
        )
    ):
        raise ValueError(f"Intrinsic/memory join contract failed: {join_audit}")

    con.execute(
        f"""
        COPY (
          SELECT
            i.*,
            {memory_projection},
            {extra_projection}
          FROM intrinsic_source i
          JOIN key_rows k USING (token_address, block_time)
          JOIN deployment_features df USING (token_address)
          JOIN read_parquet({sql_path(args.memory)}) m USING (token_address)
          {joins}
          ORDER BY i.block_time, i.token_address
        ) TO {sql_path(args.output)}
          (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )

    output_audit = scalar_row(
        con,
        f"""
        SELECT
          count(*)::BIGINT AS rows,
          count(DISTINCT token_address)::BIGINT AS unique_tokens,
          sum(cast(label = 1 AS BIGINT))::BIGINT AS positives,
          sum(cast(creator_address IS NULL OR creator_address = '' AS BIGINT))::BIGINT
            AS missing_true_creator,
          sum(cast(metadata_decoded = 0 AS BIGINT))::BIGINT AS metadata_not_decoded
        FROM read_parquet({sql_path(args.output)})
        """,
    )
    if (
        output_audit["rows"] != input_audit["rows"]
        or output_audit["unique_tokens"] != input_audit["unique_tokens"]
        or output_audit["positives"] != input_audit["positives"]
    ):
        raise ValueError(
            "Intrinsic history output changed the labeled universe: "
            f"input={input_audit}, output={output_audit}"
        )
    violation_terms: list[str] = []
    for prefix, _ in KEY_SPECS:
        violation_terms.extend(
            [
                (
                    f"sum(cast({prefix}_deployment_history_max_timestamp "
                    f">= block_time AS BIGINT))"
                ),
                (
                    f"sum(cast({prefix}_target_history_max_timestamp "
                    f">= block_time AS BIGINT))"
                ),
            ]
        )
    causal_audit = scalar_row(
        con,
        f"""
        SELECT ({' + '.join(violation_terms)})::BIGINT AS history_timestamp_violations
        FROM read_parquet({sql_path(args.output)})
        """,
    )

    report: dict[str, Any] = {
        "contract": {
            "decision_information": "deployment transaction only",
            "history_predicate": "event_time < block_time",
            "same_second_events_visible": False,
            "noncausal_label_target_encoding": False,
            "strict_causal_target_history": True,
            "target_event_available_at": "buy_time",
        },
        "time_range": [args.start, args.end],
        "inputs": {
            "positive": str(args.positive),
            "negative": str(args.negative),
            "memory": str(args.memory),
            "target_events": str(args.target_events),
            **input_audit,
        },
        "intrinsic_fallback": fallback_audit,
        "memory_join": join_audit,
        "output": {"path": str(args.output), **output_audit},
        "causality": causal_audit,
        "history_keys": [prefix for prefix, _ in KEY_SPECS],
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
