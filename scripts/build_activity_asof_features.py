"""Build strictly pre-decision deployer-activity features at every deployment.

The activity files are alternative exports for overlapping wallet sets, not
independent observations.  For each wallet we therefore choose the negative
export when it exists and otherwise the positive export.  Features are then
computed on one event-per-second aggregate and joined to deployment rows with
an ASOF condition ``activity_second < t_decision``.  Aggregating by second is
intentional: all activity in the decision second is excluded, so neither file
order nor an unavailable within-block ordering assumption can leak into the
features.

The pipeline has three resumable stages so the expensive 177M-row scans can be
reused while feature definitions are iterated:

1. ``--stage prepare`` writes a compact wallet/second history table.
2. ``--stage states`` writes cumulative feature states after each activity
   second.
3. ``--stage join`` performs strict ASOF joins at the decision time and each
   window boundary. A window is the difference of two cumulative states, so it
   is anchored exactly at `t_decision`, even when a wallet has a long activity
   gap before deployment.

Only information present in deployer activity before deployment is used.  No
trade/candle/outcome data is read.
"""

from __future__ import annotations

import argparse
import pathlib
import time

import duckdb


ROOT = pathlib.Path(__file__).resolve().parents[1]
EVENT_COLUMNS = (
    ("buys", "act_buys_cum"),
    ("sells", "act_sells_cum"),
    ("launches", "act_launches_cum"),
    ("burns", "act_burns_cum"),
)
WINDOWS = (("1h", 3_600), ("6h", 21_600), ("24h", 86_400), ("7d", 604_800))


def sql_path(path: pathlib.Path) -> str:
    """Quote an absolute path as a DuckDB SQL literal."""
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def configure(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET TimeZone='UTC'")
    args.temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory={sql_path(args.temp_dir)}")
    con.execute("SET preserve_insertion_order=false")


def parquet_columns(
    con: duckdb.DuckDBPyConnection, path: pathlib.Path
) -> set[str]:
    return {
        row[0]
        for row in con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(path.resolve())]
        ).fetchall()
    }


def activity_projection(columns: set[str], alias: str = "") -> str:
    """Return a normalized projection for full or public compact schemas."""
    prefix = f"{alias}." if alias else ""

    def numeric(name: str) -> str:
        if name in columns:
            return f"try_cast({prefix}{name} AS DOUBLE)"
        return "NULL::DOUBLE"

    if "cost_usd" in columns:
        cost = numeric("cost_usd")
    elif {"price_usd", "token_amount"}.issubset(columns):
        cost = f"{numeric('price_usd')} * {numeric('token_amount')}"
    else:
        cost = "NULL::DOUBLE"
    return f"""
      {prefix}wallet AS wallet,
      {prefix}timestamp::BIGINT AS timestamp,
      {prefix}event_type AS event_type,
      {prefix}token_address AS token_address,
      {cost} AS cost_usd,
      {numeric('gas_usd')} AS gas_usd,
      {numeric('priority_fee')} AS priority_fee,
      {numeric('tip_fee')} AS tip_fee
    """


def prepare_activity(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    """Canonicalise overlapping exports and collapse to wallet/event second."""
    args.prepared_output.parent.mkdir(parents=True, exist_ok=True)
    args.token_first_output.parent.mkdir(parents=True, exist_ok=True)
    negative = sql_path(args.negative_activity)
    positive = sql_path(args.positive_activity)
    output = sql_path(args.prepared_output)
    token_output = sql_path(args.token_first_output)
    negative_projection = activity_projection(
        parquet_columns(con, args.negative_activity), "a"
    )
    positive_projection = activity_projection(
        parquet_columns(con, args.positive_activity), "p"
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE eligible_activity_wallets AS
        SELECT DISTINCT deployer AS wallet
        FROM read_parquet({sql_path(args.index_features)})
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE negative_activity_wallets AS
        SELECT DISTINCT a.wallet
        FROM read_parquet({negative}) a
        JOIN eligible_activity_wallets e USING (wallet)
        """
    )

    # Negative export is canonical wherever a wallet occurs in both files.
    # The anti join is against only the wallet key and DuckDB can push that
    # projection into the large parquet scan.
    con.execute(
        f"""
        COPY (
          WITH canonical AS (
            SELECT
              {negative_projection},
              0::UTINYINT AS source_positive
            FROM read_parquet({negative}) a
            JOIN eligible_activity_wallets e USING (wallet)

            UNION ALL

            SELECT
              {positive_projection},
              1::UTINYINT AS source_positive
            FROM read_parquet({positive}) p
            JOIN eligible_activity_wallets e USING (wallet)
            ANTI JOIN negative_activity_wallets n USING (wallet)
          )
          SELECT
            wallet,
            timestamp,
            count(*)::UINTEGER AS second_events,
            count(*) FILTER (WHERE event_type = 'buy')::UINTEGER AS second_buys,
            count(*) FILTER (WHERE event_type = 'sell')::UINTEGER AS second_sells,
            count(*) FILTER (WHERE event_type = 'launch')::UINTEGER AS second_launches,
            count(*) FILTER (WHERE event_type = 'burn')::UINTEGER AS second_burns,
            count(*) FILTER (WHERE event_type = 'claim_fee')::UINTEGER AS second_claims,
            count(*) FILTER (WHERE event_type IN ('add', 'remove'))::UINTEGER
              AS second_liquidity_events,
            count(*) FILTER (WHERE coalesce(tip_fee, 0) > 0)::UINTEGER
              AS second_tipped_events,
            sum(cost_usd) FILTER (WHERE event_type = 'buy')::DOUBLE
              AS second_buy_usd,
            sum(cost_usd) FILTER (WHERE event_type = 'sell')::DOUBLE
              AS second_sell_usd,
            sum(priority_fee)::DOUBLE AS second_priority_fee,
            sum(tip_fee)::DOUBLE AS second_tip_fee,
            sum(gas_usd)::DOUBLE AS second_gas_usd,
            max(priority_fee)::DOUBLE AS second_max_priority_fee,
            max(tip_fee)::DOUBLE AS second_max_tip_fee,
            max(gas_usd)::DOUBLE AS second_max_gas_usd,
            max(source_positive)::UTINYINT AS source_positive
          FROM canonical
          WHERE wallet IS NOT NULL AND timestamp IS NOT NULL
          GROUP BY wallet, timestamp
          ORDER BY wallet, timestamp
        ) TO {output}
          (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
        """
    )

    audit = con.execute(
        """
        SELECT count(*) AS row_count, count(distinct wallet) AS wallets,
               min(timestamp) AS min_time, max(timestamp) AS max_time,
               sum(second_events) AS source_rows,
               count(*) FILTER (WHERE source_positive = 1) positive_source_rows
        FROM read_parquet(?)
        """,
        [str(args.prepared_output.resolve())],
    ).fetchone()
    print(
        "prepared rows=%d wallets=%d source_rows=%d positive_source_seconds=%d "
        "min_time=%d max_time=%d"
        % (audit[0], audit[1], audit[4], audit[5], audit[2], audit[3])
    )

    # A token contributes exactly once, at its first strictly observed activity
    # second for a wallet. Cumulative sums of this compact table then provide an
    # exact evolving unique-token count without an expensive DISTINCT window
    # over every activity row.
    con.execute(
        f"""
        COPY (
          WITH canonical_tokens AS (
            SELECT wallet, timestamp::BIGINT AS timestamp, token_address
            FROM read_parquet({negative}) a
            JOIN eligible_activity_wallets e USING (wallet)
            WHERE token_address IS NOT NULL AND token_address <> ''

            UNION ALL

            SELECT p.wallet, p.timestamp::BIGINT AS timestamp, p.token_address
            FROM read_parquet({positive}) p
            JOIN eligible_activity_wallets e USING (wallet)
            ANTI JOIN negative_activity_wallets n USING (wallet)
            WHERE p.token_address IS NOT NULL AND p.token_address <> ''
          ),
          token_first AS (
            SELECT wallet, token_address, min(timestamp) AS timestamp
            FROM canonical_tokens
            GROUP BY wallet, token_address
          )
          SELECT wallet, timestamp,
                 count(*)::UINTEGER AS second_new_unique_tokens
          FROM token_first
          GROUP BY wallet, timestamp
          ORDER BY wallet, timestamp
        ) TO {token_output}
          (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
        """
    )
    token_audit = con.execute(
        """
        SELECT count(*) AS row_count, sum(second_new_unique_tokens) AS wallet_tokens,
               count(distinct wallet) AS wallets
        FROM read_parquet(?)
        """,
        [str(args.token_first_output.resolve())],
    ).fetchone()
    print(
        "token_first_seconds=%d distinct_wallet_tokens=%d wallets=%d"
        % token_audit
    )


def build_states(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    """Write cumulative state immediately after every wallet/activity second."""
    args.states_output.parent.mkdir(parents=True, exist_ok=True)
    prepared = sql_path(args.prepared_output)
    token_first = sql_path(args.token_first_output)
    output = sql_path(args.states_output)

    con.execute(
        f"""
        COPY (
          WITH seconds AS (
            SELECT a.*,
                   coalesce(t.second_new_unique_tokens, 0)
                     AS second_new_unique_tokens
            FROM read_parquet({prepared}) a
            LEFT JOIN read_parquet({token_first}) t USING (wallet, timestamp)
          )
          SELECT
            wallet,
            timestamp AS activity_state_timestamp,
            cast(sum(second_events) OVER cumulative AS BIGINT) AS act_events_cum,
            cast(sum(second_buys) OVER cumulative AS BIGINT) AS act_buys_cum,
            cast(sum(second_sells) OVER cumulative AS BIGINT) AS act_sells_cum,
            cast(sum(second_launches) OVER cumulative AS BIGINT)
              AS act_launches_cum,
            cast(sum(second_burns) OVER cumulative AS BIGINT) AS act_burns_cum,
            cast(sum(second_claims) OVER cumulative AS BIGINT) AS act_claims_cum,
            cast(sum(second_liquidity_events) OVER cumulative AS BIGINT)
              AS act_liquidity_events_cum,
            cast(sum(second_tipped_events) OVER cumulative AS BIGINT)
              AS act_tipped_events_cum,
            count(*) OVER cumulative AS act_active_seconds_cum,
            dense_rank() OVER (
              PARTITION BY wallet ORDER BY timestamp // 86400
            ) AS act_active_days_cum,
            cast(sum(second_new_unique_tokens) OVER cumulative AS BIGINT)
              AS act_unique_tokens_cum,
            min(timestamp) OVER cumulative AS act_first_timestamp,
            max(timestamp) FILTER (WHERE second_buys > 0) OVER cumulative
              AS act_last_buy_timestamp,
            max(timestamp) FILTER (WHERE second_sells > 0) OVER cumulative
              AS act_last_sell_timestamp,
            min(timestamp) FILTER (WHERE second_launches > 0) OVER cumulative
              AS act_first_launch_timestamp,
            max(timestamp) FILTER (WHERE second_launches > 0) OVER cumulative
              AS act_last_launch_timestamp,
            sum(second_buy_usd) OVER cumulative AS act_buy_usd_cum,
            sum(second_sell_usd) OVER cumulative AS act_sell_usd_cum,
            sum(second_priority_fee) OVER cumulative AS act_priority_fee_cum,
            sum(second_tip_fee) OVER cumulative AS act_tip_fee_cum,
            sum(second_gas_usd) OVER cumulative AS act_gas_usd_cum,
            max(second_max_priority_fee) OVER cumulative AS act_max_priority_fee,
            max(second_max_tip_fee) OVER cumulative AS act_max_tip_fee,
            max(second_max_gas_usd) OVER cumulative AS act_max_gas_usd
          FROM seconds
          WINDOW cumulative AS (
            PARTITION BY wallet ORDER BY timestamp
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
          )
          ORDER BY wallet, activity_state_timestamp
        ) TO {output}
          (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
        """
    )

    audit = con.execute(
        """
        SELECT count(*) AS row_count, count(distinct wallet) AS wallets,
               min(activity_state_timestamp) AS min_time,
               max(activity_state_timestamp) AS max_time,
               max(act_events_cum) AS max_wallet_events
        FROM read_parquet(?)
        """,
        [str(args.states_output.resolve())],
    ).fetchone()
    print(
        "states rows=%d wallets=%d min_time=%d max_time=%d max_wallet_events=%d"
        % audit
    )


def _window_expr(alias: str, column: str) -> str:
    return f"coalesce(n.{column}, 0) - coalesce({alias}.{column}, 0)"


def join_features(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    """ASOF-join cumulative states at deployment and exact window cutoffs."""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    states = sql_path(args.states_output)
    index_features = sql_path(args.index_features)
    output = sql_path(args.output)

    window_exprs: list[str] = []
    for suffix, _ in WINDOWS:
        alias = f"w{suffix}"
        window_exprs.append(
            f"{_window_expr(alias, 'act_events_cum')} AS act_events_{suffix}"
        )
        for feature_name, cumulative_column in EVENT_COLUMNS:
            window_exprs.append(
                f"{_window_expr(alias, cumulative_column)} "
                f"AS act_{feature_name}_{suffix}"
            )
        for feature_name, cumulative_column in (
            ("buy_usd", "act_buy_usd_cum"),
            ("sell_usd", "act_sell_usd_cum"),
            ("priority_fee", "act_priority_fee_cum"),
            ("tip_fee", "act_tip_fee_cum"),
            ("gas_usd", "act_gas_usd_cum"),
            ("tipped_events", "act_tipped_events_cum"),
        ):
            window_exprs.append(
                f"{_window_expr(alias, cumulative_column)} "
                f"AS act_{feature_name}_{suffix}"
            )
    window_select = ",\n              ".join(window_exprs)
    window_joins = "\n".join(
        f"""ASOF LEFT JOIN read_parquet({states}) w{suffix}
              ON d.deployer = w{suffix}.wallet
             AND d.t_decision - {seconds} > w{suffix}.activity_state_timestamp"""
        for suffix, seconds in WINDOWS
    )

    con.execute(
        f"""
        COPY (
          SELECT
            d.*,
            n.activity_state_timestamp,
            coalesce(n.act_events_cum, 0) AS act_events_total,
            coalesce(n.act_buys_cum, 0) AS act_buys_total,
            coalesce(n.act_sells_cum, 0) AS act_sells_total,
            coalesce(n.act_launches_cum, 0) AS act_launches_total,
            coalesce(n.act_burns_cum, 0) AS act_burns_total,
            coalesce(n.act_claims_cum, 0) AS act_claims_total,
            coalesce(n.act_liquidity_events_cum, 0)
              AS act_liquidity_events_total,
            coalesce(n.act_tipped_events_cum, 0) AS act_tipped_events_total,
            coalesce(n.act_active_seconds_cum, 0) AS act_active_seconds,
            coalesce(n.act_active_days_cum, 0) AS act_active_days,
            coalesce(n.act_unique_tokens_cum, 0) AS act_unique_tokens,
            n.act_first_timestamp,
            n.activity_state_timestamp AS act_last_timestamp,
            n.act_last_buy_timestamp,
            n.act_last_sell_timestamp,
            n.act_first_launch_timestamp,
            n.act_last_launch_timestamp,
            n.act_buy_usd_cum AS act_buy_usd_total,
            n.act_sell_usd_cum AS act_sell_usd_total,
            n.act_priority_fee_cum AS act_priority_fee_total,
            n.act_tip_fee_cum AS act_tip_fee_total,
            n.act_gas_usd_cum AS act_gas_usd_total,
            n.act_max_priority_fee,
            n.act_max_tip_fee,
            n.act_max_gas_usd,
            {window_select},
            coalesce(n.act_events_cum, 0) = 0 AS act_no_prior_history,
            d.t_decision - n.activity_state_timestamp AS act_seconds_since_event,
            d.t_decision - n.act_last_buy_timestamp AS act_seconds_since_buy,
            d.t_decision - n.act_last_sell_timestamp AS act_seconds_since_sell,
            d.t_decision - n.act_last_launch_timestamp AS act_seconds_since_launch,
            n.activity_state_timestamp - n.act_first_timestamp AS act_span_seconds,
            n.act_sell_usd_cum - n.act_buy_usd_cum AS act_cashflow_usd_total,
            CASE WHEN n.act_buys_cum > 0
              THEN n.act_sells_cum::DOUBLE / n.act_buys_cum END
              AS act_sell_buy_count_ratio,
            CASE WHEN n.act_events_cum > 0
              THEN n.act_tipped_events_cum::DOUBLE / n.act_events_cum END
              AS act_tipped_event_rate,
            CASE WHEN n.act_events_cum > 0
              THEN n.act_unique_tokens_cum::DOUBLE / n.act_events_cum END
              AS act_unique_token_event_ratio,
            CASE WHEN n.act_buys_cum > 0
              THEN n.act_buy_usd_cum / n.act_buys_cum END
              AS act_mean_buy_usd,
            CASE WHEN n.act_sells_cum > 0
              THEN n.act_sell_usd_cum / n.act_sells_cum END
              AS act_mean_sell_usd,
            CASE WHEN n.act_events_cum > 0
              THEN n.act_gas_usd_cum / n.act_events_cum END
              AS act_mean_gas_usd,
            CASE WHEN n.act_tipped_events_cum > 0
              THEN n.act_tip_fee_cum / n.act_tipped_events_cum END
              AS act_mean_tip_fee_when_tipped,
            CASE WHEN n.act_launches_cum > 1
              THEN (n.act_last_launch_timestamp - n.act_first_launch_timestamp)::DOUBLE
                   / (n.act_launches_cum - 1) END
              AS act_mean_launch_interval
          FROM read_parquet({index_features}) d
          ASOF LEFT JOIN read_parquet({states}) n
            ON d.deployer = n.wallet
           AND d.t_decision > n.activity_state_timestamp
          {window_joins}
        ) TO {output}
          (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
        """
    )

    audit = con.execute(
        """
        SELECT
          count(*) AS row_count,
          sum(label) AS positives,
          count(*) FILTER (WHERE activity_state_timestamp >= t_decision)
            decision_leakage,
          count(*) FILTER (WHERE act_last_timestamp >= t_decision)
            event_leakage,
          count(*) FILTER (WHERE act_no_prior_history) AS no_history,
          count(*) FILTER (WHERE activity_state_timestamp = t_decision - 1)
            previous_second_state,
          count(distinct token_address) AS unique_tokens
        FROM read_parquet(?)
        """,
        [str(args.output.resolve())],
    ).fetchone()
    print(
        "joined rows=%d positives=%d unique_tokens=%d decision_leakage=%d "
        "event_leakage=%d no_history=%d previous_second_state=%d"
        % (audit[0], audit[1], audit[6], audit[2], audit[3], audit[4], audit[5])
    )
    if audit[2] or audit[3] or audit[0] != audit[6]:
        raise RuntimeError("activity feature causal/uniqueness audit failed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--negative-activity",
        type=pathlib.Path,
        default=ROOT / "data/core/not_bought_deployers_activity.parquet",
    )
    parser.add_argument(
        "--positive-activity",
        type=pathlib.Path,
        default=ROOT / "data/core/bought_deployers_activity.parquet",
    )
    parser.add_argument(
        "--index-features",
        type=pathlib.Path,
        default=ROOT / "artifacts/features/index_features.parquet",
    )
    parser.add_argument(
        "--prepared-output",
        type=pathlib.Path,
        default=ROOT / "artifacts/features/activity_wallet_second.parquet",
    )
    parser.add_argument(
        "--states-output",
        type=pathlib.Path,
        default=ROOT / "artifacts/features/activity_cumulative_states.parquet",
    )
    parser.add_argument(
        "--token-first-output",
        type=pathlib.Path,
        default=ROOT / "artifacts/features/activity_new_tokens_by_second.parquet",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=ROOT / "artifacts/features/index_activity_asof_features.parquet",
    )
    parser.add_argument(
        "--stage", choices=("all", "prepare", "states", "join"), default="all"
    )
    parser.add_argument("--memory-limit", default="16GB")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--temp-dir",
        type=pathlib.Path,
        default=ROOT / "artifacts/features/duckdb_activity_asof_tmp",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    con = duckdb.connect()
    configure(con, args)
    start = time.perf_counter()
    if args.stage in ("all", "prepare"):
        prepare_activity(con, args)
        print(f"prepare_seconds={time.perf_counter() - start:.1f}")
    if args.stage in ("all", "states"):
        states_start = time.perf_counter()
        build_states(con, args)
        print(f"states_seconds={time.perf_counter() - states_start:.1f}")
    if args.stage in ("all", "join"):
        join_start = time.perf_counter()
        join_features(con, args)
        print(f"join_seconds={time.perf_counter() - join_start:.1f}")
    print(f"total_seconds={time.perf_counter() - start:.1f}")


if __name__ == "__main__":
    main()
