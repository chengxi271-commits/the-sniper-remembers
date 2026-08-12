"""Build causal deployment-index features for the full labeled population.

This is deliberately narrower than the eventual model: it establishes the
label universe and time-safe recurrence/market-state features while the much
larger activity table is being acquired.  Same-second launches are grouped so
no arbitrary row order within a second can leak another simultaneous launch.
"""

from __future__ import annotations

import argparse
import pathlib

import duckdb


BOT_START = 1_773_305_601  # 2026-03-12 08:53:21 UTC, first labeled buy deploy.
TEST_END = 1_782_864_000  # 2026-07-01 00:00:00 UTC.


def sql_path(path: pathlib.Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positive", type=pathlib.Path, default=pathlib.Path("data/core/bought_deploy_txs_index.parquet"))
    parser.add_argument("--negative", type=pathlib.Path, default=pathlib.Path("data/core/not_bought_deploy_txs_index.parquet"))
    parser.add_argument(
        "--combined",
        type=pathlib.Path,
        help="Optional public full index with a bot_bought label column. "
        "When supplied, --positive/--negative are not read.",
    )
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("artifacts/features/index_features.parquet"))
    parser.add_argument("--memory-limit", default="12GB")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.parent / "duckdb_tmp"
    temporary.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET TimeZone='UTC'")
    con.execute(f"SET temp_directory={sql_path(temporary)}")
    if args.combined is not None:
        labeled_sql = f"""
            SELECT
              tx_hash, line_number, blockTime, blockSlot, token_address,
              tx_signer, creator_address, bot_bought::UTINYINT AS label
            FROM read_parquet({sql_path(args.combined)})
        """
    else:
        labeled_sql = f"""
            SELECT *, 1::UTINYINT AS label FROM read_parquet({sql_path(args.positive)})
            UNION ALL BY NAME
            SELECT *, 0::UTINYINT AS label FROM read_parquet({sql_path(args.negative)})
        """

    con.execute(
        f"""
        COPY (
          WITH labeled AS (
            {labeled_sql}
          ),
          base AS (
            SELECT
              tx_hash,
              blockTime::BIGINT AS t_decision,
              blockSlot::BIGINT AS deploy_slot,
              token_address,
              tx_signer AS deployer,
              creator_address,
              label,
              count(*) OVER (PARTITION BY tx_hash) AS deployments_in_tx
            FROM labeled
            WHERE blockTime >= {BOT_START} AND blockTime < {TEST_END}
            QUALIFY row_number() OVER (
              PARTITION BY token_address
              ORDER BY label DESC, blockTime, tx_hash
            ) = 1
          ),
          deployer_second AS (
            SELECT deployer, t_decision, count(*) AS launches_at_second
            FROM base GROUP BY deployer, t_decision
          ),
          deployer_history AS (
            SELECT
              deployer,
              t_decision,
              coalesce(sum(launches_at_second) OVER (
                PARTITION BY deployer ORDER BY t_decision
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
              ), 0) AS deployer_prior_launches,
              coalesce(sum(launches_at_second) OVER (
                PARTITION BY deployer ORDER BY t_decision
                RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
              ), 0) AS deployer_launches_1h,
              coalesce(sum(launches_at_second) OVER (
                PARTITION BY deployer ORDER BY t_decision
                RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
              ), 0) AS deployer_launches_24h,
              coalesce(sum(launches_at_second) OVER (
                PARTITION BY deployer ORDER BY t_decision
                RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING
              ), 0) AS deployer_launches_7d,
              lag(t_decision) OVER (
                PARTITION BY deployer ORDER BY t_decision
              ) AS deployer_history_max_timestamp
            FROM deployer_second
          ),
          global_second AS (
            SELECT t_decision, count(*) AS launches_at_second
            FROM base GROUP BY t_decision
          ),
          global_history AS (
            SELECT
              t_decision,
              coalesce(sum(launches_at_second) OVER (
                ORDER BY t_decision RANGE BETWEEN 60 PRECEDING AND 1 PRECEDING
              ), 0) AS market_launches_1m,
              coalesce(sum(launches_at_second) OVER (
                ORDER BY t_decision RANGE BETWEEN 300 PRECEDING AND 1 PRECEDING
              ), 0) AS market_launches_5m,
              coalesce(sum(launches_at_second) OVER (
                ORDER BY t_decision RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
              ), 0) AS market_launches_1h,
              lag(t_decision) OVER (ORDER BY t_decision)
                AS market_history_max_timestamp
            FROM global_second
          )
          SELECT
            b.tx_hash, b.token_address, b.deployer, b.t_decision,
            b.deploy_slot, b.label, b.deployments_in_tx,
            dh.deployer_prior_launches,
            dh.deployer_launches_1h,
            dh.deployer_launches_24h,
            dh.deployer_launches_7d,
            b.t_decision - dh.deployer_history_max_timestamp
              AS seconds_since_deployer_launch,
            gh.market_launches_1m, gh.market_launches_5m, gh.market_launches_1h,
            sin(2 * pi() * extract(hour FROM to_timestamp(b.t_decision)) / 24)
              AS hour_sin,
            cos(2 * pi() * extract(hour FROM to_timestamp(b.t_decision)) / 24)
              AS hour_cos,
            sin(2 * pi() * extract(dow FROM to_timestamp(b.t_decision)) / 7)
              AS weekday_sin,
            cos(2 * pi() * extract(dow FROM to_timestamp(b.t_decision)) / 7)
              AS weekday_cos,
            dh.deployer_history_max_timestamp,
            gh.market_history_max_timestamp
          FROM base b
          JOIN deployer_history dh USING (deployer, t_decision)
          JOIN global_history gh USING (t_decision)
        ) TO {sql_path(args.output)}
          (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
        """
    )
    audit = con.execute(
        """
        SELECT count(*) AS n_rows, sum(label) AS positives,
          count(*) FILTER (WHERE deployer_history_max_timestamp >= t_decision)
            deployer_leakage,
          count(*) FILTER (WHERE market_history_max_timestamp >= t_decision)
            market_leakage,
          count(distinct token_address) unique_tokens,
          min(t_decision) min_time, max(t_decision) max_time
        FROM read_parquet(?)
        """,
        [str(args.output.resolve())],
    ).fetchone()
    print(
        "rows=%d positives=%d unique_tokens=%d deployer_leakage=%d "
        "market_leakage=%d min_time=%d max_time=%d" %
        (audit[0], audit[1], audit[4], audit[2], audit[3], audit[5], audit[6])
    )
    if audit[2] or audit[3] or audit[0] != audit[4]:
        raise RuntimeError("index feature causal/uniqueness audit failed")


if __name__ == "__main__":
    main()
