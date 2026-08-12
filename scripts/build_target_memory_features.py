"""Build strictly decision-time deployer memory features.

The target wallet's *buy* becomes observable only at its recorded buy second;
its amount/cost comes from that exact first-buy transaction, never later adds.
Likewise, a trade outcome becomes observable only at its recorded close second.
Every ASOF condition below is strict (candidate ``t_decision > event_time``), so
the candidate deployment can never contribute its own label or outcome.  The
same conservative rule excludes all same-second events when transaction order
is unavailable for the full deployment universe.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import duckdb


def sql_path(path: pathlib.Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/index_features.parquet"),
        help="Full deployment universe with label, deployer and t_decision.",
    )
    parser.add_argument(
        "--positive-index",
        type=pathlib.Path,
        default=pathlib.Path("data/core/bought_deploy_txs_index.parquet"),
    )
    parser.add_argument(
        "--latency",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/part1/latency_matches.parquet"),
    )
    parser.add_argument(
        "--token-metrics",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/part1/per_token_metrics.parquet"),
    )
    parser.add_argument(
        "--wallet-activity",
        type=pathlib.Path,
        default=pathlib.Path("data/wallet/5brv79e_activity.parquet"),
        help="Target-wallet events used to value only the first buy transaction.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/target_memory_features.parquet"),
    )
    parser.add_argument(
        "--events-output",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/target_memory_events.parquet"),
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=pathlib.Path("reports/target_memory_feature_audit.json"),
    )
    parser.add_argument("--memory-limit", default="12GB")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    for required in (
        args.input,
        args.positive_index,
        args.latency,
        args.token_metrics,
        args.wallet_activity,
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.events_output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.parent / "duckdb_target_memory_tmp"
    temp.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET TimeZone='UTC'")
    con.execute(f"SET temp_directory={sql_path(temp)}")

    # One event row per indexed target buy.  latency_matches already links the
    # deployment record to the target wallet's first observed buy transaction.
    con.execute(
        f"""
        COPY (
          WITH indexed AS (
            SELECT
              token_address,
              tx_signer AS deployer,
              blockTime::BIGINT AS deployment_time
            FROM read_parquet({sql_path(args.positive_index)})
            QUALIFY row_number() OVER (
              PARTITION BY token_address ORDER BY blockTime, tx_hash
            ) = 1
          ),
          latency AS (
            SELECT
              token_address,
              tx_hash AS buy_tx_hash,
              timestamp::BIGINT AS buy_time,
              blockSlot_raw::BIGINT AS buy_slot,
              transaction_index::BIGINT AS buy_transaction_index,
              latency_slots::BIGINT AS latency_slots
            FROM read_parquet({sql_path(args.latency)})
            QUALIFY row_number() OVER (
              PARTITION BY token_address
              ORDER BY timestamp, blockSlot_raw, transaction_index, tx_hash
            ) = 1
          ),
          first_buy_tx AS (
            SELECT
              token_address,
              tx_hash AS buy_tx_hash,
              timestamp::BIGINT AS buy_time,
              sum(
                CASE WHEN upper(coalesce(quote_token_symbol, '')) = 'SOL'
                     THEN try_cast(quote_amount AS DOUBLE) END
              )::DOUBLE AS entry_quote_sol,
              sum(
                coalesce(try_cast(cost_usd AS DOUBLE), 0)
                + coalesce(try_cast(gas_usd AS DOUBLE), 0)
                + coalesce(try_cast(dex_usd AS DOUBLE), 0)
              )::DOUBLE AS entry_cost_usd
            FROM read_parquet({sql_path(args.wallet_activity)})
            WHERE event_type = 'buy'
            GROUP BY token_address, tx_hash, timestamp
          )
          SELECT
            i.token_address,
            i.deployer,
            i.deployment_time,
            l.buy_time,
            l.buy_tx_hash,
            l.buy_slot,
            l.buy_transaction_index,
            l.latency_slots,
            wb.entry_quote_sol,
            wb.entry_cost_usd,
            m.provider_net_pnl_usd::DOUBLE AS realized_pnl_usd,
            m.provider_roi::DOUBLE AS realized_roi,
            CASE
              WHEN m.closed_observed
              THEN cast(floor(m.close_time) AS BIGINT)
            END AS close_time,
            cast(coalesce(m.closed_observed, false) AS UTINYINT) AS closed_observed
          FROM indexed i
          JOIN latency l USING (token_address)
          LEFT JOIN first_buy_tx wb
            ON l.token_address = wb.token_address
           AND l.buy_tx_hash = wb.buy_tx_hash
           AND l.buy_time = wb.buy_time
          LEFT JOIN read_parquet({sql_path(args.token_metrics)}) m
            USING (token_address)
        ) TO {sql_path(args.events_output)}
          (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # Fixed-window counts are differences between strict ASOF cumulative
    # states at t and t-window.  This avoids a many-to-many range join over the
    # multi-million-row candidate universe.
    con.execute(
        f"""
        COPY (
          WITH buy_second AS (
            SELECT
              deployer,
              buy_time AS event_time,
              count(*)::BIGINT AS buys_at_second,
              sum(coalesce(entry_quote_sol, 0))::DOUBLE AS entry_sol_at_second,
              sum(coalesce(entry_cost_usd, 0))::DOUBLE AS entry_usd_at_second,
              sum(cast(latency_slots = 0 AS BIGINT))::BIGINT AS same_slot_at_second
            FROM read_parquet({sql_path(args.events_output)})
            WHERE buy_time IS NOT NULL
            GROUP BY deployer, buy_time
          ),
          buy_cumulative AS (
            SELECT
              deployer,
              event_time,
              sum(buys_at_second) OVER w AS cumulative_buys,
              sum(entry_sol_at_second) OVER w AS cumulative_entry_sol,
              sum(entry_usd_at_second) OVER w AS cumulative_entry_usd,
              sum(same_slot_at_second) OVER w AS cumulative_same_slot
            FROM buy_second
            WINDOW w AS (
              PARTITION BY deployer ORDER BY event_time
              ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            )
          ),
          close_second AS (
            SELECT
              deployer,
              close_time AS event_time,
              count(*)::BIGINT AS closes_at_second,
              sum(realized_pnl_usd)::DOUBLE AS pnl_at_second,
              sum(realized_roi)::DOUBLE AS roi_at_second,
              sum(cast(realized_pnl_usd > 0 AS BIGINT))::BIGINT AS wins_at_second
            FROM read_parquet({sql_path(args.events_output)})
            WHERE close_time IS NOT NULL
              AND realized_pnl_usd IS NOT NULL
              AND realized_roi IS NOT NULL
            GROUP BY deployer, close_time
          ),
          close_cumulative AS (
            SELECT
              deployer,
              event_time,
              sum(closes_at_second) OVER w AS cumulative_closes,
              sum(pnl_at_second) OVER w AS cumulative_pnl_usd,
              sum(roi_at_second) OVER w AS cumulative_roi,
              sum(wins_at_second) OVER w AS cumulative_wins
            FROM close_second
            WINDOW w AS (
              PARTITION BY deployer ORDER BY event_time
              ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            )
          )
          SELECT
            d.*,
            coalesce(h0.cumulative_buys, 0)::BIGINT AS target_prior_buys,
            (coalesce(h0.cumulative_buys, 0)
              - coalesce(h1h.cumulative_buys, 0))::BIGINT AS target_buys_1h,
            (coalesce(h0.cumulative_buys, 0)
              - coalesce(h24h.cumulative_buys, 0))::BIGINT AS target_buys_24h,
            (coalesce(h0.cumulative_buys, 0)
              - coalesce(h7d.cumulative_buys, 0))::BIGINT AS target_buys_7d,
            (coalesce(h0.cumulative_buys, 0)
              - coalesce(h30d.cumulative_buys, 0))::BIGINT AS target_buys_30d,
            CASE WHEN h0.cumulative_buys > 0
              THEN h0.cumulative_entry_sol / h0.cumulative_buys END
              AS target_prior_entry_sol_mean,
            CASE WHEN h0.cumulative_buys > 0
              THEN h0.cumulative_entry_usd / h0.cumulative_buys END
              AS target_prior_entry_usd_mean,
            CASE WHEN h0.cumulative_buys > 0
              THEN h0.cumulative_same_slot / h0.cumulative_buys END
              AS target_prior_same_slot_rate,
            CASE WHEN h0.event_time IS NOT NULL
              THEN d.t_decision - h0.event_time END
              AS seconds_since_target_buy,
            cast(h0.event_time IS NOT NULL AS UTINYINT)
              AS target_previously_selected_deployer,
            h0.event_time AS target_history_max_timestamp,
            coalesce(o.cumulative_closes, 0)::BIGINT AS target_prior_closed_trades,
            CASE WHEN o.cumulative_closes > 0
              THEN o.cumulative_pnl_usd / o.cumulative_closes END
              AS target_prior_pnl_usd_mean,
            CASE WHEN o.cumulative_closes > 0
              THEN o.cumulative_roi / o.cumulative_closes END
              AS target_prior_roi_mean,
            CASE WHEN o.cumulative_closes > 0
              THEN o.cumulative_wins / o.cumulative_closes END
              AS target_prior_win_rate,
            o.cumulative_pnl_usd AS target_prior_pnl_usd_sum,
            CASE WHEN o.event_time IS NOT NULL
              THEN d.t_decision - o.event_time END
              AS seconds_since_target_close,
            o.event_time AS target_outcome_history_max_timestamp
          FROM read_parquet({sql_path(args.input)}) d
          ASOF LEFT JOIN buy_cumulative h0
            ON d.deployer = h0.deployer AND d.t_decision > h0.event_time
          ASOF LEFT JOIN buy_cumulative h1h
            ON d.deployer = h1h.deployer AND d.t_decision - 3600 > h1h.event_time
          ASOF LEFT JOIN buy_cumulative h24h
            ON d.deployer = h24h.deployer AND d.t_decision - 86400 > h24h.event_time
          ASOF LEFT JOIN buy_cumulative h7d
            ON d.deployer = h7d.deployer AND d.t_decision - 604800 > h7d.event_time
          ASOF LEFT JOIN buy_cumulative h30d
            ON d.deployer = h30d.deployer AND d.t_decision - 2592000 > h30d.event_time
          ASOF LEFT JOIN close_cumulative o
            ON d.deployer = o.deployer AND d.t_decision > o.event_time
        ) TO {sql_path(args.output)}
          (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
        """
    )

    audit_row = con.execute(
        """
        SELECT
          count(*) AS rows,
          count(distinct token_address) AS unique_tokens,
          sum(label) AS positives,
          count(*) FILTER (WHERE target_history_max_timestamp >= t_decision)
            AS buy_leakage,
          count(*) FILTER (WHERE target_outcome_history_max_timestamp >= t_decision)
            AS outcome_leakage,
          count(*) FILTER (
            WHERE target_buys_1h < 0 OR target_buys_24h < target_buys_1h
               OR target_buys_7d < target_buys_24h
               OR target_buys_30d < target_buys_7d
               OR target_prior_buys < target_buys_30d
          ) AS invalid_windows,
          count(*) FILTER (WHERE target_previously_selected_deployer = 1)
            AS known_rows,
          sum(label) FILTER (WHERE target_previously_selected_deployer = 1)
            AS known_positives,
          min(t_decision), max(t_decision)
        FROM read_parquet(?)
        """,
        [str(args.output.resolve())],
    ).fetchone()
    input_rows = con.execute(
        "SELECT count(*), count(distinct token_address), sum(label) FROM read_parquet(?)",
        [str(args.input.resolve())],
    ).fetchone()
    event_row = con.execute(
        """
        SELECT count(*), count(distinct token_address), count(distinct deployer),
               count(*) FILTER (WHERE close_time IS NOT NULL),
               count(*) FILTER (WHERE entry_cost_usd IS NOT NULL),
               count(*) FILTER (WHERE entry_quote_sol IS NOT NULL)
        FROM read_parquet(?)
        """,
        [str(args.events_output.resolve())],
    ).fetchone()
    report = {
        "input": {
            "rows": input_rows[0],
            "unique_tokens": input_rows[1],
            "positives": input_rows[2],
        },
        "output": {
            "rows": audit_row[0],
            "unique_tokens": audit_row[1],
            "positives": audit_row[2],
            "known_rows": audit_row[6],
            "known_positives": audit_row[7],
            "min_time": audit_row[8],
            "max_time": audit_row[9],
        },
        "events": {
            "indexed_buys": event_row[0],
            "unique_tokens": event_row[1],
            "unique_deployers": event_row[2],
            "closed_outcomes": event_row[3],
            "first_buy_cost_usd_matched": event_row[4],
            "first_buy_sol_quote_matched": event_row[5],
        },
        "causal_audit": {
            "buy_history_at_or_after_decision": audit_row[3],
            "outcome_history_at_or_after_decision": audit_row[4],
            "invalid_nested_windows": audit_row[5],
            "same_second_policy": "excluded when full-universe transaction order is unavailable",
            "buy_availability": "recorded target buy time",
            "buy_value_provenance": "only the matched first-buy transaction; later add-on buys are excluded",
            "outcome_availability": "recorded close time, never deployment time",
        },
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if (
        input_rows != audit_row[:3]
        or audit_row[0] != audit_row[1]
        or event_row[4] != event_row[0]
        or any(audit_row[i] for i in (3, 4, 5))
    ):
        raise RuntimeError("target-memory causal or row-identity audit failed")


if __name__ == "__main__":
    main()
