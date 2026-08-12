"""Small deterministic boundary test for build_activity_asof_features.py."""

from __future__ import annotations

import pathlib
import tempfile
from types import SimpleNamespace

import duckdb

from build_activity_asof_features import (
    build_states,
    configure,
    join_features,
    prepare_activity,
)


ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="activity_asof_", dir=cache) as raw:
        work = pathlib.Path(raw)
        activity = work / "activity.parquet"
        index = work / "index.parquet"
        con = duckdb.connect()
        con.execute(
            """
            COPY (
              SELECT * FROM (VALUES
                ('A', 100::BIGINT, 'buy',    'TOKEN_A', '2', '5'),
                ('A', 200::BIGINT, 'launch', 'TOKEN_B', '0', NULL),
                ('A', 200::BIGINT, 'buy',    'TOKEN_B', '3', '7'),
                ('A', 3700::BIGINT, 'sell',  'TOKEN_B', '1', '11')
              ) a(wallet, timestamp, event_type, token_address,
                  token_amount, price_usd)
            ) TO ? (FORMAT PARQUET)
            """,
            [str(activity)],
        )
        con.execute(
            """
            COPY (
              SELECT * FROM (VALUES
                ('TX0', 'DEPLOY_0', 'A', 3700::BIGINT, 1::BIGINT, 0::UTINYINT),
                ('TX1', 'DEPLOY_1', 'A', 3701::BIGINT, 2::BIGINT, 1::UTINYINT)
              ) i(tx_hash, token_address, deployer, t_decision, deploy_slot,
                  "label")
            ) TO ? (FORMAT PARQUET)
            """,
            [str(index)],
        )
        args = SimpleNamespace(
            negative_activity=activity,
            positive_activity=activity,
            index_features=index,
            prepared_output=work / "prepared.parquet",
            token_first_output=work / "tokens.parquet",
            states_output=work / "states.parquet",
            output=work / "joined.parquet",
            memory_limit="1GB",
            threads=2,
            temp_dir=work / "tmp",
        )
        configure(con, args)
        prepare_activity(con, args)
        build_states(con, args)
        join_features(con, args)
        got = con.execute(
            """
            SELECT t_decision, act_events_total, act_events_1h,
                   act_unique_tokens, act_buy_usd_1h,
                   act_seconds_since_event
            FROM read_parquet(?) ORDER BY t_decision
            """,
            [str(args.output)],
        ).fetchall()
        expected = [
            (3700, 3, 3, 2, 31.0, 3500),
            (3701, 4, 3, 2, 21.0, 1),
        ]
        if got != expected:
            raise AssertionError(f"strict ASOF boundary mismatch: {got!r}")
        print("activity_asof_boundary_test=PASS")


if __name__ == "__main__":
    main()
