"""Literal-slot June replay for the frozen Part 3 selectors.

The selected token universe comes from the already-frozen June prediction
artifact.  Post-deployment trades are opened only after membership is fixed;
they are evaluation evidence and never enter Part 2 features or scores.

Headline fills are strict:

* delay 0: first observed buy in the deployment slot at or after the frozen
  pre-June reachable position (deploy transaction index + 115);
* delay +1/+2: first observed buy in exactly deploy_slot + 1/+2;
* no trade in the requested slot means unfilled -- no future-slot carry.

A separate next-liquidity diagnostic carries each boundary forward to the
next observed buy and reports the realized slot lag.  Both policies exit at
the first observed sell at least six whole seconds after the entry event.
The supplied ``price_usd`` is used as a transaction-level price-state proxy,
not as a reconstructed fill with our own size injected into the curve.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import duckdb

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solana_slot_replay_mpl")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRADES = ROOT / "data/supplements/selected_june_trades.parquet"
PREDICTIONS = ROOT / "artifacts/models/memory_baseline/june_frozen_predictions.parquet"
LATENCY = ROOT / "artifacts/part1/latency_matches.parquet"
PRIOR_PART3 = ROOT / "artifacts/part3_replica/summary.json"
OUT = ROOT / "artifacts/part3_trade_replay"
REPORT = ROOT / "reports/part3_trade_replay.md"

BOT_BUDGET = 4_195
MAY_BUDGET = 5_077
HOLD_SECONDS = 6
FROZEN_PERIOD_END = 1_780_272_000  # 2026-06-01T00:00:00Z
EVENT_SLOT_FACTOR = 10_000_000
EVENT_TX_FACTOR = 100
DELAYS = (0, 1, 2)


def qpath(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def finite(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): finite(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def max_drawdown(pnl: pd.Series) -> float:
    if len(pnl) == 0:
        return float("nan")
    equity = np.concatenate(([0.0], np.cumsum(pnl.to_numpy(float))))
    peak = np.maximum.accumulate(equity)
    return float(np.max(peak - equity))


def load_frozen_contract() -> tuple[float, float, float, float, dict[str, Any]]:
    prior = json.loads(PRIOR_PART3.read_text(encoding="utf-8"))
    fee = prior["pre_june_frozen_fee_and_hold"]
    stake = prior["pre_june_frozen_stake"]
    observed = prior["observed_bot_baseline"]
    if int(round(float(fee["median_hold_seconds"]))) != HOLD_SECONDS:
        raise RuntimeError("Frozen pre-June hold contract changed")
    return (
        float(fee["median_buy_cost_rate"]),
        float(fee["median_sell_cost_rate"]),
        float(stake["median_net_entry_cash_outlay_usd"]),
        float(observed["total_net_invested_usd"]),
        observed,
    )


def prepare_tables(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    trade = qpath(TRADES)
    prediction = qpath(PREDICTIONS)
    latency = qpath(LATENCY)

    con.execute(
        f"""
        CREATE TEMP VIEW trade_events AS
        SELECT
          token_address, block_slot, tx_index, event_index, tx_hash,
          block_time, side, price_usd, amount_usd, base_amount,
          deploy_block_time, deploy_block_slot, deploy_tx_index,
          target_bot_bought, target_first_buy_tx_hash,
          target_first_buy_slot, target_first_buy_tx_index,
          block_slot * {EVENT_SLOT_FACTOR}::BIGINT
            + tx_index * {EVENT_TX_FACTOR}::BIGINT + event_index AS event_order
        FROM read_parquet('{trade}')
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE membership AS
        WITH ranked AS (
          SELECT token_address, label, probability,
                 row_number() OVER (
                   ORDER BY probability DESC, token_address ASC
                 ) AS frozen_rank
          FROM read_parquet('{prediction}')
        )
        SELECT *, frozen_rank <= {BOT_BUDGET} AS in_top4195,
                  frozen_rank <= {MAY_BUDGET} AS in_top5077
        FROM ranked
        WHERE frozen_rank <= {MAY_BUDGET}
        """
    )
    membership_stats = con.execute(
        """
        SELECT count(*) AS selected, sum(label) AS positives,
               count(DISTINCT token_address) AS unique_tokens
        FROM membership
        """
    ).fetchone()
    if membership_stats != (MAY_BUDGET, 1_541, MAY_BUDGET):
        raise RuntimeError(f"Frozen membership changed: {membership_stats}")

    frozen_position = con.execute(
        f"""
        SELECT count(*) AS n,
               median(transaction_index_delta) AS median_delta,
               quantile_cont(transaction_index_delta, 0.25) AS q25_delta,
               quantile_cont(transaction_index_delta, 0.75) AS q75_delta
        FROM read_parquet('{latency}')
        WHERE timestamp < {FROZEN_PERIOD_END}
          AND latency_slots = 0
          AND transaction_index_delta IS NOT NULL
        """
    ).fetchone()
    reachable_delta = int(round(float(frozen_position[1])))
    if (reachable_delta, float(frozen_position[2]), float(frozen_position[3])) != (
        115,
        49.0,
        232.0,
    ):
        raise RuntimeError(f"Pre-June position contract changed: {frozen_position}")

    con.execute(
        """
        CREATE TEMP TABLE token_meta AS
        SELECT token_address,
               any_value(deploy_block_time) AS deploy_time,
               any_value(deploy_block_slot) AS deploy_slot,
               any_value(deploy_tx_index) AS deploy_tx_index,
               any_value(target_first_buy_tx_hash) AS target_first_buy_tx_hash,
               any_value(target_first_buy_slot) AS target_first_buy_slot,
               any_value(target_first_buy_tx_index) AS target_first_buy_tx_index
        FROM trade_events
        GROUP BY token_address
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE boundaries AS
        SELECT m.*, x.deploy_time, x.deploy_slot, x.deploy_tx_index,
               x.target_first_buy_tx_hash, x.target_first_buy_slot,
               x.target_first_buy_tx_index, d.delay_slots,
               CASE WHEN d.delay_slots = 0
                    THEN x.deploy_slot
                    ELSE x.deploy_slot + d.delay_slots END AS requested_slot,
               CASE WHEN d.delay_slots = 0
                    THEN x.deploy_tx_index + {reachable_delta}
                    ELSE 0 END AS requested_tx_index,
               CASE WHEN d.delay_slots = 0
                    THEN x.deploy_slot * {EVENT_SLOT_FACTOR}::BIGINT
                       + (x.deploy_tx_index + {reachable_delta})
                         * {EVENT_TX_FACTOR}::BIGINT
                    ELSE (x.deploy_slot + d.delay_slots)
                         * {EVENT_SLOT_FACTOR}::BIGINT END AS boundary_order
        FROM membership m
        LEFT JOIN token_meta x USING (token_address)
        CROSS JOIN (VALUES (0), (1), (2)) AS d(delay_slots)
        """
    )
    return {
        "pre_june_same_slot_observations": int(frozen_position[0]),
        "reachable_tx_index_delta_median": reachable_delta,
        "reachable_tx_index_delta_q25": float(frozen_position[2]),
        "reachable_tx_index_delta_q75": float(frozen_position[3]),
    }


def audit_trade_semantics(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    row = con.execute(
        """
        WITH ratios AS (
          SELECT amount_usd / nullif(price_usd * base_amount, 0) AS ratio
          FROM trade_events
          WHERE amount_usd > 0 AND price_usd > 0 AND base_amount > 0
        )
        SELECT
          (SELECT count(*) FROM trade_events) AS rows,
          (SELECT count(DISTINCT token_address) FROM trade_events) AS tokens,
          (SELECT count(DISTINCT tx_hash) FROM trade_events) AS transactions,
          (SELECT count(*) FROM trade_events
             WHERE price_usd IS NULL OR NOT isfinite(price_usd)
                OR price_usd <= 0) AS invalid_price_rows,
          (SELECT count(*) - count(DISTINCT
             (token_address, block_slot, tx_index, event_index))
             FROM trade_events) AS duplicate_event_keys,
          (SELECT count(DISTINCT token_address) FROM trade_events
             WHERE target_bot_bought = 1) AS selected_positive_tokens,
          (SELECT count(DISTINCT token_address) FROM trade_events
             WHERE target_bot_bought = 1
               AND tx_hash = target_first_buy_tx_hash
               AND block_slot = target_first_buy_slot
               AND tx_index = target_first_buy_tx_index
               AND side = 'buy') AS exact_target_first_buy_matches,
          (SELECT median(ratio) FROM ratios) AS median_amount_to_mark_ratio,
          (SELECT quantile_cont(ratio, 0.01) FROM ratios) AS p01_amount_to_mark_ratio,
          (SELECT quantile_cont(ratio, 0.99) FROM ratios) AS p99_amount_to_mark_ratio
        """
    ).fetchone()
    keys = [
        "rows",
        "tokens",
        "transactions",
        "invalid_price_rows",
        "duplicate_event_keys",
        "selected_positive_tokens",
        "exact_target_first_buy_matches",
        "median_amount_to_mark_ratio",
        "p01_amount_to_mark_ratio",
        "p99_amount_to_mark_ratio",
    ]
    audit = dict(zip(keys, map(finite, row)))
    if audit["invalid_price_rows"] != 0 or audit["duplicate_event_keys"] != 0:
        raise RuntimeError(f"Trade event audit failed: {audit}")
    if audit["exact_target_first_buy_matches"] != audit["selected_positive_tokens"]:
        raise RuntimeError(f"Target first-buy identity audit failed: {audit}")
    audit["price_interpretation"] = (
        "price_usd is a positive provider transaction-level price-state mark. "
        "It is not treated as the observed trade's cash-flow VWAP because "
        "amount_usd/(price_usd*base_amount) has non-trivial tails. Entry is "
        "anchored to an observed buy and exit to an observed sell, but our own "
        "size, curve impact, priority, slippage and fill probability are absent."
    )
    return audit


def create_entry_and_exit_tables(
    con: duckdb.DuckDBPyConnection,
    buy_cost: float,
    sell_cost: float,
) -> None:
    # One observed buy in the requested slot.  Delay 0 additionally respects
    # the pre-June reachable transaction-index boundary.
    con.execute(
        """
        CREATE TEMP TABLE strict_entry_match AS
        SELECT b.token_address, b.delay_slots,
               arg_min(t.block_slot, t.event_order) AS entry_slot,
               arg_min(t.tx_index, t.event_order) AS entry_tx_index,
               arg_min(t.event_index, t.event_order) AS entry_event_index,
               arg_min(t.tx_hash, t.event_order) AS entry_tx_hash,
               arg_min(t.block_time, t.event_order) AS entry_time,
               arg_min(t.price_usd, t.event_order) AS entry_price_usd
        FROM boundaries b
        JOIN trade_events t
          ON b.token_address = t.token_address
         AND t.side = 'buy'
         AND t.block_slot = b.requested_slot
         AND (b.delay_slots > 0 OR t.tx_index >= b.requested_tx_index)
        GROUP BY b.token_address, b.delay_slots
        """
    )
    # Diagnostic only: carry the same boundary to the next observed buy.
    con.execute(
        """
        CREATE TEMP TABLE buy_events AS
        SELECT token_address, event_order,
               block_slot AS entry_slot, tx_index AS entry_tx_index,
               event_index AS entry_event_index, tx_hash AS entry_tx_hash,
               block_time AS entry_time, price_usd AS entry_price_usd
        FROM trade_events
        WHERE side = 'buy'
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE next_entry_match AS
        SELECT b.token_address, b.delay_slots,
               e.entry_slot, e.entry_tx_index, e.entry_event_index,
               e.entry_tx_hash, e.entry_time, e.entry_price_usd
        FROM boundaries b
        ASOF LEFT JOIN buy_events e
          ON b.token_address = e.token_address
         AND b.boundary_order <= e.event_order
        WHERE b.deploy_slot IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE sell_first_by_second AS
        SELECT token_address, block_time AS exit_time,
               arg_min(block_slot, event_order) AS exit_slot,
               arg_min(tx_index, event_order) AS exit_tx_index,
               arg_min(event_index, event_order) AS exit_event_index,
               arg_min(tx_hash, event_order) AS exit_tx_hash,
               arg_min(price_usd, event_order) AS exit_price_usd
        FROM trade_events
        WHERE side = 'sell'
        GROUP BY token_address, block_time
        """
    )
    for policy, match in (
        ("strict_requested_slot", "strict_entry_match"),
        ("next_liquidity", "next_entry_match"),
    ):
        con.execute(
            f"""
            CREATE TEMP TABLE {policy}_entries AS
            SELECT b.*, '{policy}' AS fill_policy,
                   e.entry_slot, e.entry_tx_index, e.entry_event_index,
                   e.entry_tx_hash, e.entry_time, e.entry_price_usd
            FROM boundaries b
            LEFT JOIN {match} e USING (token_address, delay_slots)
            """
        )
        con.execute(
            f"""
            CREATE TEMP TABLE {policy}_exit_match AS
            SELECT e.token_address, e.delay_slots,
                   s.exit_time, s.exit_slot, s.exit_tx_index,
                   s.exit_event_index, s.exit_tx_hash, s.exit_price_usd
            FROM {policy}_entries e
            ASOF LEFT JOIN sell_first_by_second s
              ON e.token_address = s.token_address
             AND e.entry_time + {HOLD_SECONDS} <= s.exit_time
            WHERE e.entry_price_usd IS NOT NULL
            """
        )
        con.execute(
            f"""
            CREATE TEMP TABLE {policy}_replay AS
            SELECT e.*, x.exit_time, x.exit_slot, x.exit_tx_index,
                   x.exit_event_index, x.exit_tx_hash, x.exit_price_usd,
                   e.entry_slot - e.requested_slot AS realized_entry_slot_lag,
                   x.exit_time - e.entry_time AS realized_hold_seconds,
                   x.exit_price_usd / e.entry_price_usd - 1 AS gross_roi,
                   (x.exit_price_usd / e.entry_price_usd)
                     * (1 - {sell_cost}) / (1 + {buy_cost}) - 1 AS net_roi
            FROM {policy}_entries e
            LEFT JOIN {policy}_exit_match x USING (token_address, delay_slots)
            """
        )
    con.execute(
        """
        CREATE TEMP TABLE replay AS
        SELECT * FROM strict_requested_slot_replay
        UNION ALL
        SELECT * FROM next_liquidity_replay
        """
    )


def target_overlap_comparator(
    con: duckdb.DuckDBPyConnection, buy_cost: float, sell_cost: float
) -> pd.DataFrame:
    con.execute(
        """
        CREATE TEMP TABLE target_entry AS
        SELECT m.token_address, m.label, m.frozen_rank,
               t.block_slot AS target_entry_slot,
               t.tx_index AS target_entry_tx_index,
               t.event_index AS target_entry_event_index,
               t.tx_hash AS target_entry_tx_hash,
               t.block_time AS target_entry_time,
               t.price_usd AS target_entry_price_usd
        FROM membership m
        JOIN trade_events t USING (token_address)
        WHERE m.label = 1
          AND t.tx_hash = t.target_first_buy_tx_hash
          AND t.block_slot = t.target_first_buy_slot
          AND t.tx_index = t.target_first_buy_tx_index
          AND t.side = 'buy'
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE target_exit AS
        SELECT e.token_address, s.exit_time AS target_exit_time,
               s.exit_slot AS target_exit_slot,
               s.exit_tx_index AS target_exit_tx_index,
               s.exit_event_index AS target_exit_event_index,
               s.exit_tx_hash AS target_exit_tx_hash,
               s.exit_price_usd AS target_exit_price_usd
        FROM target_entry e
        ASOF LEFT JOIN sell_first_by_second s
          ON e.token_address = s.token_address
         AND e.target_entry_time + {HOLD_SECONDS} <= s.exit_time
        """
    )
    target = con.execute(
        f"""
        SELECT e.*, x.* EXCLUDE (token_address),
               (x.target_exit_price_usd / e.target_entry_price_usd)
                 * (1 - {sell_cost}) / (1 + {buy_cost}) - 1
                   AS target_fixed6s_net_roi
        FROM target_entry e
        LEFT JOIN target_exit x USING (token_address)
        """
    ).fetch_df()
    if len(target) != 1_541:
        raise RuntimeError(f"Target overlap identity changed: {len(target)}")
    return target


def collect_replay(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    frame = con.execute(
        """
        SELECT * FROM replay
        ORDER BY fill_policy, delay_slots, frozen_rank
        """
    ).fetch_df()
    if len(frame) != 2 * len(DELAYS) * MAY_BUDGET:
        raise RuntimeError(f"Replay row preservation failed: {len(frame)}")
    return frame


def summarise(
    replay: pd.DataFrame,
    natural_stake: float,
    common_total_capital: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selector_masks = {
        "replica_top4195_budget_matched": replay["frozen_rank"] <= BOT_BUDGET,
        "replica_top5077_may_budget": replay["frozen_rank"] <= MAY_BUDGET,
    }
    rows: list[dict[str, Any]] = []
    for selector, mask in selector_masks.items():
        selected = BOT_BUDGET if "4195" in selector else MAY_BUDGET
        for (policy, delay), frame in replay[mask].groupby(
            ["fill_policy", "delay_slots"], sort=True
        ):
            filled = frame[frame["entry_price_usd"].notna()]
            valid = frame[frame["net_roi"].notna()].copy()
            valid = valid.sort_values(
                ["exit_slot", "exit_tx_index", "exit_event_index", "token_address"]
            )
            matched_stake = common_total_capital / selected
            capital_pnl = valid["net_roi"] * matched_stake
            natural_pnl = valid["net_roi"] * natural_stake
            tp = valid[valid["label"] == 1]
            fp = valid[valid["label"] == 0]
            rows.append(
                {
                    "selector": selector,
                    "fill_policy": policy,
                    "delay_slots": int(delay),
                    "selected_tokens": selected,
                    "tokens_with_trade_data": int(frame["deploy_slot"].notna().sum()),
                    "entry_filled_tokens": int(len(filled)),
                    "entry_fill_rate": len(filled) / selected,
                    "entries_in_requested_slot": int(
                        (filled["realized_entry_slot_lag"] == 0).sum()
                    ),
                    "requested_slot_fill_rate": float(
                        (filled["realized_entry_slot_lag"] == 0).sum() / selected
                    ),
                    "evaluable_tokens": int(len(valid)),
                    "unresolved_tokens": int(selected - len(valid)),
                    "evaluation_coverage": len(valid) / selected,
                    "median_realized_entry_slot_lag": (
                        float(filled["realized_entry_slot_lag"].median())
                        if len(filled)
                        else None
                    ),
                    "p95_realized_entry_slot_lag": (
                        float(filled["realized_entry_slot_lag"].quantile(0.95))
                        if len(filled)
                        else None
                    ),
                    "max_realized_entry_slot_lag": (
                        int(filled["realized_entry_slot_lag"].max())
                        if len(filled)
                        else None
                    ),
                    "median_realized_hold_seconds": (
                        float(valid["realized_hold_seconds"].median())
                        if len(valid)
                        else None
                    ),
                    "p95_realized_hold_seconds": (
                        float(valid["realized_hold_seconds"].quantile(0.95))
                        if len(valid)
                        else None
                    ),
                    "gross_mean_roi": float(valid["gross_roi"].mean()),
                    "gross_median_roi": float(valid["gross_roi"].median()),
                    "net_mean_roi": float(valid["net_roi"].mean()),
                    "net_median_roi": float(valid["net_roi"].median()),
                    "net_hit_rate": float((valid["net_roi"] > 0).mean()),
                    "net_roi_p01": float(valid["net_roi"].quantile(0.01)),
                    "net_roi_p99": float(valid["net_roi"].quantile(0.99)),
                    "capital_matched_net_stake_per_selected_usd": matched_stake,
                    "capital_matched_evaluable_invested_usd": matched_stake
                    * len(valid),
                    "capital_matched_unfilled_or_unresolved_usd": matched_stake
                    * (selected - len(valid)),
                    "capital_matched_net_pnl_usd": float(capital_pnl.sum()),
                    "capital_matched_max_drawdown_usd": max_drawdown(capital_pnl),
                    "prejune_natural_net_stake_per_selected_usd": natural_stake,
                    "prejune_natural_net_pnl_usd": float(natural_pnl.sum()),
                    "prejune_natural_max_drawdown_usd": max_drawdown(natural_pnl),
                    "evaluable_true_positives": int(len(tp)),
                    "evaluable_false_positives": int(len(fp)),
                    "true_positive_net_mean_roi": float(tp["net_roi"].mean()),
                    "false_positive_net_mean_roi": float(fp["net_roi"].mean()),
                }
            )
    metrics = pd.DataFrame(rows).sort_values(
        ["fill_policy", "selector", "delay_slots"]
    )

    # Paired delay sensitivity on the intersection with all three strict fills
    # and exits.  This avoids confusing a changing liquidity cohort with price
    # delay, but is explicitly diagnostic because intersection membership uses
    # post-deployment evaluability.
    strict = replay[replay["fill_policy"] == "strict_requested_slot"]
    paired_rows: list[dict[str, Any]] = []
    for selector, max_rank in (
        ("replica_top4195_budget_matched", BOT_BUDGET),
        ("replica_top5077_may_budget", MAY_BUDGET),
    ):
        subset = strict[strict["frozen_rank"] <= max_rank]
        pivot = subset.pivot(index="token_address", columns="delay_slots", values="net_roi")
        common = pivot.dropna(subset=list(DELAYS))
        for delay in DELAYS:
            values = common[delay]
            paired_rows.append(
                {
                    "selector": selector,
                    "delay_slots": delay,
                    "common_evaluable_tokens": int(len(common)),
                    "net_mean_roi": float(values.mean()),
                    "net_median_roi": float(values.median()),
                    "net_hit_rate": float((values > 0).mean()),
                }
            )
    paired = pd.DataFrame(paired_rows)
    return metrics, paired


def target_comparison(
    replay: pd.DataFrame, target: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    target_cols = target[
        [
            "token_address",
            "target_entry_slot",
            "target_entry_tx_index",
            "target_entry_price_usd",
            "target_fixed6s_net_roi",
        ]
    ]
    strict = replay[replay["fill_policy"] == "strict_requested_slot"]
    for selector, max_rank in (
        ("replica_top4195_budget_matched", BOT_BUDGET),
        ("replica_top5077_may_budget", MAY_BUDGET),
    ):
        overlap = strict[
            (strict["frozen_rank"] <= max_rank) & (strict["label"] == 1)
        ].merge(target_cols, on="token_address", how="left", validate="many_to_one")
        for delay, frame in overlap.groupby("delay_slots", sort=True):
            valid = frame[
                frame["net_roi"].notna()
                & frame["target_fixed6s_net_roi"].notna()
            ]
            rows.append(
                {
                    "selector": selector,
                    "delay_slots": int(delay),
                    "selected_target_overlap_tokens": int(len(frame)),
                    "paired_evaluable_tokens": int(len(valid)),
                    "replica_entry_proxy_mean_net_roi": float(valid["net_roi"].mean()),
                    "target_actual_entry_proxy_mean_net_roi": float(
                        valid["target_fixed6s_net_roi"].mean()
                    ),
                    "replica_entry_proxy_median_net_roi": float(
                        valid["net_roi"].median()
                    ),
                    "target_actual_entry_proxy_median_net_roi": float(
                        valid["target_fixed6s_net_roi"].median()
                    ),
                    "median_replica_to_target_entry_price_ratio": float(
                        (valid["entry_price_usd"] / valid["target_entry_price_usd"])
                        .replace([np.inf, -np.inf], np.nan)
                        .median()
                    ),
                    "median_replica_minus_target_entry_slots": float(
                        (valid["entry_slot"] - valid["target_entry_slot"]).median()
                    ),
                }
            )
    return pd.DataFrame(rows)


def make_figures(metrics: pd.DataFrame, paired: pd.DataFrame) -> None:
    colors = {BOT_BUDGET: "#0072B2", MAY_BUDGET: "#D55E00"}
    strict = metrics[metrics["fill_policy"] == "strict_requested_slot"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for selector, group in strict.groupby("selector", sort=True):
        k = BOT_BUDGET if "4195" in selector else MAY_BUDGET
        label = f"Top {k:,}"
        axes[0].plot(
            group["delay_slots"], 100 * group["entry_fill_rate"],
            marker="o", lw=2.2, label=label, color=colors[k]
        )
        axes[1].plot(
            group["delay_slots"], 100 * group["net_median_roi"],
            marker="o", lw=2.2, label=label, color=colors[k]
        )
        axes[2].plot(
            group["delay_slots"], 100 * group["net_hit_rate"],
            marker="o", lw=2.2, label=label, color=colors[k]
        )
    axes[0].set(title="Strict requested-slot entry coverage", ylabel="Filled selections (%)")
    axes[1].set(title="Median net ROI among evaluable fills", ylabel="Net ROI (%)")
    axes[2].set(title="Net hit rate among evaluable fills", ylabel="Hit rate (%)")
    for ax in axes:
        ax.set_xlabel("Literal entry delay (slots)")
        ax.set_xticks(DELAYS)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Literal-slot replay: liquidity coverage and outcomes", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "literal_slot_replay.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for selector, group in paired.groupby("selector", sort=True):
        k = BOT_BUDGET if "4195" in selector else MAY_BUDGET
        label = f"Top {k:,} (n={int(group['common_evaluable_tokens'].iloc[0]):,})"
        axes[0].plot(
            group["delay_slots"], 100 * group["net_median_roi"],
            marker="o", lw=2.2, label=label, color=colors[k]
        )
        axes[1].plot(
            group["delay_slots"], 100 * group["net_hit_rate"],
            marker="o", lw=2.2, label=label, color=colors[k]
        )
    axes[0].set(title="Paired median net ROI", ylabel="Net ROI (%)")
    axes[1].set(title="Paired net hit rate", ylabel="Hit rate (%)")
    for ax in axes:
        ax.set_xlabel("Literal entry delay (slots)")
        ax.set_xticks(DELAYS)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Common-liquidity diagnostic (same tokens at all delays)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "paired_literal_slot_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(
    position: dict[str, Any],
    audit: dict[str, Any],
    metrics: pd.DataFrame,
    paired: pd.DataFrame,
    comparison: pd.DataFrame,
    observed: dict[str, Any],
) -> None:
    strict = metrics[metrics["fill_policy"] == "strict_requested_slot"]
    next_liq = metrics[metrics["fill_policy"] == "next_liquidity"]
    lines = [
        "# Literal-slot Part 3 trade replay",
        "",
        "## Frozen protocol",
        "",
        f"- Selection is unchanged: top **{MAY_BUDGET:,}** is the deployable May-count budget; "
        f"top **{BOT_BUDGET:,}** is the target-volume-matched diagnostic.",
        f"- The same-slot reachable position is frozen from **{position['pre_june_same_slot_observations']:,}** "
        "pre-June same-slot target entries: median transaction-index delta "
        f"**{position['reachable_tx_index_delta_median']}** "
        f"(IQR **{position['reachable_tx_index_delta_q25']:.0f}-"
        f"{position['reachable_tx_index_delta_q75']:.0f}**).",
        "- Delay 0 admits only a buy in the deployment slot at or after "
        "`deploy_tx_index + 115`. Delays +1/+2 admit only the first observed buy "
        "in exactly `deploy_slot + 1/+2`. Missing the requested slot is unfilled; "
        "the headline never carries entry to a later slot.",
        f"- Exit is the first observed sell at least **{HOLD_SECONDS} seconds** after entry. "
        "Buy/sell cost rates remain frozen pre-June.",
        "- The post-deployment trade table is evaluation-only and never enters Part 2.",
        "",
        "## Price and identity audit",
        "",
        f"The extract contains **{audit['rows']:,}** events for **{audit['tokens']:,}** of "
        f"{MAY_BUDGET:,} selected tokens. All event keys are unique and all provider "
        f"`price_usd` marks are positive/finite. Exact hash + slot + transaction-index "
        f"matching recovers **{audit['exact_target_first_buy_matches']:,} / "
        f"{audit['selected_positive_tokens']:,}** target first buys inside the selected set.",
        "",
        "`price_usd` is a transaction-level state mark, not our realized VWAP. The "
        "median `amount_usd / (price_usd * base_amount)` is "
        f"{audit['median_amount_to_mark_ratio']:.4f}, but its tails diverge "
        f"(p1 {audit['p01_amount_to_mark_ratio']:.3f}, p99 "
        f"{audit['p99_amount_to_mark_ratio']:.3f}). We therefore do not claim that the "
        "replay injects our stake into the bonding curve. Entry is anchored to an "
        "observed buy and exit to an observed sell; size impact, priority, slippage, "
        "fill probability and competition remain unmodeled.",
        "",
        "## Strict requested-slot headline",
        "",
        "| Selector | Delay | Entry fill | Evaluable | Exit seconds med/p95 | Mean net ROI | Median net ROI | Hit rate | Capital-matched P&L | Max DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in strict.itertuples(index=False):
        k = BOT_BUDGET if "4195" in row.selector else MAY_BUDGET
        lines.append(
            f"| Top {k:,} | +{row.delay_slots} slot | "
            f"{row.entry_filled_tokens:,}/{row.selected_tokens:,} "
            f"({100*row.entry_fill_rate:.2f}%) | {row.evaluable_tokens:,} "
            f"({100*row.evaluation_coverage:.2f}%) | "
            f"{row.median_realized_hold_seconds:.0f}/{row.p95_realized_hold_seconds:.0f} | "
            f"{100*row.net_mean_roi:+.2f}% | "
            f"{100*row.net_median_roi:+.2f}% | {100*row.net_hit_rate:.2f}% | "
            f"${row.capital_matched_net_pnl_usd:,.0f} | "
            f"${row.capital_matched_max_drawdown_usd:,.0f} |"
        )
    lines += [
        "",
        "Raw means and capital-matched P&L retain the full long right tail; median ROI, "
        "p1/p99 and hit rate are available in `replay_metrics.csv`. Unfilled and "
        "unresolved selections are disclosed, not assigned zero return. Exit waits can "
        "also exceed six seconds when the next observed sell is later; the per-token "
        "realized hold is retained rather than relabeled as an exact-six-second fill.",
        "",
        "## Common-liquidity delay diagnostic",
        "",
        "The strict fill set changes by slot. The paired table holds the token cohort "
        "fixed to entries/exits evaluable at all three delays; it is diagnostic because "
        "post-deployment liquidity determines membership.",
        "",
        "| Selector | Common n | Delay | Mean net ROI | Median net ROI | Hit rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in paired.itertuples(index=False):
        k = BOT_BUDGET if "4195" in row.selector else MAY_BUDGET
        lines.append(
            f"| Top {k:,} | {row.common_evaluable_tokens:,} | +{row.delay_slots} | "
            f"{100*row.net_mean_roi:+.2f}% | {100*row.net_median_roi:+.2f}% | "
            f"{100*row.net_hit_rate:.2f}% |"
        )
    lines += [
        "",
        "## Next-liquidity diagnostic",
        "",
        "This branch starts at the same boundary but carries forward to the next observed "
        "buy. It is not the headline fill rule; realized slot lag exposes how often a "
        "nominal delay is not available in its requested slot.",
        "",
        "| Selector | Delay | Entry fill | In requested slot | Median lag | P95 lag | Max lag |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in next_liq.itertuples(index=False):
        k = BOT_BUDGET if "4195" in row.selector else MAY_BUDGET
        lines.append(
            f"| Top {k:,} | +{row.delay_slots} | {row.entry_filled_tokens:,} "
            f"({100*row.entry_fill_rate:.2f}%) | {row.entries_in_requested_slot:,} "
            f"({100*row.requested_slot_fill_rate:.2f}%) | "
            f"{row.median_realized_entry_slot_lag:.0f} | "
            f"{row.p95_realized_entry_slot_lag:.0f} | "
            f"{row.max_realized_entry_slot_lag:,} |"
        )
    lines += [
        "",
        "## Target comparator",
        "",
        "The extract contains target first-buy identity only for the target positives "
        "inside the frozen top 5,077. `target_overlap_comparator.csv` compares those "
        "shared tokens under the same provider mark and fixed-six-second exit. It is an "
        "overlap-only execution diagnostic, not the full target portfolio.",
        "",
        "| Selector | Delay | Paired overlap | Replica-entry mean ROI | Actual-target-entry mean ROI | Median entry price ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples(index=False):
        k = BOT_BUDGET if "4195" in row.selector else MAY_BUDGET
        lines.append(
            f"| Top {k:,} | +{row.delay_slots} | {row.paired_evaluable_tokens:,} | "
            f"{100*row.replica_entry_proxy_mean_net_roi:+.2f}% | "
            f"{100*row.target_actual_entry_proxy_mean_net_roi:+.2f}% | "
            f"{row.median_replica_to_target_entry_price_ratio:.3f}x |"
        )
    lines += [
        "",
        "The full observed-wallet June comparator remains separate: "
        f"**{observed['selected_tokens']:,}** selected, "
        f"**${observed['total_net_pnl_usd']:,.2f}** provider-USD net P&L, "
        f"**{100*observed['aggregate_net_roi']:.2f}%** aggregate net ROI, "
        f"**{100*observed['net_hit_rate']:.2f}%** hit rate, and "
        f"**${observed['max_drawdown_realized_pnl_usd']:,.2f}** realized-P&L max "
        "drawdown. Those are actual wallet cash flows and must not be conflated with "
        "transaction-price proxy P&L.",
        "",
        "## Artifacts",
        "",
        "- `replay_per_token.parquet`: strict and next-liquidity token-delay rows.",
        "- `replay_metrics.csv`: full coverage, ROI, P&L and drawdown summary.",
        "- `paired_delay_sensitivity.csv`: common-liquidity diagnostic.",
        "- `target_overlap_comparator.csv`: actual-target-entry proxy on shared tokens.",
        "- `literal_slot_replay.png` and `paired_literal_slot_sensitivity.png`.",
        "",
    ]
    text = "\n".join(lines)
    REPORT.write_text(text, encoding="utf-8")
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    buy_cost, sell_cost, natural_stake, total_capital, observed = load_frozen_contract()
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET memory_limit='16GB'")
    con.execute("SET TimeZone='UTC'")

    position = prepare_tables(con)
    audit = audit_trade_semantics(con)
    create_entry_and_exit_tables(con, buy_cost, sell_cost)
    target = target_overlap_comparator(con, buy_cost, sell_cost)
    replay = collect_replay(con)
    metrics, paired = summarise(replay, natural_stake, total_capital)
    comparison = target_comparison(replay, target)

    replay.to_parquet(OUT / "replay_per_token.parquet", index=False)
    metrics.to_csv(OUT / "replay_metrics.csv", index=False)
    paired.to_csv(OUT / "paired_delay_sensitivity.csv", index=False)
    comparison.to_csv(OUT / "target_overlap_comparator.csv", index=False)
    target.to_parquet(OUT / "target_overlap_proxy.parquet", index=False)
    make_figures(metrics, paired)
    summary = {
        "scope": {
            "period": "2026-06-01T00:00:00Z/2026-07-01T00:00:00Z",
            "selection": "Frozen June prediction ranking before trade data are opened",
            "feature_boundary": (
                "Post-deployment trades are evaluation/backtest evidence only and are "
                "never joined into Part 2 feature or score computation."
            ),
        },
        "frozen_position": position,
        "price_and_identity_audit": audit,
        "policy": {
            "headline_fill": (
                "Strict requested slot; delay 0 at deploy_tx_index+115 or later in "
                "the deployment slot, +1/+2 at the first buy in the literal slot; "
                "no future-slot carry."
            ),
            "diagnostic_fill": "Next observed buy at/after the same boundary",
            "exit": f"First observed sell at least {HOLD_SECONDS}s after entry",
            "hold_seconds": HOLD_SECONDS,
            "median_buy_cost_rate": buy_cost,
            "median_sell_cost_rate": sell_cost,
            "natural_net_stake_usd": natural_stake,
            "capital_matching_total_usd": total_capital,
        },
        "replay_metrics": records(metrics),
        "paired_delay_sensitivity": records(paired),
        "target_overlap_comparator": records(comparison),
        "observed_target_wallet_comparator": observed,
        "limitations": [
            "price_usd is a provider transaction-level state mark, not an injected-size fill.",
            "Observed same-direction events anchor entry/exit but do not prove our queue priority or fill.",
            "No bonding-curve size impact, slippage, failed fills, MEV competition or concurrency is modeled.",
            "Strict-delay cohorts differ because requested-slot liquidity differs; paired common-liquidity results are diagnostic.",
            "The exact target-entry proxy covers target positives inside the frozen selector only; the full target comparator is observed wallet cash flow.",
        ],
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report(position, audit, metrics, paired, comparison, observed)
    print(OUT / "summary.json")


if __name__ == "__main__":
    main()
