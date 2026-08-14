"""Literal-slot replay for a frozen champion's online and diagnostic sets.

The fixed-May threshold is the primary deployable selector.  Full-month top
4,195 and top 5,077 are budget-matched ranking diagnostics.  Provider events
are opened only after those memberships are fixed.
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

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solana_champion_slot_mpl")
)
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = ROOT / "data/supplements/champion_selected_june_trades.parquet"
DEFAULT_PREDICTIONS = (
    ROOT / "artifacts/models/selection_model/june_predictions.parquet"
)
LATENCY = ROOT / "artifacts/part1/latency_matches.parquet"
CANDLE_SUMMARY = ROOT / "artifacts/part3_champion/candle_summary.json"
DEFAULT_OUT = ROOT / "artifacts/part3_champion"

HOLD_SECONDS = 6
FROZEN_PERIOD_END = 1_780_272_000
EVENT_SLOT_FACTOR = 10_000_000
EVENT_TX_FACTOR = 100
DELAYS = (0, 1, 2)
SELECTORS = (
    (
        "replica_online_may_threshold",
        "Online May threshold",
        "selected_online_threshold",
    ),
    (
        "replica_top4195_budget_matched",
        "Top 4,195 diagnostic",
        "frozen_rank <= 4195",
    ),
    (
        "replica_top5077_budget_matched",
        "Top 5,077 diagnostic",
        "frozen_rank <= 5077",
    ),
)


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
    prior = json.loads(CANDLE_SUMMARY.read_text(encoding="utf-8"))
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


def prepare_tables(
    con: duckdb.DuckDBPyConnection, predictions: Path, trades: Path
) -> dict[str, Any]:
    con.execute(
        f"""
        CREATE TEMP VIEW provider_events_raw AS
        SELECT
          token_address, block_slot, tx_index, event_index, tx_hash,
          block_time, side, price_usd, amount_usd, base_amount,
          deploy_block_time, deploy_block_slot, deploy_tx_index,
          target_bot_bought, target_first_buy_tx_hash,
          target_first_buy_slot, target_first_buy_tx_index,
          block_slot * {EVENT_SLOT_FACTOR}::BIGINT
            + tx_index * {EVENT_TX_FACTOR}::BIGINT + event_index AS event_order
        FROM read_parquet('{qpath(trades)}')
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE membership AS
        WITH ranked AS (
          SELECT token_address, label, probability, selected_online_threshold,
                 selected_top4195, selected_top5077,
                 row_number() OVER (
                   ORDER BY probability DESC, token_address ASC
                 ) AS frozen_rank
          FROM read_parquet('{qpath(predictions)}')
        )
        SELECT *, frozen_rank <= 4195 AS in_top4195,
                  frozen_rank <= 5077 AS in_top5077
        FROM ranked
        WHERE selected_online_threshold OR frozen_rank <= 5077
        """
    )
    membership_stats = con.execute(
        """
        SELECT count(*), count(DISTINCT token_address),
               count(*) FILTER (WHERE selected_online_threshold),
               sum(label) FILTER (WHERE selected_online_threshold),
               sum(label) FILTER (WHERE frozen_rank <= 4195),
               sum(label) FILTER (WHERE frozen_rank <= 5077),
               count(*) FILTER (WHERE selected_top4195 != (frozen_rank <= 4195)),
               count(*) FILTER (WHERE selected_top5077 != (frozen_rank <= 5077))
        FROM membership
        """
    ).fetchone()
    if (
        membership_stats[0] != membership_stats[1]
        or membership_stats[2] == 0
        or membership_stats[6]
        or membership_stats[7]
    ):
        raise RuntimeError(f"Frozen membership contract failed: {membership_stats}")

    con.execute(
        """
        CREATE TEMP VIEW trade_events AS
        SELECT p.*
        FROM provider_events_raw p
        INNER JOIN membership m USING (token_address)
        """
    )

    frozen_position = con.execute(
        f"""
        SELECT count(*), median(transaction_index_delta),
               quantile_cont(transaction_index_delta, 0.25),
               quantile_cont(transaction_index_delta, 0.75)
        FROM read_parquet('{qpath(LATENCY)}')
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
        FROM trade_events GROUP BY token_address
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE boundaries AS
        SELECT m.*, x.deploy_time, x.deploy_slot, x.deploy_tx_index,
               x.target_first_buy_tx_hash, x.target_first_buy_slot,
               x.target_first_buy_tx_index, d.delay_slots,
               CASE WHEN d.delay_slots = 0 THEN x.deploy_slot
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
        CROSS JOIN (VALUES (0), (1), (2)) d(delay_slots)
        """
    )
    return {
        "selected_union_tokens": int(membership_stats[0]),
        "online_selected_tokens": int(membership_stats[2]),
        "online_true_positives": int(membership_stats[3]),
        "top4195_true_positives": int(membership_stats[4]),
        "top5077_true_positives": int(membership_stats[5]),
        "pre_june_same_slot_observations": int(frozen_position[0]),
        "reachable_tx_index_delta_median": reachable_delta,
        "reachable_tx_index_delta_q25": float(frozen_position[2]),
        "reachable_tx_index_delta_q75": float(frozen_position[3]),
    }


def audit_trade_semantics(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    row = con.execute(
        """
        WITH ratios AS (
          SELECT amount_usd / nullif(price_usd * base_amount, 0) ratio
          FROM trade_events
          WHERE amount_usd > 0 AND price_usd > 0 AND base_amount > 0
        )
        SELECT
          (SELECT count(*) FROM trade_events),
          (SELECT count(DISTINCT token_address) FROM trade_events),
          (SELECT count(DISTINCT tx_hash) FROM trade_events),
          (SELECT count(*) FROM trade_events
             WHERE price_usd IS NULL OR NOT isfinite(price_usd) OR price_usd <= 0),
          (SELECT count(*) - count(DISTINCT
             (token_address, block_slot, tx_index, event_index)) FROM trade_events),
          (SELECT count(DISTINCT token_address) FROM trade_events
             WHERE target_bot_bought = 1),
          (SELECT count(DISTINCT token_address) FROM trade_events
             WHERE target_bot_bought = 1
               AND tx_hash = target_first_buy_tx_hash
               AND block_slot = target_first_buy_slot
               AND tx_index = target_first_buy_tx_index AND side = 'buy'),
          (SELECT median(ratio) FROM ratios),
          (SELECT quantile_cont(ratio, 0.01) FROM ratios),
          (SELECT quantile_cont(ratio, 0.99) FROM ratios)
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
    if audit["invalid_price_rows"] or audit["duplicate_event_keys"]:
        raise RuntimeError(f"Trade event semantics failed: {audit}")
    if audit["exact_target_first_buy_matches"] != audit["selected_positive_tokens"]:
        raise RuntimeError(f"Target first-buy identity failed: {audit}")
    return audit


def create_replay_tables(
    con: duckdb.DuckDBPyConnection, buy_cost: float, sell_cost: float
) -> None:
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
        FROM boundaries b JOIN trade_events t
          ON b.token_address = t.token_address
         AND t.side = 'buy' AND t.block_slot = b.requested_slot
         AND (b.delay_slots > 0 OR t.tx_index >= b.requested_tx_index)
        GROUP BY b.token_address, b.delay_slots
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE buy_events AS
        SELECT token_address, event_order,
               block_slot AS entry_slot, tx_index AS entry_tx_index,
               event_index AS entry_event_index, tx_hash AS entry_tx_hash,
               block_time AS entry_time, price_usd AS entry_price_usd
        FROM trade_events WHERE side = 'buy'
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE next_entry_match AS
        SELECT b.token_address, b.delay_slots,
               e.entry_slot, e.entry_tx_index, e.entry_event_index,
               e.entry_tx_hash, e.entry_time, e.entry_price_usd
        FROM boundaries b ASOF LEFT JOIN buy_events e
          ON b.token_address = e.token_address AND b.boundary_order <= e.event_order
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
        FROM trade_events WHERE side = 'sell'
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
            FROM boundaries b LEFT JOIN {match} e USING (token_address, delay_slots)
            """
        )
        con.execute(
            f"""
            CREATE TEMP TABLE {policy}_exit_match AS
            SELECT e.token_address, e.delay_slots,
                   s.exit_time, s.exit_slot, s.exit_tx_index,
                   s.exit_event_index, s.exit_tx_hash, s.exit_price_usd
            FROM {policy}_entries e ASOF LEFT JOIN sell_first_by_second s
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
        UNION ALL SELECT * FROM next_liquidity_replay
        """
    )


def target_overlap(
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
        FROM membership m JOIN trade_events t USING (token_address)
        WHERE m.label = 1 AND t.tx_hash = t.target_first_buy_tx_hash
          AND t.block_slot = t.target_first_buy_slot
          AND t.tx_index = t.target_first_buy_tx_index AND t.side = 'buy'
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
        FROM target_entry e ASOF LEFT JOIN sell_first_by_second s
          ON e.token_address = s.token_address
         AND e.target_entry_time + {HOLD_SECONDS} <= s.exit_time
        """
    )
    return con.execute(
        f"""
        SELECT e.*, x.* EXCLUDE (token_address),
               (x.target_exit_price_usd / e.target_entry_price_usd)
                 * (1 - {sell_cost}) / (1 + {buy_cost}) - 1
                   AS target_fixed6s_net_roi
        FROM target_entry e LEFT JOIN target_exit x USING (token_address)
        """
    ).fetch_df()


def collect_replay(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        "SELECT * FROM replay ORDER BY fill_policy, delay_slots, frozen_rank"
    ).fetch_df()


def summarise(
    replay: pd.DataFrame, natural_stake: float, total_capital: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for selector, _, expression in SELECTORS:
        mask = (
            replay["selected_online_threshold"]
            if expression == "selected_online_threshold"
            else replay["frozen_rank"] <= int(expression.rsplit(" ", 1)[1])
        )
        subset = replay[mask]
        selected = int(subset["token_address"].nunique())
        for (policy, delay), frame in subset.groupby(
            ["fill_policy", "delay_slots"], sort=True
        ):
            filled = frame[frame["entry_price_usd"].notna()]
            valid = frame[frame["net_roi"].notna()].sort_values(
                ["exit_slot", "exit_tx_index", "exit_event_index", "token_address"]
            )
            stake = total_capital / selected
            pnl = valid["net_roi"] * stake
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
                    "entries_in_requested_slot": int((filled["realized_entry_slot_lag"] == 0).sum()),
                    "requested_slot_fill_rate": float((filled["realized_entry_slot_lag"] == 0).sum() / selected),
                    "evaluable_tokens": int(len(valid)),
                    "unresolved_tokens": int(selected - len(valid)),
                    "evaluation_coverage": len(valid) / selected,
                    "median_realized_entry_slot_lag": float(filled["realized_entry_slot_lag"].median()) if len(filled) else None,
                    "p95_realized_entry_slot_lag": float(filled["realized_entry_slot_lag"].quantile(0.95)) if len(filled) else None,
                    "max_realized_entry_slot_lag": int(filled["realized_entry_slot_lag"].max()) if len(filled) else None,
                    "median_realized_hold_seconds": float(valid["realized_hold_seconds"].median()) if len(valid) else None,
                    "p95_realized_hold_seconds": float(valid["realized_hold_seconds"].quantile(0.95)) if len(valid) else None,
                    "gross_mean_roi": float(valid["gross_roi"].mean()),
                    "gross_median_roi": float(valid["gross_roi"].median()),
                    "net_mean_roi": float(valid["net_roi"].mean()),
                    "net_median_roi": float(valid["net_roi"].median()),
                    "net_hit_rate": float((valid["net_roi"] > 0).mean()),
                    "net_roi_p01": float(valid["net_roi"].quantile(0.01)),
                    "net_roi_p99": float(valid["net_roi"].quantile(0.99)),
                    "capital_matched_net_stake_per_selected_usd": stake,
                    "capital_matched_evaluable_invested_usd": stake * len(valid),
                    "capital_matched_unfilled_or_unresolved_usd": stake * (selected - len(valid)),
                    "capital_matched_net_pnl_usd": float(pnl.sum()),
                    "capital_matched_max_drawdown_usd": max_drawdown(pnl),
                    "prejune_natural_net_stake_per_selected_usd": natural_stake,
                    "prejune_natural_net_pnl_usd": float(natural_pnl.sum()),
                    "prejune_natural_max_drawdown_usd": max_drawdown(natural_pnl),
                    "evaluable_true_positives": int(len(tp)),
                    "evaluable_false_positives": int(len(fp)),
                    "true_positive_net_mean_roi": float(tp["net_roi"].mean()),
                    "false_positive_net_mean_roi": float(fp["net_roi"].mean()),
                }
            )
        strict = subset[subset["fill_policy"] == "strict_requested_slot"]
        pivot = strict.pivot(index="token_address", columns="delay_slots", values="net_roi")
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
    return pd.DataFrame(rows), pd.DataFrame(paired_rows)


def target_comparison(replay: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    cols = target[
        [
            "token_address",
            "target_entry_slot",
            "target_entry_tx_index",
            "target_entry_price_usd",
            "target_fixed6s_net_roi",
        ]
    ]
    strict = replay[replay["fill_policy"] == "strict_requested_slot"]
    rows: list[dict[str, Any]] = []
    for selector, _, expression in SELECTORS:
        mask = (
            strict["selected_online_threshold"]
            if expression == "selected_online_threshold"
            else strict["frozen_rank"] <= int(expression.rsplit(" ", 1)[1])
        )
        overlap = strict[mask & (strict["label"] == 1)].merge(
            cols, on="token_address", how="left", validate="many_to_one"
        )
        for delay, frame in overlap.groupby("delay_slots", sort=True):
            valid = frame[frame["net_roi"].notna() & frame["target_fixed6s_net_roi"].notna()]
            rows.append(
                {
                    "selector": selector,
                    "delay_slots": int(delay),
                    "selected_target_overlap_tokens": int(len(frame)),
                    "paired_evaluable_tokens": int(len(valid)),
                    "replica_entry_proxy_mean_net_roi": float(valid["net_roi"].mean()),
                    "target_actual_entry_proxy_mean_net_roi": float(valid["target_fixed6s_net_roi"].mean()),
                    "replica_entry_proxy_median_net_roi": float(valid["net_roi"].median()),
                    "target_actual_entry_proxy_median_net_roi": float(valid["target_fixed6s_net_roi"].median()),
                    "median_replica_to_target_entry_price_ratio": float((valid["entry_price_usd"] / valid["target_entry_price_usd"]).replace([np.inf, -np.inf], np.nan).median()),
                    "median_replica_minus_target_entry_slots": float((valid["entry_slot"] - valid["target_entry_slot"]).median()),
                }
            )
    return pd.DataFrame(rows)


def make_figures(metrics: pd.DataFrame, paired: pd.DataFrame, out: Path) -> None:
    if plt is None:
        return
    names = {key: title for key, title, _ in SELECTORS}
    colors = {
        "replica_online_may_threshold": "#009E73",
        "replica_top4195_budget_matched": "#0072B2",
        "replica_top5077_budget_matched": "#D55E00",
    }
    strict = metrics[metrics["fill_policy"] == "strict_requested_slot"]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))
    for selector, group in strict.groupby("selector", sort=False):
        axes[0].plot(group["delay_slots"], 100 * group["entry_fill_rate"], marker="o", lw=2, label=names[selector], color=colors[selector])
        axes[1].plot(group["delay_slots"], 100 * group["net_median_roi"], marker="o", lw=2, label=names[selector], color=colors[selector])
        axes[2].plot(group["delay_slots"], 100 * group["net_hit_rate"], marker="o", lw=2, label=names[selector], color=colors[selector])
    axes[0].set(title="Requested-slot entry coverage", ylabel="Filled selections (%)")
    axes[1].set(title="Median ROI among evaluable fills", ylabel="Net ROI (%)")
    axes[2].set(title="Hit rate among evaluable fills", ylabel="Hit rate (%)")
    for ax in axes:
        ax.set_xlabel("Literal entry delay (slots)")
        ax.set_xticks(DELAYS)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Literal-slot provider-event replay", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "literal_slot_replay.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for selector, group in paired.groupby("selector", sort=False):
        label = f"{names[selector]} (n={int(group['common_evaluable_tokens'].iloc[0]):,})"
        axes[0].plot(group["delay_slots"], 100 * group["net_median_roi"], marker="o", lw=2, label=label, color=colors[selector])
        axes[1].plot(group["delay_slots"], 100 * group["net_hit_rate"], marker="o", lw=2, label=label, color=colors[selector])
    axes[0].set(title="Paired median net ROI", ylabel="Net ROI (%)")
    axes[1].set(title="Paired net hit rate", ylabel="Hit rate (%)")
    for ax in axes:
        ax.set_xlabel("Literal entry delay (slots)")
        ax.set_xticks(DELAYS)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Common-liquidity delay diagnostic", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "paired_literal_slot_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(
    position: dict[str, Any],
    audit: dict[str, Any],
    metrics: pd.DataFrame,
    paired: pd.DataFrame,
    comparison: pd.DataFrame,
    observed: dict[str, Any],
    out: Path,
) -> None:
    names = {key: title for key, title, _ in SELECTORS}
    strict = metrics[metrics["fill_policy"] == "strict_requested_slot"]
    next_liq = metrics[metrics["fill_policy"] == "next_liquidity"]
    lines = [
        "# Champion Part 3: literal-slot provider-event replay",
        "",
        "The fixed-May threshold is the deployable online strategy. Full-month top 4,195 and top 5,077 cohorts are budget-matched ranking diagnostics only.",
        "",
        "## Frozen selection",
        "",
        f"- **Online May threshold:** {position['online_true_positives']:,}/{position['online_selected_tokens']:,} target buys.",
        f"- **Top 4,195 diagnostic:** {position['top4195_true_positives']:,}/4,195 target buys.",
        f"- **Top 5,077 diagnostic:** {position['top5077_true_positives']:,}/5,077 target buys.",
        (
            f"- The online probability threshold is **{position['may_probability_threshold']:.9f}**, fitted once on May."
            if "may_probability_threshold" in position
            else "- The online threshold was fitted once on May."
        ),
        "",
        f"Same-slot reach is fixed from {position['pre_june_same_slot_observations']:,} pre-June entries: median transaction-index delta {position['reachable_tx_index_delta_median']} (IQR {position['reachable_tx_index_delta_q25']:.0f}-{position['reachable_tx_index_delta_q75']:.0f}). Delay 0 uses that boundary in the deployment slot; +1/+2 require a buy in exactly the requested slot. Missing requested-slot liquidity is unfilled.",
        "",
        "## Provider-event coverage",
        "",
        f"The extract has **{audit['rows']:,}** events for **{audit['tokens']:,}/{position['selected_union_tokens']:,}** union-selected tokens. Exact target first-buy identity is recovered for **{audit['exact_target_first_buy_matches']:,}/{audit['selected_positive_tokens']:,}** covered positives.",
        "",
        "## Strict requested-slot replay",
        "",
        "| Selector | Delay | Entry fill | Evaluable | Mean ROI | Median ROI | Hit rate | Capital-matched P&L |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in strict.itertuples(index=False):
        lines.append(
            f"| {names[row.selector]} | +{row.delay_slots} | {row.entry_filled_tokens:,}/{row.selected_tokens:,} ({100*row.entry_fill_rate:.2f}%) | {row.evaluable_tokens:,} ({100*row.evaluation_coverage:.2f}%) | {100*row.net_mean_roi:+.2f}% | {100*row.net_median_roi:+.2f}% | {100*row.net_hit_rate:.2f}% | ${row.capital_matched_net_pnl_usd:,.0f} |"
        )
    lines += [
        "",
        "Unfilled entries and filled entries without an eligible exit stay in the selected-set denominator and their unresolved capital is reported in `slot_replay_metrics.csv`.",
        "",
        "## Common-liquidity diagnostic",
        "",
        "| Selector | Common n | Delay | Mean ROI | Median ROI | Hit rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in paired.itertuples(index=False):
        lines.append(
            f"| {names[row.selector]} | {row.common_evaluable_tokens:,} | +{row.delay_slots} | {100*row.net_mean_roi:+.2f}% | {100*row.net_median_roi:+.2f}% | {100*row.net_hit_rate:.2f}% |"
        )
    lines += [
        "",
        "## Next-liquidity diagnostic",
        "",
        "| Selector | Delay | Filled | In requested slot | Median lag | P95 lag |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in next_liq.itertuples(index=False):
        lines.append(
            f"| {names[row.selector]} | +{row.delay_slots} | {row.entry_filled_tokens:,}/{row.selected_tokens:,} | {row.entries_in_requested_slot:,} ({100*row.requested_slot_fill_rate:.2f}%) | {row.median_realized_entry_slot_lag:.0f} | {row.p95_realized_entry_slot_lag:.0f} |"
        )
    lines += [
        "",
        "## Target-entry comparator",
        "",
        "| Selector | Delay | Paired | Replica-entry ROI | Actual-target-entry ROI | Median price ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {names[row.selector]} | +{row.delay_slots} | {row.paired_evaluable_tokens:,} | {100*row.replica_entry_proxy_mean_net_roi:+.2f}% | {100*row.target_actual_entry_proxy_mean_net_roi:+.2f}% | {row.median_replica_to_target_entry_price_ratio:.3f}x |"
        )
    lines += [
        "",
        f"The full observed wallet remains separate: **{observed['selected_tokens']:,}** tokens, **${observed['total_net_pnl_usd']:,.2f}** net P&L, **{100*observed['aggregate_net_roi']:.2f}%** aggregate ROI, and **{100*observed['net_hit_rate']:.2f}%** hit rate.",
        "",
    ]
    (out / "slot_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    buy_cost, sell_cost, natural_stake, total_capital, observed = load_frozen_contract()
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET memory_limit='16GB'")
    con.execute("SET TimeZone='UTC'")
    position = prepare_tables(con, args.predictions, args.trades)
    model_metrics_path = args.predictions.parent / "metrics.json"
    if model_metrics_path.exists():
        model_metrics = json.loads(model_metrics_path.read_text(encoding="utf-8"))
        position["may_score_threshold"] = float(
            model_metrics["model"]["may_score_threshold"]
        )
        position["may_probability_threshold"] = float(
            model_metrics["model"]["may_probability_threshold"]
        )
    audit = audit_trade_semantics(con)
    create_replay_tables(con, buy_cost, sell_cost)
    target = target_overlap(con, buy_cost, sell_cost)
    replay = collect_replay(con)
    metrics, paired = summarise(replay, natural_stake, total_capital)
    comparison = target_comparison(replay, target)

    replay.to_parquet(args.output / "slot_replay_per_token.parquet", index=False)
    metrics.to_csv(args.output / "slot_replay_metrics.csv", index=False)
    paired.to_csv(args.output / "slot_paired_delay_sensitivity.csv", index=False)
    comparison.to_csv(args.output / "slot_target_overlap_comparator.csv", index=False)
    target.to_parquet(args.output / "slot_target_overlap_proxy.parquet", index=False)
    make_figures(metrics, paired, args.output)
    summary = {
        "scope": {
            "period": "2026-06-01T00:00:00Z/2026-07-01T00:00:00Z",
            "primary_selector": "Fixed-May online threshold applied independently at each decision",
            "diagnostics": "Full-month top 4,195 and top 5,077 score ranks",
            "feature_boundary": "Provider trades are evaluation-only and enter after membership is fixed",
        },
        "frozen_position_and_membership": position,
        "price_and_identity_audit": audit,
        "policy": {
            "headline_fill": "Strict requested slot; no future-slot carry",
            "diagnostic_fill": "Next observed buy at or after the same boundary",
            "exit": f"First observed sell at least {HOLD_SECONDS}s after entry",
            "median_buy_cost_rate": buy_cost,
            "median_sell_cost_rate": sell_cost,
            "natural_net_stake_usd": natural_stake,
            "capital_matching_total_usd": total_capital,
        },
        "replay_metrics": records(metrics),
        "paired_delay_sensitivity": records(paired),
        "target_overlap_comparator": records(comparison),
        "observed_target_wallet_comparator": observed,
    }
    (args.output / "slot_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report(position, audit, metrics, paired, comparison, observed, args.output)
    print(args.output / "slot_summary.json")


if __name__ == "__main__":
    main()
