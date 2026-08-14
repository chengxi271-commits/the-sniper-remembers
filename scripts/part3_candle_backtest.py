"""Build the Part 3 June outcome/backtest baseline from 1-second candles.

The candle file is deliberately used only after selection.  No value derived
from it is written to a model-feature table.  The script benchmarks the known
June tokens selected by the target bot and supplies transparent exit-policy and
entry-delay sensitivity baselines for a later replica selector.

Important resolution contract
-----------------------------
``mcap_candles.parquet`` contains sparse 1-second OHLC candles (seconds with no
change are omitted).  It has no transaction ordering inside a second and no
slot identifier.  We therefore report two separate notions:

* the target bot's observed execution, reconstructed from wallet cash flows;
* a candle-only replay whose ``0/1/2 slot`` stress test is conservatively
  quantized to ``0/1/2 whole seconds``.  This is intentionally harsher than a
  literal Solana slot and is *not* a claim of exact zero-block execution.

The replay uses candle market-cap ratios as price-return proxies.  It cannot
model bonding-curve size impact or intra-second order.  Those limitations are
recorded in every generated summary.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

# The desktop sandbox may not permit writing the user's default matplotlib
# cache.  A temp-local cache keeps reruns quiet without creating repo clutter.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solana_part3_mpl"))
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # Metrics can still run in a minimal local runtime.
    plt = None
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
BOUGHT_INDEX = ROOT / "data" / "core" / "bought_deploy_txs_index.parquet"
WALLET_ACTIVITY = ROOT / "data" / "wallet" / "5brv79e_activity.parquet"
WALLET_TX_INDEX = ROOT / "data" / "wallet" / "5brv79e_activity_txs_index.parquet"
CANDLES = ROOT / "data" / "supplements" / "mcap_candles.parquet"
OUT = ROOT / "artifacts" / "part3"

JUNE_START = 1_780_272_000  # 2026-06-01 00:00:00 UTC
JULY_START = 1_782_864_000  # 2026-07-01 00:00:00 UTC


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str
    hold_seconds: int | None = None
    take_profit: float | None = None
    stop_loss: float | None = None
    horizon_seconds: int | None = None


# The 6-second hold is frozen from the pre-June wallet history, not selected on
# June candle outcomes.  The remaining policies are round-number stress tests.
POLICIES = (
    Policy("fixed_6s_prejune_median", "fixed", hold_seconds=6),
    Policy("fixed_30s", "fixed", hold_seconds=30),
    Policy("tp20_sl10_h60", "barrier", take_profit=0.20, stop_loss=0.10, horizon_seconds=60),
    Policy("tp50_sl20_h120", "barrier", take_profit=0.50, stop_loss=0.20, horizon_seconds=120),
)

# The source lacks slot timestamps.  These are explicitly labelled a
# whole-second conservative stress proxy, not literal slot durations.
DELAY_PROXY_SECONDS = {0: 0, 1: 1, 2: 2}


def qpath(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def clean_number(value: Any) -> Any:
    """Convert numpy/pandas scalars to strict JSON values."""

    if value is None or value is pd.NA:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def dict_clean(values: dict[str, Any]) -> dict[str, Any]:
    return {str(key): clean_number(value) for key, value in values.items()}


def max_drawdown_from_pnl(pnl: np.ndarray) -> float:
    """Peak-to-trough decline of an additive cumulative-P&L series."""

    if len(pnl) == 0:
        return float("nan")
    equity = np.r_[0.0, np.cumsum(np.asarray(pnl, dtype=float))]
    running_peak = np.maximum.accumulate(equity)
    return float(np.max(running_peak - equity))


def metric_row(frame: pd.DataFrame, policy: str, slots: int) -> dict[str, Any]:
    valid = frame[frame["net_roi"].notna()].copy()
    gross = valid["gross_roi"].to_numpy(float)
    net = valid["net_roi"].to_numpy(float)
    return {
        "policy": policy,
        "delay_slots_label": slots,
        "delay_proxy_seconds": DELAY_PROXY_SECONDS[slots],
        "selected_tokens": int(len(frame)),
        "evaluable_tokens": int(len(valid)),
        "coverage": float(len(valid) / len(frame)) if len(frame) else None,
        "gross_mean_roi": float(np.mean(gross)) if len(gross) else None,
        "gross_median_roi": float(np.median(gross)) if len(gross) else None,
        "net_mean_roi": float(np.mean(net)) if len(net) else None,
        "net_median_roi": float(np.median(net)) if len(net) else None,
        "net_hit_rate": float(np.mean(net > 0)) if len(net) else None,
        "net_total_pnl_equal_1usd": float(np.sum(net)) if len(net) else None,
        "net_max_drawdown_equal_1usd": max_drawdown_from_pnl(net),
        "p05_net_roi": float(np.quantile(net, 0.05)) if len(net) else None,
        "p95_net_roi": float(np.quantile(net, 0.95)) if len(net) else None,
        "median_exit_seconds_after_deploy": (
            float(valid["exit_rel_s"].median()) if len(valid) else None
        ),
        "same_second_barrier_ambiguities": int(valid["barrier_ambiguous"].sum()),
    }


def first_price_at_or_after_zero(group: pd.DataFrame, target: int) -> tuple[float, int] | None:
    """Price at integer target second using sparse-candle as-of semantics.

    If a candle starts exactly at target, its open is used.  Otherwise the last
    close strictly before target is carried forward because unchanged seconds
    are omitted.  No future candle is used as an entry price.
    """

    rel = group["rel_s"].to_numpy(np.int64)
    exact = np.flatnonzero(rel == target)
    if len(exact):
        pos = int(exact[0])
        return float(group.iloc[pos]["open_mcap"]), pos
    prior = np.flatnonzero(rel < target)
    if len(prior):
        pos = int(prior[-1])
        return float(group.iloc[pos]["close_mcap"]), pos
    return None


def replay_one(group: pd.DataFrame, policy: Policy, target: int) -> dict[str, Any]:
    entry = first_price_at_or_after_zero(group, target)
    base = {
        "entry_mcap": np.nan,
        "exit_mcap": np.nan,
        "entry_rel_s": target,
        "exit_rel_s": np.nan,
        "gross_roi": np.nan,
        "exit_reason": "entry_unavailable",
        "barrier_ambiguous": False,
    }
    if entry is None:
        return base
    entry_price, _ = entry
    if not np.isfinite(entry_price) or entry_price <= 0:
        return base
    base["entry_mcap"] = entry_price

    rel = group["rel_s"].to_numpy(np.int64)
    if policy.kind == "fixed":
        exit_target = target + int(policy.hold_seconds or 0)
        exit_quote = first_price_at_or_after_zero(group, exit_target)
        if exit_quote is None:
            base["exit_reason"] = "exit_unavailable"
            return base
        exit_price, _ = exit_quote
        base.update(
            exit_mcap=exit_price,
            exit_rel_s=exit_target,
            gross_roi=exit_price / entry_price - 1.0,
            exit_reason=f"fixed_{policy.hold_seconds}s",
        )
        return base

    assert policy.kind == "barrier"
    assert policy.take_profit is not None and policy.stop_loss is not None
    assert policy.horizon_seconds is not None
    tp_price = entry_price * (1.0 + policy.take_profit)
    sl_price = entry_price * (1.0 - policy.stop_loss)
    horizon = target + policy.horizon_seconds

    # The entry second is excluded: OHLC does not reveal whether its high/low
    # occurred before or after entry.  If both barriers occur in a later single
    # candle, choose the stop (adverse ordering) and count the ambiguity.
    scan = group[(rel > target) & (rel <= horizon)]
    for row in scan.itertuples(index=False):
        hit_tp = float(row.high_mcap) >= tp_price
        hit_sl = float(row.low_mcap) <= sl_price
        if not (hit_tp or hit_sl):
            continue
        if hit_sl:
            reason = "sl_and_tp_same_second_adverse_sl" if hit_tp else "stop_loss"
            exit_price = sl_price
        else:
            reason = "take_profit"
            exit_price = tp_price
        base.update(
            exit_mcap=exit_price,
            exit_rel_s=int(row.rel_s),
            gross_roi=exit_price / entry_price - 1.0,
            exit_reason=reason,
            barrier_ambiguous=bool(hit_tp and hit_sl),
        )
        return base

    fallback = first_price_at_or_after_zero(group, horizon)
    if fallback is None:
        base["exit_reason"] = "horizon_unavailable"
        return base
    exit_price, _ = fallback
    base.update(
        exit_mcap=exit_price,
        exit_rel_s=horizon,
        gross_roi=exit_price / entry_price - 1.0,
        exit_reason="horizon",
    )
    return base


def observed_bot_baseline(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Observed June bot cash flows for the indexed bought-token subset."""

    query = f"""
    WITH d AS (
      SELECT token_address, blockTime AS deploy_time, blockSlot AS deploy_slot
      FROM read_parquet('{qpath(BOUGHT_INDEX)}')
      WHERE blockTime >= {JUNE_START} AND blockTime < {JULY_START}
    ), a AS (
      SELECT a.token_address, a.timestamp, a.event_type, a.tx_hash,
             a.quote_token_symbol,
             try_cast(a.cost_usd AS DOUBLE) AS notional_usd,
             coalesce(try_cast(a.gas_usd AS DOUBLE), 0) AS gas_usd,
             coalesce(try_cast(a.dex_usd AS DOUBLE), 0) AS dex_usd,
             try_cast(a.price_usd AS DOUBLE) * try_cast(a.token_total_supply AS DOUBLE)
               AS observed_mcap,
             i.blockSlot AS activity_slot
      FROM read_parquet('{qpath(WALLET_ACTIVITY)}') a
      LEFT JOIN read_parquet('{qpath(WALLET_TX_INDEX)}') i USING (tx_hash)
      INNER JOIN d USING (token_address)
      WHERE a.event_type IN ('buy', 'sell')
    ), p AS (
      SELECT d.token_address, d.deploy_time, d.deploy_slot,
             min(a.timestamp) FILTER (WHERE a.event_type='buy') AS first_buy_time,
             max(a.timestamp) FILTER (WHERE a.event_type='sell') AS last_sell_time,
             arg_min(a.activity_slot, struct_pack(t := a.timestamp, x := a.tx_hash))
               FILTER (WHERE a.event_type='buy') AS first_buy_slot,
             arg_min(a.observed_mcap, struct_pack(t := a.timestamp, x := a.tx_hash))
               FILTER (WHERE a.event_type='buy') AS first_buy_mcap,
             count(*) FILTER (WHERE a.event_type='buy') AS buy_rows,
             count(*) FILTER (WHERE a.event_type='sell') AS sell_rows,
             string_agg(DISTINCT a.quote_token_symbol, ',' ORDER BY a.quote_token_symbol)
               AS quote_assets,
             sum(a.notional_usd) FILTER (WHERE a.event_type='buy') AS buy_notional_usd,
             sum(a.notional_usd) FILTER (WHERE a.event_type='sell') AS sell_notional_usd,
             sum(a.gas_usd+a.dex_usd) FILTER (WHERE a.event_type='buy') AS buy_fees_usd,
             sum(a.gas_usd+a.dex_usd) FILTER (WHERE a.event_type='sell') AS sell_fees_usd
      FROM d LEFT JOIN a USING (token_address)
      GROUP BY ALL
    )
    SELECT *,
           first_buy_time-deploy_time AS buy_delay_seconds,
           first_buy_slot-deploy_slot AS buy_delay_slots,
           buy_notional_usd+buy_fees_usd AS net_invested_usd,
           sell_notional_usd-sell_fees_usd AS net_proceeds_usd,
           (sell_notional_usd-buy_notional_usd) AS gross_pnl_usd,
           (sell_notional_usd-sell_fees_usd)-(buy_notional_usd+buy_fees_usd)
             AS net_pnl_usd,
           ((sell_notional_usd-sell_fees_usd)-(buy_notional_usd+buy_fees_usd))
             /nullif(buy_notional_usd+buy_fees_usd,0)
             AS net_roi
    FROM p ORDER BY deploy_time, token_address
    """
    frame = con.execute(query).fetch_df()
    closed = frame[(frame["buy_rows"] > 0) & (frame["sell_rows"] > 0) & frame["net_roi"].notna()].copy()
    pnl = closed["net_pnl_usd"].to_numpy(float)
    roi = closed["net_roi"].to_numpy(float)
    slots = frame["buy_delay_slots"].dropna().to_numpy(float)
    seconds = frame["buy_delay_seconds"].dropna().to_numpy(float)
    summary = {
        "selected_tokens": int(len(frame)),
        "closed_tokens": int(len(closed)),
        "open_or_unresolved_tokens": int(len(frame) - len(closed)),
        "accounting_unit": "provider USD",
        "total_net_invested_usd": float(closed["net_invested_usd"].sum()),
        "total_net_proceeds_usd": float(closed["net_proceeds_usd"].sum()),
        "total_gross_pnl_usd": float(closed["gross_pnl_usd"].sum()),
        "total_net_pnl_usd": float(closed["net_pnl_usd"].sum()),
        "aggregate_net_roi": float(closed["net_pnl_usd"].sum() / closed["net_invested_usd"].sum()),
        "mean_token_net_roi": float(np.mean(roi)),
        "median_token_net_roi": float(np.median(roi)),
        "net_hit_rate": float(np.mean(roi > 0)),
        "max_drawdown_realized_pnl_usd": max_drawdown_from_pnl(pnl),
        "median_observed_hold_seconds": float(
            (closed["last_sell_time"] - closed["first_buy_time"]).median()
        ),
        "entry_feasibility": {
            "same_deployment_slot": int(np.sum(slots == 0)),
            "plus_1_slot": int(np.sum(slots == 1)),
            "plus_2_slots": int(np.sum(slots == 2)),
            "later_than_2_slots": int(np.sum(slots > 2)),
            "median_delay_slots": float(np.median(slots)),
            "median_delay_seconds": float(np.median(seconds)),
            "p95_delay_seconds": float(np.quantile(seconds, 0.95)),
        },
        "pnl_definition": (
            "Observed wallet provider-USD cash flow, harmonizing SOL/WSOL/USDC/USD1. "
            "Buy outflow = cost_usd + gas_usd + dex_usd; sell inflow = cost_usd "
            "- gas_usd - dex_usd. cost_usd is the traded token notional (verified "
            "against price_usd*token_amount), so the separately listed fees are not "
            "double-counted. Open positions are excluded rather than assigned a future mark."
        ),
        "drawdown_definition": (
            "Maximum peak-to-trough decline in chronological cumulative per-token "
            "realized net P&L in provider USD; it is not an account-equity percentage because initial "
            "capital and overlapping-position capital constraints are unavailable."
        ),
    }
    return frame, summary


def pre_june_fee_and_hold_contract(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    query = f"""
    WITH a AS (
      SELECT token_address, timestamp, event_type,
             try_cast(cost_usd AS DOUBLE) AS q,
             coalesce(try_cast(gas_usd AS DOUBLE),0)
               + coalesce(try_cast(dex_usd AS DOUBLE),0) AS fee
      FROM read_parquet('{qpath(WALLET_ACTIVITY)}')
      WHERE timestamp < {JUNE_START} AND event_type IN ('buy','sell')
    ), holds AS (
      SELECT token_address,
             min(timestamp) FILTER (WHERE event_type='buy') AS first_buy,
             max(timestamp) FILTER (WHERE event_type='sell') AS last_sell
      FROM a GROUP BY 1
    )
    SELECT
      median(last_sell-first_buy) FILTER (WHERE first_buy IS NOT NULL AND last_sell IS NOT NULL)
        AS median_hold_seconds,
      (SELECT median(fee/nullif(q,0)) FROM a WHERE event_type='buy' AND q>0)
        AS median_buy_cost_rate,
      (SELECT median(fee/nullif(q,0)) FROM a WHERE event_type='sell' AND q>0)
        AS median_sell_cost_rate
    FROM holds
    """
    result = con.execute(query).fetchone()
    return {
        "frozen_period_end_utc": "2026-06-01T00:00:00Z",
        "median_hold_seconds": float(result[0]),
        "median_buy_cost_rate": float(result[1]),
        "median_sell_cost_rate": float(result[2]),
        "use": (
            "The hold and cost parameters are estimated only from pre-June wallet "
            "activity in provider USD across quote assets, then frozen before June "
            "candle evaluation."
        ),
    }


def usd_field_semantics_audit(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Verify the common-currency field contract before aggregating cash flows."""

    relation = con.execute(
        f"""
        SELECT count(*) AS rows,
               count(*) FILTER (WHERE try_cast(cost_usd AS DOUBLE) IS NULL) AS null_cost_usd,
               median(abs(try_cast(cost_usd AS DOUBLE)
                          - try_cast(price_usd AS DOUBLE)*try_cast(token_amount AS DOUBLE)))
                 AS median_abs_cost_minus_price_times_amount_usd,
               max(abs(try_cast(cost_usd AS DOUBLE)
                       - try_cast(price_usd AS DOUBLE)*try_cast(token_amount AS DOUBLE)))
                 AS max_abs_cost_minus_price_times_amount_usd
        FROM read_parquet('{qpath(WALLET_ACTIVITY)}')
        WHERE timestamp >= {JUNE_START} AND timestamp < {JULY_START}
          AND event_type IN ('buy','sell')
        """
    ).fetchone()
    cur = con.execute(
        f"""
        SELECT quote_token_symbol, event_type, count(*) AS rows
        FROM read_parquet('{qpath(WALLET_ACTIVITY)}')
        WHERE timestamp >= {JUNE_START} AND timestamp < {JULY_START}
          AND event_type IN ('buy','sell')
        GROUP BY 1,2 ORDER BY 1,2
        """
    )
    columns = [item[0] for item in cur.description]
    counts = [dict(zip(columns, values)) for values in cur.fetchall()]
    return {
        "accounting_unit": "provider USD",
        "june_buy_sell_rows": int(relation[0]),
        "null_cost_usd_rows": int(relation[1]),
        "median_abs_cost_minus_price_times_amount_usd": float(relation[2]),
        "max_abs_cost_minus_price_times_amount_usd": float(relation[3]),
        "quote_asset_event_counts": counts,
        "conclusion": (
            "cost_usd equals price_usd*token_amount to numerical precision and is "
            "therefore the traded-token notional, not a fee-inclusive cash flow. "
            "gas_usd and dex_usd are applied separately. Native quote_amount values "
            "from SOL, WSOL, USDC and USD1 are never summed together."
        ),
    }


def load_june_candles(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict[str, Any]]:
    query = f"""
    WITH b AS (
      SELECT token_address, blockTime AS deploy_time, blockSlot AS deploy_slot
      FROM read_parquet('{qpath(BOUGHT_INDEX)}')
      WHERE blockTime >= {JUNE_START} AND blockTime < {JULY_START}
    )
    SELECT b.token_address, b.deploy_time, b.deploy_slot,
           c.resolution, c.deploy_time_s AS candle_deploy_time,
           c.candle_time_s, c.candle_time_s-c.deploy_time_s AS rel_s,
           c.open_mcap, c.high_mcap, c.low_mcap, c.close_mcap,
           c.volume, c.amount
    FROM b INNER JOIN read_parquet('{qpath(CANDLES)}') c USING (token_address)
    ORDER BY b.deploy_time, b.token_address, c.candle_time_s
    """
    candles = con.execute(query).fetch_df()
    per_token = candles.groupby("token_address", sort=False).agg(
        deploy_time=("deploy_time", "first"),
        rows=("rel_s", "size"),
        min_rel_s=("rel_s", "min"),
        max_rel_s=("rel_s", "max"),
        has_rel0=("rel_s", lambda x: bool((x == 0).any())),
    )
    source_pf = pq.ParquetFile(CANDLES)
    june_selected = int(
        con.execute(
            f"SELECT count(*) FROM read_parquet('{qpath(BOUGHT_INDEX)}') "
            f"WHERE blockTime >= {JUNE_START} AND blockTime < {JULY_START}"
        ).fetchone()[0]
    )
    coverage = {
        "candle_file_rows": int(source_pf.metadata.num_rows),
        "candle_file_row_groups": int(source_pf.metadata.num_row_groups),
        "candle_file_columns": int(source_pf.metadata.num_columns),
        "resolution_values": sorted(str(x) for x in candles["resolution"].dropna().unique()),
        "june_bot_selected_tokens": june_selected,
        "tokens_with_any_candle": int(len(per_token)),
        "tokens_with_deployment_second_candle": int(per_token["has_rel0"].sum()),
        "tokens_missing_deployment_second_candle": int((~per_token["has_rel0"]).sum()),
        "joined_candle_rows": int(len(candles)),
        "median_rows_per_selected_token": float(per_token["rows"].median()),
        "minimum_relative_second": int(candles["rel_s"].min()),
        "maximum_relative_second": int(candles["rel_s"].max()),
        "all_candle_times_whole_seconds": True,
        "sparse_semantics": (
            "One-second OHLC. Seconds with no change are omitted; fixed-time marks "
            "carry the last close forward, but never take a future candle."
        ),
    }
    return candles, coverage


def add_actual_entry_comparison(
    candles: pd.DataFrame, observed: pd.DataFrame, coverage: dict[str, Any]
) -> None:
    first = (
        candles.sort_values(["token_address", "rel_s"])
        .groupby("token_address", as_index=False)
        .first()[["token_address", "rel_s", "open_mcap", "high_mcap", "low_mcap", "close_mcap"]]
    )
    joined = observed[["token_address", "first_buy_mcap"]].merge(first, on="token_address", how="left")
    valid = joined[(joined["first_buy_mcap"] > 0) & (joined["open_mcap"] > 0)].copy()
    within = (valid["first_buy_mcap"] >= valid["low_mcap"]) & (
        valid["first_buy_mcap"] <= valid["high_mcap"]
    )
    ratio = valid["first_buy_mcap"] / valid["open_mcap"]
    coverage["observed_entry_vs_first_candle"] = {
        "comparable_tokens": int(len(valid)),
        "observed_entry_inside_first_candle_low_high": int(within.sum()),
        "inside_share": float(within.mean()),
        "median_observed_entry_over_first_open": float(ratio.median()),
        "p10_observed_entry_over_first_open": float(ratio.quantile(0.10)),
        "p90_observed_entry_over_first_open": float(ratio.quantile(0.90)),
        "interpretation": (
            "The first-candle open is an optimistic earliest-available proxy; the "
            "wallet's observed first-buy market cap usually occurs within that "
            "second's range, whose internal ordering is unavailable."
        ),
    }


def run_replays(candles: pd.DataFrame, fee_contract: dict[str, Any]) -> pd.DataFrame:
    groups = {key: value.reset_index(drop=True) for key, value in candles.groupby("token_address", sort=False)}
    records: list[dict[str, Any]] = []
    buy_cost = float(fee_contract["median_buy_cost_rate"])
    sell_cost = float(fee_contract["median_sell_cost_rate"])
    for token_address, group in groups.items():
        deploy_time = int(group.iloc[0]["deploy_time"])
        for slots, target in DELAY_PROXY_SECONDS.items():
            for policy in POLICIES:
                result = replay_one(group, policy, target)
                gross = float(result["gross_roi"]) if pd.notna(result["gross_roi"]) else np.nan
                # One unit of gross token notional: pay frozen entry cost, receive
                # proceeds net of the frozen exit-cost rate.
                net = ((1.0 + gross) * (1.0 - sell_cost) / (1.0 + buy_cost) - 1.0) if np.isfinite(gross) else np.nan
                records.append(
                    {
                        "token_address": token_address,
                        "deploy_time": deploy_time,
                        "policy": policy.name,
                        "delay_slots_label": slots,
                        "delay_proxy_seconds": target,
                        **result,
                        "net_roi": net,
                    }
                )
    return pd.DataFrame.from_records(records).sort_values(
        ["policy", "delay_slots_label", "deploy_time", "token_address"]
    )


def make_figures(metrics: pd.DataFrame, replay: pd.DataFrame, observed: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for policy, group in metrics.groupby("policy"):
        ax.plot(
            group["delay_slots_label"],
            100 * group["net_mean_roi"],
            marker="o",
            linewidth=2,
            label=policy,
        )
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Delay label (slots); evaluated as 0/1/2-second conservative proxy")
    ax.set_ylabel("Mean fee-adjusted ROI per selected token (%)")
    ax.set_title("June candle replay: entry-delay sensitivity")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "delay_sensitivity.png", dpi=180)
    plt.close(fig)

    chosen = replay[(replay["delay_slots_label"] == 0) & replay["net_roi"].notna()].copy()
    policies = [policy.name for policy in POLICIES]
    arrays = [
        np.clip(chosen.loc[chosen["policy"] == name, "net_roi"].to_numpy(float), -1.0, 3.0)
        for name in policies
    ]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.boxplot(arrays, tick_labels=policies, showfliers=False)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Fee-adjusted ROI (clipped to [-100%, 300%] for display)")
    ax.set_title("June selected-token outcome distribution at zero-delay proxy")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(OUT / "policy_roi_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    obs = observed[(observed["sell_rows"] > 0) & observed["net_pnl_usd"].notna()].sort_values("deploy_time")
    ax.plot(
        pd.to_datetime(obs["deploy_time"], unit="s", utc=True),
        obs["net_pnl_usd"].cumsum(),
        label="Observed bot realized net P&L (provider USD)",
        linewidth=2,
    )
    ax.set_xlabel("Deployment time (UTC)")
    ax.set_ylabel("Cumulative realized net P&L (provider USD)")
    ax.set_title("Target bot June indexed-token baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "observed_bot_equity.png", dpi=180)
    plt.close(fig)

    entry_proxy = (
        replay[
            (replay["policy"] == "fixed_6s_prejune_median")
            & (replay["delay_slots_label"] == 0)
        ][["token_address", "entry_mcap"]]
        .drop_duplicates("token_address")
        .merge(observed[["token_address", "first_buy_mcap"]], on="token_address", how="inner")
    )
    ratio = (
        entry_proxy["first_buy_mcap"] / entry_proxy["entry_mcap"]
    ).replace([np.inf, -np.inf], np.nan).dropna()
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.hist(np.clip(ratio.to_numpy(float), 0, 4), bins=60, color="#4C78A8", alpha=0.9)
    ax.axvline(float(ratio.median()), color="#E45756", linewidth=2,
               label=f"median = {ratio.median():.2f}x")
    ax.set_xlabel("Observed bot first-buy market cap / first-candle open (clipped at 4x)")
    ax.set_ylabel("Selected tokens")
    ax.set_title("Why the zero-delay candle-open replay is optimistic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "entry_proxy_bias.png", dpi=180)
    plt.close(fig)


def write_readme(summary: dict[str, Any]) -> None:
    coverage = summary["coverage"]
    observed = summary["observed_bot_baseline"]
    usd_audit = summary["usd_field_semantics_audit"]
    lines = [
        "# Part 3 candle outcome/backtest baseline",
        "",
        "This artifact evaluates the target bot's June selected-token subset. The candle",
        "data is post-deployment and is used **only for outcome/backtest evaluation**, never",
        "as an entry feature.",
        "",
        "## Coverage",
        "",
        f"- June selected tokens: **{coverage['june_bot_selected_tokens']:,}**.",
        f"- Any candle coverage: **{coverage['tokens_with_any_candle']:,}**.",
        f"- Exact deployment-second candle: **{coverage['tokens_with_deployment_second_candle']:,}**.",
        f"- Candle grain: **{', '.join(coverage['resolution_values'])}**, sparse unchanged seconds.",
        "",
        "## Currency and fee accounting",
        "",
        "- The wallet mixes native quote assets `SOL`, `WSOL`, `USDC`, and `USD1`;",
        "  native `quote_amount` values are never added together.",
        "- All observed-bot cash flow and drawdown headline values use **provider USD**.",
        "- Buy outflow is `cost_usd + gas_usd + dex_usd`; sell inflow is",
        "  `cost_usd - gas_usd - dex_usd`.",
        f"- Across {usd_audit['june_buy_sell_rows']:,} June buy/sell rows, `cost_usd`",
        "  matches `price_usd * token_amount`; the maximum absolute difference is",
        f"  ${usd_audit['max_abs_cost_minus_price_times_amount_usd']:.3g}. Thus",
        "  `cost_usd` is notional before the separately applied gas/dex fees.",
        "",
        "## Entry and exit contract",
        "",
        "- `0/1/2 slot` sensitivity is evaluated as a deliberately conservative `0/1/2`",
        "  **whole-second** proxy. It is not literal slot timing.",
        "- Entry uses the candle open at the target second; if that second is omitted, it",
        "  carries the last earlier close. It never uses a future candle.",
        "- Fixed exits use the same sparse as-of rule.",
        "- Barrier exits start with the first full second after entry. If TP and SL are both",
        "  touched in one candle, the replay takes the stop-loss (adverse ordering).",
        "- The 6-second hold and fee rates were frozen from pre-June wallet history.",
        "- Returns use market-cap ratios as token-price proxies; curve impact, fill size and",
        "  intra-second ordering remain unmodeled.",
        "",
        "## Observed target-bot June baseline",
        "",
        f"- Closed indexed tokens: **{observed['closed_tokens']:,} / {observed['selected_tokens']:,}**.",
        f"- Actual provider-USD cash-flow net P&L: **${observed['total_net_pnl_usd']:,.2f}**.",
        f"- Aggregate net ROI: **{100*observed['aggregate_net_roi']:.2f}%**.",
        f"- Per-token net hit rate: **{100*observed['net_hit_rate']:.2f}%**.",
        "",
        "See `summary.json`, `policy_metrics.csv`, `replay_per_token.parquet`, and",
        "`observed_bot_per_token.parquet` for recomputable details.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    fee_contract = pre_june_fee_and_hold_contract(con)
    if int(round(fee_contract["median_hold_seconds"])) != 6:
        raise RuntimeError("pre-June median hold changed; update the frozen policy contract explicitly")

    usd_audit = usd_field_semantics_audit(con)
    observed, observed_summary = observed_bot_baseline(con)
    candles, coverage = load_june_candles(con)
    add_actual_entry_comparison(candles, observed, coverage)
    replay = run_replays(candles, fee_contract)

    metric_records = []
    for (policy, slots), group in replay.groupby(["policy", "delay_slots_label"], sort=True):
        metric_records.append(metric_row(group, str(policy), int(slots)))
    metrics = pd.DataFrame(metric_records).sort_values(["policy", "delay_slots_label"])

    summary = {
        "scope": {
            "period": "2026-06-01T00:00:00Z/2026-07-01T00:00:00Z",
            "population": "tokens in the bought deployment index during June 2026",
            "purpose": "Part 3 outcome/backtest infrastructure and target-bot baseline",
            "selection_feature_boundary": (
                "Candle fields are post-deployment outcome/evaluation data only. This script "
                "does not construct or export any model/entry feature from candles."
            ),
        },
        "coverage": coverage,
        "pre_june_frozen_contract": fee_contract,
        "usd_field_semantics_audit": usd_audit,
        "observed_bot_baseline": observed_summary,
        "candle_replay_contract": {
            "delay_proxy": DELAY_PROXY_SECONDS,
            "delay_warning": (
                "The source has 1-second OHLC and no slot/intra-second ordering. Labels 1 "
                "and 2 slots are evaluated as pessimistic +1s and +2s stress scenarios; "
                "they are not literal Solana-slot estimates."
            ),
            "entry": (
                "Open at exact target second; otherwise carry the last earlier close. "
                "No future candle is used."
            ),
            "fixed_exit": "Sparse as-of price at entry proxy second plus hold duration.",
            "barrier_exit": (
                "Scan full candles strictly after the entry second. Stop-loss wins when "
                "both barriers touch in the same second; otherwise exit at frozen horizon."
            ),
            "costs": (
                "Apply pre-June median observed (gas_usd+dex_usd)/cost_usd "
                "separately on entry and single exit. This is common-currency provider USD."
            ),
            "return_proxy": (
                "Market-cap ratio, assumed proportional to token price. No bonding-curve "
                "size impact, fill probability, liquidity or sub-second ordering."
            ),
            "drawdown": (
                "Peak-to-trough decline of chronological cumulative P&L. Replay uses one "
                "USD notional independently per token; no concurrency capital constraint."
            ),
            "policies": [policy.__dict__ for policy in POLICIES],
        },
        "policy_metrics": [dict_clean(row) for row in metrics.to_dict(orient="records")],
        "limitations": [
            "Candles are 1-second OHLC; zero-block ordering and exact 0/1/2-slot fills require raw blocks/trades.",
            "The first-candle open is an optimistic earliest price, while +1s/+2s are conservative stress proxies.",
            "Sparse carry-forward supplies a valuation but does not prove executable liquidity at that price.",
            "Market-cap returns omit bonding-curve slippage and size-dependent price impact.",
            "Actual bot cash flows use provider USD because native quote assets mix SOL, WSOL, USDC and USD1.",
            "cost_usd is verified as price_usd*token_amount and excludes separately applied gas_usd/dex_usd.",
            "Provider USD conversions inherit the data provider's contemporaneous price methodology; open positions are excluded.",
            "This evaluates known bot selections only. Replica-vs-bot precision/recall awaits the time-safe classifier.",
        ],
    }

    observed_out = observed.copy()
    replay_out = replay.copy()
    pq.write_table(pa.Table.from_pandas(observed_out, preserve_index=False), OUT / "observed_bot_per_token.parquet")
    pq.write_table(pa.Table.from_pandas(replay_out, preserve_index=False), OUT / "replay_per_token.parquet")
    metrics.to_csv(OUT / "policy_metrics.csv", index=False)
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    make_figures(metrics, replay, observed)
    write_readme(summary)
    print(OUT / "summary.json")


if __name__ == "__main__":
    main()
