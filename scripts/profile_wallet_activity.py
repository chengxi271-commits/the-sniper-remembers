"""Reproducible Part 1 analysis of the target wallet.

Primary P&L uses the provider's USD valuation fields so SOL, WSOL, USDC and USD1
cash flows share one unit.  Net event cash flow is ``+cost_usd`` on a sell,
``-cost_usd`` on a buy, and subtracts ``gas_usd`` and ``dex_usd`` on both. The
raw target-wallet native SOL delta is retained only as a coverage/cross-check:
it necessarily omits WSOL and stablecoin principal flows.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str((Path(__file__).resolve().parents[1] / ".cache" / "matplotlib")))
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WALLET = "5brv79eFZ2rGprXNvqgVJBkBptkkw8GJX1XydJyZLyAr"
ACTIVITY = ROOT / "data" / "wallet" / "5brv79e_activity.parquet"
WALLET_INDEX = ROOT / "data" / "wallet" / "5brv79e_activity_txs_index.parquet"
WALLET_TXS = ROOT / "data" / "wallet" / "5brv79e_activity_txs.jsonl.gz"
DEPLOY_INDEX = ROOT / "data" / "core" / "bought_deploy_txs_index.parquet"
DEPLOY_TXS = ROOT / "data" / "core" / "bought_deploy_txs.jsonl.gz"
OUT = ROOT / "artifacts" / "part1"

COLORS = {
    "ink": "#13213C",
    "blue": "#2676B8",
    "cyan": "#38A3A5",
    "green": "#2A9D68",
    "red": "#D1495B",
    "gold": "#E6A23C",
    "gray": "#718096",
    "light": "#E9EFF5",
}


def json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if pd.isna(value):
        return None
    return value


def describe(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return {"n": 0}
    q = values.quantile([0.0, 0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 1.0])
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(q.loc[0.0]),
        "p01": float(q.loc[0.01]),
        "p10": float(q.loc[0.10]),
        "p25": float(q.loc[0.25]),
        "median": float(q.loc[0.50]),
        "p75": float(q.loc[0.75]),
        "p90": float(q.loc[0.90]),
        "p99": float(q.loc[0.99]),
        "max": float(q.loc[1.0]),
        "iqr": float(q.loc[0.75] - q.loc[0.25]),
    }


def pubkeys(message: dict[str, Any]) -> list[str]:
    result = []
    for value in message.get("accountKeys", []):
        result.append(value.get("pubkey") if isinstance(value, dict) else value)
    return result


def extract_wallet_transactions() -> pd.DataFrame:
    """Extract exact target-wallet native balance deltas and tx positions."""
    records: list[dict[str, Any]] = []
    with gzip.open(WALLET_TXS, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            transaction = row["transaction"]
            message = transaction["message"]
            keys = pubkeys(message)
            if WALLET not in keys:
                raise ValueError(f"target wallet missing at wallet JSONL line {line_number}")
            position = keys.index(WALLET)
            meta = row["meta"]
            native_delta = (meta["postBalances"][position] - meta["preBalances"][position]) / 1e9
            records.append(
                {
                    "line_number": line_number,
                    "tx_hash": transaction["signatures"][0],
                    "blockTime_raw": int(row["blockTime"]),
                    "blockSlot_raw": int(row["slot"]),
                    "transaction_index": int(row["transactionIndex"]),
                    "native_delta_exact": float(native_delta),
                    "network_fee_raw": float(meta["fee"]) / 1e9,
                    "tx_error": meta.get("err") is not None,
                }
            )
    return pd.DataFrame.from_records(records)


def extract_deployment_positions(deploy_index: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    expected = deploy_index.set_index("line_number")
    with gzip.open(DEPLOY_TXS, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            transaction = row["transaction"]
            ref = expected.loc[line_number]
            signature = transaction["signatures"][0]
            if signature != ref["tx_hash"]:
                raise ValueError(f"deployment signature/index mismatch at line {line_number}")
            records.append(
                {
                    "line_number": line_number,
                    "token_address": ref["token_address"],
                    "deploy_transaction_index": int(row["transactionIndex"]),
                }
            )
    return pd.DataFrame.from_records(records)


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FBFCFE",
            "axes.edgecolor": "#CFD8E3",
            "axes.labelcolor": COLORS["ink"],
            "axes.titlecolor": COLORS["ink"],
            "axes.titleweight": "bold",
            "font.size": 10,
            "xtick.color": "#4A5568",
            "ytick.color": "#4A5568",
            "grid.color": "#D9E2EC",
            "grid.alpha": 0.65,
            "legend.frameon": False,
        }
    )


def plot_entry_sizes(per_token: pd.DataFrame, metrics: dict[str, Any]) -> None:
    x = per_token["provider_entry_cost_usd"].dropna()
    positive = x[x > 0]
    bins = np.logspace(np.log10(positive.min()), np.log10(positive.max()), 55)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.hist(positive, bins=bins, color=COLORS["blue"], alpha=0.88, edgecolor="white", linewidth=0.35)
    ax.set_xscale("log")
    ax.axvline(positive.median(), color=COLORS["red"], lw=2, label=f"Median ${positive.median():,.2f}")
    ax.axvline(positive.quantile(0.99), color=COLORS["gold"], lw=2, ls="--", label=f"P99 ${positive.quantile(0.99):,.2f}")
    ax.set(title="Provider-valued entry cost has a long right tail", xlabel="All-in entry cost per token (USD, log scale)", ylabel="Tokens")
    ax.grid(True, which="major", axis="y")
    ax.legend(loc="upper right")
    share = metrics["outlier_diagnostics"]["top_1pct_share_of_provider_entry_cost"]
    ax.text(0.02, 0.95, f"Top 1% of tokens = {share:.1%} of entry cost\nFull max = ${positive.max():,.2f}; no observations removed", transform=ax.transAxes, va="top", color=COLORS["ink"], bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#D9E2EC"})
    save_figure(fig, "01_entry_size_distribution.png")


def plot_latency(latency: pd.DataFrame, metrics: dict[str, Any]) -> None:
    slot = latency["latency_slots"]
    slot_counts = pd.Series(
        {
            "0 (zero block)": int((slot == 0).sum()),
            "1": int((slot == 1).sum()),
            "2": int((slot == 2).sum()),
            "3+": int((slot >= 3).sum()),
        }
    )
    sec = latency["latency_seconds"]
    sec_counts = pd.Series(
        {
            "0": int((sec == 0).sum()),
            "1": int((sec == 1).sum()),
            "2–5": int(sec.between(2, 5).sum()),
            "6–30": int(sec.between(6, 30).sum()),
            "31–300": int(sec.between(31, 300).sum()),
            ">300": int((sec > 300).sum()),
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, counts, title, xlabel in [
        (axes[0], slot_counts, "Slot latency", "Slots after deployment"),
        (axes[1], sec_counts, "Wall-clock latency", "Seconds after deployment"),
    ]:
        bars = ax.bar(counts.index, counts.values, color=[COLORS["green"]] + [COLORS["blue"]] * (len(counts) - 1), edgecolor="white")
        ax.set(title=title, xlabel=xlabel, ylabel="First buys")
        ax.grid(True, axis="y")
        ax.tick_params(axis="x", rotation=18)
        for bar, value in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}\n{value / len(latency):.1%}", ha="center", va="bottom", fontsize=8)
    z = metrics["latency"]["zero_block_share"]
    fig.suptitle(f"Most matched buys occur in the deployment slot ({z:.1%} zero block)", fontsize=14, fontweight="bold", color=COLORS["ink"])
    fig.tight_layout()
    save_figure(fig, "02_deployment_to_buy_latency.png")


def plot_exit_structure(per_token: pd.DataFrame, sells: pd.DataFrame) -> None:
    closed = per_token[per_token["closed_observed"]]
    counts = closed["sell_tx_count"].fillna(0).astype(int)
    labels = ["0", "1", "2", "3", "4", "5", "6", "7", "8+"]
    values = [int((counts == k).sum()) for k in range(8)] + [int((counts >= 8).sum())]

    ordered = sells[sells["token_address"].isin(closed["token_address"])].copy()
    ordered = ordered.sort_values(["token_address", "timestamp", "blockSlot_raw", "transaction_index"])
    ordered["exit_order"] = ordered.groupby("token_address").cumcount() + 1
    ordered = ordered.merge(per_token[["token_address", "buy_token_amount"]], on="token_address", how="left")
    ordered["exit_fraction"] = ordered["token_amount_num"] / ordered["buy_token_amount"]
    first_six = ordered[ordered["exit_order"] <= 6].groupby("exit_order")["exit_fraction"].median()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    bars = axes[0].bar(labels, values, color=COLORS["blue"], edgecolor="white")
    axes[0].set(title="Observed sell transactions per closed token", xlabel="Number of sell transactions", ylabel="Tokens")
    axes[0].grid(True, axis="y")
    for bar, value in zip(bars, values):
        if value:
            axes[0].text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=8)

    axes[1].plot(first_six.index, first_six.values * 100, marker="o", lw=2.5, color=COLORS["green"])
    axes[1].fill_between(first_six.index, 0, first_six.values * 100, color=COLORS["green"], alpha=0.12)
    axes[1].set(title="Median token fraction sold at each exit", xlabel="Exit order", ylabel="Fraction of entry tokens (%)", xticks=list(first_six.index))
    axes[1].grid(True)
    fig.suptitle("The bot usually scales out through multiple rapid sells", fontsize=14, fontweight="bold", color=COLORS["ink"])
    fig.tight_layout()
    save_figure(fig, "03_exit_structure.png")


def plot_hold_times(per_token: pd.DataFrame) -> None:
    hold = per_token.loc[per_token["closed_observed"], "hold_seconds"].dropna().clip(lower=0)
    transformed = np.log10(hold + 1)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.hist(transformed, bins=55, color=COLORS["cyan"], edgecolor="white", linewidth=0.35)
    ticks_seconds = np.array([0, 1, 2, 5, 10, 30, 60, 300, 3600, 86400])
    ticks = np.log10(ticks_seconds + 1)
    ax.set_xticks(ticks, ["0", "1", "2", "5", "10", "30", "1m", "5m", "1h", "1d"], rotation=20)
    ax.axvline(np.log10(hold.median() + 1), color=COLORS["red"], lw=2, label=f"Median {hold.median():.0f}s")
    ax.set(title="Observed holding period: first buy to final disposal", xlabel="Hold time (log-compressed seconds)", ylabel="Closed tokens")
    ax.grid(True, axis="y")
    ax.legend()
    ax.text(0.98, 0.94, f"P90 {hold.quantile(.90):,.0f}s  •  P99 {hold.quantile(.99):,.0f}s\nFull max {hold.max():,.0f}s", transform=ax.transAxes, ha="right", va="top", bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#D9E2EC"})
    save_figure(fig, "04_hold_time_distribution.png")


def plot_pnl(per_token: pd.DataFrame, metrics: dict[str, Any]) -> None:
    closed = per_token[per_token["closed_observed"]]
    pnl = closed["provider_net_pnl_usd"].dropna()
    lo, hi = pnl.quantile([0.01, 0.99])
    clipped = pnl.clip(lo, hi)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    bins = np.linspace(lo, hi, 70)
    ax.hist(clipped[clipped < 0], bins=bins, color=COLORS["red"], alpha=0.78, label="Losses")
    ax.hist(clipped[clipped >= 0], bins=bins, color=COLORS["green"], alpha=0.78, label="Wins")
    ax.axvline(0, color=COLORS["ink"], lw=1.2)
    ax.set(title="Provider-valued net P&L per closed token (P1–P99 view)", xlabel="Net P&L (USD)", ylabel="Closed tokens")
    ax.grid(True, axis="y")
    ax.legend()
    p = metrics["pnl_primary_provider_net_usd"]
    ax.text(0.98, 0.95, f"Hit rate {p['hit_rate']:.1%}\nMean win {p['average_win_usd']:,.1f} USD\nMean loss {p['average_loss_usd']:,.1f} USD\nFull range {p['min_trade_usd']:,.0f} to {p['max_trade_usd']:,.0f} USD", transform=ax.transAxes, ha="right", va="top", bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#D9E2EC"})
    ax.text(0.02, 0.05, f"Plot winsorizes only for visibility at P1={lo:.2f}, P99={hi:.2f}; metrics use every closed token.", transform=ax.transAxes, fontsize=8, color=COLORS["gray"])
    save_figure(fig, "05_pnl_distribution.png")


def plot_equity(per_token: pd.DataFrame, metrics: dict[str, Any]) -> None:
    closed = per_token[per_token["closed_observed"]].sort_values(["close_time", "token_address"]).copy()
    closed["cumulative_pnl"] = closed["provider_net_pnl_usd"].cumsum()
    closed["running_peak"] = closed["cumulative_pnl"].cummax().clip(lower=0)
    closed["drawdown"] = closed["cumulative_pnl"] - closed["running_peak"]
    dates = pd.to_datetime(closed["close_time"], unit="s", utc=True)
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.1, 1]})
    axes[0].plot(dates, closed["cumulative_pnl"], color=COLORS["blue"], lw=1.7)
    axes[0].fill_between(dates, 0, closed["cumulative_pnl"], where=closed["cumulative_pnl"] >= 0, color=COLORS["blue"], alpha=0.12)
    axes[0].set(title="Chronological provider-valued P&L at each observed close", ylabel="Cumulative net P&L (USD)")
    axes[0].grid(True)
    axes[1].fill_between(dates, closed["drawdown"], 0, color=COLORS["red"], alpha=0.75)
    axes[1].set(ylabel="Drawdown (USD)", xlabel="Close date (UTC)")
    axes[1].grid(True)
    axes[1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    p = metrics["pnl_primary_provider_net_usd"]
    axes[0].text(0.02, 0.94, f"Total {p['total_pnl_usd']:,.0f} USD", transform=axes[0].transAxes, va="top", fontweight="bold")
    axes[1].text(0.02, 0.10, f"Max peak-to-trough drawdown {p['max_drawdown_usd']:,.0f} USD", transform=axes[1].transAxes, va="bottom", fontweight="bold", color=COLORS["red"])
    fig.tight_layout()
    save_figure(fig, "06_realized_equity_and_drawdown.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()

    activity = pd.read_parquet(ACTIVITY)
    wallet_index = pd.read_parquet(WALLET_INDEX)
    deploy_index = pd.read_parquet(DEPLOY_INDEX)
    flows = extract_wallet_transactions()
    deploy_positions = extract_deployment_positions(deploy_index)

    if len(flows) != len(wallet_index) or flows["tx_hash"].nunique() != len(flows):
        raise ValueError("wallet raw/index cardinality mismatch")
    index_check = wallet_index.merge(flows, on=["tx_hash", "line_number"], how="outer", indicator=True)
    if not (index_check["_merge"] == "both").all():
        raise ValueError("wallet raw transaction/index mismatch")
    if bool(flows["tx_error"].any()):
        raise ValueError("activity contains a failed raw transaction")

    numeric_columns = [
        "quote_amount", "token_amount", "cost_usd", "gas_native", "gas_usd",
        "dex_native", "dex_usd", "priority_fee", "tip_fee"
    ]
    invalid_numeric: dict[str, int] = {}
    for column in numeric_columns:
        parsed = pd.to_numeric(activity[column], errors="coerce")
        invalid_numeric[column] = int(parsed.isna().sum() - activity[column].isna().sum())
        activity[column + "_num"] = parsed

    activity = activity.merge(
        flows[["tx_hash", "blockSlot_raw", "transaction_index", "native_delta_exact", "network_fee_raw"]],
        on="tx_hash",
        how="left",
        validate="many_to_one",
    )
    if activity["native_delta_exact"].isna().any():
        raise ValueError("unmatched activity transaction")
    activity["provider_net_cashflow_usd"] = np.select(
        [activity["event_type"] == "buy", activity["event_type"] == "sell"],
        [
            -activity["cost_usd_num"] - activity["gas_usd_num"] - activity["dex_usd_num"],
            activity["cost_usd_num"] - activity["gas_usd_num"] - activity["dex_usd_num"],
        ],
        default=0.0,
    )

    buys = activity[activity["event_type"] == "buy"].copy()
    sells = activity[activity["event_type"] == "sell"].copy()
    burns = activity[activity["event_type"] == "burn"].copy()

    buy_agg = buys.groupby("token_address", as_index=False).agg(
        first_buy_time=("timestamp", "min"),
        entry_quote_sol=("quote_amount_num", "sum"),
        buy_token_amount=("token_amount_num", "sum"),
        buy_tx_count=("tx_hash", "nunique"),
        buy_gas_sol=("gas_native_num", "sum"),
        buy_dex_sol=("dex_native_num", "sum"),
    )
    sell_agg = sells.groupby("token_address", as_index=False).agg(
        first_sell_time=("timestamp", "min"),
        last_sell_time=("timestamp", "max"),
        exit_quote_sol=("quote_amount_num", "sum"),
        sell_token_amount=("token_amount_num", "sum"),
        sell_tx_count=("tx_hash", "nunique"),
        sell_gas_sol=("gas_native_num", "sum"),
        sell_dex_sol=("dex_native_num", "sum"),
    )
    burn_agg = burns.groupby("token_address", as_index=False).agg(
        last_burn_time=("timestamp", "max"),
        burn_token_amount=("token_amount_num", "sum"),
        burn_tx_count=("tx_hash", "nunique"),
    )

    # One tx produces both a buy and launch activity. Deduplicate at token/tx so
    # its wallet balance delta is counted once.
    token_tx = activity.drop_duplicates(["token_address", "tx_hash"])
    exact_all = token_tx.groupby("token_address", as_index=False).agg(
        native_delta_crosscheck_sol=("native_delta_exact", "sum"),
        provider_net_pnl_usd=("provider_net_cashflow_usd", "sum"),
    )
    exact_entry = (
        buys.drop_duplicates(["token_address", "tx_hash"])
        .groupby("token_address", as_index=False)
        .agg(entry_native_delta_exact=("native_delta_exact", "sum"))
    )

    per_token = buy_agg.merge(sell_agg, on="token_address", how="left")
    per_token = per_token.merge(burn_agg, on="token_address", how="left")
    per_token = per_token.merge(exact_all, on="token_address", how="left", validate="one_to_one")
    per_token = per_token.merge(exact_entry, on="token_address", how="left", validate="one_to_one")
    fill_zero = [
        "exit_quote_sol", "sell_token_amount", "sell_tx_count", "sell_gas_sol", "sell_dex_sol",
        "burn_token_amount", "burn_tx_count",
    ]
    per_token[fill_zero] = per_token[fill_zero].fillna(0)
    per_token["disposed_ratio"] = (
        per_token["sell_token_amount"] + per_token["burn_token_amount"]
    ) / per_token["buy_token_amount"]
    # At least 99.9% disposed is treated as observed closed; this admits tiny
    # rounding/dust balances but leaves material partial positions censored.
    per_token["closed_observed"] = per_token["disposed_ratio"] >= 0.999
    per_token["close_time"] = per_token[["last_sell_time", "last_burn_time"]].max(axis=1)
    per_token["hold_seconds"] = per_token["close_time"] - per_token["first_buy_time"]
    per_token["entry_cash_out_exact_sol"] = -per_token["entry_native_delta_exact"]
    per_token["gross_quote_pnl_sol"] = per_token["exit_quote_sol"] - per_token["entry_quote_sol"]
    per_token["schema_stated_fee_pnl_sol"] = (
        per_token["gross_quote_pnl_sol"]
        - per_token["buy_gas_sol"] - per_token["sell_gas_sol"]
        - per_token["buy_dex_sol"] - per_token["sell_dex_sol"]
    )
    provider_entry = (
        buys.groupby("token_address", as_index=False)
        .agg(provider_entry_cost_usd=("provider_net_cashflow_usd", lambda x: -float(x.sum())))
    )
    per_token = per_token.merge(provider_entry, on="token_address", how="left", validate="one_to_one")
    per_token["provider_roi"] = per_token["provider_net_pnl_usd"] / per_token["provider_entry_cost_usd"]
    core_tokens = set(deploy_index["token_address"])
    per_token["in_deployment_cohort"] = per_token["token_address"].isin(core_tokens)

    # First buy transaction for deployment latency. Use slot index join, not
    # timestamps alone; tx-position deltas are descriptive and never labeled as
    # bundle membership.
    first_buys = buys.sort_values(
        ["token_address", "timestamp", "blockSlot_raw", "transaction_index", "tx_hash"]
    ).drop_duplicates("token_address")
    latency = first_buys[[
        "token_address", "tx_hash", "timestamp", "blockSlot_raw", "transaction_index"
    ]].merge(
        deploy_index[["token_address", "tx_hash", "blockTime", "blockSlot"]].rename(
            columns={"tx_hash": "deploy_tx_hash"}
        ),
        on="token_address",
        how="inner",
        validate="one_to_one",
    )
    latency = latency.merge(
        deploy_positions[["token_address", "deploy_transaction_index"]],
        on="token_address",
        how="left",
        validate="one_to_one",
    )
    latency["latency_seconds"] = latency["timestamp"] - latency["blockTime"]
    latency["latency_slots"] = latency["blockSlot_raw"] - latency["blockSlot"]
    latency["transaction_index_delta"] = latency["transaction_index"] - latency["deploy_transaction_index"]
    if (latency[["latency_seconds", "latency_slots"]] < 0).any().any():
        raise ValueError("negative deployment-to-buy latency")

    closed = per_token[per_token["closed_observed"]].copy()
    wins = closed[closed["provider_net_pnl_usd"] > 0]
    losses = closed[closed["provider_net_pnl_usd"] < 0]
    breakeven = closed[closed["provider_net_pnl_usd"] == 0]
    ordered_closed = closed.sort_values(["close_time", "token_address"]).copy()
    ordered_closed["cumulative_pnl"] = ordered_closed["provider_net_pnl_usd"].cumsum()
    ordered_closed["running_peak"] = ordered_closed["cumulative_pnl"].cummax().clip(lower=0)
    ordered_closed["drawdown"] = ordered_closed["running_peak"] - ordered_closed["cumulative_pnl"]

    n_top = max(1, math.ceil(len(per_token) * 0.01))
    top_entry = per_token.nlargest(n_top, "entry_quote_sol")
    top_provider_entry = per_token.nlargest(n_top, "provider_entry_cost_usd")
    p01, p99 = closed["provider_net_pnl_usd"].quantile([0.01, 0.99])
    winsorized = closed["provider_net_pnl_usd"].clip(p01, p99)

    zero_slot = latency["latency_slots"] == 0
    same_slot_positions = latency[zero_slot & latency["transaction_index_delta"].notna()]
    pnl_metrics = {
        "closed_tokens": int(len(closed)),
        "open_or_materially_partial_tokens_excluded": int((~per_token["closed_observed"]).sum()),
        "closure_rule": "(sold token amount + burned token amount) / bought token amount >= 0.999",
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "breakeven": int(len(breakeven)),
        "hit_rate": float(len(wins) / len(closed)),
        "total_pnl_usd": float(closed["provider_net_pnl_usd"].sum()),
        "mean_pnl_usd": float(closed["provider_net_pnl_usd"].mean()),
        "median_pnl_usd": float(closed["provider_net_pnl_usd"].median()),
        "average_win_usd": float(wins["provider_net_pnl_usd"].mean()),
        "median_win_usd": float(wins["provider_net_pnl_usd"].median()),
        "average_loss_usd": float(losses["provider_net_pnl_usd"].mean()),
        "median_loss_usd": float(losses["provider_net_pnl_usd"].median()),
        "min_trade_usd": float(closed["provider_net_pnl_usd"].min()),
        "max_trade_usd": float(closed["provider_net_pnl_usd"].max()),
        "roi": describe(closed["provider_roi"]),
        "max_drawdown_usd": float(ordered_closed["drawdown"].max()),
        "drawdown_definition": "peak-to-trough decline of cumulative provider-net USD P&L, ordered by final observed disposal time; initial peak is zero",
        "provider_formula": "sell: +cost_usd - gas_usd - dex_usd; buy: -cost_usd - gas_usd - dex_usd",
    }

    metrics: dict[str, Any] = {
        "scope": {
            "wallet": WALLET,
            "wallet_activity_rows": int(len(activity)),
            "wallet_unique_transactions": int(activity["tx_hash"].nunique()),
            "wallet_unique_tokens_any_event": int(activity["token_address"].nunique()),
            "wallet_bought_tokens": int(len(per_token)),
            "deployment_cohort_tokens": int(len(deploy_index)),
            "deployment_cohort_matched_to_wallet_buys": int(len(latency)),
            "wallet_bought_tokens_outside_deployment_cohort": int(len(per_token) - len(latency)),
            "activity_start_utc": pd.to_datetime(activity["timestamp"].min(), unit="s", utc=True),
            "activity_end_utc": pd.to_datetime(activity["timestamp"].max(), unit="s", utc=True),
        },
        "data_quality": {
            "invalid_numeric_strings": invalid_numeric,
            "raw_wallet_transactions_parsed": int(len(flows)),
            "failed_raw_transactions": int(flows["tx_error"].sum()),
            "duplicate_activity_transactions": int(len(activity) - activity["tx_hash"].nunique()),
            "creator_address_nulls_in_deployment_index": int(deploy_index["creator_address"].isna().sum()),
            "usable_unique_deployer_tx_signers": int(deploy_index["tx_signer"].nunique()),
        },
        "events": {
            row["event_type"]: {
                "rows": int(row["rows"]), "transactions": int(row["transactions"]), "tokens": int(row["tokens"])
            }
            for row in (
                activity.groupby("event_type")
                .agg(rows=("event_type", "size"), transactions=("tx_hash", "nunique"), tokens=("token_address", "nunique"))
                .reset_index()
                .to_dict("records")
            )
        },
        "entry": {
            "provider_all_in_cost_usd_per_token": describe(per_token["provider_entry_cost_usd"]),
            "quoted_principal_sol_per_token": describe(per_token["entry_quote_sol"]),
            "exact_all_in_native_cash_out_sol_per_token": describe(per_token["entry_cash_out_exact_sol"]),
            "tokens_with_multiple_buy_transactions": int((per_token["buy_tx_count"] > 1).sum()),
            "buy_transactions_per_token": describe(per_token["buy_tx_count"]),
        },
        "latency": {
            "matched_tokens": int(len(latency)),
            "seconds": describe(latency["latency_seconds"]),
            "slots": describe(latency["latency_slots"]),
            "zero_block_count": int(zero_slot.sum()),
            "zero_block_share": float(zero_slot.mean()),
            "same_second_count": int((latency["latency_seconds"] == 0).sum()),
            "same_second_share": float((latency["latency_seconds"] == 0).mean()),
            "same_slot_transaction_index_delta": describe(same_slot_positions["transaction_index_delta"]),
            "same_slot_next_observed_transaction_count": int((same_slot_positions["transaction_index_delta"] == 1).sum()),
            "position_limitation": "transactionIndex delta is observable here; exact June Jito pair membership is reported by analyze_jito_position.py",
        },
        "exit_and_hold": {
            "tokens_with_any_sell": int((per_token["sell_tx_count"] > 0).sum()),
            "tokens_with_multiple_sells": int((per_token["sell_tx_count"] > 1).sum()),
            "multiple_sell_share_of_sold_tokens": float((per_token["sell_tx_count"] > 1).sum() / (per_token["sell_tx_count"] > 0).sum()),
            "sell_transactions_per_sold_token": describe(per_token.loc[per_token["sell_tx_count"] > 0, "sell_tx_count"]),
            "hold_seconds_closed_tokens": describe(closed["hold_seconds"]),
            "activity_burn_events": int(len(burns)),
            "burned_tokens": int(burns["token_address"].nunique()),
            "bought_tokens_with_burn": int(per_token["token_address"].isin(burns["token_address"]).sum()),
            "closed_tokens": int(per_token["closed_observed"].sum()),
            "open_or_materially_partial_tokens": int((~per_token["closed_observed"]).sum()),
        },
        "pnl_primary_provider_net_usd": pnl_metrics,
        "pnl_secondary_crosschecks": {
            "native_sol_balance_delta_total_closed": float(closed["native_delta_crosscheck_sol"].sum()),
            "quote_assets": {
                str(k): int(v) for k, v in activity[activity["event_type"].isin(["buy", "sell"])]["quote_token_symbol"].value_counts().items()
            },
            "warning": "Native SOL balance delta is not economic P&L for WSOL/USDC/USD1 trades because it omits their token-account principal flows. gas_native already includes priority_fee and tip_fee; those fee fields are not subtracted again. Provider cost_usd/gas_usd/dex_usd values are taken as given rather than mixing in an invented exchange rate.",
        },
        "outlier_diagnostics": {
            "primary_metrics_remove_no_closed_trades": True,
            "plots_use_log_axes_or_p01_p99_clipping_only": True,
            "top_1pct_token_count": int(n_top),
            "top_1pct_share_of_provider_entry_cost": float(top_provider_entry["provider_entry_cost_usd"].sum() / per_token["provider_entry_cost_usd"].sum()),
            "top_1pct_share_of_entry_quote": float(top_entry["entry_quote_sol"].sum() / per_token["entry_quote_sol"].sum()),
            "top_1pct_share_of_absolute_closed_pnl": float(
                closed.loc[closed["provider_net_pnl_usd"].abs().nlargest(max(1, math.ceil(len(closed) * 0.01))).index, "provider_net_pnl_usd"].abs().sum()
                / closed["provider_net_pnl_usd"].abs().sum()
            ),
            "pnl_p01_usd": float(p01),
            "pnl_p99_usd": float(p99),
            "winsorized_p01_p99_mean_pnl_usd_sensitivity": float(winsorized.mean()),
            "untrimmed_mean_pnl_usd": float(closed["provider_net_pnl_usd"].mean()),
        },
        "limitations": [
            "Latency is available only for the 15,927-token deployment cohort; 236 wallet-bought tokens have no row in that deployment index.",
            "This base behavior script does not infer Jito membership; the separate analyze_jito_position.py pipeline handles June bundle and full-block position classification.",
            "Three materially open/partial positions are excluded from hit rate, ROI and realized P&L because no mark-to-market outcome dataset is present.",
            "Provider USD P&L depends on the supplied per-event USD valuation fields; it is not independently repriced from an external oracle.",
            "The realized drawdown curve recognizes each token's P&L at final disposal; it is not a mark-to-market portfolio equity curve.",
        ],
    }

    metrics_path = OUT / "metrics.json"
    metrics_path.write_text(json.dumps(json_value(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    # Compact row-level evidence for downstream notebook/writeup reconstruction.
    per_token.to_parquet(OUT / "per_token_metrics.parquet", index=False)
    latency.to_parquet(OUT / "latency_matches.parquet", index=False)

    plot_entry_sizes(per_token, metrics)
    plot_latency(latency, metrics)
    plot_exit_structure(per_token, sells)
    plot_hold_times(per_token)
    plot_pnl(per_token, metrics)
    plot_equity(per_token, metrics)

    # Preserve the earlier report path as a small pointer/summary for callers.
    legacy = ROOT / "reports" / "wallet_activity_first_pass.json"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(json.dumps(json_value(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    print(metrics_path)


if __name__ == "__main__":
    main()
