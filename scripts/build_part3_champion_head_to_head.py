"""Assemble the champion Part 3 candle, slot and observed-wallet results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/part3_champion"

DISPLAY = {
    "target_bot_reference": "Target set",
    "replica_online_may_threshold": "Online May threshold",
    "replica_top4195_budget_matched": "Top 4,195 diagnostic",
    "replica_top5077_budget_matched": "Top 5,077 diagnostic",
}
COLORS = {
    "target_bot_reference": "#666666",
    "replica_online_may_threshold": "#009E73",
    "replica_top4195_budget_matched": "#0072B2",
    "replica_top5077_budget_matched": "#D55E00",
}


def build_table(
    selection: pd.DataFrame,
    candle: pd.DataFrame,
    slot: pd.DataFrame,
    observed: dict,
) -> pd.DataFrame:
    rows: list[dict] = [
        {
            "selector": "target_bot_observed_provider_usd",
            "display_name": "Observed target wallet",
            "measurement": "observed_wallet_cash_flow",
            "delay": np.nan,
            "selected_tokens": observed["selected_tokens"],
            "entry_filled_tokens": observed["selected_tokens"],
            "evaluable_tokens": observed["closed_tokens"],
            "unresolved_tokens": observed["selected_tokens"] - observed["closed_tokens"],
            "coverage": observed["closed_tokens"] / observed["selected_tokens"],
            "mean_or_aggregate_net_roi": observed["aggregate_net_roi"],
            "median_net_roi": np.nan,
            "net_hit_rate": observed["net_hit_rate"],
            "capital_matched_or_observed_net_pnl_usd": observed["total_net_pnl_usd"],
            "max_drawdown_usd": observed["max_drawdown_realized_pnl_usd"],
        }
    ]
    for row in candle.itertuples(index=False):
        rows.append(
            {
                "selector": row.selector,
                "display_name": DISPLAY[row.selector],
                "measurement": "candle_fixed6_whole_second",
                "delay": int(row.delay_proxy_seconds),
                "selected_tokens": row.selected_tokens,
                "entry_filled_tokens": row.evaluable_tokens,
                "evaluable_tokens": row.evaluable_tokens,
                "unresolved_tokens": row.unresolved_tokens,
                "coverage": row.coverage,
                "mean_or_aggregate_net_roi": row.net_mean_roi,
                "median_net_roi": row.net_median_roi,
                "net_hit_rate": row.net_hit_rate,
                "capital_matched_or_observed_net_pnl_usd": row.capital_matched_net_pnl_usd,
                "max_drawdown_usd": row.capital_matched_max_drawdown_usd,
            }
        )
    strict = slot[slot["fill_policy"] == "strict_requested_slot"]
    for row in strict.itertuples(index=False):
        rows.append(
            {
                "selector": row.selector,
                "display_name": DISPLAY[row.selector],
                "measurement": "provider_event_strict_requested_slot",
                "delay": int(row.delay_slots),
                "selected_tokens": row.selected_tokens,
                "entry_filled_tokens": row.entry_filled_tokens,
                "evaluable_tokens": row.evaluable_tokens,
                "unresolved_tokens": row.unresolved_tokens,
                "coverage": row.evaluation_coverage,
                "mean_or_aggregate_net_roi": row.net_mean_roi,
                "median_net_roi": row.net_median_roi,
                "net_hit_rate": row.net_hit_rate,
                "capital_matched_or_observed_net_pnl_usd": row.capital_matched_net_pnl_usd,
                "max_drawdown_usd": row.capital_matched_max_drawdown_usd,
            }
        )
    result = pd.DataFrame(rows)
    overlap = selection.set_index("selector")
    result["selection_precision"] = result["selector"].map(overlap["precision"])
    result["selection_recall"] = result["selector"].map(overlap["recall"])
    result["selection_f1"] = result["selector"].map(overlap["f1"])
    return result


def make_figure(
    selection: pd.DataFrame, candle: pd.DataFrame, slot: pd.DataFrame, out: Path
) -> None:
    replica_selection = selection[selection["selector"].str.startswith("replica")]
    fig = plt.figure(figsize=(14.8, 8.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.9, 1.1], hspace=0.36, wspace=0.25)

    ax = fig.add_subplot(grid[0, :])
    x = np.arange(len(replica_selection))
    width = 0.32
    ax.bar(x - width / 2, 100 * replica_selection["precision"], width, label="Precision", color="#56B4E9")
    ax.bar(x + width / 2, 100 * replica_selection["recall"], width, label="Recall", color="#E69F00")
    ax.set_xticks(x, [DISPLAY[key] for key in replica_selection["selector"]])
    ax.set_ylabel("Selection overlap (%)")
    ax.set_title("Frozen June selection: online strategy and budget diagnostics")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.2)

    ax = fig.add_subplot(grid[1, 0])
    for selector, group in candle.groupby("selector", sort=False):
        ax.plot(group["delay_proxy_seconds"], 100 * group["net_mean_roi"], marker="o", lw=2, label=DISPLAY[selector], color=COLORS[selector])
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Whole-second entry stress")
    ax.set_ylabel("Mean net ROI (%)")
    ax.set_title("Candle replay, fixed six-second hold")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    ax = fig.add_subplot(grid[1, 1])
    strict = slot[slot["fill_policy"] == "strict_requested_slot"]
    annotation_y = {
        "replica_online_may_threshold": 22,
        "replica_top4195_budget_matched": 2,
        "replica_top5077_budget_matched": -18,
    }
    for selector, group in strict.groupby("selector", sort=False):
        ax.plot(group["delay_slots"], 100 * group["net_median_roi"], marker="o", lw=2, label=DISPLAY[selector], color=COLORS[selector])
        for row in group.itertuples(index=False):
            edge = int(row.delay_slots)
            x_offset = 5 if edge == 0 else (-5 if edge == 2 else 0)
            alignment = "left" if edge == 0 else ("right" if edge == 2 else "center")
            ax.annotate(
                f"{100*row.entry_fill_rate:.0f}% fill",
                (row.delay_slots, 100 * row.net_median_roi),
                xytext=(x_offset, annotation_y[selector]),
                textcoords="offset points",
                ha=alignment,
                fontsize=7,
                color=COLORS[selector],
            )
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Literal entry delay (slots)")
    ax.set_ylabel("Median net ROI among evaluable fills (%)")
    ax.set_title("Provider-event replay, strict requested slot")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Selection travels; execution does not", fontsize=16, fontweight="bold")
    fig.savefig(out / "head_to_head.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_readme(
    selection: pd.DataFrame,
    candle: pd.DataFrame,
    slot: pd.DataFrame,
    observed: dict,
    slot_summary: dict,
    capital_summary: dict | None,
    out: Path,
) -> None:
    online = selection.set_index("selector").loc["replica_online_may_threshold"]
    top4195 = selection.set_index("selector").loc["replica_top4195_budget_matched"]
    top5077 = selection.set_index("selector").loc["replica_top5077_budget_matched"]
    online_candle = candle[candle["selector"] == "replica_online_may_threshold"].sort_values("delay_proxy_seconds")
    online_slot = slot[(slot["selector"] == "replica_online_may_threshold") & (slot["fill_policy"] == "strict_requested_slot")].sort_values("delay_slots")
    audit = slot_summary["price_and_identity_audit"]
    position = slot_summary["frozen_position_and_membership"]

    lines = [
        "# Part 3: selection travels; execution does not",
        "",
        "The replica gets surprisingly close to the wallet's token selection. The hard part is arriving at the same price. A one-second delay erases the candle-open edge; literal-slot replay shows the same liquidity constraint from transaction events.",
        "",
        "## Frozen selection",
        "",
        "| Strategy | Selected | Target buys | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Online May threshold | {int(online.selected):,} | {int(online.true_positives_overlap):,} | {100*online.precision:.2f}% | {100*online.recall:.2f}% | {online.f1:.6f} |",
        f"| Top 4,195 diagnostic | {int(top4195.selected):,} | {int(top4195.true_positives_overlap):,} | {100*top4195.precision:.2f}% | {100*top4195.recall:.2f}% | {top4195.f1:.6f} |",
        f"| Top 5,077 diagnostic | {int(top5077.selected):,} | {int(top5077.true_positives_overlap):,} | {100*top5077.precision:.2f}% | {100*top5077.recall:.2f}% | {top5077.f1:.6f} |",
        "",
        "The first row is the deployable strategy: one threshold fitted in May and applied independently to each June decision. The two top-K rows rank the full month and are budget-matched diagnostics.",
        "",
        "## Six seconds, three entry clocks",
        "",
        "| Replay | Delay | Filled/evaluable | Mean net ROI | Median net ROI | Hit rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in online_candle.itertuples(index=False):
        lines.append(f"| 1-second candles | {int(row.delay_proxy_seconds)}s | {row.evaluable_tokens:,}/{row.selected_tokens:,} | {100*row.net_mean_roi:+.2f}% | {100*row.net_median_roi:+.2f}% | {100*row.net_hit_rate:.2f}% |")
    for row in online_slot.itertuples(index=False):
        lines.append(f"| Provider events | +{row.delay_slots} slot | {row.entry_filled_tokens:,} filled; {row.evaluable_tokens:,}/{row.selected_tokens:,} evaluable | {100*row.net_mean_roi:+.2f}% | {100*row.net_median_roi:+.2f}% | {100*row.net_hit_rate:.2f}% |")
    lines += [
        "",
        f"Provider-event coverage is **{audit['tokens']:,}/{position['selected_union_tokens']:,}** union-selected tokens. Every table keeps the full selected count as its denominator; missing entry liquidity or exit marks are shown as unresolved.",
    ]
    if capital_summary:
        capital = next(
            row
            for row in capital_summary["scenarios"]
            if row["selector"] == "replica_online_may_threshold"
        )
        lines += [
            "",
            "## Fixed-capital stress: a right-tail result",
            "",
            (
                f"With the post-freeze **7 SOL / three-seat / fixed 2 SOL stake** book at +1 slot, the online selector attempts {capital['attempted']:,} entries: "
                f"{capital['filled']:,} fill, {capital['liquidity_unfilled']:,} lack requested-slot liquidity, and {capital['capacity_rejected']:,} are rejected by capacity. "
                f"Aggregate P&L is **{capital['net_pnl_sol']:+.4f} SOL**, but the median resolved fill is **{100*capital['filled_median_net_roi']:+.2f}%** and the filled-set hit rate is only **{100*capital['filled_hit_rate']:.2f}%**."
            ),
            "",
            (
                f"The largest five fills contribute **{capital['top5_pnl_sol']:+.4f} SOL**, more than the total; the remaining fills contribute **{capital['remaining_after_top5_pnl_sol']:+.4f} SOL**. "
                "The positive headline is therefore driven by a few extreme right-tail outcomes, not a positive typical fill. This normalized-stake diagnostic does not model injected-size price impact."
            ),
        ]
    lines += [
        "",
        "## The wallet's realized baseline",
        "",
        f"Across {observed['selected_tokens']:,} June selections, the observed wallet closed {observed['closed_tokens']:,}, earned **${observed['total_net_pnl_usd']:,.2f}** after provider-reported fees, returned **{100*observed['aggregate_net_roi']:.2f}%**, and won on **{100*observed['net_hit_rate']:.2f}%** of closed tokens.",
        "",
        "The zero-second candle open is an optimistic price boundary. The literal-slot result uses the first observed buy in the requested slot and the first observed sell at least six seconds later; it is a transaction-price replay rather than a claim of queue priority or injected-size fills.",
        "",
        "See `head_to_head.csv`, `candle_replay_metrics.csv`, `slot_replay_metrics.csv`, `capital_seat_stress.csv`, and the per-token parquet files for the full result.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    selection = pd.read_csv(args.output / "selection_metrics.csv")
    candle = pd.read_csv(args.output / "candle_replay_metrics.csv")
    slot = pd.read_csv(args.output / "slot_replay_metrics.csv")
    candle_summary = json.loads((args.output / "candle_summary.json").read_text(encoding="utf-8"))
    slot_summary = json.loads((args.output / "slot_summary.json").read_text(encoding="utf-8"))
    capital_path = args.output / "capital_seat_stress.json"
    capital_summary = (
        json.loads(capital_path.read_text(encoding="utf-8"))
        if capital_path.exists()
        else None
    )
    observed = candle_summary["observed_bot_baseline"]

    head = build_table(selection, candle, slot, observed)
    head.to_csv(args.output / "head_to_head.csv", index=False)
    make_figure(selection, candle, slot, args.output)
    write_readme(
        selection,
        candle,
        slot,
        observed,
        slot_summary,
        capital_summary,
        args.output,
    )
    print(args.output / "head_to_head.csv")


if __name__ == "__main__":
    main()
