"""Chronological fixed-capital stress over frozen literal-slot replay rows.

This is an execution diagnostic, not a selector or exit-policy search.  The
default book mirrors the bounded public comparison: 7 SOL initial capital,
2 SOL fixed stake, at most three concurrent positions (6 SOL exposure), and
strict +1-slot entries.  Entry/exit outcomes come unchanged from the existing
fixed-six-second row-level replay.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "artifacts/part3_champion/slot_replay_per_token.parquet"
DEFAULT_OUTPUT = ROOT / "artifacts/part3_champion"
EVENT_SLOT_FACTOR = 10_000_000
EVENT_TX_FACTOR = 100
SELECTORS = (
    ("replica_online_may_threshold", "Online May threshold"),
    ("replica_top4195_budget_matched", "Top 4,195 diagnostic"),
    ("replica_top5077_budget_matched", "Top 5,077 diagnostic"),
)


def selector_mask(frame: pd.DataFrame, selector: str) -> pd.Series:
    if selector == "replica_online_may_threshold":
        return frame["selected_online_threshold"].astype(bool)
    if selector == "replica_top4195_budget_matched":
        return frame["frozen_rank"] <= 4195
    if selector == "replica_top5077_budget_matched":
        return frame["frozen_rank"] <= 5077
    raise ValueError(selector)


def event_order(row: pd.Series, prefix: str) -> int | None:
    slot = row[f"{prefix}_slot"]
    if pd.isna(slot):
        return None
    return (
        int(slot) * EVENT_SLOT_FACTOR
        + int(row[f"{prefix}_tx_index"]) * EVENT_TX_FACTOR
        + int(row[f"{prefix}_event_index"])
    )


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


def simulate(
    frame: pd.DataFrame,
    selector: str,
    initial_capital: float,
    stake: float,
    max_positions: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    selected = frame[selector_mask(frame, selector)].copy()
    selected["_entry_order"] = (
        selected["entry_slot"] * EVENT_SLOT_FACTOR
        + selected["entry_tx_index"] * EVENT_TX_FACTOR
        + selected["entry_event_index"]
    )
    unfilled = selected[selected["entry_price_usd"].isna()].copy()
    fillable = selected[selected["entry_price_usd"].notna()].sort_values(
        ["_entry_order", "probability", "token_address"],
        ascending=[True, False, True],
        kind="mergesort",
    )

    cash = float(initial_capital)
    active: list[tuple[int, int, dict[str, Any]]] = []
    serial = 0
    maximum_open = 0
    peak_equity = float(initial_capital)
    maximum_drawdown = 0.0
    decisions: list[dict[str, Any]] = []
    closed = 0
    filled = 0
    liquidity_unfilled = 0
    seat_rejected = 0
    capital_rejected = 0
    realized_pnl = 0.0

    def observe_equity(terminal: bool = False) -> None:
        nonlocal peak_equity, maximum_drawdown
        # Positions are carried at fixed cost until their frozen replay exit;
        # unresolved terminal inventory is conservatively marked to zero.
        equity = cash if terminal else cash + stake * len(active)
        peak_equity = max(peak_equity, equity)
        maximum_drawdown = max(maximum_drawdown, peak_equity - equity)

    def release_through(order: int) -> None:
        nonlocal cash, closed, realized_pnl
        while active and active[0][0] < order:
            _, _, position = heapq.heappop(active)
            pnl = stake * float(position["net_roi"])
            cash += stake + pnl
            realized_pnl += pnl
            closed += 1
            position["closed"] = True
            position["realized_pnl_sol"] = pnl
            observe_equity()

    def decision_row(row: pd.Series) -> dict[str, Any]:
        boundary = None if pd.isna(row["boundary_order"]) else int(row["boundary_order"])
        return {
            "selector": selector,
            "token_address": row["token_address"],
            "frozen_rank": int(row["frozen_rank"]),
            "boundary_order": boundary,
            "entry_slot": finite(row["entry_slot"]),
            "exit_slot": finite(row["exit_slot"]),
            "net_roi": finite(row["net_roi"]),
            "status": None,
            "rejection_reason": None,
            "closed": False,
            "realized_pnl_sol": None,
        }

    # Requested-slot liquidity is an observed property of the frozen replay,
    # independent of book state, so classify it before capacity scheduling.
    for _, row in unfilled.iterrows():
        decision = decision_row(row)
        decision["status"] = "liquidity_unfilled"
        liquidity_unfilled += 1
        decisions.append(decision)

    for _, row in fillable.iterrows():
        decision = decision_row(row)
        entry_at = int(row["_entry_order"])
        release_through(entry_at)
        if len(active) >= max_positions:
            decision["status"] = "capacity_rejected"
            decision["rejection_reason"] = "max_positions"
            seat_rejected += 1
        elif cash + 1e-12 < stake:
            decision["status"] = "capacity_rejected"
            decision["rejection_reason"] = "insufficient_cash"
            capital_rejected += 1
        else:
            decision["status"] = "filled"
            filled += 1
            cash -= stake
            exit_at = event_order(row, "exit")
            serial += 1
            # No frozen replay exit means the seat remains occupied and the
            # inventory is marked to zero at the June terminal boundary.
            heapq.heappush(
                active,
                (exit_at if exit_at is not None else 2**63 - 1, serial, decision),
            )
            maximum_open = max(maximum_open, len(active))
            observe_equity()
        decisions.append(decision)

    # Realize all resolved exits; unresolved positions remain for terminal
    # zero-marking and therefore contribute a full-stake loss.
    release_through(2**63 - 1)
    terminal_open = len(active)
    terminal_open_loss = terminal_open * stake
    observe_equity(terminal=True)
    net_pnl = cash - initial_capital
    capacity_rejected = seat_rejected + capital_rejected
    attempted = len(selected)
    if attempted != filled + liquidity_unfilled + capacity_rejected:
        raise AssertionError("capital stress status accounting mismatch")
    if filled != closed + terminal_open:
        raise AssertionError("capital stress fill/close accounting mismatch")
    if not np.isclose(net_pnl, realized_pnl - terminal_open_loss, atol=1e-12):
        raise AssertionError("capital stress terminal cash accounting mismatch")

    filled_decisions = [row for row in decisions if row["status"] == "filled"]
    resolved_filled_rois = np.asarray(
        [float(row["net_roi"]) for row in filled_decisions if row["net_roi"] is not None],
        dtype=float,
    )
    filled_pnl = np.asarray(
        [
            float(row["realized_pnl_sol"])
            if row["realized_pnl_sol"] is not None
            else -stake
            for row in filled_decisions
        ],
        dtype=float,
    )
    if len(resolved_filled_rois) != closed or len(filled_pnl) != filled:
        raise AssertionError("capital stress filled-tail accounting mismatch")
    ranked_pnl = np.sort(filled_pnl)[::-1]
    top1_pnl = float(ranked_pnl[:1].sum())
    top5_pnl = float(ranked_pnl[:5].sum())

    summary = {
        "selector": selector,
        "delay_slots": 1,
        "fill_policy": "strict_requested_slot",
        "initial_capital_sol": initial_capital,
        "stake_per_fill_sol": stake,
        "maximum_positions": max_positions,
        "maximum_exposure_sol": stake * max_positions,
        "attempted": attempted,
        "filled": filled,
        "liquidity_unfilled": liquidity_unfilled,
        "capacity_rejected": capacity_rejected,
        "seat_rejected": seat_rejected,
        "capital_rejected": capital_rejected,
        "closed": closed,
        "terminal_open_zero_marked": terminal_open,
        "maximum_concurrent_positions": maximum_open,
        "filled_median_net_roi": float(np.median(resolved_filled_rois)),
        "filled_hit_rate": float(np.sum(resolved_filled_rois > 0) / filled),
        "top1_pnl_sol": top1_pnl,
        "top5_pnl_sol": top5_pnl,
        "remaining_after_top5_pnl_sol": float(net_pnl - top5_pnl),
        "terminal_cash_sol": cash,
        "net_pnl_sol": net_pnl,
        "roi": net_pnl / initial_capital,
        "maximum_drawdown_sol": maximum_drawdown,
        "maximum_drawdown_fraction_of_initial": maximum_drawdown / initial_capital,
    }
    return summary, pd.DataFrame(decisions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--initial-capital-sol", type=float, default=7.0)
    parser.add_argument("--stake-sol", type=float, default=2.0)
    parser.add_argument("--max-positions", type=int, default=3)
    parser.add_argument("--delay-slots", type=int, default=1)
    args = parser.parse_args()
    if args.initial_capital_sol <= 0 or args.stake_sol <= 0 or args.max_positions <= 0:
        raise ValueError("capital, stake, and position limit must be positive")
    if args.delay_slots != 1:
        raise ValueError("This pre-registered stress is fixed to +1 slot")
    if args.stake_sol * args.max_positions > args.initial_capital_sol:
        raise ValueError("maximum exposure exceeds initial capital")

    replay = pd.read_parquet(args.input)
    replay = replay[
        (replay["fill_policy"] == "strict_requested_slot")
        & (replay["delay_slots"] == args.delay_slots)
    ].copy()
    if replay["token_address"].duplicated().any():
        raise AssertionError("strict +1-slot replay must have one row per token")

    summaries = []
    decisions = []
    for selector, _ in SELECTORS:
        summary, rows = simulate(
            replay,
            selector,
            args.initial_capital_sol,
            args.stake_sol,
            args.max_positions,
        )
        summaries.append(summary)
        decisions.append(rows)

    args.output.mkdir(parents=True, exist_ok=True)
    summary_frame = pd.DataFrame(summaries)
    decision_frame = pd.concat(decisions, ignore_index=True)
    summary_frame.to_csv(args.output / "capital_seat_stress.csv", index=False)
    decision_frame.to_parquet(
        args.output / "capital_seat_stress_per_token.parquet", index=False
    )
    payload = {
        "scope": {
            "purpose": "post-freeze capital/seat execution stress; not used for selection",
            "source": args.input.name,
            "entry": "strict requested +1 slot",
            "exit": "unchanged first observed sell at least six seconds after entry",
            "scheduling_order": "actual entry slot/transaction/event ascending; exact ties use pointwise deployment-time probability descending, then token address ascending",
            "costs": "unchanged pre-June-frozen proportional buy/sell costs already embedded in source net_roi",
            "status_order": "classify requested-slot liquidity first; for fillable rows release prior exits at the actual entry event, then enforce seat and cash capacity",
            "valuation": "fixed 2-SOL normalized stake times frozen USD-price net ROI; open terminal inventory marked to zero",
            "filled_distribution": "median uses resolved fills; hit rate is positive resolved fills divided by all fills, so terminal-unresolved fills are non-wins",
        },
        "scenarios": [
            {str(key): finite(value) for key, value in row.items()}
            for row in summaries
        ],
    }
    (args.output / "capital_seat_stress.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    names = dict(SELECTORS)
    lines = [
        "# Fixed-capital and seat stress",
        "",
        "Frozen diagnostic: 7 SOL initial book, fixed 2 SOL stake, at most three open positions (6 SOL exposure), strict +1-slot entries, and the unchanged fixed-six-second exit rule. This scenario did not participate in model or policy selection.",
        "",
        "| Selector | Attempted | Filled | Liquidity unfilled | Capacity rejected | Closed | Median fill ROI | Hit rate | Net P&L | Top 1 / Top 5 P&L | Remainder after top 5 | Max drawdown |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {names[row['selector']]} | {row['attempted']:,} | {row['filled']:,} | "
            f"{row['liquidity_unfilled']:,} | {row['capacity_rejected']:,} | "
            f"{row['closed']:,} | {100 * row['filled_median_net_roi']:+.2f}% | "
            f"{100 * row['filled_hit_rate']:.2f}% | {row['net_pnl_sol']:+.4f} SOL | "
            f"{row['top1_pnl_sol']:+.4f} / {row['top5_pnl_sol']:+.4f} SOL | "
            f"{row['remaining_after_top5_pnl_sol']:+.4f} SOL | "
            f"{row['maximum_drawdown_sol']:.4f} SOL |"
        )
    lines += [
        "",
        "Requested-slot liquidity is classified before book capacity. Fillable rows are scheduled at their actual entry event; prior exits are released before the three-seat/cash check, with deployment-time probability used only for exact event ties. Resolved inventory is carried at fixed cost until exit; unresolved terminal inventory is conservatively marked to zero.",
        "",
        "The aggregate P&L is heavy-tailed: the top-one/top-five columns isolate the few largest winners, while the median fill and remainder show that a typical fill is negative and the headline gain is not broadly distributed.",
        "",
    ]
    (args.output / "capital_seat_stress.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(args.output / "capital_seat_stress.json")


if __name__ == "__main__":
    main()
