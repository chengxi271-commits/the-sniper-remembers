"""Head-to-head June backtest of frozen replica selections and the target bot.

Selection is loaded from the already-frozen Part 2 prediction artifact.  The
post-deployment candle file is joined only after membership is fixed.  Three
sets are evaluated:

* the target bot's observed 4,195-token June set (evaluation reference only),
* the model's top 4,195 scores (budget-matched diagnostic), and
* the model's top 5,077 scores (May positive-count budget, deployable protocol).

All sets use exactly the same six-second exit policy, frozen from pre-June bot
history, the same pre-June provider-USD fee rates, and the same 0/+1/+2 whole-
second candle stress.  The script deliberately does not optimize a threshold,
policy, or delay on June outcomes.  Every selected false positive remains in
the replay.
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
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solana_replica_mpl")
)
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from part3_candle_backtest import (
    DELAY_PROXY_SECONDS,
    Policy,
    max_drawdown_from_pnl,
    observed_bot_baseline,
    pre_june_fee_and_hold_contract,
    replay_one,
)


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "artifacts/models/memory_baseline/june_frozen_predictions.parquet"
CANDLES = ROOT / "data/supplements/mcap_candles.parquet"
WALLET_ACTIVITY = ROOT / "data/wallet/5brv79e_activity.parquet"
OUT = ROOT / "artifacts/part3_replica"

BOT_BUDGET = 4_195
MAY_BUDGET = 5_077
FIXED_POLICY = Policy("fixed_6s_prejune_median", "fixed", hold_seconds=6)
SELECTORS = (
    ("target_bot_reference", "Target bot selected set", "label = 1"),
    (
        "replica_top4195_budget_matched",
        "Replica top 4,195 (budget-matched diagnostic)",
        f"rank <= {BOT_BUDGET}",
    ),
    (
        "replica_top5077_may_budget",
        "Replica top 5,077 (May-derived budget)",
        "selected_top_may_positive_budget = true",
    ),
)


def qpath(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def json_number(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): json_number(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def load_frozen_membership(
    con: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load only tokens in at least one frozen/reference selection set."""

    prediction = qpath(PREDICTIONS)
    ranked = f"""
      SELECT *, row_number() OVER (
        ORDER BY probability DESC, token_address
      ) AS frozen_rank
      FROM read_parquet('{prediction}')
    """
    selected = con.execute(
        f"""
        WITH ranked AS ({ranked})
        SELECT token_address, deployer, t_decision, label, probability,
               frozen_rank, selected_top_may_positive_budget,
               label = 1 AS in_target_bot,
               frozen_rank <= {BOT_BUDGET} AS in_replica_top4195,
               selected_top_may_positive_budget AS in_replica_top5077
        FROM ranked
        WHERE label = 1 OR frozen_rank <= {BOT_BUDGET}
           OR selected_top_may_positive_budget
        ORDER BY t_decision, token_address
        """
    ).fetch_df()

    definitions = {
        "target_bot_reference": selected[selected["in_target_bot"]].copy(),
        "replica_top4195_budget_matched": selected[
            selected["in_replica_top4195"]
        ].copy(),
        "replica_top5077_may_budget": selected[
            selected["in_replica_top5077"]
        ].copy(),
    }
    metrics: list[dict[str, Any]] = []
    total_positives = int(
        con.execute(
            f"SELECT sum(label) FROM read_parquet('{prediction}')"
        ).fetchone()[0]
    )
    for key, title, rule in SELECTORS:
        frame = definitions[key]
        selected_count = len(frame)
        true_positives = int(frame["label"].sum())
        precision = true_positives / selected_count
        recall = true_positives / total_positives
        f1 = 2 * precision * recall / (precision + recall)
        metrics.append(
            {
                "selector": key,
                "display_name": title,
                "membership_rule": rule,
                "selected": selected_count,
                "true_positives_overlap": true_positives,
                "false_positives": selected_count - true_positives,
                "missed_target_tokens": total_positives - true_positives,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    metric_frame = pd.DataFrame(metrics)

    audit = con.execute(
        f"""
        WITH ranked AS ({ranked})
        SELECT count(*) AS rows, sum(label) AS positives,
               count(distinct token_address) AS unique_tokens,
               count(*) FILTER (
                 WHERE selected_top_may_positive_budget
                   != (frozen_rank <= {MAY_BUDGET})
               ) AS may_membership_rank_mismatches,
               count(*) FILTER (
                 WHERE probability IS NULL OR NOT isfinite(probability)
               ) AS invalid_scores,
               min(t_decision) AS min_time, max(t_decision) AS max_time
        FROM ranked
        """
    ).fetchone()
    protocol = {
        "prediction_rows": int(audit[0]),
        "target_bot_positive_tokens": int(audit[1]),
        "unique_tokens": int(audit[2]),
        "may_membership_rank_mismatches": int(audit[3]),
        "invalid_scores": int(audit[4]),
        "min_t_decision": int(audit[5]),
        "max_t_decision": int(audit[6]),
        "ranking_tie_break": "probability descending, then token address ascending",
        "top4195_contract": (
            "Budget-matched evaluation diagnostic. K equals the target bot's June "
            "selection count; no June outcome changes the score order or policy."
        ),
        "top5077_contract": (
            "Primary deployable operating point. K is the observed May positive "
            "count and membership was written by the frozen Part 2 pipeline."
        ),
    }
    if audit[0] != audit[2] or audit[3] or audit[4]:
        raise RuntimeError(f"frozen prediction membership audit failed: {protocol}")
    return selected, metric_frame, protocol


def load_selected_candles(
    con: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read candles only for the union of target and frozen replica selections."""

    query = f"""
    WITH ranked AS (
      SELECT *, row_number() OVER (
        ORDER BY probability DESC, token_address
      ) AS frozen_rank
      FROM read_parquet('{qpath(PREDICTIONS)}')
    ), selected AS (
      SELECT token_address, t_decision
      FROM ranked
      WHERE label = 1 OR frozen_rank <= {MAY_BUDGET}
    )
    SELECT s.token_address, s.t_decision,
           c.resolution, c.deploy_time_s AS candle_deploy_time,
           c.candle_time_s, c.candle_time_s-c.deploy_time_s AS rel_s,
           c.open_mcap, c.high_mcap, c.low_mcap, c.close_mcap,
           c.volume, c.amount
    FROM selected s
    INNER JOIN read_parquet('{qpath(CANDLES)}') c USING (token_address)
    ORDER BY s.t_decision, s.token_address, c.candle_time_s
    """
    candles = con.execute(query).fetch_df()
    per_token = candles.groupby("token_address", sort=False).agg(
        t_decision=("t_decision", "first"),
        candle_deploy_time=("candle_deploy_time", "first"),
        rows=("rel_s", "size"),
        min_rel_s=("rel_s", "min"),
        max_rel_s=("rel_s", "max"),
        has_rel0=("rel_s", lambda x: bool((x == 0).any())),
    )
    deploy_diff = per_token["candle_deploy_time"] - per_token["t_decision"]
    coverage = {
        "union_tokens_with_any_candle": int(len(per_token)),
        "union_tokens_with_deployment_second_candle": int(per_token["has_rel0"].sum()),
        "joined_candle_rows": int(len(candles)),
        "resolution_values": sorted(
            str(value) for value in candles["resolution"].dropna().unique()
        ),
        "median_rows_per_covered_token": float(per_token["rows"].median()),
        "minimum_relative_second": int(candles["rel_s"].min()),
        "maximum_relative_second": int(candles["rel_s"].max()),
        "candle_deploy_minus_index_decision_min_seconds": int(deploy_diff.min()),
        "candle_deploy_minus_index_decision_max_seconds": int(deploy_diff.max()),
        "sparse_semantics": (
            "One-second OHLC with unchanged seconds omitted. Exact target-second "
            "open is used when present; otherwise only the last earlier close is "
            "carried forward. A future candle is never used."
        ),
    }
    if coverage["candle_deploy_minus_index_decision_min_seconds"] != 0 or coverage[
        "candle_deploy_minus_index_decision_max_seconds"
    ] != 0:
        raise RuntimeError("candle deployment time differs from frozen t_decision")
    return candles, coverage


def pre_june_stake_contract(
    con: duckdb.DuckDBPyConnection, fee_contract: dict[str, Any]
) -> dict[str, Any]:
    """Freeze a natural dollar stake from per-token pre-June bot buys."""

    result = con.execute(
        f"""
        WITH tokens AS (
          SELECT token_address,
                 sum(try_cast(cost_usd AS DOUBLE)) FILTER (WHERE event_type='buy')
                   AS gross_buy_notional_usd
          FROM read_parquet('{qpath(WALLET_ACTIVITY)}')
          WHERE timestamp < 1780272000 AND event_type IN ('buy','sell')
          GROUP BY token_address
        )
        SELECT count(*) FILTER (WHERE gross_buy_notional_usd > 0),
               median(gross_buy_notional_usd) FILTER (
                 WHERE gross_buy_notional_usd > 0
               )
        FROM tokens
        """
    ).fetchone()
    gross = float(result[1])
    buy_cost = float(fee_contract["median_buy_cost_rate"])
    return {
        "period_end_utc": "2026-06-01T00:00:00Z",
        "tokens_with_positive_buy_notional": int(result[0]),
        "median_gross_buy_notional_usd": gross,
        "median_net_entry_cash_outlay_usd": gross * (1.0 + buy_cost),
        "use": (
            "Natural-dollar P&L scaling only. Selection, exit policy and score "
            "ranking do not use this value."
        ),
    }


def unavailable_result(target: int) -> dict[str, Any]:
    return {
        "entry_mcap": np.nan,
        "exit_mcap": np.nan,
        "entry_rel_s": target,
        "exit_rel_s": np.nan,
        "gross_roi": np.nan,
        "exit_reason": "no_candle_for_selected_token",
        "barrier_ambiguous": False,
    }


def run_replay(
    selected_union: pd.DataFrame,
    selection_metrics: pd.DataFrame,
    candles: pd.DataFrame,
    fee_contract: dict[str, Any],
    stake_contract: dict[str, Any],
    observed_summary: dict[str, Any],
) -> pd.DataFrame:
    groups = {
        token: group.reset_index(drop=True)
        for token, group in candles.groupby("token_address", sort=False)
    }
    definitions = {
        "target_bot_reference": selected_union[selected_union["in_target_bot"]],
        "replica_top4195_budget_matched": selected_union[
            selected_union["in_replica_top4195"]
        ],
        "replica_top5077_may_budget": selected_union[
            selected_union["in_replica_top5077"]
        ],
    }
    selected_counts = selection_metrics.set_index("selector")["selected"].to_dict()
    buy_cost = float(fee_contract["median_buy_cost_rate"])
    sell_cost = float(fee_contract["median_sell_cost_rate"])
    natural_net_stake = float(stake_contract["median_net_entry_cash_outlay_usd"])
    common_total_capital = float(observed_summary["total_net_invested_usd"])

    rows: list[dict[str, Any]] = []
    for selector, members in definitions.items():
        matched_net_stake = common_total_capital / int(selected_counts[selector])
        for row in members.itertuples(index=False):
            group = groups.get(row.token_address)
            has_candle = group is not None
            has_rel0 = bool((group["rel_s"] == 0).any()) if has_candle else False
            for delay_label, target in DELAY_PROXY_SECONDS.items():
                result = (
                    replay_one(group, FIXED_POLICY, target)
                    if has_candle
                    else unavailable_result(target)
                )
                gross = (
                    float(result["gross_roi"])
                    if pd.notna(result["gross_roi"])
                    else np.nan
                )
                net = (
                    (1.0 + gross) * (1.0 - sell_cost) / (1.0 + buy_cost) - 1.0
                    if np.isfinite(gross)
                    else np.nan
                )
                rows.append(
                    {
                        "selector": selector,
                        "token_address": row.token_address,
                        "deployer": row.deployer,
                        "t_decision": int(row.t_decision),
                        "target_bot_label": int(row.label),
                        "frozen_probability": float(row.probability),
                        "frozen_rank": int(row.frozen_rank),
                        "delay_slots_label": int(delay_label),
                        "delay_proxy_seconds": int(target),
                        "has_any_candle": has_candle,
                        "has_deployment_second_candle": has_rel0,
                        **result,
                        "net_roi": net,
                        "capital_matched_net_stake_usd": matched_net_stake,
                        "capital_matched_net_pnl_usd": (
                            matched_net_stake * net if np.isfinite(net) else np.nan
                        ),
                        "prejune_natural_net_stake_usd": natural_net_stake,
                        "prejune_natural_net_pnl_usd": (
                            natural_net_stake * net if np.isfinite(net) else np.nan
                        ),
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["selector", "delay_slots_label", "t_decision", "token_address"]
    )


def replay_metrics(replay: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for (selector, delay), frame in replay.groupby(
        ["selector", "delay_slots_label"], sort=True
    ):
        valid = frame[frame["net_roi"].notna()].copy()
        net = valid["net_roi"].to_numpy(float)
        capital_pnl = valid["capital_matched_net_pnl_usd"].to_numpy(float)
        natural_pnl = valid["prejune_natural_net_pnl_usd"].to_numpy(float)
        tp = valid[valid["target_bot_label"] == 1]
        fp = valid[valid["target_bot_label"] == 0]
        exit_counts = frame["exit_reason"].value_counts().to_dict()
        records.append(
            {
                "selector": selector,
                "delay_slots_label": int(delay),
                "delay_proxy_seconds": int(
                    frame["delay_proxy_seconds"].iloc[0]
                ),
                "selected_tokens": int(len(frame)),
                "tokens_with_any_candle": int(frame["has_any_candle"].sum()),
                "tokens_with_deployment_second_candle": int(
                    frame["has_deployment_second_candle"].sum()
                ),
                "evaluable_tokens": int(len(valid)),
                "unresolved_tokens": int(len(frame) - len(valid)),
                "coverage": float(len(valid) / len(frame)),
                "gross_mean_roi": float(valid["gross_roi"].mean()),
                "gross_median_roi": float(valid["gross_roi"].median()),
                "net_mean_roi": float(np.mean(net)),
                "net_median_roi": float(np.median(net)),
                "net_hit_rate": float(np.mean(net > 0)),
                "capital_matched_net_stake_per_selected_usd": float(
                    frame["capital_matched_net_stake_usd"].iloc[0]
                ),
                "capital_matched_evaluable_invested_usd": float(
                    valid["capital_matched_net_stake_usd"].sum()
                ),
                "capital_matched_unresolved_capital_usd": float(
                    frame.loc[
                        frame["net_roi"].isna(), "capital_matched_net_stake_usd"
                    ].sum()
                ),
                "capital_matched_net_pnl_usd": float(np.sum(capital_pnl)),
                "capital_matched_max_drawdown_usd": max_drawdown_from_pnl(
                    capital_pnl
                ),
                "prejune_natural_net_stake_per_selected_usd": float(
                    frame["prejune_natural_net_stake_usd"].iloc[0]
                ),
                "prejune_natural_evaluable_invested_usd": float(
                    valid["prejune_natural_net_stake_usd"].sum()
                ),
                "prejune_natural_net_pnl_usd": float(np.sum(natural_pnl)),
                "prejune_natural_max_drawdown_usd": max_drawdown_from_pnl(
                    natural_pnl
                ),
                "evaluable_true_positive_tokens": int(len(tp)),
                "evaluable_false_positive_tokens": int(len(fp)),
                "true_positive_capital_matched_pnl_usd": float(
                    tp["capital_matched_net_pnl_usd"].sum()
                ),
                "false_positive_capital_matched_pnl_usd": float(
                    fp["capital_matched_net_pnl_usd"].sum()
                ),
                "true_positive_net_hit_rate": (
                    float((tp["net_roi"] > 0).mean()) if len(tp) else None
                ),
                "false_positive_net_hit_rate": (
                    float((fp["net_roi"] > 0).mean()) if len(fp) else None
                ),
                "exit_reason_counts": json.dumps(exit_counts, sort_keys=True),
            }
        )
    return pd.DataFrame(records).sort_values(
        ["selector", "delay_slots_label"]
    )


def make_head_to_head(
    proxy: pd.DataFrame, observed: dict[str, Any]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = [
        {
            "series": "target_bot_observed_provider_usd",
            "measurement": "observed_wallet_cash_flow",
            "delay_proxy_seconds": np.nan,
            "selected_tokens": observed["selected_tokens"],
            "evaluable_tokens": observed["closed_tokens"],
            "net_pnl_usd": observed["total_net_pnl_usd"],
            "aggregate_or_mean_net_roi": observed["aggregate_net_roi"],
            "net_hit_rate": observed["net_hit_rate"],
            "max_drawdown_usd": observed["max_drawdown_realized_pnl_usd"],
        }
    ]
    for row in proxy.itertuples(index=False):
        rows.append(
            {
                "series": row.selector,
                "measurement": "same_candle_fixed6_capital_matched_proxy",
                "delay_proxy_seconds": row.delay_proxy_seconds,
                "selected_tokens": row.selected_tokens,
                "evaluable_tokens": row.evaluable_tokens,
                "net_pnl_usd": row.capital_matched_net_pnl_usd,
                "aggregate_or_mean_net_roi": row.net_mean_roi,
                "net_hit_rate": row.net_hit_rate,
                "max_drawdown_usd": row.capital_matched_max_drawdown_usd,
            }
        )
    return pd.DataFrame(rows)


def make_figures(
    selection: pd.DataFrame,
    metrics: pd.DataFrame,
    replay: pd.DataFrame,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    replica_selection = selection[selection["selector"].str.startswith("replica")]
    labels = ["Top 4,195\nbudget match", "Top 5,077\nMay budget"]
    x = np.arange(len(replica_selection))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.bar(x - width / 2, 100 * replica_selection["precision"], width, label="Precision")
    ax.bar(x + width / 2, 100 * replica_selection["recall"], width, label="Recall")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Frozen June selection overlap with target bot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "selection_precision_recall.png", dpi=180)
    plt.close(fig)

    display = {
        "target_bot_reference": "Target set",
        "replica_top4195_budget_matched": "Replica 4,195",
        "replica_top5077_may_budget": "Replica 5,077",
    }
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for selector, group in metrics.groupby("selector", sort=False):
        ax.plot(
            group["delay_proxy_seconds"],
            100 * group["net_mean_roi"],
            marker="o",
            linewidth=2,
            label=display[selector],
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Entry delay stress (whole seconds; not literal slots)")
    ax.set_ylabel("Mean fee-adjusted ROI per selected token (%)")
    ax.set_title("Same-policy June candle replay includes every false positive")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "head_to_head_delay.png", dpi=180)
    plt.close(fig)

    zero = replay[(replay["delay_proxy_seconds"] == 0) & replay["net_roi"].notna()]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for selector, group in zero.groupby("selector", sort=False):
        ordered = group.sort_values(["t_decision", "token_address"])
        ax.plot(
            pd.to_datetime(ordered["t_decision"], unit="s", utc=True),
            ordered["capital_matched_net_pnl_usd"].cumsum(),
            linewidth=1.8,
            label=display[selector],
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Deployment time (UTC)")
    ax.set_ylabel("Cumulative capital-matched proxy P&L (provider USD)")
    ax.set_title("Zero-delay candle-open proxy is optimistic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "capital_matched_equity_zero_delay.png", dpi=180)
    plt.close(fig)


def write_readme(summary: dict[str, Any], selection: pd.DataFrame) -> None:
    observed = summary["observed_bot_baseline"]
    replay_summary = pd.DataFrame(summary["replay_metrics"])
    lines = [
        "# Part 3 frozen-replica head-to-head",
        "",
        "This evaluation fixes selection before reading candles. It includes every",
        "selected false positive and uses one pre-June-frozen six-second exit policy.",
        "",
        "## Frozen selection",
        "",
    ]
    for row in selection.itertuples(index=False):
        if row.selector == "target_bot_reference":
            continue
        lines.append(
            f"- **{row.display_name}:** {row.true_positives_overlap:,} overlap; "
            f"precision {100*row.precision:.2f}%, recall {100*row.recall:.2f}%, "
            f"F1 {row.f1:.3f}."
        )
    lines += [
        "",
        "Top 4,195 is a like-for-like budget diagnostic; its K comes from the target",
        "bot's June count. Top 5,077 is the primary deployable point because K was",
        "fixed from May before June evaluation. Neither rank order nor membership uses",
        "a June candle, trade outcome, or tuned June threshold.",
        "",
        "## Head-to-head contract",
        "",
        "- Entry/exit use the same sparse 1-second OHLC as-of semantics as Part 3.",
        "- Delay labels 0/+1/+2 are evaluated as whole seconds, not literal Solana slots.",
        "- The 0-second candle open is an optimistic earliest-price proxy.",
        "- Holding time (6s), buy cost rate, sell cost rate, and natural dollar stake",
        "  are estimated only from pre-June wallet activity.",
        "- Same-candle capital-matched P&L gives each selector the target bot's observed",
        "  June invested-capital total, split equally across its selections. This is an",
        "  evaluation normalization, not a claim about live fills or concurrency.",
        "- Missing entry/exit candles remain unresolved; they are not silently assigned",
        "  zero return and their unallocated capital is reported.",
        "",
        "## Same-candle fixed-6s result",
        "",
        "Capital-matched mean net ROI by whole-second entry stress:",
        "",
    ]
    display = {
        "target_bot_reference": "Target selected set",
        "replica_top4195_budget_matched": "Replica top 4,195",
        "replica_top5077_may_budget": "Replica top 5,077",
    }
    for selector in display:
        group = replay_summary[replay_summary["selector"] == selector].sort_values(
            "delay_proxy_seconds"
        )
        values = ", ".join(
            f"{int(row.delay_proxy_seconds)}s: {100*row.net_mean_roi:+.2f}%"
            for row in group.itertuples(index=False)
        )
        lines.append(f"- **{display[selector]}:** {values}.")
    lines += [
        "",
        "The zero-second candle open is an optimistic boundary: false positives also",
        "show very high zero-delay returns. At +1s every set is net negative, including",
        "the true target set. Selection overlap and economic proxy results are therefore",
        "reported as separate axes.",
        "",
        "## Observed target baseline",
        "",
        f"- Closed tokens: **{observed['closed_tokens']:,} / {observed['selected_tokens']:,}**.",
        f"- Observed provider-USD net P&L: **${observed['total_net_pnl_usd']:,.2f}**.",
        f"- Aggregate ROI: **{100*observed['aggregate_net_roi']:.2f}%**; hit rate: "
        f"**{100*observed['net_hit_rate']:.2f}%**.",
        "",
        "The observed-wallet row and candle proxy rows answer different questions. Use",
        "the target-set candle proxy for apples-to-apples selection comparison, and the",
        "observed row only as the realized execution baseline.",
        "",
        "See `selection_metrics.csv`, `replay_metrics.csv`, `head_to_head.csv`,",
        "`replay_per_token.parquet`, and `summary.json`.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET memory_limit='16GB'")
    con.execute("SET TimeZone='UTC'")

    selected, selection, prediction_protocol = load_frozen_membership(con)
    fee_contract = pre_june_fee_and_hold_contract(con)
    if int(round(float(fee_contract["median_hold_seconds"]))) != 6:
        raise RuntimeError("pre-June median hold changed; frozen policy is no longer 6s")
    stake_contract = pre_june_stake_contract(con, fee_contract)
    observed, observed_summary = observed_bot_baseline(con)
    candles, candle_coverage = load_selected_candles(con)
    replay = run_replay(
        selected,
        selection,
        candles,
        fee_contract,
        stake_contract,
        observed_summary,
    )
    metrics = replay_metrics(replay)
    head_to_head = make_head_to_head(metrics, observed_summary)

    selected_counts = selection.set_index("selector")["selected"].to_dict()
    coverage_by_selector = []
    for selector, group in replay[replay["delay_proxy_seconds"] == 0].groupby(
        "selector", sort=True
    ):
        coverage_by_selector.append(
            {
                "selector": selector,
                "selected": int(selected_counts[selector]),
                "any_candle": int(group["has_any_candle"].sum()),
                "deployment_second_candle": int(
                    group["has_deployment_second_candle"].sum()
                ),
                "zero_delay_evaluable": int(group["net_roi"].notna().sum()),
                "zero_delay_unresolved": int(group["net_roi"].isna().sum()),
            }
        )

    summary = {
        "scope": {
            "period": "2026-06-01T00:00:00Z/2026-07-01T00:00:00Z",
            "purpose": "Full-population frozen replica-vs-target selection and outcome replay",
            "feature_outcome_boundary": (
                "Selection membership is read from the frozen prediction parquet before "
                "candles are joined. Candles and target labels are evaluation-only."
            ),
        },
        "prediction_protocol": prediction_protocol,
        "selection_metrics": clean_records(selection),
        "pre_june_frozen_fee_and_hold": fee_contract,
        "pre_june_frozen_stake": stake_contract,
        "candle_coverage": candle_coverage,
        "coverage_by_selector": coverage_by_selector,
        "observed_bot_baseline": observed_summary,
        "proxy_contract": {
            "policy": FIXED_POLICY.__dict__,
            "delay_proxy_seconds": DELAY_PROXY_SECONDS,
            "entry_exit": candle_coverage["sparse_semantics"],
            "costs": (
                "Pre-June median provider-USD (gas_usd+dex_usd)/cost_usd rates "
                "applied at entry and exit."
            ),
            "capital_matching": (
                "For each selector, split the target bot's observed June total net "
                "invested USD equally over all selected tokens. Unresolved tokens retain "
                "reported capital but no invented outcome."
            ),
            "natural_stake": (
                "Also report P&L at the pre-June median gross token-buy notional, "
                "converted to a fee-inclusive entry stake."
            ),
        },
        "replay_metrics": clean_records(metrics.drop(columns=["exit_reason_counts"])),
        "limitations": [
            "The zero-delay candle open is optimistic and has no intra-second ordering.",
            "+1/+2 labels are whole-second stress tests, not literal Solana slot fills.",
            "Sparse carry-forward is a valuation rule and does not prove executable liquidity.",
            "Market-cap ratios omit bonding-curve size impact, slippage and failed fills.",
            "Equal-stake capital matching omits concurrency constraints and position-size effects.",
            (
                f"{len(selected) - candle_coverage['union_tokens_with_any_candle']} "
                "union-selected tokens have no candle; unresolved selections are "
                "reported, not imputed."
            ),
            "The target-set candle replay is an evaluation oracle comparator, not a deployable strategy.",
        ],
    }

    selection.to_csv(OUT / "selection_metrics.csv", index=False)
    metrics.to_csv(OUT / "replay_metrics.csv", index=False)
    head_to_head.to_csv(OUT / "head_to_head.csv", index=False)
    pq.write_table(
        pa.Table.from_pandas(replay, preserve_index=False),
        OUT / "replay_per_token.parquet",
        compression="zstd",
    )
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    make_figures(selection, metrics, replay)
    write_readme(summary, selection)
    print(OUT / "summary.json")


if __name__ == "__main__":
    main()
