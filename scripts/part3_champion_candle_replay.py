"""Whole-second Part 3 replay for a frozen champion ranking.

The primary selector is the May-fitted online threshold applied independently
at each June decision.  Full-month top 4,195 and top 5,077 sets are retained as
budget-matched ranking diagnostics, not deployable strategies.  Membership is
fixed before June candles are opened.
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
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solana_champion_candle_mpl")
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
    observed_bot_baseline,
    pre_june_fee_and_hold_contract,
    replay_one,
)
from part3_replica_backtest import (
    max_drawdown_from_pnl,
    pre_june_stake_contract,
    unavailable_result,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = (
    ROOT / "artifacts/models/selection_model/june_predictions.parquet"
)
DEFAULT_CANDLES = ROOT / "data/supplements/mcap_candles.parquet"
DEFAULT_OUT = ROOT / "artifacts/part3_champion"
FIXED_POLICY = Policy("fixed_6s_prejune_median", "fixed", hold_seconds=6)

SELECTORS = (
    ("target_bot_reference", "Target bot selected set", "target"),
    (
        "replica_online_may_threshold",
        "Replica online selection (fixed May threshold)",
        "online",
    ),
    (
        "replica_top4195_budget_matched",
        "Replica top 4,195 (full-month diagnostic)",
        4_195,
    ),
    (
        "replica_top5077_budget_matched",
        "Replica top 5,077 (full-month diagnostic)",
        5_077,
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


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): json_number(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def load_membership(
    con: duckdb.DuckDBPyConnection, predictions: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    pred = qpath(predictions)
    selected = con.execute(
        f"""
        WITH ranked AS (
          SELECT *, row_number() OVER (
            ORDER BY probability DESC, token_address ASC
          ) AS frozen_rank
          FROM read_parquet('{pred}')
        )
        SELECT token_address, deployer, t_decision, label, probability,
               frozen_rank, label = 1 AS in_target_bot,
               selected_online_threshold AS in_replica_online_threshold,
               frozen_rank <= 4195 AS in_replica_top4195,
               frozen_rank <= 5077 AS in_replica_top5077
        FROM ranked
        WHERE label = 1 OR selected_online_threshold OR frozen_rank <= 5077
        ORDER BY t_decision, token_address
        """
    ).fetch_df()
    audit = con.execute(
        f"""
        WITH ranked AS (
          SELECT *, row_number() OVER (
            ORDER BY probability DESC, token_address ASC
          ) AS frozen_rank
          FROM read_parquet('{pred}')
        )
        SELECT count(*), sum(label), count(DISTINCT token_address),
               count(*) FILTER (WHERE probability IS NULL OR NOT isfinite(probability)),
               count(*) FILTER (WHERE selected_top4195 != (frozen_rank <= 4195)),
               count(*) FILTER (WHERE selected_top5077 != (frozen_rank <= 5077)),
               min(t_decision), max(t_decision)
        FROM ranked
        """
    ).fetchone()
    protocol = {
        "prediction_rows": int(audit[0]),
        "target_positive_tokens": int(audit[1]),
        "unique_tokens": int(audit[2]),
        "invalid_scores": int(audit[3]),
        "flag_rank_mismatches": {
            "top4195": int(audit[4]),
            "top5077": int(audit[5]),
        },
        "min_t_decision": int(audit[6]),
        "max_t_decision": int(audit[7]),
        "ranking_tie_break": "probability descending, then token address ascending",
    }
    if audit[0] != audit[2] or audit[3] or any(audit[i] for i in (4, 5)):
        raise RuntimeError(f"Frozen prediction contract failed: {protocol}")

    metric_rows: list[dict[str, Any]] = []
    total_positives = int(audit[1])
    for key, title, selector_type in SELECTORS:
        if selector_type == "target":
            frame = selected[selected["in_target_bot"]]
            rule = "label = 1"
        elif selector_type == "online":
            frame = selected[selected["in_replica_online_threshold"]]
            rule = "selected_online_threshold = true (May-fitted threshold)"
        else:
            frame = selected[selected[f"in_replica_top{selector_type}"]]
            rule = f"full-month rank <= {selector_type} (diagnostic)"
        n = len(frame)
        if n == 0:
            raise RuntimeError(f"Frozen selector has no rows: {key}")
        tp = int(frame["label"].sum())
        precision = tp / n
        recall = tp / total_positives
        f1 = 2 * precision * recall / (precision + recall)
        metric_rows.append(
            {
                "selector": key,
                "display_name": title,
                "membership_rule": rule,
                "selected": n,
                "true_positives_overlap": tp,
                "false_positives": n - tp,
                "missed_target_tokens": total_positives - tp,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return selected, pd.DataFrame(metric_rows), protocol


def load_candles(
    con: duckdb.DuckDBPyConnection, predictions: Path, candles_path: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = con.execute(
        f"""
        WITH ranked AS (
          SELECT token_address, t_decision, label, selected_online_threshold,
                 row_number() OVER (
                   ORDER BY probability DESC, token_address ASC
                 ) AS frozen_rank
          FROM read_parquet('{qpath(predictions)}')
        ), selected AS (
          SELECT token_address, t_decision
          FROM ranked
          WHERE label = 1 OR selected_online_threshold OR frozen_rank <= 5077
        )
        SELECT s.token_address, s.t_decision,
               c.resolution, c.deploy_time_s AS candle_deploy_time,
               c.candle_time_s, c.candle_time_s-c.deploy_time_s AS rel_s,
               c.open_mcap, c.high_mcap, c.low_mcap, c.close_mcap,
               c.volume, c.amount
        FROM selected s
        INNER JOIN read_parquet('{qpath(candles_path)}') c USING (token_address)
        ORDER BY s.t_decision, s.token_address, c.candle_time_s
        """
    ).fetch_df()
    per_token = frame.groupby("token_address", sort=False).agg(
        t_decision=("t_decision", "first"),
        candle_deploy_time=("candle_deploy_time", "first"),
        rows=("rel_s", "size"),
        has_rel0=("rel_s", lambda x: bool((x == 0).any())),
    )
    deploy_diff = per_token["candle_deploy_time"] - per_token["t_decision"]
    coverage = {
        "union_tokens_with_any_candle": int(len(per_token)),
        "union_tokens_with_deployment_second_candle": int(per_token["has_rel0"].sum()),
        "joined_candle_rows": int(len(frame)),
        "resolution_values": sorted(str(x) for x in frame["resolution"].dropna().unique()),
        "median_rows_per_covered_token": float(per_token["rows"].median()),
        "minimum_relative_second": int(frame["rel_s"].min()),
        "maximum_relative_second": int(frame["rel_s"].max()),
        "candle_deploy_minus_decision_min_seconds": int(deploy_diff.min()),
        "candle_deploy_minus_decision_max_seconds": int(deploy_diff.max()),
        "sparse_semantics": (
            "One-second OHLC with unchanged seconds omitted; exact target-second open "
            "when present, otherwise last earlier close, never a future candle"
        ),
    }
    if deploy_diff.min() != 0 or deploy_diff.max() != 0:
        raise RuntimeError("Candle deployment time differs from t_decision")
    return frame, coverage


def run_replay(
    selected: pd.DataFrame,
    selection: pd.DataFrame,
    candles: pd.DataFrame,
    fee: dict[str, Any],
    stake: dict[str, Any],
    observed: dict[str, Any],
) -> pd.DataFrame:
    groups = {
        token: group.reset_index(drop=True)
        for token, group in candles.groupby("token_address", sort=False)
    }
    counts = selection.set_index("selector")["selected"].to_dict()
    buy_cost = float(fee["median_buy_cost_rate"])
    sell_cost = float(fee["median_sell_cost_rate"])
    natural_stake = float(stake["median_net_entry_cash_outlay_usd"])
    total_capital = float(observed["total_net_invested_usd"])
    rows: list[dict[str, Any]] = []
    for selector, _, selector_type in SELECTORS:
        if selector_type == "target":
            members = selected[selected["in_target_bot"]]
        elif selector_type == "online":
            members = selected[selected["in_replica_online_threshold"]]
        else:
            members = selected[selected[f"in_replica_top{selector_type}"]]
        matched_stake = total_capital / int(counts[selector])
        for row in members.itertuples(index=False):
            group = groups.get(row.token_address)
            has_candle = group is not None
            has_rel0 = bool((group["rel_s"] == 0).any()) if has_candle else False
            for delay_label, target_s in DELAY_PROXY_SECONDS.items():
                result = (
                    replay_one(group, FIXED_POLICY, target_s)
                    if has_candle
                    else unavailable_result(target_s)
                )
                gross = float(result["gross_roi"]) if pd.notna(result["gross_roi"]) else np.nan
                net = (
                    (1 + gross) * (1 - sell_cost) / (1 + buy_cost) - 1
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
                        "delay_proxy_seconds": int(target_s),
                        "has_any_candle": has_candle,
                        "has_deployment_second_candle": has_rel0,
                        **result,
                        "net_roi": net,
                        "capital_matched_net_stake_usd": matched_stake,
                        "capital_matched_net_pnl_usd": matched_stake * net if np.isfinite(net) else np.nan,
                        "prejune_natural_net_stake_usd": natural_stake,
                        "prejune_natural_net_pnl_usd": natural_stake * net if np.isfinite(net) else np.nan,
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["selector", "delay_slots_label", "t_decision", "token_address"]
    )


def summarise(replay: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (selector, delay), frame in replay.groupby(
        ["selector", "delay_slots_label"], sort=True
    ):
        valid = frame[frame["net_roi"].notna()].copy()
        net = valid["net_roi"].to_numpy(float)
        capital_pnl = valid["capital_matched_net_pnl_usd"].to_numpy(float)
        natural_pnl = valid["prejune_natural_net_pnl_usd"].to_numpy(float)
        tp = valid[valid["target_bot_label"] == 1]
        fp = valid[valid["target_bot_label"] == 0]
        rows.append(
            {
                "selector": selector,
                "delay_slots_label": int(delay),
                "delay_proxy_seconds": int(frame["delay_proxy_seconds"].iloc[0]),
                "selected_tokens": int(len(frame)),
                "tokens_with_any_candle": int(frame["has_any_candle"].sum()),
                "tokens_with_deployment_second_candle": int(frame["has_deployment_second_candle"].sum()),
                "evaluable_tokens": int(len(valid)),
                "unresolved_tokens": int(len(frame) - len(valid)),
                "coverage": float(len(valid) / len(frame)),
                "gross_mean_roi": float(valid["gross_roi"].mean()),
                "gross_median_roi": float(valid["gross_roi"].median()),
                "net_mean_roi": float(np.mean(net)),
                "net_median_roi": float(np.median(net)),
                "net_hit_rate": float(np.mean(net > 0)),
                "capital_matched_net_stake_per_selected_usd": float(frame["capital_matched_net_stake_usd"].iloc[0]),
                "capital_matched_evaluable_invested_usd": float(valid["capital_matched_net_stake_usd"].sum()),
                "capital_matched_unresolved_capital_usd": float(frame.loc[frame["net_roi"].isna(), "capital_matched_net_stake_usd"].sum()),
                "capital_matched_net_pnl_usd": float(np.sum(capital_pnl)),
                "capital_matched_max_drawdown_usd": max_drawdown_from_pnl(capital_pnl),
                "prejune_natural_net_stake_per_selected_usd": float(frame["prejune_natural_net_stake_usd"].iloc[0]),
                "prejune_natural_evaluable_invested_usd": float(valid["prejune_natural_net_stake_usd"].sum()),
                "prejune_natural_net_pnl_usd": float(np.sum(natural_pnl)),
                "prejune_natural_max_drawdown_usd": max_drawdown_from_pnl(natural_pnl),
                "evaluable_true_positive_tokens": int(len(tp)),
                "evaluable_false_positive_tokens": int(len(fp)),
                "true_positive_net_hit_rate": float((tp["net_roi"] > 0).mean()) if len(tp) else None,
                "false_positive_net_hit_rate": float((fp["net_roi"] > 0).mean()) if len(fp) else None,
            }
        )
    return pd.DataFrame(rows).sort_values(["selector", "delay_slots_label"])


def make_figures(selection: pd.DataFrame, metrics: pd.DataFrame, replay: pd.DataFrame, out: Path) -> None:
    if plt is None:
        return
    plt.style.use("seaborn-v0_8-whitegrid")
    replicas = selection[selection["selector"].str.startswith("replica")]
    labels = ["Online\nMay threshold", "Top 4,195\ndiagnostic", "Top 5,077\ndiagnostic"]
    x = np.arange(len(replicas))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.bar(x - width / 2, 100 * replicas["precision"], width, label="Precision")
    ax.bar(x + width / 2, 100 * replicas["recall"], width, label="Recall")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Frozen selector overlap with target bot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "selection_precision_recall.png", dpi=180)
    plt.close(fig)

    display = {key: title.replace(" selected", "") for key, title, _ in SELECTORS}
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for selector, group in metrics.groupby("selector", sort=False):
        ax.plot(group["delay_proxy_seconds"], 100 * group["net_mean_roi"], marker="o", lw=2, label=display[selector])
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Entry delay stress (whole seconds; not literal slots)")
    ax.set_ylabel("Mean fee-adjusted ROI per selected token (%)")
    ax.set_title("Same-policy June candle replay")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "candle_whole_second_stress.png", dpi=180)
    plt.close(fig)

    zero = replay[(replay["delay_proxy_seconds"] == 0) & replay["net_roi"].notna()]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for selector, group in zero.groupby("selector", sort=False):
        ordered = group.sort_values(["t_decision", "token_address"])
        ax.plot(pd.to_datetime(ordered["t_decision"], unit="s", utc=True), ordered["capital_matched_net_pnl_usd"].cumsum(), lw=1.7, label=display[selector])
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("Deployment time (UTC)")
    ax.set_ylabel("Cumulative capital-matched proxy P&L (provider USD)")
    ax.set_title("Zero-delay candle-open proxy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "candle_equity_zero_delay.png", dpi=180)
    plt.close(fig)


def write_report(summary: dict[str, Any], selection: pd.DataFrame, metrics: pd.DataFrame, out: Path) -> None:
    observed = summary["observed_bot_baseline"]
    threshold = summary["prediction_protocol"].get("may_probability_threshold")
    lines = [
        "# Champion Part 3: whole-second candle replay",
        "",
        "Membership is frozen before June candles are opened. Every false positive stays in the denominator, and missing candles remain unresolved rather than receiving an invented return.",
        (
            f"The primary online selector applies the May-fitted probability threshold "
            f"**{threshold:.9f}** independently to each June decision."
            if threshold is not None
            else "The primary online selector applies one May-fitted threshold independently to each June decision."
        ),
        "",
        "## Selection",
        "",
    ]
    for row in selection.itertuples(index=False):
        if row.selector == "target_bot_reference":
            continue
        lines.append(
            f"- **{row.display_name}:** {row.true_positives_overlap:,}/{row.selected:,} target buys; precision {100*row.precision:.2f}%, recall {100*row.recall:.2f}%, F1 {row.f1:.6f}."
        )
    lines += ["", "## Fixed-six-second candle stress", ""]
    for selector, title, _ in SELECTORS:
        group = metrics[metrics["selector"] == selector].sort_values("delay_proxy_seconds")
        values = ", ".join(
            f"{int(row.delay_proxy_seconds)}s {100*row.net_mean_roi:+.2f}% ({row.evaluable_tokens:,}/{row.selected_tokens:,} evaluable)"
            for row in group.itertuples(index=False)
        )
        lines.append(f"- **{title}:** {values}.")
    lines += [
        "",
        "Delay 0 uses the deployment-second candle open and is optimistic; +1/+2 are whole-second stress tests, not literal Solana slots. The literal-slot provider-event replay is reported separately.",
        "",
        "## Observed bot",
        "",
        f"The wallet selected **{observed['selected_tokens']:,}** tokens and closed **{observed['closed_tokens']:,}**. Observed provider-USD net P&L was **${observed['total_net_pnl_usd']:,.2f}**, aggregate ROI **{100*observed['aggregate_net_roi']:.2f}%**, and hit rate **{100*observed['net_hit_rate']:.2f}%**.",
        "",
    ]
    text = "\n".join(lines)
    (out / "candle_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--candles", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET memory_limit='16GB'")
    con.execute("SET TimeZone='UTC'")
    selected, selection, prediction_protocol = load_membership(con, args.predictions)
    model_metrics_path = args.predictions.parent / "metrics.json"
    if model_metrics_path.exists():
        model_metrics = json.loads(model_metrics_path.read_text(encoding="utf-8"))
        prediction_protocol["may_score_threshold"] = float(
            model_metrics["model"]["may_score_threshold"]
        )
        prediction_protocol["may_probability_threshold"] = float(
            model_metrics["model"]["may_probability_threshold"]
        )
    fee = pre_june_fee_and_hold_contract(con)
    if int(round(float(fee["median_hold_seconds"]))) != 6:
        raise RuntimeError("Frozen pre-June hold is no longer six seconds")
    stake = pre_june_stake_contract(con, fee)
    _, observed = observed_bot_baseline(con)
    candles, candle_coverage = load_candles(con, args.predictions, args.candles)
    replay = run_replay(selected, selection, candles, fee, stake, observed)
    metrics = summarise(replay)

    coverage_by_selector = []
    for selector, group in replay[replay["delay_proxy_seconds"] == 0].groupby("selector", sort=True):
        coverage_by_selector.append(
            {
                "selector": selector,
                "selected": int(len(group)),
                "any_candle": int(group["has_any_candle"].sum()),
                "deployment_second_candle": int(group["has_deployment_second_candle"].sum()),
                "zero_delay_evaluable": int(group["net_roi"].notna().sum()),
                "zero_delay_unresolved": int(group["net_roi"].isna().sum()),
            }
        )
    summary = {
        "scope": {
            "period": "2026-06-01T00:00:00Z/2026-07-01T00:00:00Z",
            "purpose": "Frozen selector-vs-target selection and whole-second candle replay",
            "feature_boundary": "Membership is fixed before candles are joined; candles and labels are evaluation-only",
        },
        "prediction_protocol": prediction_protocol,
        "selection_metrics": records(selection),
        "pre_june_frozen_fee_and_hold": fee,
        "pre_june_frozen_stake": stake,
        "candle_coverage": candle_coverage,
        "coverage_by_selector": coverage_by_selector,
        "observed_bot_baseline": observed,
        "policy": {
            "exit": FIXED_POLICY.__dict__,
            "delay_proxy_seconds": DELAY_PROXY_SECONDS,
            "entry_exit": candle_coverage["sparse_semantics"],
            "capital_matching": "Target bot June net invested USD divided equally across every selected token; unresolved capital is disclosed",
        },
        "replay_metrics": records(metrics),
    }
    selection.to_csv(args.output / "selection_metrics.csv", index=False)
    metrics.to_csv(args.output / "candle_replay_metrics.csv", index=False)
    pq.write_table(pa.Table.from_pandas(replay, preserve_index=False), args.output / "candle_replay_per_token.parquet", compression="zstd")
    (args.output / "candle_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    make_figures(selection, metrics, replay, args.output)
    write_report(summary, selection, metrics, args.output)
    print(args.output / "candle_summary.json")


if __name__ == "__main__":
    main()
