"""May-selected, June-frozen baseline for target/deployer memory.

Protocol
--------
* March 12--April 30: candidate training (all positives + deterministic 5% negatives).
* May: complete-population validation and candidate/operating-point selection.
* June: loaded only after the May winner is frozen; it is not used for tuning.
* The frozen candidate is refit on March--May, then ranked on complete June.

The primary operating point is top-K, where K is the number of May positives.
That budget is observable at the June refit boundary and is robust to probability
recalibration after refitting.  A May-F1 threshold transfer is also reported for
the non-refit model, but never used to choose a June threshold.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TRAIN_START = 1_773_305_601  # 2026-03-12 08:53:21 UTC
MAY_START = 1_777_593_600  # 2026-05-01 00:00:00 UTC
JUNE_START = 1_780_272_000  # 2026-06-01 00:00:00 UTC
TEST_END = 1_782_864_000  # 2026-07-01 00:00:00 UTC

BASE_FEATURES = [
    "deployments_in_tx",
    "deployer_prior_launches",
    "deployer_launches_1h",
    "deployer_launches_24h",
    "deployer_launches_7d",
    "seconds_since_deployer_launch",
    "market_launches_1m",
    "market_launches_5m",
    "market_launches_1h",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]
MEMORY_FEATURES = [
    "target_prior_buys",
    "target_buys_1h",
    "target_buys_24h",
    "target_buys_7d",
    "target_buys_30d",
    "target_prior_entry_sol_mean",
    "target_prior_entry_usd_mean",
    "target_prior_same_slot_rate",
    "seconds_since_target_buy",
    "target_previously_selected_deployer",
]
OUTCOME_FEATURES = [
    "target_prior_closed_trades",
    "target_prior_pnl_usd_mean",
    "target_prior_roi_mean",
    "target_prior_win_rate",
    "target_prior_pnl_usd_sum",
    "seconds_since_target_close",
]
ENGINEERED_FEATURES = [
    "target_selection_share",
    "target_recent_affinity",
    "target_recency_per_buy",
    "target_same_slot_evidence",
    "target_closed_share",
    "target_profitable_evidence",
]
ALL_FEATURES = BASE_FEATURES + MEMORY_FEATURES + OUTCOME_FEATURES + ENGINEERED_FEATURES
RAW_FEATURES = BASE_FEATURES + MEMORY_FEATURES + OUTCOME_FEATURES

# Small, predeclared May-only design space.  No candidate is added after June is
# evaluated.  outcome_memory is isolated to show whether past-realized PnL adds
# stable ranking value beyond selection memory.
CANDIDATES = [
    {
        "name": "memory_hgb_stable",
        "feature_set": "selection_memory",
        "features": BASE_FEATURES + MEMORY_FEATURES + ENGINEERED_FEATURES[:4],
        "learning_rate": 0.05,
        "max_iter": 250,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 200,
        "l2_regularization": 5.0,
    },
    {
        "name": "memory_hgb_capacity",
        "feature_set": "selection_memory",
        "features": BASE_FEATURES + MEMORY_FEATURES + ENGINEERED_FEATURES[:4],
        "learning_rate": 0.08,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 50,
        "l2_regularization": 1.0,
    },
    {
        "name": "outcome_hgb_stable",
        "feature_set": "selection_plus_past_closed_outcomes",
        "features": ALL_FEATURES,
        "learning_rate": 0.05,
        "max_iter": 250,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 200,
        "l2_regularization": 5.0,
    },
]


def add_engineered(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    prior_buys = frame["target_prior_buys"].astype(float)
    prior_launches = frame["deployer_prior_launches"].astype(float)
    recency = frame["seconds_since_target_buy"].astype(float)
    closed = frame["target_prior_closed_trades"].astype(float)
    frame["target_selection_share"] = prior_buys / np.maximum(prior_launches, 1.0)
    frame["target_recent_affinity"] = np.log1p(np.maximum(prior_buys, 0.0)) / (
        1.0 + np.log1p(np.maximum(recency, 0.0))
    )
    frame["target_recency_per_buy"] = recency / np.maximum(prior_buys, 1.0)
    frame["target_same_slot_evidence"] = frame[
        "target_prior_same_slot_rate"
    ].astype(float) * np.log1p(np.maximum(prior_buys, 0.0))
    frame["target_closed_share"] = closed / np.maximum(prior_buys, 1.0)
    frame["target_profitable_evidence"] = (
        frame["target_prior_win_rate"].astype(float)
        * np.log1p(np.maximum(closed, 0.0))
    )
    return frame


def load_period(
    con: duckdb.DuckDBPyConnection,
    path: pathlib.Path,
    start: int,
    end: int,
    *,
    sample_negatives: bool,
) -> pd.DataFrame:
    sample = (
        "AND (label = 1 OR abs(hash(token_address)) % 1000 < 50)"
        if sample_negatives
        else ""
    )
    columns = ", ".join(RAW_FEATURES)
    frame = con.execute(
        f"""
        SELECT token_address, deployer, t_decision, label, {columns}
        FROM read_parquet(?)
        WHERE t_decision >= ? AND t_decision < ? {sample}
        ORDER BY t_decision, token_address
        """,
        [str(path.resolve()), start, end],
    ).fetchdf()
    return add_engineered(frame)


def build_hgb(config: dict[str, Any]) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=config["learning_rate"],
                    max_iter=config["max_iter"],
                    max_leaf_nodes=config["max_leaf_nodes"],
                    min_samples_leaf=config["min_samples_leaf"],
                    l2_regularization=config["l2_regularization"],
                    class_weight="balanced",
                    random_state=20260812,
                ),
            ),
        ]
    )


def best_f1_threshold(y: np.ndarray, probability: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-15
    )
    return float(thresholds[int(np.nanargmax(f1))])


def binary_metrics(y: np.ndarray, selected: np.ndarray) -> dict[str, Any]:
    return {
        "selected": int(selected.sum()),
        "true_positives": int(y[selected].sum()),
        "precision": float(precision_score(y, selected, zero_division=0)),
        "recall": float(recall_score(y, selected, zero_division=0)),
        "f1": float(f1_score(y, selected, zero_division=0)),
    }


def metrics_at_threshold(
    y: np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, Any]:
    return {
        "rows": len(y),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, probability)),
        "threshold": float(threshold),
        **binary_metrics(y, probability >= threshold),
    }


def top_k_mask(frame: pd.DataFrame, probability: np.ndarray, k: int) -> np.ndarray:
    rank = pd.DataFrame(
        {
            "probability": probability,
            "token_address": frame["token_address"].to_numpy(),
            "row_id": np.arange(len(frame)),
        }
    ).sort_values(
        ["probability", "token_address"],
        ascending=[False, True],
        kind="mergesort",
    )
    result = np.zeros(len(frame), dtype=bool)
    result[rank.head(min(k, len(rank)))["row_id"].to_numpy()] = True
    return result


def segment_metrics(
    frame: pd.DataFrame, probability: np.ndarray, selected: np.ndarray
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    segments = {
        "known_deployer": frame["target_previously_selected_deployer"].to_numpy() == 1,
        "unseen_deployer": frame["target_previously_selected_deployer"].to_numpy() == 0,
    }
    for name, mask in segments.items():
        y = frame.loc[mask, "label"].to_numpy()
        result[name] = {
            "rows": int(mask.sum()),
            "positives": int(y.sum()),
            "base_rate": float(y.mean()),
            "pr_auc": float(average_precision_score(y, probability[mask])),
            **binary_metrics(y, selected[mask]),
        }
    return result


def weekly_metrics(
    frame: pd.DataFrame, probability: np.ndarray, selected: np.ndarray
) -> list[dict[str, Any]]:
    scored = frame[["t_decision", "label"]].copy()
    scored["probability"] = probability
    scored["selected"] = selected
    scored["week"] = pd.to_datetime(scored["t_decision"], unit="s", utc=True).dt.strftime(
        "%Y-W%U"
    )
    rows = []
    for week, group in scored.groupby("week", sort=True):
        y = group["label"].to_numpy()
        rows.append(
            {
                "week": week,
                "rows": len(group),
                "positives": int(y.sum()),
                "pr_auc": float(average_precision_score(y, group["probability"])),
                **binary_metrics(y, group["selected"].to_numpy()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/target_memory_features.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/models/memory_baseline"),
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=pathlib.Path("reports/memory_baseline.md"),
    )
    parser.add_argument("--training-negative-rate", type=float, default=0.05)
    parser.add_argument(
        "--reference-budget",
        type=int,
        default=7330,
        help="Fixed public-frontier selection count, for like-for-like reporting only.",
    )
    parser.add_argument("--skip-june", action="store_true")
    args = parser.parse_args()
    if args.training_negative_rate != 0.05:
        raise ValueError("Current deterministic SQL sampler is frozen at 5%")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    train = load_period(
        con, args.features, TRAIN_START, MAY_START, sample_negatives=True
    )
    may = load_period(con, args.features, MAY_START, JUNE_START, sample_negatives=False)
    y_train = train["label"].to_numpy()
    y_may = may["label"].to_numpy()
    may_budget = int(y_may.sum())

    candidate_results = []
    fitted: dict[str, Pipeline] = {}
    may_probabilities: dict[str, np.ndarray] = {}
    for config in CANDIDATES:
        model = build_hgb(config)
        model.fit(train[config["features"]], y_train)
        probability = model.predict_proba(may[config["features"]])[:, 1]
        threshold = best_f1_threshold(y_may, probability)
        top_k = top_k_mask(may, probability, may_budget)
        candidate_results.append(
            {
                "name": config["name"],
                "feature_set": config["feature_set"],
                "pr_auc": float(average_precision_score(y_may, probability)),
                "best_f1_operating_point": metrics_at_threshold(
                    y_may, probability, threshold
                ),
                "top_positive_budget": binary_metrics(y_may, top_k),
            }
        )
        fitted[config["name"]] = model
        may_probabilities[config["name"]] = probability

    # Rank by the explicitly primary May criterion, then top-budget F1.  The
    # lexical name is only a deterministic final tie-break.
    selected_row = max(
        candidate_results,
        key=lambda r: (r["pr_auc"], r["top_positive_budget"]["f1"], r["name"]),
    )
    selected_name = selected_row["name"]
    selected_config = next(c for c in CANDIDATES if c["name"] == selected_name)
    selected_model = fitted[selected_name]
    may_probability = may_probabilities[selected_name]
    may_threshold = selected_row["best_f1_operating_point"]["threshold"]
    may_top_k = top_k_mask(may, may_probability, may_budget)

    may_output = may[["token_address", "deployer", "t_decision", "label"]].copy()
    may_output["probability"] = may_probability
    may_output["selected_f1_threshold"] = may_probability >= may_threshold
    may_output["selected_top_positive_budget"] = may_top_k
    may_output.to_parquet(args.output_dir / "may_predictions.parquet", index=False)

    summary: dict[str, Any] = {
        "protocol": {
            "candidate_train": [TRAIN_START, MAY_START],
            "may_validation": [MAY_START, JUNE_START],
            "june_frozen_test": [JUNE_START, TEST_END],
            "training_negative_sampling_rate": args.training_negative_rate,
            "evaluation_negative_sampling_rate": 1.0,
            "candidate_selection": "maximum complete-May PR-AUC; no June input",
            "primary_operating_point": "top-K using prior month's observed positive count",
            "same_second_target_history": "excluded",
            "buy_value_provenance": "matched first-buy transaction only; later add-on buys excluded",
            "outcome_availability": "only after observed close_time",
        },
        "rows": {
            "train_sample": len(train),
            "train_sample_positives": int(y_train.sum()),
            "may_complete": len(may),
            "may_positives": may_budget,
        },
        "candidate_results_may": candidate_results,
        "selected_candidate": selected_name,
        "selected_may_segments_top_k": segment_metrics(
            may, may_probability, may_top_k
        ),
    }

    if not args.skip_june:
        # The test frame is deliberately not loaded until after selection.
        refit = load_period(
            con, args.features, TRAIN_START, JUNE_START, sample_negatives=True
        )
        refit_model = build_hgb(selected_config)
        refit_model.fit(
            refit[selected_config["features"]], refit["label"].to_numpy()
        )
        june = load_period(
            con, args.features, JUNE_START, TEST_END, sample_negatives=False
        )
        y_june = june["label"].to_numpy()
        june_probability = refit_model.predict_proba(
            june[selected_config["features"]]
        )[:, 1]
        june_top_k = top_k_mask(june, june_probability, may_budget)
        june_positive_budget = top_k_mask(june, june_probability, int(y_june.sum()))
        reference_budget = top_k_mask(june, june_probability, args.reference_budget)

        # Also evaluate the selected pre-refit model with its literal May F1
        # threshold.  This is the only valid threshold transfer because refit
        # may change the probability scale.
        june_pre_refit_probability = selected_model.predict_proba(
            june[selected_config["features"]]
        )[:, 1]
        june_pre_refit_selected = june_pre_refit_probability >= may_threshold

        june_output = june[
            [
                "token_address",
                "deployer",
                "t_decision",
                "label",
                "target_previously_selected_deployer",
            ]
        ].copy()
        june_output["probability"] = june_probability
        june_output["selected_top_may_positive_budget"] = june_top_k
        june_output["pre_refit_probability"] = june_pre_refit_probability
        june_output["pre_refit_selected_may_f1_threshold"] = june_pre_refit_selected
        june_output.to_parquet(
            args.output_dir / "june_frozen_predictions.parquet", index=False
        )
        joblib.dump(refit_model, args.output_dir / "frozen_refit_model.joblib")
        summary["rows"].update(
            {
                "refit_sample": len(refit),
                "refit_sample_positives": int(refit["label"].sum()),
                "june_complete": len(june),
                "june_positives": int(y_june.sum()),
            }
        )
        summary["june_frozen"] = {
            "pr_auc": float(average_precision_score(y_june, june_probability)),
            "top_may_positive_budget": binary_metrics(y_june, june_top_k),
            "top_test_positive_count_diagnostic": {
                "note": "Ranking diagnostic only; test positive count is not an operational input.",
                **binary_metrics(y_june, june_positive_budget),
            },
            "fixed_public_reference_budget": {
                "budget": args.reference_budget,
                "note": "Like-for-like comparison budget declared from the public frontier, not selected on June.",
                **binary_metrics(y_june, reference_budget),
            },
            "segments_top_k": segment_metrics(june, june_probability, june_top_k),
            "weekly_top_k": weekly_metrics(june, june_probability, june_top_k),
            "pre_refit_may_threshold_transfer": {
                "pr_auc": float(
                    average_precision_score(y_june, june_pre_refit_probability)
                ),
                "may_threshold": may_threshold,
                **binary_metrics(y_june, june_pre_refit_selected),
            },
        }

    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    joblib.dump(selected_model, args.output_dir / "may_selected_model.joblib")

    lines = [
        "# Target/deployer memory baseline",
        "",
        "All history joins are strict `< t_decision`. Candidate selection uses May only; June is a frozen final evaluation.",
        "",
        "## Complete May candidate comparison",
        "",
        "| candidate | features | PR-AUC | best F1 | precision | recall | top-K F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in candidate_results:
        op = row["best_f1_operating_point"]
        lines.append(
            f"| {row['name']} | {row['feature_set']} | {row['pr_auc']:.6f} | "
            f"{op['f1']:.6f} | {op['precision']:.6f} | {op['recall']:.6f} | "
            f"{row['top_positive_budget']['f1']:.6f} |"
        )
    lines.extend(["", f"May-selected candidate: **{selected_name}**."])
    if "june_frozen" in summary:
        jt = summary["june_frozen"]["top_may_positive_budget"]
        lines.extend(
            [
                "",
                "## Frozen June result",
                "",
                f"- PR-AUC: **{summary['june_frozen']['pr_auc']:.6f}**",
                f"- Top-{may_budget}: precision **{jt['precision']:.6f}**, recall **{jt['recall']:.6f}**, F1 **{jt['f1']:.6f}**, true positives **{jt['true_positives']}**.",
                f"- Top-{int(y_june.sum())} ranking diagnostic: **{summary['june_frozen']['top_test_positive_count_diagnostic']['true_positives']}** TP, F1 **{summary['june_frozen']['top_test_positive_count_diagnostic']['f1']:.6f}**.",
                f"- Fixed public-reference top-{args.reference_budget}: **{summary['june_frozen']['fixed_public_reference_budget']['true_positives']}** TP, precision **{summary['june_frozen']['fixed_public_reference_budget']['precision']:.6f}**, recall **{summary['june_frozen']['fixed_public_reference_budget']['recall']:.6f}**, F1 **{summary['june_frozen']['fixed_public_reference_budget']['f1']:.6f}**.",
                "- June was loaded after the candidate and operating policy were frozen.",
            ]
        )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
