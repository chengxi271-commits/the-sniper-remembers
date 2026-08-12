"""May-only calibrated gate for known and unseen deployers.

The activity table keeps every positive but samples pre-June negatives; its
``neg_sample_scale`` is therefore used for training and evaluation.  The
activity classifier is trained on March--April.  Early May calibrates segment
models and late May chooses among three *predeclared* unseen-deployer modes.
Known deployers always use the stronger behavior-memory score.  Only after the
gate is frozen do we score June once, using the same March--April base models
and calibrators refit on all May.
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
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


TRAIN_START = 1_773_305_601
MAY_START = 1_777_593_600
MAY_CALIBRATION_END = 1_778_932_800  # 2026-05-16 12:00:00 UTC
JUNE_START = 1_780_272_000
TEST_END = 1_782_864_000

ACTIVITY_FEATURES = [
    "hist_events",
    "hist_launches",
    "hist_buys",
    "hist_sells",
    "hist_burns",
    "hist_claim_fees",
    "total_volume_usd",
    "mean_buy_usd",
    "wallet_age_s",
    "secs_since_last",
    "launch_rate_per_day",
    "sell_to_buy_ratio",
    "launches_last_24h",
    "launches_last_7d",
    "history_truncated",
    "hour_utc",
    "dow",
    "minute_of_hour",
]
UNSEEN_MODES = ["memory", "activity", "memory_activity"]
UNSEEN_RESERVE_FRACTIONS = [0.0, 0.005, 0.01, 0.02, 0.05]


def build_activity_model() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=300,
                    max_leaf_nodes=31,
                    min_samples_leaf=100,
                    l2_regularization=5.0,
                    random_state=20260812,
                ),
            ),
        ]
    )


def logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(float), 1e-8, 1 - 1e-8)
    return np.log(clipped / (1 - clipped))


def design(frame: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "memory":
        return logit(frame[["memory_probability"]].to_numpy())
    if mode == "activity":
        return logit(frame[["activity_probability"]].to_numpy())
    if mode == "memory_activity":
        return np.column_stack(
            [
                logit(frame["memory_probability"].to_numpy()),
                logit(frame["activity_probability"].to_numpy()),
            ]
        )
    raise ValueError(mode)


def fit_calibrator(frame: pd.DataFrame, mode: str) -> LogisticRegression:
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=20260812)
    model.fit(
        design(frame, mode),
        frame["label"].to_numpy(),
        sample_weight=frame["neg_sample_scale"].to_numpy(float),
    )
    return model


def fit_gate(
    frame: pd.DataFrame, unseen_mode: str
) -> dict[str, tuple[str, LogisticRegression]]:
    known = frame["target_previously_selected_deployer"] == 1
    return {
        "known": ("memory", fit_calibrator(frame.loc[known], "memory")),
        "unseen": (
            unseen_mode,
            fit_calibrator(frame.loc[~known], unseen_mode),
        ),
    }


def predict_gate(
    frame: pd.DataFrame,
    models: dict[str, tuple[str, LogisticRegression]],
) -> np.ndarray:
    result = np.empty(len(frame), dtype=float)
    known = frame["target_previously_selected_deployer"].to_numpy() == 1
    for segment, mask in (("known", known), ("unseen", ~known)):
        mode, model = models[segment]
        result[mask] = model.predict_proba(design(frame.loc[mask], mode))[:, 1]
    return result


def binary_metrics(
    y: np.ndarray,
    selected: np.ndarray,
    weight: np.ndarray,
) -> dict[str, Any]:
    return {
        "estimated_selected": float(weight[selected].sum()),
        "true_positives": int(y[selected].sum()),
        "precision": float(
            precision_score(y, selected, sample_weight=weight, zero_division=0)
        ),
        "recall": float(
            recall_score(y, selected, sample_weight=weight, zero_division=0)
        ),
        "f1": float(f1_score(y, selected, sample_weight=weight, zero_division=0)),
    }


def top_weighted_budget(
    frame: pd.DataFrame, probability: np.ndarray, budget: float
) -> np.ndarray:
    order = np.lexsort((frame["token_address"].to_numpy(), -probability))
    weight = frame["neg_sample_scale"].to_numpy(float)
    cutoff = int(np.searchsorted(np.cumsum(weight[order]), budget, side="left"))
    selected = np.zeros(len(frame), dtype=bool)
    selected[order[: min(cutoff + 1, len(frame))]] = True
    return selected


def tiered_budget(
    frame: pd.DataFrame,
    probability: np.ndarray,
    budget: float,
    unseen_fraction: float,
) -> np.ndarray:
    """Allocate a frozen budget independently to known and unseen strata."""
    known = frame["target_previously_selected_deployer"].to_numpy() == 1
    selected = np.zeros(len(frame), dtype=bool)
    known_local = top_weighted_budget(
        frame.loc[known], probability[known], budget * (1.0 - unseen_fraction)
    )
    selected[np.where(known)[0][known_local]] = True
    if unseen_fraction > 0:
        unseen_local = top_weighted_budget(
            frame.loc[~known], probability[~known], budget * unseen_fraction
        )
        selected[np.where(~known)[0][unseen_local]] = True
    return selected


def reserve_metrics(
    frame: pd.DataFrame,
    probability: np.ndarray,
    budget: float,
    unseen_fraction: float,
) -> dict[str, Any]:
    y = frame["label"].to_numpy()
    weight = frame["neg_sample_scale"].to_numpy(float)
    known = frame["target_previously_selected_deployer"].to_numpy() == 1
    selected = tiered_budget(frame, probability, budget, unseen_fraction)
    return {
        "unseen_reserve_fraction": unseen_fraction,
        **binary_metrics(y, selected, weight),
        "known_true_positives": int(y[selected & known].sum()),
        "unseen_true_positives": int(y[selected & ~known].sum()),
        "unseen_recall": float(y[selected & ~known].sum() / max(y[~known].sum(), 1)),
    }


def metric_set(
    frame: pd.DataFrame, probability: np.ndarray, budget: float
) -> dict[str, Any]:
    y = frame["label"].to_numpy()
    weight = frame["neg_sample_scale"].to_numpy(float)
    selected = top_weighted_budget(frame, probability, budget)
    return {
        "sample_rows": len(frame),
        "estimated_rows": float(weight.sum()),
        "positives": int(y.sum()),
        "estimated_base_rate": float(np.sum(weight * y) / weight.sum()),
        "pr_auc": float(
            average_precision_score(y, probability, sample_weight=weight)
        ),
        **binary_metrics(y, selected, weight),
    }


def segmented_metrics(
    frame: pd.DataFrame, probability: np.ndarray, budget: float
) -> dict[str, Any]:
    selected = top_weighted_budget(frame, probability, budget)
    result = {}
    known = frame["target_previously_selected_deployer"].to_numpy() == 1
    for name, mask in (("known_deployer", known), ("unseen_deployer", ~known)):
        subset = frame.loc[mask]
        y = subset["label"].to_numpy()
        weight = subset["neg_sample_scale"].to_numpy(float)
        result[name] = {
            "sample_rows": len(subset),
            "estimated_rows": float(weight.sum()),
            "positives": int(y.sum()),
            "estimated_base_rate": float(np.sum(weight * y) / weight.sum()),
            "pr_auc": float(
                average_precision_score(
                    y, probability[mask], sample_weight=weight
                )
            ),
            **binary_metrics(y, selected[mask], weight),
        }
    return result


def load_activity(
    con: duckdb.DuckDBPyConnection,
    path: pathlib.Path,
    start: int,
    end: int,
) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT token_address, deploy_time, label, neg_sample_scale,
               {", ".join(ACTIVITY_FEATURES)}
        FROM read_parquet(?)
        WHERE deploy_time >= ? AND deploy_time < ?
        ORDER BY deploy_time, token_address
        """,
        [str(path.resolve()), start, end],
    ).fetchdf()


def load_known_flags(
    con: duckdb.DuckDBPyConnection,
    path: pathlib.Path,
    start: int,
    end: int,
) -> pd.DataFrame:
    return con.execute(
        """
        SELECT token_address, target_previously_selected_deployer
        FROM read_parquet(?)
        WHERE t_decision >= ? AND t_decision < ?
        """,
        [str(path.resolve()), start, end],
    ).fetchdf()


def join_period(
    activity: pd.DataFrame,
    memory_path: pathlib.Path,
    flags: pd.DataFrame,
    activity_probability: np.ndarray,
    *,
    memory_probability_column: str,
) -> pd.DataFrame:
    activity = activity[
        ["token_address", "deploy_time", "label", "neg_sample_scale"]
    ].copy()
    activity["activity_probability"] = activity_probability
    memory = pd.read_parquet(memory_path)
    if "target_previously_selected_deployer" in memory.columns:
        memory = memory.drop(columns="target_previously_selected_deployer")
    memory = memory[
        ["token_address", "t_decision", "label", memory_probability_column]
    ].rename(
        columns={
            "label": "memory_label",
            memory_probability_column: "memory_probability",
        }
    )
    joined = activity.merge(memory, on="token_address", validate="one_to_one").merge(
        flags, on="token_address", validate="one_to_one"
    )
    if not (joined["label"] == joined["memory_label"]).all():
        raise RuntimeError("activity and memory labels disagree")
    if not (joined["deploy_time"] == joined["t_decision"]).all():
        raise RuntimeError("activity and memory decision times disagree")
    return joined.drop(columns="memory_label")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--activity-features",
        type=pathlib.Path,
        default=pathlib.Path("data/public_aleaiest/features_all.parquet"),
    )
    parser.add_argument(
        "--memory-features",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/target_memory_features.parquet"),
    )
    parser.add_argument(
        "--may-memory-predictions",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/models/memory_baseline/may_predictions.parquet"),
    )
    parser.add_argument(
        "--june-memory-predictions",
        type=pathlib.Path,
        default=pathlib.Path(
            "artifacts/models/memory_baseline/june_frozen_predictions.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/models/gated_ensemble"),
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=pathlib.Path("reports/gated_ensemble.md"),
    )
    parser.add_argument("--skip-june", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    train_activity = load_activity(
        con, args.activity_features, TRAIN_START, MAY_START
    )
    may_activity = load_activity(con, args.activity_features, MAY_START, JUNE_START)
    activity_model = build_activity_model()
    activity_model.fit(
        train_activity[ACTIVITY_FEATURES],
        train_activity["label"].to_numpy(),
        model__sample_weight=train_activity["neg_sample_scale"].to_numpy(float),
    )
    may_activity_probability = activity_model.predict_proba(
        may_activity[ACTIVITY_FEATURES]
    )[:, 1]
    may = join_period(
        may_activity,
        args.may_memory_predictions,
        load_known_flags(con, args.memory_features, MAY_START, JUNE_START),
        may_activity_probability,
        memory_probability_column="probability",
    )
    early = may["t_decision"] < MAY_CALIBRATION_END
    late = ~early
    calibration = may.loc[early].copy()
    validation = may.loc[late].copy()
    late_budget = float(validation["label"].sum())

    candidate_rows = []
    candidate_models = {}
    candidate_predictions = {}
    for unseen_mode in UNSEEN_MODES:
        models = fit_gate(calibration, unseen_mode)
        probability = predict_gate(validation, models)
        metrics = metric_set(validation, probability, late_budget)
        segments = segmented_metrics(validation, probability, late_budget)
        candidate_rows.append(
            {
                "unseen_mode": unseen_mode,
                **metrics,
                "segments": segments,
            }
        )
        candidate_models[unseen_mode] = models
        candidate_predictions[unseen_mode] = probability

    baseline = next(row for row in candidate_rows if row["unseen_mode"] == "memory")
    admissible = [
        row
        for row in candidate_rows
        if row["pr_auc"] >= baseline["pr_auc"]
        and row["segments"]["unseen_deployer"]["pr_auc"]
        > baseline["segments"]["unseen_deployer"]["pr_auc"]
    ]
    selected_row = max(
        admissible or [baseline],
        key=lambda row: (row["pr_auc"], row["segments"]["unseen_deployer"]["pr_auc"]),
    )
    selected_mode = selected_row["unseen_mode"]
    admission = selected_mode != "memory"
    selected_probability = candidate_predictions[selected_mode]
    reserve_rows = [
        reserve_metrics(validation, selected_probability, late_budget, fraction)
        for fraction in UNSEEN_RESERVE_FRACTIONS
    ]
    no_reserve = reserve_rows[0]
    reserve_admissible = [
        row
        for row in reserve_rows[1:]
        if row["f1"] >= 0.995 * no_reserve["f1"]
        and row["unseen_true_positives"] > 0
    ]
    selected_reserve = (
        max(
            reserve_admissible,
            key=lambda row: (
                row["unseen_true_positives"],
                row["f1"],
                -row["unseen_reserve_fraction"],
            ),
        )
        if reserve_admissible
        else no_reserve
    )
    selected_reserve_fraction = float(selected_reserve["unseen_reserve_fraction"])

    validation_output = validation[
        [
            "token_address",
            "t_decision",
            "label",
            "neg_sample_scale",
            "target_previously_selected_deployer",
        ]
    ].copy()
    validation_output["gated_probability"] = selected_probability
    validation_output["selected_tiered_budget"] = tiered_budget(
        validation,
        selected_probability,
        late_budget,
        selected_reserve_fraction,
    )
    validation_output.to_parquet(
        args.output_dir / "late_may_predictions.parquet", index=False
    )

    report: dict[str, Any] = {
        "protocol": {
            "activity_model_train": [TRAIN_START, MAY_START],
            "calibration": [MAY_START, MAY_CALIBRATION_END],
            "gate_selection": [MAY_CALIBRATION_END, JUNE_START],
            "june_frozen_test": [JUNE_START, TEST_END],
            "activity_source": "direct retrain on causal activity feature columns",
            "sampling": "all positives plus inverse-probability-weighted negatives before June",
            "known_mode": "calibrated memory",
            "unseen_candidates_predeclared": UNSEEN_MODES,
            "unseen_reserve_fractions_predeclared": UNSEEN_RESERVE_FRACTIONS,
            "selection": "late-May overall weighted PR-AUC subject to overall-nondegradation and unseen improvement",
        },
        "rows": {
            "activity_train_sample": len(train_activity),
            "activity_train_positives": int(train_activity["label"].sum()),
            "may_activity_sample": len(may),
            "may_positives": int(may["label"].sum()),
            "early_may_calibration_sample": len(calibration),
            "late_may_validation_sample": len(validation),
            "late_may_positives": int(validation["label"].sum()),
            "late_may_estimated_population": float(
                validation["neg_sample_scale"].sum()
            ),
        },
        "late_may_candidates": candidate_rows,
        "selected_unseen_mode": selected_mode,
        "late_may_reserve_candidates": reserve_rows,
        "selected_unseen_reserve_fraction": selected_reserve_fraction,
        "reserve_admission_rule": "maximize unseen true positives subject to less than 0.5% relative F1 loss versus no reserve",
        "admission_gate": {
            "overall_not_worse_than_memory": selected_row["pr_auc"]
            >= baseline["pr_auc"],
            "unseen_pr_auc_improves": selected_row["segments"]["unseen_deployer"][
                "pr_auc"
            ]
            > baseline["segments"]["unseen_deployer"]["pr_auc"],
            "passed": admission,
        },
    }

    # Refit only the calibration layer on all May. Base scores remain from the
    # March--April models, preserving comparable probability scales in June.
    frozen_gate = fit_gate(may, selected_mode)
    joblib.dump(activity_model, args.output_dir / "activity_model_mar_apr.joblib")
    joblib.dump(frozen_gate, args.output_dir / "gate_calibrated_on_may.joblib")

    if not args.skip_june and admission:
        june_activity = load_activity(
            con, args.activity_features, JUNE_START, TEST_END
        )
        june_activity_probability = activity_model.predict_proba(
            june_activity[ACTIVITY_FEATURES]
        )[:, 1]
        june_memory_raw = pd.read_parquet(args.june_memory_predictions)
        june = join_period(
            june_activity,
            args.june_memory_predictions,
            load_known_flags(con, args.memory_features, JUNE_START, TEST_END),
            june_activity_probability,
            memory_probability_column="pre_refit_probability",
        )
        if not np.allclose(june["neg_sample_scale"], 1.0):
            raise RuntimeError("June activity population is not complete")
        june_probability = predict_gate(june, frozen_gate)
        june_budget = float(may["label"].sum())
        june_tiered_selected = tiered_budget(
            june, june_probability, june_budget, selected_reserve_fraction
        )
        june_y = june["label"].to_numpy()
        june_weight = june["neg_sample_scale"].to_numpy(float)
        june_known = june["target_previously_selected_deployer"].to_numpy() == 1
        memory_probability = june_memory_raw.set_index("token_address").loc[
            june["token_address"], "probability"
        ].to_numpy()
        memory_selected = top_weighted_budget(june, memory_probability, june_budget)
        memory_metrics = {
            "pr_auc": float(average_precision_score(june_y, memory_probability)),
            **binary_metrics(june_y, memory_selected, june_weight),
        }
        report["rows"].update(
            {
                "june_complete": len(june),
                "june_positives": int(june["label"].sum()),
            }
        )
        report["june_frozen"] = {
            **metric_set(june, june_probability, june_budget),
            "segments": segmented_metrics(june, june_probability, june_budget),
            "budget": june_budget,
            "tiered_budget": {
                "unseen_reserve_fraction": selected_reserve_fraction,
                **binary_metrics(june_y, june_tiered_selected, june_weight),
                "known_true_positives": int(
                    june_y[june_tiered_selected & june_known].sum()
                ),
                "unseen_true_positives": int(
                    june_y[june_tiered_selected & ~june_known].sum()
                ),
            },
            "headline_memory_comparison": memory_metrics,
            "disposition": "coverage diagnostic only; retain memory model as headline unless gated ranking improves both frozen overall PR-AUC and budget F1",
        }
        june_output = june[
            [
                "token_address",
                "t_decision",
                "label",
                "target_previously_selected_deployer",
            ]
        ].copy()
        june_output["gated_probability"] = june_probability
        june_output["selected_tiered_budget"] = june_tiered_selected
        june_output.to_parquet(
            args.output_dir / "june_frozen_predictions.parquet", index=False
        )

    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    lines = [
        "# May-frozen known/unseen gate",
        "",
        "Activity features are modeled directly; public precomputed test scores are not inputs.",
        "",
        "## Late-May selection",
        "",
        f"- Calibrated-memory baseline PR-AUC: {baseline['pr_auc']:.6f}",
        f"- Selected unseen mode: **{selected_mode}**",
        f"- Selected overall PR-AUC: {selected_row['pr_auc']:.6f}",
        f"- Memory unseen PR-AUC: {baseline['segments']['unseen_deployer']['pr_auc']:.6f}",
        f"- Selected unseen PR-AUC: {selected_row['segments']['unseen_deployer']['pr_auc']:.6f}",
        f"- Admission passed: **{admission}**",
        f"- Selected unseen budget reserve: **{selected_reserve_fraction:.1%}**",
        f"- Late-May reserve unseen TP: **{selected_reserve['unseen_true_positives']}**; relative F1 change: **{selected_reserve['f1'] / no_reserve['f1'] - 1:.3%}**",
    ]
    if "june_frozen" in report:
        lines.extend(
            [
                "",
                "## Frozen June diagnostic",
                "",
                f"- Overall PR-AUC: {report['june_frozen']['pr_auc']:.6f}",
                f"- Unseen PR-AUC: {report['june_frozen']['segments']['unseen_deployer']['pr_auc']:.6f}",
                f"- F1 at May positive budget: {report['june_frozen']['f1']:.6f}",
                f"- Tiered-budget F1: {report['june_frozen']['tiered_budget']['f1']:.6f}; unseen TP: {report['june_frozen']['tiered_budget']['unseen_true_positives']}",
                f"- Headline memory comparison: PR-AUC {report['june_frozen']['headline_memory_comparison']['pr_auc']:.6f}, F1 {report['june_frozen']['headline_memory_comparison']['f1']:.6f}",
                "- Disposition: **coverage diagnostic only; retain the memory model as the headline classifier.**",
            ]
        )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
