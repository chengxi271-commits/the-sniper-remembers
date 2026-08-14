"""Train the launch-selection model and score the June forward period.

The recipe is fixed from the complete May selection period.  Three LightGBM
classifiers provide the probability signal; a LambdaRank model trained on
six-hour launch groups adjusts the ordering.  The rank transforms use empirical
distributions learned on May, so every later launch can be scored on its own.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import warnings

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

import train_intrinsic_residual as feature_spec


ROOT = Path(__file__).resolve().parents[1]
FEATURE_PATH = ROOT / "artifacts/features/intrinsic_history_features.parquet"
OUTPUT_DIR = ROOT / "artifacts/models/selection_model"

TRAIN_START = 1_773_305_601
MAY_START = 1_777_593_600
MAY_MID = 1_778_889_600
JUNE_START = 1_780_272_000
TEST_END = 1_782_864_000
SEED = 20260812
MAY_BUDGET = 5077

MODEL_CONFIG = {
    "n_estimators": 420,
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 100,
    "max_depth": -1,
    "reg_lambda": 5.0,
    "reg_alpha": 0.25,
}

CHAMPION_FEATURES = [
    "identity_prior_deployments_max",
    "identity_prior_deployments_sum",
    "identity_target_prior_buys_max",
    "identity_target_prior_buys_sum",
    "identity_target_channels",
    "identity_repeat_channels",
    "identity_target_rate_max",
    "identity_target_rate_mean",
    "identity_deployment_recency_min",
    "identity_target_recency_min",
    "identity_target_support_log",
    "identity_launch_support_log",
    "creator_user_target_union",
    "metadata_target_union",
    "creator_target_without_fee_payer",
    "metadata_target_without_fee_payer",
]
FEATURES = list(feature_spec.FULL_FEATURES) + CHAMPION_FEATURES


def add_identity_summaries(frame: pd.DataFrame) -> pd.DataFrame:
    """Combine the strict-history identity channels without encoding addresses."""

    prefixes = list(feature_spec.HISTORY_PREFIXES)
    prior = frame[[f"{p}_prior_deployments" for p in prefixes]].to_numpy(float)
    target = frame[[f"{p}_target_prior_buys" for p in prefixes]].to_numpy(float)
    deploy_recency = frame[
        [f"seconds_since_{p}_deployment" for p in prefixes]
    ].to_numpy(float)
    target_recency = frame[
        [f"seconds_since_{p}_target_buy" for p in prefixes]
    ].to_numpy(float)
    rates = target / np.maximum(prior, 1.0)

    # Keep an all-missing identity row missing; LightGBM handles that value.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        min_deploy_recency = np.nanmin(deploy_recency, axis=1)
        min_target_recency = np.nanmin(target_recency, axis=1)
    creator_user_target = np.maximum(
        frame["creator_target_prior_buys"].to_numpy(float),
        frame["create_user_target_prior_buys"].to_numpy(float),
    )
    metadata_target = np.maximum.reduce(
        [
            frame["uri_host_target_prior_buys"].to_numpy(float),
            frame["uri_provider_target_prior_buys"].to_numpy(float),
            frame["name_target_prior_buys"].to_numpy(float),
            frame["symbol_target_prior_buys"].to_numpy(float),
        ]
    )
    summaries = {
        "identity_prior_deployments_max": np.nanmax(prior, axis=1),
        "identity_prior_deployments_sum": np.nansum(prior, axis=1),
        "identity_target_prior_buys_max": np.nanmax(target, axis=1),
        "identity_target_prior_buys_sum": np.nansum(target, axis=1),
        "identity_target_channels": np.sum(target > 0, axis=1),
        "identity_repeat_channels": np.sum(prior > 0, axis=1),
        "identity_target_rate_max": np.nanmax(rates, axis=1),
        "identity_target_rate_mean": np.nanmean(rates, axis=1),
        "identity_deployment_recency_min": min_deploy_recency,
        "identity_target_recency_min": min_target_recency,
        "identity_target_support_log": np.log1p(np.nansum(target, axis=1)),
        "identity_launch_support_log": np.log1p(np.nansum(prior, axis=1)),
        "creator_user_target_union": creator_user_target,
        "metadata_target_union": metadata_target,
        "creator_target_without_fee_payer": (
            (frame["creator_target_prior_buys"].to_numpy(float) > 0)
            & (frame["fee_payer_target_prior_buys"].to_numpy(float) == 0)
        ).astype(np.int8),
        "metadata_target_without_fee_payer": (
            (metadata_target > 0)
            & (frame["fee_payer_target_prior_buys"].to_numpy(float) == 0)
        ).astype(np.int8),
    }
    return pd.concat([frame, pd.DataFrame(summaries, index=frame.index)], axis=1)


def load_period(
    con: duckdb.DuckDBPyConnection,
    start: int,
    end: int,
    negative_sample_rate: float | None,
) -> pd.DataFrame:
    raw_projection = ",\n          ".join(feature_spec.RAW_LOAD_FEATURES)
    indicators = ",\n          ".join(
        f"{feature_spec.INDICATOR_SQL[name]} AS {name}"
        for name in feature_spec.CATEGORY_INDICATORS
    )
    if negative_sample_rate is None:
        sample = ""
    else:
        per_thousand = int(round(1000 * negative_sample_rate))
        sample = (
            "AND (label = 1 OR "
            f"abs(hash(token_address)) % 1000 < {per_thousand})"
        )
    frame = con.execute(
        f"""
        SELECT
          token_address,
          deployer,
          t_decision,
          label::TINYINT AS label,
          target_previously_selected_deployer::TINYINT AS target_memory_segment,
          {raw_projection},
          {indicators}
        FROM read_parquet(?)
        WHERE t_decision >= ? AND t_decision < ? {sample}
        ORDER BY t_decision, token_address
        """,
        [str(FEATURE_PATH.resolve()), start, end],
    ).fetchdf()
    return add_identity_summaries(feature_spec.add_engineered(frame))


def fit_classifier(
    train: pd.DataFrame,
    training_end: int,
    temporal_half_life_days: float | None,
) -> lgb.LGBMClassifier:
    y = train["label"].to_numpy(np.int8)
    model = lgb.LGBMClassifier(
        objective="binary",
        importance_type="gain",
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        n_jobs=-1,
        verbosity=-1,
        scale_pos_weight=float((y == 0).sum() / (y == 1).sum()),
        subsample=1.0,
        colsample_bytree=0.85,
        max_bin=255,
        **MODEL_CONFIG,
    )
    sample_weight = None
    if temporal_half_life_days is not None:
        age_days = (training_end - train["t_decision"].to_numpy(float)) / 86400.0
        sample_weight = np.exp(
            -np.log(2.0) * age_days / temporal_half_life_days
        )
        sample_weight /= sample_weight.mean()
    model.fit(train[FEATURES], y, sample_weight=sample_weight)
    return model


def fit_classifier_from_spec(
    train: pd.DataFrame,
    training_end: int,
    temporal_half_life_days: float | None,
) -> lgb.LGBMClassifier:
    """Public name for fitting one of the three fixed classifier branches."""

    return fit_classifier(train, training_end, temporal_half_life_days)


def fit_ranker(train: pd.DataFrame) -> lgb.LGBMRanker:
    work = train.copy()
    work["rank_group"] = (
        (work["t_decision"] - TRAIN_START) // (6 * 3600)
    ).astype(np.int32)
    work = work.sort_values(
        ["rank_group", "t_decision", "token_address"], kind="mergesort"
    )
    groups = work.groupby("rank_group", sort=True).size().to_numpy()
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        label_gain=[0, 1],
        lambdarank_truncation_level=250,
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        n_jobs=-1,
        verbosity=-1,
        subsample=1.0,
        colsample_bytree=0.85,
        max_bin=255,
        **MODEL_CONFIG,
    )
    model.fit(work[FEATURES], work["label"].to_numpy(np.int8), group=groups)
    return model


def logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


def sigmoid(score: np.ndarray) -> np.ndarray:
    score = np.clip(score, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-score))


def classifier_score(
    frame: pd.DataFrame,
    classifier05: lgb.LGBMClassifier,
    classifier20: lgb.LGBMClassifier,
    classifier20_recent: lgb.LGBMClassifier,
) -> np.ndarray:
    probabilities = [
        model.predict_proba(frame[FEATURES])[:, 1]
        for model in (classifier05, classifier20, classifier20_recent)
    ]
    return sum(logit(p) for p in probabilities) / 3.0


def empirical_percentile(sorted_reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mid-rank empirical CDF fixed from an earlier reference period."""

    left = np.searchsorted(sorted_reference, values, side="left")
    right = np.searchsorted(sorted_reference, values, side="right")
    return (left + right) / (2.0 * len(sorted_reference))


def empirical_quantile(sorted_reference: np.ndarray, percentiles: np.ndarray) -> np.ndarray:
    positions = np.floor(percentiles * len(sorted_reference)).astype(np.int64)
    positions = np.clip(positions, 0, len(sorted_reference) - 1)
    return sorted_reference[positions]


def build_may_calibrator(
    classifier_score_may: np.ndarray,
    ranker_score_may: np.ndarray,
) -> dict[str, np.ndarray]:
    sorted_classifier = np.sort(classifier_score_may, kind="mergesort")
    sorted_ranker = np.sort(ranker_score_may, kind="mergesort")
    mixed = (
        0.75 * empirical_percentile(sorted_classifier, classifier_score_may)
        + 0.25 * empirical_percentile(sorted_ranker, ranker_score_may)
    )
    return {
        "classifier_score": sorted_classifier,
        "ranker_score": sorted_ranker,
        "mixed_rank": np.sort(mixed, kind="mergesort"),
    }


def selection_score(
    classifier: np.ndarray,
    ranker: np.ndarray,
    calibrator: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the May-fitted score transform independently to each row."""

    classifier_rank = empirical_percentile(calibrator["classifier_score"], classifier)
    ranker_rank = empirical_percentile(calibrator["ranker_score"], ranker)
    mixed_rank = 0.75 * classifier_rank + 0.25 * ranker_rank
    calibrated_rank = empirical_percentile(calibrator["mixed_rank"], mixed_rank)
    score = empirical_quantile(calibrator["classifier_score"], calibrated_rank)
    return score, sigmoid(score)


def top_mask(frame: pd.DataFrame, score: np.ndarray, k: int) -> np.ndarray:
    ranking = pd.DataFrame(
        {
            "score": score,
            "token_address": frame["token_address"].to_numpy(),
            "row": np.arange(len(frame)),
        }
    ).sort_values(
        ["score", "token_address"],
        ascending=[False, True],
        kind="mergesort",
    )
    selected = np.zeros(len(frame), dtype=bool)
    selected[ranking.head(k)["row"].to_numpy()] = True
    return selected


def threshold_at_budget(score: np.ndarray, k: int) -> float:
    ordered = np.sort(score)[::-1]
    upper = float(ordered[k - 1])
    lower = float(ordered[k])
    if upper > lower:
        return (upper + lower) / 2.0
    return upper


def binary_metrics(y: np.ndarray, selected: np.ndarray) -> dict[str, Any]:
    return {
        "selected": int(selected.sum()),
        "true_positives": int(y[selected].sum()),
        "precision": float(precision_score(y, selected, zero_division=0)),
        "recall": float(recall_score(y, selected, zero_division=0)),
        "f1": float(f1_score(y, selected, zero_division=0)),
    }


def period_metrics(
    frame: pd.DataFrame,
    probability: np.ndarray,
    online_selected: np.ndarray,
) -> dict[str, Any]:
    y = frame["label"].to_numpy(np.int8)
    known = frame["target_memory_segment"].to_numpy(np.int8) == 1
    result: dict[str, Any] = {
        "rows": len(frame),
        "positives": int(y.sum()),
        "pr_auc": float(average_precision_score(y, probability)),
        "known_pr_auc": float(average_precision_score(y[known], probability[known])),
        "unseen_pr_auc": float(average_precision_score(y[~known], probability[~known])),
        "may_threshold_operating_point": binary_metrics(y, online_selected),
    }
    for k in (4195, 5077, 7330):
        selected = top_mask(frame, probability, k)
        result[f"top{k}_diagnostic"] = binary_metrics(y, selected)
    return result


def may_slices(frame: pd.DataFrame, probability: np.ndarray) -> dict[str, Any]:
    y = frame["label"].to_numpy(np.int8)
    t = frame["t_decision"].to_numpy(np.int64)
    early = t < MAY_MID
    edges = np.linspace(MAY_START, JUNE_START, 6, dtype=np.int64)
    return {
        "early_pr_auc": float(average_precision_score(y[early], probability[early])),
        "late_pr_auc": float(average_precision_score(y[~early], probability[~early])),
        "rolling_pr_auc": [
            float(
                average_precision_score(
                    y[(t >= edges[i]) & (t < edges[i + 1])],
                    probability[(t >= edges[i]) & (t < edges[i + 1])],
                )
            )
            for i in range(5)
        ],
    }


def weekly_metrics(frame: pd.DataFrame, probability: np.ndarray) -> list[dict[str, Any]]:
    scored = frame[["t_decision", "label"]].copy()
    scored["probability"] = probability
    scored["week"] = pd.to_datetime(
        scored["t_decision"], unit="s", utc=True
    ).dt.strftime("%Y-W%U")
    return [
        {
            "week": week,
            "rows": len(group),
            "positives": int(group["label"].sum()),
            "pr_auc": float(
                average_precision_score(group["label"], group["probability"])
            ),
        }
        for week, group in scored.groupby("week", sort=True)
    ]


def aligned_reference(frame: pd.DataFrame, path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    reference = pd.read_parquet(path, columns=["token_address", "probability"])
    aligned = frame[["token_address"]].merge(
        reference, on="token_address", how="left", validate="one_to_one"
    )
    if aligned["probability"].isna().any():
        raise ValueError(f"Prediction rows do not align with {path}")
    return aligned["probability"].to_numpy(float)


def combined_importance(models: dict[str, Any]) -> pd.DataFrame:
    rows = []
    gains = []
    splits = []
    for model in models.values():
        booster = model.booster_
        gain = booster.feature_importance(importance_type="gain").astype(float)
        split = booster.feature_importance(importance_type="split").astype(int)
        gains.append(gain / max(gain.sum(), 1.0))
        splits.append(split)
    mean_gain = np.mean(gains, axis=0)
    for i, feature in enumerate(FEATURES):
        rows.append(
            {
                "feature": feature,
                "mean_normalized_gain": float(mean_gain[i]),
                "models_with_gain": int(sum(gain[i] > 0 for gain in gains)),
                "total_splits": int(sum(split[i] for split in splits)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["mean_normalized_gain", "feature"], ascending=[False, True]
    )


def main() -> None:
    global FEATURE_PATH

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=FEATURE_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    FEATURE_PATH = args.features
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    # Once the May calibrator and frozen refit bundle exist, reproduce the
    # published forward scores from those artifacts rather than refitting.
    frozen_bundle_path = output / "model_bundle.joblib"
    if frozen_bundle_path.exists():
        bundle = joblib.load(frozen_bundle_path)
        con = duckdb.connect()
        june = load_period(con, JUNE_START, TEST_END, None)
        con.close()
        models = bundle["models"]
        june_raw = classifier_score(
            june,
            models["classifier05"],
            models["classifier20"],
            models["classifier20_recent"],
        )
        june_ranker_score = models["ranker6h"].predict(june[FEATURES])
        june_score, june_probability = selection_score(
            june_raw, june_ranker_score, bundle["may_calibrator"]
        )
        threshold = float(bundle["recipe"]["may_score_threshold"])
        output_frame = june[
            ["token_address", "deployer", "t_decision", "label", "target_memory_segment"]
        ].copy()
        old_intrinsic = aligned_reference(
            june,
            ROOT / "artifacts/models/intrinsic_residual/june_frozen_predictions.parquet",
        )
        if old_intrinsic is not None:
            output_frame["existing_intrinsic_probability"] = old_intrinsic
        output_frame["classifier_logit_mean"] = june_raw
        output_frame["ranker_score"] = june_ranker_score
        output_frame["score"] = june_score
        output_frame["probability"] = june_probability
        output_frame["selected_online_threshold"] = june_score >= threshold
        for k in (4195, 5077, 7330):
            selected = top_mask(june, june_probability, k)
            output_frame[f"selected_top{k}_diagnostic"] = selected
            output_frame[f"selected_top{k}"] = selected
        output_frame.to_parquet(output / "june_predictions.parquet", index=False)
        print(
            json.dumps(
                {
                    "mode": "score_frozen_bundle",
                    "june_pr_auc": float(
                        average_precision_score(june["label"], june_probability)
                    ),
                    "selected_online_threshold": int(
                        output_frame["selected_online_threshold"].sum()
                    ),
                },
                indent=2,
            )
        )
        return

    con = duckdb.connect()
    train05 = load_period(con, TRAIN_START, MAY_START, 0.05)
    train20 = load_period(con, TRAIN_START, MAY_START, 0.20)
    candidate_rows05 = len(train05)
    candidate_rows20 = len(train20)
    may = load_period(con, MAY_START, JUNE_START, None)

    may_classifier05 = fit_classifier(train05, MAY_START, None)
    may_classifier20 = fit_classifier(train20, MAY_START, None)
    may_classifier20_recent = fit_classifier(train20, MAY_START, 21.0)
    may_ranker = fit_ranker(train20)
    may_raw = classifier_score(
        may, may_classifier05, may_classifier20, may_classifier20_recent
    )
    may_ranker_score = may_ranker.predict(may[FEATURES])
    calibrator = build_may_calibrator(may_raw, may_ranker_score)
    may_score, may_probability = selection_score(may_raw, may_ranker_score, calibrator)
    score_threshold = threshold_at_budget(may_score, MAY_BUDGET)
    probability_threshold = float(sigmoid(np.asarray([score_threshold]))[0])
    may_online = may_score >= score_threshold

    may_prediction = may[
        ["token_address", "t_decision", "label", "target_memory_segment"]
    ].copy()
    may_prediction["classifier_logit_mean"] = may_raw
    may_prediction["ranker_score"] = may_ranker_score
    may_prediction["score"] = may_score
    may_prediction["probability"] = may_probability
    may_prediction["selected_online_threshold"] = may_online
    for k in (4195, 5077, 7330):
        may_prediction[f"selected_top{k}_diagnostic"] = top_mask(
            may, may_probability, k
        )
    may_prediction.to_parquet(output / "may_predictions.parquet", index=False)

    del train05, train20
    refit05 = load_period(con, TRAIN_START, JUNE_START, 0.05)
    refit20 = load_period(con, TRAIN_START, JUNE_START, 0.20)
    classifier05 = fit_classifier(refit05, JUNE_START, None)
    classifier20 = fit_classifier(refit20, JUNE_START, None)
    classifier20_recent = fit_classifier(refit20, JUNE_START, 21.0)
    ranker = fit_ranker(refit20)
    june = load_period(con, JUNE_START, TEST_END, None)
    con.close()

    june_raw = classifier_score(
        june, classifier05, classifier20, classifier20_recent
    )
    june_ranker_score = ranker.predict(june[FEATURES])
    june_score, june_probability = selection_score(
        june_raw, june_ranker_score, calibrator
    )
    june_online = june_score >= score_threshold

    top_flags = {k: top_mask(june, june_probability, k) for k in (4195, 5077, 7330)}
    prediction = june[
        ["token_address", "deployer", "t_decision", "label", "target_memory_segment"]
    ].copy()
    old_intrinsic = aligned_reference(
        june,
        ROOT / "artifacts/models/intrinsic_residual/june_frozen_predictions.parquet",
    )
    if old_intrinsic is not None:
        prediction["existing_intrinsic_probability"] = old_intrinsic
    prediction["classifier_logit_mean"] = june_raw
    prediction["ranker_score"] = june_ranker_score
    prediction["score"] = june_score
    prediction["probability"] = june_probability
    prediction["selected_online_threshold"] = june_online
    for k, selected in top_flags.items():
        prediction[f"selected_top{k}_diagnostic"] = selected
        prediction[f"selected_top{k}"] = selected
    prediction.to_parquet(output / "june_predictions.parquet", index=False)

    may_result = {
        **period_metrics(may, may_probability, may_online),
        **may_slices(may, may_probability),
    }
    june_result = period_metrics(june, june_probability, june_online)
    june_result["weekly"] = weekly_metrics(june, june_probability)

    references: dict[str, Any] = {}
    memory_may = aligned_reference(
        may, ROOT / "artifacts/models/memory_baseline/may_predictions.parquet"
    )
    memory_june = aligned_reference(
        june, ROOT / "artifacts/models/memory_baseline/june_frozen_predictions.parquet"
    )
    intrinsic_may = aligned_reference(
        may, ROOT / "artifacts/models/intrinsic_residual/may_predictions.parquet"
    )
    if memory_may is not None:
        references["memory_may_pr_auc"] = float(
            average_precision_score(may["label"], memory_may)
        )
    if memory_june is not None:
        references["memory_june_pr_auc"] = float(
            average_precision_score(june["label"], memory_june)
        )
    if intrinsic_may is not None:
        references["previous_intrinsic_may_pr_auc"] = float(
            average_precision_score(may["label"], intrinsic_may)
        )
    if old_intrinsic is not None:
        references["previous_intrinsic_june_pr_auc"] = float(
            average_precision_score(june["label"], old_intrinsic)
        )

    recipe = {
        "name": "three_classifier_mean_plus_six_hour_ranker",
        "features": len(FEATURES),
        "classifiers": [
            {"negative_sample_rate": 0.05, "temporal_half_life_days": None},
            {"negative_sample_rate": 0.20, "temporal_half_life_days": None},
            {"negative_sample_rate": 0.20, "temporal_half_life_days": 21.0},
        ],
        "classifier_combination": "arithmetic mean of three classifier logits",
        "ranker": {
            "objective": "LambdaRank",
            "training_group_seconds": 21600,
            "blend_weight": 0.25,
        },
        "online_transform": (
            "May empirical CDFs transform the classifier and ranker scores; "
            "their 75/25 mixture is mapped through the May mixture CDF and "
            "back to the May classifier-score quantiles"
        ),
        "probability": "sigmoid of the mapped classifier score",
        "may_score_threshold": score_threshold,
        "may_probability_threshold": probability_threshold,
    }
    metrics = {
        "model": recipe,
        "protocol": {
            "candidate_fit": [TRAIN_START, MAY_START],
            "selection": [MAY_START, JUNE_START],
            "refit": [TRAIN_START, JUNE_START],
            "forward_test": [JUNE_START, TEST_END],
            "models_and_weights_selected_on_may": True,
            "june_used_for_selection": False,
            "each_june_score_uses_only_frozen_may_transforms": True,
            "monthly_top_k_is_budget_matched_diagnostic": True,
            "online_operating_point": "May score threshold applied row by row",
        },
        "training_rows": {
            "candidate_negative_05": candidate_rows05,
            "candidate_negative_20": candidate_rows20,
            "refit_negative_05": int(len(refit05)),
            "refit_negative_20": int(len(refit20)),
        },
        "may_selection": may_result,
        "june_forward": june_result,
        "references": references,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (output / "scoring_recipe.json").write_text(
        json.dumps(recipe, indent=2) + "\n", encoding="utf-8"
    )

    models = {
        "classifier05": classifier05,
        "classifier20": classifier20,
        "classifier20_recent": classifier20_recent,
        "ranker6h": ranker,
    }
    joblib.dump(
        {
            "recipe": recipe,
            "features": FEATURES,
            "models": models,
            "may_calibrator": calibrator,
        },
        output / "model_bundle.joblib",
    )
    combined_importance(models).to_csv(output / "feature_importance.csv", index=False)
    print(
        json.dumps(
            {
                "may_pr_auc": may_result["pr_auc"],
                "june_pr_auc": june_result["pr_auc"],
                "june_online": june_result["may_threshold_operating_point"],
                "june_top5077": june_result["top5077_diagnostic"],
                "output": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
