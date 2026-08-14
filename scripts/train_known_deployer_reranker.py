"""Select, freeze, refit, and score the known-deployer reranker.

This is the public reproduction entry point for the final selection model.  It
must run after ``train_selection_model.py`` because it treats that model's
causal score as a frozen base.  Candidate selection reads March--May only.  The
June feature frame and predictions are opened only after the preregistered May
gate admits a candidate.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
from typing import Any
import warnings

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import train_selection_model as base_selection


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "artifacts/features/intrinsic_history_features.parquet"
DEFAULT_BASE = ROOT / "artifacts/models/selection_model_base"
DEFAULT_OUTPUT = ROOT / "artifacts/models/selection_model"

TRAIN_START = 1_773_305_601
MAY_START = 1_777_593_600
MAY_MID = 1_778_889_600
JUNE_START = 1_780_272_000
TEST_END = 1_782_864_000
MAY_BUDGET = 5077
TOP_K = (4195, 5077, 7330)
SEED = 20260813
BLEND_WEIGHTS = (0.25, 0.50)
FEATURES = list(base_selection.FEATURES)


def add_reranker_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the fixed cross-identity summaries used at May selection."""

    frame = frame.copy()
    spec = base_selection.feature_spec
    prefixes = list(spec.HISTORY_PREFIXES)
    prior = frame[[f"{p}_prior_deployments" for p in prefixes]].astype(float)
    target = frame[[f"{p}_target_prior_buys" for p in prefixes]].astype(float)
    deploy_recency = frame[
        [f"seconds_since_{p}_deployment" for p in prefixes]
    ].astype(float)
    target_recency = frame[
        [f"seconds_since_{p}_target_buy" for p in prefixes]
    ].astype(float)
    prior_values = prior.to_numpy()
    target_values = target.to_numpy()
    rates = target_values / np.maximum(prior_values, 1.0)
    metadata_target = np.maximum.reduce(
        [
            frame["uri_host_target_prior_buys"].to_numpy(float),
            frame["uri_provider_target_prior_buys"].to_numpy(float),
            frame["name_target_prior_buys"].to_numpy(float),
            frame["symbol_target_prior_buys"].to_numpy(float),
        ]
    )
    # The final flag below is kept byte-for-byte compatible with the frozen May
    # experiment: URI-provider memory enters metadata_target_union, while this
    # boolean uses host/name/symbol channels.
    metadata_flag_target = np.maximum.reduce(
        [
            frame["uri_host_target_prior_buys"].to_numpy(float),
            frame["name_target_prior_buys"].to_numpy(float),
            frame["symbol_target_prior_buys"].to_numpy(float),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        min_deploy_recency = np.nanmin(deploy_recency.to_numpy(), axis=1)
        min_target_recency = np.nanmin(target_recency.to_numpy(), axis=1)
    derived = {
        "identity_prior_deployments_max": np.nanmax(prior_values, axis=1),
        "identity_prior_deployments_sum": np.nansum(prior_values, axis=1),
        "identity_target_prior_buys_max": np.nanmax(target_values, axis=1),
        "identity_target_prior_buys_sum": np.nansum(target_values, axis=1),
        "identity_target_channels": np.sum(target_values > 0, axis=1),
        "identity_repeat_channels": np.sum(prior_values > 0, axis=1),
        "identity_target_rate_max": np.nanmax(rates, axis=1),
        "identity_target_rate_mean": np.nanmean(rates, axis=1),
        "identity_deployment_recency_min": min_deploy_recency,
        "identity_target_recency_min": min_target_recency,
        "identity_target_support_log": np.log1p(np.nansum(target_values, axis=1)),
        "identity_launch_support_log": np.log1p(np.nansum(prior_values, axis=1)),
        "creator_user_target_union": np.maximum(
            frame["creator_target_prior_buys"].to_numpy(float),
            frame["create_user_target_prior_buys"].to_numpy(float),
        ),
        "metadata_target_union": metadata_target,
        "creator_target_without_fee_payer": (
            (frame["creator_target_prior_buys"].to_numpy(float) > 0)
            & (frame["fee_payer_target_prior_buys"].to_numpy(float) == 0)
        ).astype(np.int8),
        "metadata_target_without_fee_payer": (
            (metadata_flag_target > 0)
            & (frame["fee_payer_target_prior_buys"].to_numpy(float) == 0)
        ).astype(np.int8),
    }
    return pd.concat([frame, pd.DataFrame(derived, index=frame.index)], axis=1)


def load_period(
    con: duckdb.DuckDBPyConnection,
    feature_path: Path,
    start: int,
    end: int,
) -> pd.DataFrame:
    frame = base_selection.feature_spec.load_period(
        con,
        feature_path,
        start,
        end,
        sample_negatives=False,
    )
    return add_reranker_features(frame)


def load_hard_train(
    con: duckdb.DuckDBPyConnection,
    feature_path: Path,
    end: int,
) -> pd.DataFrame:
    """Load all positives plus deterministic locally confusable negatives."""

    spec = base_selection.feature_spec
    raw_features = ", ".join(spec.RAW_LOAD_FEATURES)
    indicators = ", ".join(
        f"{spec.INDICATOR_SQL[name]} AS {name}" for name in spec.CATEGORY_INDICATORS
    )
    frame = con.execute(
        f"""
        WITH base AS (
          SELECT token_address, deployer, t_decision,
                 label::TINYINT AS label,
                 target_previously_selected_deployer::TINYINT
                   AS target_memory_segment,
                 {raw_features}, {indicators},
                 floor((t_decision - {TRAIN_START}) / 21600)::BIGINT AS bin6h,
                 max(label) OVER (PARTITION BY deployer)::TINYINT
                   AS deployer_has_positive,
                 max(label) OVER (
                   PARTITION BY floor((t_decision - {TRAIN_START}) / 21600)
                 )::TINYINT AS bin_has_positive
          FROM read_parquet(?)
          WHERE t_decision >= ? AND t_decision < ?
        )
        SELECT * EXCLUDE (bin6h, deployer_has_positive, bin_has_positive)
        FROM base
        WHERE label = 1
           OR (
             (deployer_has_positive = 1 OR bin_has_positive = 1)
             AND abs(hash(token_address)) % 1000 < 200
           )
        ORDER BY t_decision, token_address
        """,
        [str(feature_path.resolve()), TRAIN_START, end],
    ).fetchdf()
    return add_reranker_features(spec.add_engineered(frame))


def fit_specialist(frame: pd.DataFrame) -> lgb.LGBMClassifier:
    known = frame.loc[frame["target_memory_segment"] == 1]
    label = known["label"].to_numpy(np.int8)
    scale = float((label == 0).sum() / max(int((label == 1).sum()), 1))
    model = lgb.LGBMClassifier(
        objective="binary",
        boosting_type="goss",
        n_estimators=520,
        learning_rate=0.025,
        num_leaves=63,
        min_child_samples=80,
        reg_lambda=6.0,
        reg_alpha=0.25,
        colsample_bytree=0.80,
        max_bin=255,
        scale_pos_weight=scale,
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(known[FEATURES], label)
    return model


def align_base(
    frame: pd.DataFrame,
    path: Path,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    use_columns = ["token_address", "score"] if columns is None else columns
    prediction = pd.read_parquet(path, columns=use_columns)
    aligned = frame[["token_address"]].merge(
        prediction,
        on="token_address",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if aligned.drop(columns="token_address").isna().any().any():
        raise ValueError(f"Base predictions did not align: {path}")
    return aligned


def rank01(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    rank = np.empty(len(values), dtype=np.float64)
    rank[order] = (np.arange(len(values), dtype=np.float64) + 0.5) / len(values)
    return rank


def ecdf(values: np.ndarray, sorted_reference: np.ndarray) -> np.ndarray:
    left = np.searchsorted(sorted_reference, values, side="left")
    right = np.searchsorted(sorted_reference, values, side="right")
    return (left + right) / (2.0 * len(sorted_reference))


def select_may_candidates(
    may: pd.DataFrame,
    base_score: np.ndarray,
    specialist_probability: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    known = may["target_memory_segment"].to_numpy(np.int8) == 1
    candidates: dict[str, np.ndarray] = {}
    direct = base_score.copy()
    direct[known] = specialist_probability[known]
    candidates["known_hard_lgb"] = direct
    base_rank = rank01(base_score[known])
    specialist_rank = rank01(specialist_probability[known])
    for weight in BLEND_WEIGHTS:
        score = base_score.copy()
        mixture = (1.0 - weight) * base_rank + weight * specialist_rank
        order = np.argsort(mixture, kind="mergesort")
        mapped = np.empty(int(known.sum()), dtype=np.float64)
        mapped[order] = np.sort(base_score[known], kind="mergesort")
        score[known] = mapped
        candidates[f"known_hard_blend_{weight:.3f}"] = score

    reference = may_gate_metrics(may, base_score)
    results: list[dict[str, Any]] = []
    for name, score in candidates.items():
        result = {"name": name, **may_gate_metrics(may, score)}
        result["gain_ap"] = result["ap_all"] - reference["ap_all"]
        result["gain_top5077_tp"] = (
            result["top5077_tp"] - reference["top5077_tp"]
        )
        result["rolling_deltas"] = [
            candidate["ap"] - baseline["ap"]
            for candidate, baseline in zip(
                result["rolling"], reference["rolling"], strict=True
            )
        ]
        result["passes_gate"] = passes_gate(result, reference)
        results.append(result)
    results.sort(key=lambda row: row["ap_all"], reverse=True)
    return candidates, reference, results


def may_gate_metrics(frame: pd.DataFrame, score: np.ndarray) -> dict[str, Any]:
    label = frame["label"].to_numpy(np.int8)
    time = frame["t_decision"].to_numpy(np.int64)
    known = frame["target_memory_segment"].to_numpy(np.int8) == 1
    result: dict[str, Any] = {
        "ap_all": float(average_precision_score(label, score)),
        "ap_early": float(
            average_precision_score(label[time < MAY_MID], score[time < MAY_MID])
        ),
        "ap_late": float(
            average_precision_score(label[time >= MAY_MID], score[time >= MAY_MID])
        ),
        "ap_known": float(average_precision_score(label[known], score[known])),
        "ap_unseen": float(average_precision_score(label[~known], score[~known])),
        "top5077_tp": int(label[np.argpartition(score, -MAY_BUDGET)[-MAY_BUDGET:]].sum()),
    }
    edges = np.linspace(MAY_START, JUNE_START, 6, dtype=np.int64)
    result["rolling"] = []
    for index in range(5):
        mask = (time >= edges[index]) & (time < edges[index + 1])
        result["rolling"].append(
            {
                "start": int(edges[index]),
                "end": int(edges[index + 1]),
                "ap": float(average_precision_score(label[mask], score[mask])),
            }
        )
    return result


def passes_gate(candidate: dict[str, Any], reference: dict[str, Any]) -> bool:
    deltas = candidate["rolling_deltas"]
    negative = [delta for delta in deltas if delta < 0]
    return bool(
        candidate["ap_all"] >= reference["ap_all"] + 0.003
        and candidate["ap_early"] >= reference["ap_early"]
        and candidate["ap_late"] >= reference["ap_late"]
        and len(negative) <= 1
        and all(delta >= -0.001 for delta in negative)
        and sum(delta > 0 for delta in deltas) >= 4
        and candidate["ap_unseen"] >= reference["ap_unseen"]
        and candidate["top5077_tp"] >= reference["top5077_tp"] + 20
    )


def may_calibrator(
    may: pd.DataFrame,
    base_score: np.ndarray,
    specialist_probability: np.ndarray,
    weight: float,
) -> dict[str, np.ndarray]:
    known = may["target_memory_segment"].to_numpy(np.int8) == 1
    champion = base_score[known]
    specialist = specialist_probability[known]
    champion_sorted = np.sort(champion, kind="mergesort")
    specialist_sorted = np.sort(specialist, kind="mergesort")
    mixture = (
        (1.0 - weight) * ecdf(champion, champion_sorted)
        + weight * ecdf(specialist, specialist_sorted)
    )
    order = np.argsort(mixture, kind="mergesort")
    mapped = np.empty(len(champion), dtype=np.float64)
    mapped[order] = champion_sorted
    return {
        "champion": champion_sorted,
        "specialist": specialist_sorted,
        "mixture_x": mixture[order],
        "output_y": mapped[order],
    }


def apply_frozen_reranker(
    frame: pd.DataFrame,
    base_score: np.ndarray,
    specialist_probability: np.ndarray,
    calibrator: dict[str, np.ndarray],
    weight: float,
) -> np.ndarray:
    score = base_score.copy()
    known = frame["target_memory_segment"].to_numpy(np.int8) == 1
    mixed = (
        (1.0 - weight)
        * ecdf(base_score[known], calibrator["champion"])
        + weight
        * ecdf(specialist_probability[known], calibrator["specialist"])
    )
    score[known] = np.interp(
        mixed,
        calibrator["mixture_x"],
        calibrator["output_y"],
        left=float(calibrator["output_y"][0]),
        right=float(calibrator["output_y"][-1]),
    )
    return score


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


def sigmoid(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    result = np.empty_like(score)
    positive = score >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-score[positive]))
    exp_score = np.exp(score[~positive])
    result[~positive] = exp_score / (1.0 + exp_score)
    return result


def binary_metrics(label: np.ndarray, selected: np.ndarray) -> dict[str, Any]:
    count = int(selected.sum())
    positives = int(label.sum())
    true_positives = int(label[selected].sum())
    precision = true_positives / count if count else 0.0
    recall = true_positives / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "selected": count,
        "true_positives": true_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def forward_metrics(
    frame: pd.DataFrame,
    score: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    label = frame["label"].to_numpy(np.int8)
    time = frame["t_decision"].to_numpy(np.int64)
    known = frame["target_memory_segment"].to_numpy(np.int8) == 1
    result: dict[str, Any] = {
        "rows": len(frame),
        "positives": int(label.sum()),
        "pr_auc": float(average_precision_score(label, score)),
        "known_pr_auc": float(average_precision_score(label[known], score[known])),
        "unseen_pr_auc": float(
            average_precision_score(label[~known], score[~known])
        ),
        "may_threshold_operating_point": binary_metrics(label, score >= threshold),
    }
    for k in TOP_K:
        result[f"top{k}_diagnostic"] = binary_metrics(
            label, top_mask(frame, score, k)
        )
    dates = pd.to_datetime(time, unit="s", utc=True)
    iso = dates.isocalendar()
    result["weekly"] = []
    row_index = pd.Series(np.arange(len(frame)))
    for (year, week), indices in row_index.groupby(
        [iso["year"].to_numpy(), iso["week"].to_numpy()]
    ):
        rows = indices.to_numpy()
        result["weekly"].append(
            {
                "week": f"{int(year)}-W{int(week):02d}",
                "rows": len(rows),
                "positives": int(label[rows].sum()),
                "pr_auc": float(average_precision_score(label[rows], score[rows])),
            }
        )
    result["daily"] = []
    for day, indices in row_index.groupby(dates.strftime("%Y-%m-%d")):
        rows = indices.to_numpy()
        result["daily"].append(
            {
                "day": day,
                "rows": len(rows),
                "positives": int(label[rows].sum()),
                "pr_auc": float(average_precision_score(label[rows], score[rows])),
            }
        )
    return result


def attach_deltas(
    candidate: dict[str, Any], reference: dict[str, Any]
) -> dict[str, Any]:
    candidate = copy.deepcopy(candidate)
    for index, row in enumerate(candidate["weekly"]):
        row["base_pr_auc"] = reference["weekly"][index]["pr_auc"]
        row["delta"] = row["pr_auc"] - row["base_pr_auc"]
    daily_deltas = []
    for index, row in enumerate(candidate["daily"]):
        row["base_pr_auc"] = reference["daily"][index]["pr_auc"]
        row["delta"] = row["pr_auc"] - row["base_pr_auc"]
        daily_deltas.append(row["delta"])
    values = np.asarray(daily_deltas)
    candidate["daily_stability"] = {
        "days_improved": int(np.sum(values > 0)),
        "days_total": len(values),
        "median_delta": float(np.median(values)),
        "min_delta": float(np.min(values)),
        "max_delta": float(np.max(values)),
    }
    return candidate


def promote_prediction_frame(
    base_path: Path,
    feature_frame: pd.DataFrame,
    base_score: np.ndarray,
    specialist_probability: np.ndarray,
    score: np.ndarray,
    threshold: float,
    output_path: Path,
) -> pd.DataFrame:
    base = pd.read_parquet(base_path)
    aligned = feature_frame[["token_address"]].copy()
    aligned["base_champion_score"] = base_score
    aligned["specialist_probability"] = specialist_probability
    aligned["reranker_score"] = score
    aligned = base[["token_address"]].merge(
        aligned,
        on="token_address",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if aligned.drop(columns="token_address").isna().any().any():
        raise ValueError("Reranker scores do not cover the base prediction frame")
    promoted = base.copy()
    promoted["base_champion_score"] = aligned["base_champion_score"].to_numpy(float)
    promoted["specialist_probability"] = aligned[
        "specialist_probability"
    ].to_numpy(float)
    promoted["score"] = aligned["reranker_score"].to_numpy(float)
    promoted["probability"] = sigmoid(promoted["score"].to_numpy(float))
    promoted["selected_online_threshold"] = (
        promoted["score"].to_numpy(float) >= threshold
    )
    for k in TOP_K:
        selected = top_mask(promoted, promoted["score"].to_numpy(float), k)
        promoted[f"selected_top{k}_diagnostic"] = selected
        if f"selected_top{k}" in promoted.columns:
            promoted[f"selected_top{k}"] = selected
    promoted.to_parquet(output_path, index=False)
    return promoted


def final_recipe(base_recipe: dict[str, Any], threshold: float) -> dict[str, Any]:
    recipe = copy.deepcopy(base_recipe)
    recipe["name"] = (
        "three_classifier_mean_plus_six_hour_ranker_"
        "plus_known_deployer_hard_negative_reranker"
    )
    recipe["known_deployer_reranker"] = {
        "model": "LightGBM classifier on known-deployer hard negatives",
        "blend_weight": 0.25,
        "scope": "known-deployer rows only; unseen scores unchanged",
        "forward_transform": (
            "May-fitted base-score ECDF, specialist ECDF, and frozen "
            "mixture-to-score interpolation"
        ),
    }
    recipe["may_score_threshold"] = threshold
    recipe["may_probability_threshold"] = float(sigmoid(np.array([threshold]))[0])
    return recipe


def write_model_bundle(
    base_path: Path,
    model: lgb.LGBMClassifier,
    calibrator: dict[str, np.ndarray],
    gate: dict[str, Any],
    recipe: dict[str, Any],
    output_path: Path,
) -> None:
    bundle = joblib.load(base_path)
    bundle["recipe"] = recipe
    bundle["models"] = copy.copy(bundle["models"])
    bundle["models"]["known_deployer_specialist"] = model
    bundle["scoring_gap"] = {
        "features": FEATURES,
        "frozen_candidate": gate,
        "may_calibrator": calibrator,
    }
    joblib.dump(bundle, output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    base_dir = args.base_dir.resolve()
    output = args.output_dir.resolve()
    if base_dir == output:
        raise ValueError("--base-dir and --output-dir must be different directories")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Reranker output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    # The recipe is frozen on May and contains no June evaluation.  Do not open
    # base metrics (which include June) until a candidate has passed the gate.
    base_recipe = json.loads(
        (base_dir / "scoring_recipe.json").read_text(encoding="utf-8")
    )
    threshold = float(base_recipe["may_score_threshold"])

    # Phase 1: May-only selection.  No June artifact is opened above or here.
    con = duckdb.connect()
    candidate_train = load_hard_train(con, args.features, MAY_START)
    may = load_period(con, args.features, MAY_START, JUNE_START)
    con.close()
    base_may = align_base(may, base_dir / "may_predictions.parquet")
    base_may_score = base_may["score"].to_numpy(float)
    candidate_model = fit_specialist(candidate_train)
    may_specialist = candidate_model.predict_proba(may[FEATURES])[:, 1]
    candidates, reference_gate, candidate_results = select_may_candidates(
        may, base_may_score, may_specialist
    )
    selected = next(
        (row for row in candidate_results if row["passes_gate"]), None
    )
    gate_report = {
        "protocol": {
            "june_read_during_selection": False,
            "candidate_count": 3,
            "mechanism": (
                "known-deployer specialist with same-deployer/six-hour "
                "hard negatives"
            ),
            "base_model_artifact": base_dir.name,
            "base_score_column": "score",
        },
        "train": {
            "rows": len(candidate_train),
            "positives": int(candidate_train["label"].sum()),
            "known_rows": int(
                (candidate_train["target_memory_segment"] == 1).sum()
            ),
        },
        "reference": reference_gate,
        "candidates": candidate_results,
        "selected": selected,
    }
    gate_path = output / "may_gate.json"
    gate_temp = output / "may_gate.json.part"
    gate_temp.write_text(
        json.dumps(gate_report, indent=2) + "\n", encoding="utf-8"
    )
    gate_temp.replace(gate_path)
    if selected is None:
        raise SystemExit("May gate rejected every known-deployer reranker")
    selected_weight = float(selected["name"].rsplit("_", 1)[1])
    selected_may_score = candidates[selected["name"]]
    calibrator = may_calibrator(
        may, base_may_score, may_specialist, selected_weight
    )

    # Phase 2: configuration is frozen.  Base metrics and June are now unlocked.
    base_metrics = json.loads(
        (base_dir / "metrics.json").read_text(encoding="utf-8")
    )
    con = duckdb.connect()
    refit = load_hard_train(con, args.features, JUNE_START)
    june = load_period(con, args.features, JUNE_START, TEST_END)
    con.close()
    refit_model = fit_specialist(refit)
    base_june = align_base(june, base_dir / "june_predictions.parquet")
    base_june_score = base_june["score"].to_numpy(float)
    june_specialist = refit_model.predict_proba(june[FEATURES])[:, 1]
    june_score = apply_frozen_reranker(
        june,
        base_june_score,
        june_specialist,
        calibrator,
        selected_weight,
    )

    base_forward = forward_metrics(june, base_june_score, threshold)
    candidate_forward = attach_deltas(
        forward_metrics(june, june_score, threshold), base_forward
    )
    delta = {
        "pr_auc": candidate_forward["pr_auc"] - base_forward["pr_auc"],
        "known_pr_auc": (
            candidate_forward["known_pr_auc"] - base_forward["known_pr_auc"]
        ),
        "unseen_pr_auc": (
            candidate_forward["unseen_pr_auc"] - base_forward["unseen_pr_auc"]
        ),
        "online_true_positives": (
            candidate_forward["may_threshold_operating_point"]["true_positives"]
            - base_forward["may_threshold_operating_point"]["true_positives"]
        ),
    }

    may_prediction = promote_prediction_frame(
        base_dir / "may_predictions.parquet",
        may,
        base_may_score,
        may_specialist,
        selected_may_score,
        threshold,
        output / "may_predictions.parquet",
    )
    june_prediction = promote_prediction_frame(
        base_dir / "june_predictions.parquet",
        june,
        base_june_score,
        june_specialist,
        june_score,
        threshold,
        output / "june_predictions.parquet",
    )

    recipe = final_recipe(base_metrics["model"], threshold)
    metrics = copy.deepcopy(base_metrics)
    metrics["model"] = recipe
    metrics["protocol"].update(
        {
            "reranker_selected_on_may": True,
            "reranker_one_shot_june": True,
            "reranker_june_cohort_rank_or_quantile": False,
            "reranker_unseen_score_unchanged": True,
        }
    )
    metrics["training_rows"].update(
        {
            "reranker_candidate_rows": len(candidate_train),
            "reranker_candidate_known_rows": int(
                (candidate_train["target_memory_segment"] == 1).sum()
            ),
            "reranker_refit_rows": len(refit),
            "reranker_refit_known_rows": int(
                (refit["target_memory_segment"] == 1).sum()
            ),
        }
    )
    may_result = forward_metrics(may, selected_may_score, threshold)
    may_result.update(
        {
            "early_pr_auc": selected["ap_early"],
            "late_pr_auc": selected["ap_late"],
            "rolling_pr_auc": [row["ap"] for row in selected["rolling"]],
        }
    )
    may_result.pop("weekly", None)
    may_result.pop("daily", None)
    metrics["may_selection"] = may_result
    metrics["june_forward"] = candidate_forward
    metrics["reranker_forward_delta"] = delta
    metrics["references"].update(
        {
            "base_selection_model_may_pr_auc": reference_gate["ap_all"],
            "base_selection_model_june_pr_auc": base_forward["pr_auc"],
        }
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (output / "scoring_recipe.json").write_text(
        json.dumps(recipe, indent=2) + "\n", encoding="utf-8"
    )
    frozen_forward = {
        "protocol": {
            "one_shot_frozen_june": True,
            "configuration_changed_after_may": False,
            "unseen_base_score_unchanged": True,
            "blend_weight": selected_weight,
            "online_threshold": threshold,
            "june_cohort_rank_or_quantile": False,
        },
        "training": {
            "rows": len(refit),
            "positives": int(refit["label"].sum()),
            "known_rows": int((refit["target_memory_segment"] == 1).sum()),
        },
        "base_reference": base_forward,
        "candidate": candidate_forward,
        "delta": delta,
    }
    (output / "frozen_june_result.json").write_text(
        json.dumps(frozen_forward, indent=2) + "\n", encoding="utf-8"
    )
    (output / "stability_diagnostic.json").write_text(
        json.dumps(
            {
                "purpose": "post-freeze reranker-vs-base stability description",
                "weekly": candidate_forward["weekly"],
                "daily": candidate_forward["daily"],
                **candidate_forward["daily_stability"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_model_bundle(
        base_dir / "model_bundle.joblib",
        refit_model,
        calibrator,
        selected,
        recipe,
        output / "model_bundle.joblib",
    )
    shutil.copy2(base_dir / "feature_importance.csv", output / "feature_importance.csv")
    specialist_importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "gain": refit_model.booster_.feature_importance(importance_type="gain"),
        }
    ).sort_values(["gain", "feature"], ascending=[False, True])
    specialist_importance["gain_share"] = (
        specialist_importance["gain"] / specialist_importance["gain"].sum()
    )
    specialist_importance.to_csv(
        output / "specialist_feature_importance.csv", index=False
    )

    print(
        json.dumps(
            {
                "may_gate": selected,
                "june_pr_auc": candidate_forward["pr_auc"],
                "june_delta": delta,
                "june_online": candidate_forward[
                    "may_threshold_operating_point"
                ],
                "june_top5077": candidate_forward["top5077_diagnostic"],
                "output": str(output),
                "prediction_rows": {
                    "may": len(may_prediction),
                    "june": len(june_prediction),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
