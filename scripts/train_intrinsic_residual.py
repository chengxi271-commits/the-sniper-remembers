"""May-select an intrinsic residual branch and evaluate frozen June once.

The target/deployer memory model is deliberately preserved on rows whose fee
payer was selected before.  Intrinsic candidates may change the score only for
the *unseen target-memory* segment.  This lets true-creator/create-user,
metadata-reuse, transaction-shape, and same-transaction dev-buy evidence solve
the cold-start residual without perturbing the strongest known-deployer rank.

Protocol
--------
* March 12--April 30: build the deterministic sample from all positives plus
  5% of negatives; intrinsic candidates fit its target-memory-unseen slice.
* Complete May: select model and residual blend.  An intrinsic candidate is
  admissible only if it improves both overall and unseen-deployer PR-AUC over
  the frozen memory reference.
* June is not read by default.  ``--run-frozen-june`` must be supplied after
  the selected candidate has been written to ``frozen_candidate.json``.  June
  is never used to change a feature set, model, blend, or operating policy.

High-cardinality strings/addresses are not label-encoded.  The HGB models use
only exact strict-history counts/recencies and transaction-local numeric or
low-cardinality indicator features.  Thus there is no fold leakage from URI
hosts, names, symbols, or creators.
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
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


TRAIN_START = 1_773_305_601
MAY_START = 1_777_593_600
MAY_MID = 1_778_889_600  # 2026-05-16 00:00:00 UTC
JUNE_START = 1_780_272_000
TEST_END = 1_782_864_000
MIN_OVERALL_AP_GAIN = 0.0005
MIN_UNSEEN_AP_GAIN = 0.0005

HISTORY_PREFIXES = (
    "creator",
    "create_user",
    "fee_payer",
    "uri_host",
    "uri_provider",
    "name",
    "symbol",
)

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
MEMORY_ENGINEERED = [
    "target_selection_share",
    "target_recent_affinity",
    "target_recency_per_buy",
    "target_same_slot_evidence",
    "target_closed_share",
    "target_profitable_evidence",
]
REFERENCE_RAW = BASE_FEATURES + MEMORY_FEATURES + OUTCOME_FEATURES
REFERENCE_FEATURES = REFERENCE_RAW + MEMORY_ENGINEERED

HISTORY_RAW: list[str] = []
HISTORY_ENGINEERED: list[str] = []
for _prefix in HISTORY_PREFIXES:
    HISTORY_RAW.extend(
        [
            f"{_prefix}_prior_deployments",
            f"seconds_since_{_prefix}_deployment",
            f"{_prefix}_target_prior_buys",
            f"seconds_since_{_prefix}_target_buy",
        ]
    )
    HISTORY_ENGINEERED.extend(
        [
            f"{_prefix}_target_rate",
            f"{_prefix}_target_recency_evidence",
            f"{_prefix}_deployment_recency_density",
        ]
    )

TRANSACTION_FEATURES = [
    "transaction_index",
    "fee_lamports",
    "compute_units",
    "cost_units",
    "account_count",
    "static_account_count",
    "loaded_account_count",
    "signer_count",
    "writable_count",
    "lookup_account_count",
    "address_table_lookup_count",
    "instruction_count",
    "inner_group_count",
    "inner_instruction_count",
    "log_count",
    "program_invoke_count",
    "unique_program_count",
    "compute_budget_instruction_count",
    "system_instruction_count",
    "pump_instruction_count",
    "direct_system_transfer_count",
    "direct_system_transfer_lamports",
    "fee_payer_pre_balance_sol",
    "fee_payer_post_balance_sol",
    "fee_payer_balance_delta_sol",
    "fee_payer_same_tx_spend_sol",
    "create_user_pre_balance_sol",
    "create_user_post_balance_sol",
    "create_user_balance_delta_sol",
    "create_user_same_tx_spend_sol",
    "creator_pre_balance_sol",
    "creator_post_balance_sol",
    "creator_balance_delta_sol",
    "creator_same_tx_spend_sol",
    "create_user_is_fee_payer",
    "creator_is_create_user",
    "creator_is_fee_payer",
    "creator_in_account_keys",
    "token_is_signer",
    "has_dev_buy",
    "dev_buy_arg0",
    "dev_buy_arg1",
    "dev_buy_max_sol",
    "dev_buy_token_amount",
    "dev_buy_args_decoded",
    "metadata_decoded",
    "metadata_discriminator_count",
    "name_length",
    "symbol_length",
    "uri_length",
    "name_byte_length",
    "symbol_byte_length",
    "name_digit_share",
    "symbol_digit_share",
    "name_upper_share",
    "symbol_upper_share",
    "name_space_count",
    "symbol_non_alnum_count",
    "name_equals_symbol",
    "uri_path_depth",
    "uri_query_count",
    "uri_is_https",
    "uri_is_ipfs",
    "uri_has_raw_ip",
    "uses_token_2022",
    "uses_legacy_token",
    "transaction_error",
]

# Deterministic indicators are safe for categories with a tiny fixed domain.
# Raw creator/name/symbol/host values are intentionally absent.
CATEGORY_INDICATORS = [
    "tx_is_legacy",
    "tx_version_zero",
    "creator_source_create_event",
    "dev_buy_kind_buy",
    "dev_buy_kind_buy_exact_sol_in",
    "dev_buy_kind_buy_v2",
    "dev_buy_kind_buy_exact_quote_v2",
    "create_kind_create",
    "create_kind_createv2",
    "create_kind_create_coin_and_buy_v2",
    "uri_scheme_https",
    "uri_scheme_http",
    "uri_scheme_ipfs",
]

INDICATOR_SQL = {
    "tx_is_legacy": "cast(lower(coalesce(tx_version, '')) = 'legacy' AS TINYINT)",
    "tx_version_zero": "cast(coalesce(tx_version, '') = '0' AS TINYINT)",
    "creator_source_create_event": (
        "cast(lower(coalesce(creator_source, '')) = 'create_event' AS TINYINT)"
    ),
    "dev_buy_kind_buy": (
        "cast(lower(coalesce(dev_buy_kind, '')) = 'buy' AS TINYINT)"
    ),
    "dev_buy_kind_buy_exact_sol_in": (
        "cast(lower(coalesce(dev_buy_kind, '')) = 'buy_exact_sol_in' AS TINYINT)"
    ),
    "dev_buy_kind_buy_v2": (
        "cast(lower(coalesce(dev_buy_kind, '')) = 'buy_v2' AS TINYINT)"
    ),
    "dev_buy_kind_buy_exact_quote_v2": (
        "cast(lower(coalesce(dev_buy_kind, '')) = 'buy_exact_quote_v2' AS TINYINT)"
    ),
    "create_kind_create": (
        "cast(lower(coalesce(create_kind, '')) = 'create' AS TINYINT)"
    ),
    "create_kind_createv2": (
        "cast(lower(coalesce(create_kind, '')) = 'createv2' AS TINYINT)"
    ),
    "create_kind_create_coin_and_buy_v2": (
        "cast(lower(coalesce(create_kind, '')) = "
        "'createcoinandbuybondingcurvev2' AS TINYINT)"
    ),
    "uri_scheme_https": (
        "cast(lower(coalesce(uri_scheme, '')) = 'https' AS TINYINT)"
    ),
    "uri_scheme_http": (
        "cast(lower(coalesce(uri_scheme, '')) = 'http' AS TINYINT)"
    ),
    "uri_scheme_ipfs": (
        "cast(lower(coalesce(uri_scheme, '')) = 'ipfs' AS TINYINT)"
    ),
}

IDENTITY_FEATURES = REFERENCE_FEATURES + HISTORY_RAW + HISTORY_ENGINEERED
FULL_FEATURES = IDENTITY_FEATURES + TRANSACTION_FEATURES + CATEGORY_INDICATORS

# Bounded, predeclared May-only model family.  Each model is blended into only
# the target-memory-unseen rows at the fixed alpha grid below.
MODEL_CONFIGS = [
    {
        "name": "identity_history_unseen_stable",
        "train_segment": "unseen",
        "features": IDENTITY_FEATURES,
        "learning_rate": 0.05,
        "max_iter": 250,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 200,
        "l2_regularization": 5.0,
    },
    {
        "name": "intrinsic_history_unseen_stable",
        "train_segment": "unseen",
        "features": FULL_FEATURES,
        "learning_rate": 0.05,
        "max_iter": 250,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 200,
        "l2_regularization": 5.0,
    },
    {
        "name": "intrinsic_history_unseen_capacity",
        "train_segment": "unseen",
        "features": FULL_FEATURES,
        "learning_rate": 0.07,
        "max_iter": 220,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "l2_regularization": 3.0,
    },
]
RESIDUAL_ALPHAS = (0.25, 0.50, 0.75, 1.00)
REFERENCE_CONFIG = {
    "name": "memory_outcome_reference",
    "features": REFERENCE_FEATURES,
    "learning_rate": 0.05,
    "max_iter": 250,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 200,
    "l2_regularization": 5.0,
}


def unique_in_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


RAW_LOAD_FEATURES = unique_in_order(
    REFERENCE_RAW + HISTORY_RAW + TRANSACTION_FEATURES
)


def add_engineered(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    prior_buys = frame["target_prior_buys"].astype(float)
    prior_launches = frame["deployer_prior_launches"].astype(float)
    recency = frame["seconds_since_target_buy"].astype(float)
    closed = frame["target_prior_closed_trades"].astype(float)
    engineered: dict[str, Any] = {
        "target_selection_share": prior_buys / np.maximum(prior_launches, 1.0),
        "target_recent_affinity": np.log1p(np.maximum(prior_buys, 0.0))
        / (1.0 + np.log1p(np.maximum(recency, 0.0))),
        "target_recency_per_buy": recency / np.maximum(prior_buys, 1.0),
        "target_same_slot_evidence": frame[
            "target_prior_same_slot_rate"
        ].astype(float)
        * np.log1p(np.maximum(prior_buys, 0.0)),
        "target_closed_share": closed / np.maximum(prior_buys, 1.0),
        "target_profitable_evidence": frame[
            "target_prior_win_rate"
        ].astype(float)
        * np.log1p(np.maximum(closed, 0.0)),
    }
    for prefix in HISTORY_PREFIXES:
        deployments = frame[f"{prefix}_prior_deployments"].astype(float)
        deployment_recency = frame[
            f"seconds_since_{prefix}_deployment"
        ].astype(float)
        target_buys = frame[f"{prefix}_target_prior_buys"].astype(float)
        target_recency = frame[f"seconds_since_{prefix}_target_buy"].astype(float)
        engineered[f"{prefix}_target_rate"] = target_buys / np.maximum(
            deployments, 1.0
        )
        engineered[f"{prefix}_target_recency_evidence"] = np.log1p(
            np.maximum(target_buys, 0.0)
        ) / (1.0 + np.log1p(np.maximum(target_recency, 0.0)))
        engineered[f"{prefix}_deployment_recency_density"] = np.log1p(
            np.maximum(deployments, 0.0)
        ) / (1.0 + np.log1p(np.maximum(deployment_recency, 0.0)))
    return pd.concat([frame, pd.DataFrame(engineered, index=frame.index)], axis=1)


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
    raw_projection = ",\n          ".join(RAW_LOAD_FEATURES)
    indicator_projection = ",\n          ".join(
        f"{INDICATOR_SQL[name]} AS {name}" for name in CATEGORY_INDICATORS
    )
    frame = con.execute(
        f"""
        SELECT
          token_address,
          deployer,
          t_decision,
          label::TINYINT AS label,
          target_previously_selected_deployer::TINYINT
            AS target_memory_segment,
          {raw_projection},
          {indicator_projection}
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
            (
                "impute",
                SimpleImputer(
                    strategy="constant", fill_value=-1, keep_empty_features=True
                ),
            ),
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


def model_training_frame(
    frame: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    if config.get("train_segment") == "unseen":
        return frame.loc[frame["target_memory_segment"] == 0]
    return frame


def safe_ap(y: np.ndarray, probability: np.ndarray) -> float:
    if len(y) == 0 or y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, probability))


def best_f1_threshold(y: np.ndarray, probability: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if len(thresholds) == 0:
        return 1.0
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


def top_k_mask(frame: pd.DataFrame, probability: np.ndarray, k: int) -> np.ndarray:
    ranking = pd.DataFrame(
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
    result[ranking.head(min(k, len(frame)))["row_id"].to_numpy()] = True
    return result


def segment_metrics(
    frame: pd.DataFrame, probability: np.ndarray, selected: np.ndarray
) -> dict[str, Any]:
    y_all = frame["label"].to_numpy()
    known = frame["target_memory_segment"].to_numpy() == 1
    result: dict[str, Any] = {}
    for name, mask in (("known", known), ("unseen", ~known)):
        y = y_all[mask]
        result[name] = {
            "rows": int(mask.sum()),
            "positives": int(y.sum()),
            "base_rate": float(y.mean()) if len(y) else float("nan"),
            "pr_auc": safe_ap(y, probability[mask]),
            **binary_metrics(y, selected[mask]),
        }
    return result


def score_candidate(
    *,
    name: str,
    model_name: str,
    alpha: float,
    frame: pd.DataFrame,
    probability: np.ndarray,
    budget: int,
) -> dict[str, Any]:
    y = frame["label"].to_numpy()
    selected = top_k_mask(frame, probability, budget)
    threshold = best_f1_threshold(y, probability)
    threshold_selected = probability >= threshold
    segments = segment_metrics(frame, probability, selected)
    unseen = frame["target_memory_segment"].to_numpy() == 0
    decision_time = frame["t_decision"].to_numpy()
    early_unseen = unseen & (decision_time < MAY_MID)
    late_unseen = unseen & (decision_time >= MAY_MID)
    return {
        "name": name,
        "model_name": model_name,
        "alpha": alpha,
        "pr_auc": safe_ap(y, probability),
        "unseen_pr_auc": segments["unseen"]["pr_auc"],
        "known_pr_auc": segments["known"]["pr_auc"],
        "early_may_unseen_pr_auc": safe_ap(
            y[early_unseen], probability[early_unseen]
        ),
        "late_may_unseen_pr_auc": safe_ap(
            y[late_unseen], probability[late_unseen]
        ),
        "top_positive_budget": binary_metrics(y, selected),
        "best_f1_operating_point": {
            "threshold": threshold,
            **binary_metrics(y, threshold_selected),
        },
        "segments_top_positive_budget": segments,
    }


def merge_external_probability(
    frame: pd.DataFrame, prediction_path: pathlib.Path
) -> np.ndarray:
    prediction = pd.read_parquet(
        prediction_path, columns=["token_address", "probability"]
    )
    if prediction["token_address"].duplicated().any():
        raise ValueError(f"Duplicate tokens in {prediction_path}")
    aligned = frame[["token_address"]].merge(
        prediction, on="token_address", how="left", validate="one_to_one"
    )
    if aligned["probability"].isna().any():
        raise ValueError(
            f"{int(aligned['probability'].isna().sum())} missing probabilities "
            f"in {prediction_path}"
        )
    return aligned["probability"].to_numpy(dtype=float)


def reference_probability(
    *,
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    external_path: pathlib.Path | None,
    config: dict[str, Any] = REFERENCE_CONFIG,
) -> tuple[np.ndarray, Pipeline | None, str]:
    if external_path is not None and external_path.exists():
        return (
            merge_external_probability(evaluation, external_path),
            None,
            str(external_path),
        )
    model = build_hgb(config)
    model.fit(train[REFERENCE_FEATURES], train["label"].to_numpy())
    return (
        model.predict_proba(evaluation[REFERENCE_FEATURES])[:, 1],
        model,
        "trained_in_script",
    )


def gated_residual(
    frame: pd.DataFrame,
    memory_probability: np.ndarray,
    intrinsic_probability: np.ndarray,
    alpha: float,
) -> np.ndarray:
    probability = memory_probability.copy()
    unseen = frame["target_memory_segment"].to_numpy() == 0
    probability[unseen] = (
        (1.0 - alpha) * memory_probability[unseen]
        + alpha * intrinsic_probability[unseen]
    )
    return probability


def weekly_metrics(
    frame: pd.DataFrame, probability: np.ndarray, selected: np.ndarray
) -> list[dict[str, Any]]:
    scored = frame[["t_decision", "label"]].copy()
    scored["probability"] = probability
    scored["selected"] = selected
    scored["week"] = pd.to_datetime(
        scored["t_decision"], unit="s", utc=True
    ).dt.strftime("%Y-W%U")
    rows: list[dict[str, Any]] = []
    for week, group in scored.groupby("week", sort=True):
        y = group["label"].to_numpy()
        rows.append(
            {
                "week": week,
                "rows": len(group),
                "positives": int(y.sum()),
                "pr_auc": safe_ap(y, group["probability"].to_numpy()),
                **binary_metrics(y, group["selected"].to_numpy()),
            }
        )
    return rows


def run_frozen_june(args: argparse.Namespace) -> None:
    """Evaluate June from the already-written May contract, without reselecting."""

    freeze_path = args.output_dir / "frozen_candidate.json"
    metrics_path = args.output_dir / "metrics.json"
    june_predictions_path = args.output_dir / "june_frozen_predictions.parquet"
    if not freeze_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(
            "Run May selection first; frozen_candidate.json and metrics.json "
            "are required for --run-frozen-june"
        )
    if june_predictions_path.exists():
        raise FileExistsError(
            f"Frozen June was already materialized at {june_predictions_path}"
        )

    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    if frozen.get("june_used_for_selection") is not False:
        raise ValueError("Frozen candidate does not assert June-independent selection")
    if summary.get("selected_candidate", {}).get("selected_name") != frozen.get(
        "selected_name"
    ):
        raise ValueError("metrics.json and frozen_candidate.json disagree")
    if "june_frozen" in summary:
        raise FileExistsError("metrics.json already contains a frozen June result")

    model_config = frozen.get("model_config")
    reference_config = frozen.get("reference_config")
    may_budget = int(frozen["may_positive_budget"])
    alpha = float(frozen["alpha"])
    if reference_config is None:
        raise ValueError("Frozen candidate lacks exact reference_config")
    if model_config is None and frozen["model_name"] != "memory_reference":
        raise ValueError("Frozen intrinsic candidate lacks exact model_config")

    con = duckdb.connect()
    refit = load_period(
        con, args.features, TRAIN_START, JUNE_START, sample_negatives=True
    )
    # Complete June is deliberately loaded only after the frozen artifact has
    # been read and validated; nothing below can change candidate selection.
    june = load_period(
        con, args.features, JUNE_START, TEST_END, sample_negatives=False
    )
    if june["label"].nunique() != 2:
        raise ValueError("Complete June must contain both labels")
    y_june = june["label"].to_numpy()

    june_reference_path = (
        args.memory_predictions_dir / "june_frozen_predictions.parquet"
    )
    june_reference, refit_reference_model, june_reference_source = (
        reference_probability(
            train=refit,
            evaluation=june,
            external_path=june_reference_path,
            config=reference_config,
        )
    )
    if model_config is None:
        june_probability = june_reference
        refit_intrinsic_model = None
    else:
        intrinsic_refit = model_training_frame(refit, model_config)
        if intrinsic_refit["label"].nunique() != 2:
            raise ValueError("Frozen intrinsic refit segment lacks both labels")
        refit_intrinsic_model = build_hgb(model_config)
        refit_intrinsic_model.fit(
            intrinsic_refit[model_config["features"]],
            intrinsic_refit["label"].to_numpy(),
        )
        june_intrinsic = refit_intrinsic_model.predict_proba(
            june[model_config["features"]]
        )[:, 1]
        june_probability = gated_residual(
            june, june_reference, june_intrinsic, alpha
        )

    june_top_k = top_k_mask(june, june_probability, may_budget)
    june_positive_budget = top_k_mask(june, june_probability, int(y_june.sum()))
    reference_budget = top_k_mask(june, june_probability, args.reference_budget)
    june_output = june[
        [
            "token_address",
            "deployer",
            "t_decision",
            "label",
            "target_memory_segment",
        ]
    ].copy()
    june_output["memory_probability"] = june_reference
    june_output["probability"] = june_probability
    june_output["selected_top_may_positive_budget"] = june_top_k
    june_output.to_parquet(june_predictions_path, index=False)

    summary["protocol"]["june_loaded_after_frozen_candidate_written"] = True
    summary["rows"].update(
        {
            "refit_sample": len(refit),
            "refit_sample_positives": int(refit["label"].sum()),
            "june_complete": len(june),
            "june_positives": int(y_june.sum()),
        }
    )
    summary["june_frozen"] = {
        "reference_source": june_reference_source,
        "pr_auc": safe_ap(y_june, june_probability),
        "memory_reference_pr_auc": safe_ap(y_june, june_reference),
        "top_may_positive_budget": binary_metrics(y_june, june_top_k),
        "segments_top_may_positive_budget": segment_metrics(
            june, june_probability, june_top_k
        ),
        "top_test_positive_count_diagnostic": {
            "note": (
                "Ranking diagnostic only; June positive count is not an "
                "operational input."
            ),
            **binary_metrics(y_june, june_positive_budget),
        },
        "fixed_public_reference_budget": {
            "budget": args.reference_budget,
            **binary_metrics(y_june, reference_budget),
        },
        "weekly_top_may_positive_budget": weekly_metrics(
            june, june_probability, june_top_k
        ),
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    joblib.dump(
        {
            "frozen_candidate": frozen,
            "refit_reference_model": refit_reference_model,
            "refit_intrinsic_model": refit_intrinsic_model,
        },
        args.output_dir / "frozen_refit_bundle.joblib",
    )

    june_result = summary["june_frozen"]
    top = june_result["top_may_positive_budget"]
    unseen = june_result["segments_top_may_positive_budget"]["unseen"]
    with args.report.open("a", encoding="utf-8") as report_file:
        report_file.write(
            "\n## Frozen June (loaded from the existing May contract)\n\n"
            f"- PR-AUC: **{june_result['pr_auc']:.6f}** "
            f"(memory reference {june_result['memory_reference_pr_auc']:.6f}).\n"
            f"- Top-{may_budget}: {top['true_positives']} TP, precision "
            f"{top['precision']:.6f}, recall {top['recall']:.6f}, "
            f"F1 {top['f1']:.6f}.\n"
            f"- Unseen segment PR-AUC: **{unseen['pr_auc']:.6f}**.\n"
        )
    print(json.dumps(summary["june_frozen"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        type=pathlib.Path,
        default=pathlib.Path(
            "artifacts/features/intrinsic_history_features.parquet"
        ),
    )
    parser.add_argument(
        "--memory-predictions-dir",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/models/memory_baseline"),
        help=(
            "Optional frozen memory baseline predictions. If absent, the "
            "reference HGB is trained here."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/models/intrinsic_residual"),
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=pathlib.Path("reports/intrinsic_residual.md"),
    )
    parser.add_argument("--training-negative-rate", type=float, default=0.05)
    parser.add_argument("--reference-budget", type=int, default=7330)
    parser.add_argument(
        "--run-frozen-june",
        action="store_true",
        help="Load complete June after the May candidate has been frozen.",
    )
    args = parser.parse_args()

    if not args.features.exists():
        raise FileNotFoundError(args.features)
    if args.training_negative_rate != 0.05:
        raise ValueError("The deterministic SQL sampler is frozen at 5%")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.run_frozen_june:
        run_frozen_june(args)
        return

    con = duckdb.connect()
    train = load_period(
        con, args.features, TRAIN_START, MAY_START, sample_negatives=True
    )
    may = load_period(
        con, args.features, MAY_START, JUNE_START, sample_negatives=False
    )
    if train["label"].nunique() != 2:
        raise ValueError("Training sample must contain both labels")
    if may["label"].nunique() != 2:
        raise ValueError("Complete May must contain both labels")
    y_train = train["label"].to_numpy()
    y_may = may["label"].to_numpy()
    may_budget = int(y_may.sum())

    may_reference_path = args.memory_predictions_dir / "may_predictions.parquet"
    may_reference, reference_model, reference_source = reference_probability(
        train=train,
        evaluation=may,
        external_path=may_reference_path,
    )
    reference_row = score_candidate(
        name="memory_reference",
        model_name="memory_reference",
        alpha=0.0,
        frame=may,
        probability=may_reference,
        budget=may_budget,
    )

    fitted: dict[str, Pipeline] = {}
    may_model_probability: dict[str, np.ndarray] = {}
    candidate_rows = [reference_row]
    candidate_probability: dict[str, np.ndarray] = {
        "memory_reference": may_reference
    }
    for config in MODEL_CONFIGS:
        model_train = model_training_frame(train, config)
        if model_train["label"].nunique() != 2:
            raise ValueError(
                f"Training segment for {config['name']} lacks both labels"
            )
        model = build_hgb(config)
        model.fit(
            model_train[config["features"]],
            model_train["label"].to_numpy(),
        )
        intrinsic_probability = model.predict_proba(
            may[config["features"]]
        )[:, 1]
        fitted[config["name"]] = model
        may_model_probability[config["name"]] = intrinsic_probability
        for alpha in RESIDUAL_ALPHAS:
            name = f"{config['name']}__unseen_alpha_{alpha:.2f}"
            probability = gated_residual(
                may, may_reference, intrinsic_probability, alpha
            )
            row = score_candidate(
                name=name,
                model_name=config["name"],
                alpha=alpha,
                frame=may,
                probability=probability,
                budget=may_budget,
            )
            row["training_segment"] = config.get("train_segment", "all")
            row["training_rows"] = len(model_train)
            row["training_positives"] = int(model_train["label"].sum())
            candidate_rows.append(row)
            candidate_probability[name] = probability

    # Intrinsic changes are admitted only when the complete-May ranking and
    # the intended cold-start segment both improve over the memory reference.
    admissible = [reference_row]
    for row in candidate_rows[1:]:
        if (
            row["pr_auc"]
            >= reference_row["pr_auc"] + MIN_OVERALL_AP_GAIN
            and row["unseen_pr_auc"]
            >= reference_row["unseen_pr_auc"] + MIN_UNSEEN_AP_GAIN
            and row["early_may_unseen_pr_auc"]
            >= reference_row["early_may_unseen_pr_auc"]
            and row["late_may_unseen_pr_auc"]
            >= reference_row["late_may_unseen_pr_auc"]
        ):
            admissible.append(row)
    selected_row = max(
        admissible,
        key=lambda row: (
            row["pr_auc"],
            row["unseen_pr_auc"],
            row["top_positive_budget"]["f1"],
            row["name"],
        ),
    )
    selected_name = selected_row["name"]
    selected_probability = candidate_probability[selected_name]
    selected_threshold = selected_row["best_f1_operating_point"]["threshold"]
    may_top_k = top_k_mask(may, selected_probability, may_budget)

    may_output = may[
        [
            "token_address",
            "deployer",
            "t_decision",
            "label",
            "target_memory_segment",
        ]
    ].copy()
    may_output["memory_probability"] = may_reference
    may_output["probability"] = selected_probability
    may_output["selected_top_positive_budget"] = may_top_k
    may_output["selected_f1_threshold"] = (
        selected_probability >= selected_threshold
    )
    may_output.to_parquet(args.output_dir / "may_predictions.parquet", index=False)

    selected_config = next(
        (
            config
            for config in MODEL_CONFIGS
            if config["name"] == selected_row["model_name"]
        ),
        None,
    )
    frozen_candidate = {
        "selected_name": selected_name,
        "model_name": selected_row["model_name"],
        "alpha": selected_row["alpha"],
        "may_positive_budget": may_budget,
        "reference_config": dict(REFERENCE_CONFIG),
        "model_config": (
            dict(selected_config) if selected_config is not None else None
        ),
        "training_segment": (
            selected_config.get("train_segment", "all")
            if selected_config is not None
            else "all"
        ),
        "features": (
            selected_config["features"]
            if selected_config is not None
            else REFERENCE_FEATURES
        ),
        "may_pr_auc": selected_row["pr_auc"],
        "may_unseen_pr_auc": selected_row["unseen_pr_auc"],
        "may_reference_pr_auc": reference_row["pr_auc"],
        "may_reference_unseen_pr_auc": reference_row["unseen_pr_auc"],
        "june_used_for_selection": False,
    }
    (args.output_dir / "frozen_candidate.json").write_text(
        json.dumps(frozen_candidate, indent=2), encoding="utf-8"
    )

    summary: dict[str, Any] = {
        "protocol": {
            "candidate_train": [TRAIN_START, MAY_START],
            "may_complete_selection": [MAY_START, JUNE_START],
            "june_frozen_test": [JUNE_START, TEST_END],
            "training_negative_sampling_rate": args.training_negative_rate,
            "evaluation_negative_sampling_rate": 1.0,
            "same_second_history": "excluded",
            "high_cardinality_encoding": (
                "strict prior counts/recencies only; no global or fold-leaky "
                "target encoding"
            ),
            "residual_gate": (
                "memory score unchanged when target_memory_segment=1; "
                "intrinsic blend only when segment=0"
            ),
            "admission": (
                "complete-May overall and unseen PR-AUC improve by at least "
                "0.0005, and early/late-May unseen PR-AUC are each no worse "
                "than the memory reference"
            ),
            "may_stability_split": [MAY_START, MAY_MID, JUNE_START],
            "june_loaded_after_frozen_candidate_written": args.run_frozen_june,
        },
        "reference_source": reference_source,
        "rows": {
            "train_sample": len(train),
            "train_sample_positives": int(y_train.sum()),
            "may_complete": len(may),
            "may_positives": may_budget,
        },
        "candidate_results_may": candidate_rows,
        "admissible_candidates": [row["name"] for row in admissible],
        "selected_candidate": frozen_candidate,
    }

    final_bundle: dict[str, Any] = {
        "frozen_candidate": frozen_candidate,
        "may_reference_model": reference_model,
        "may_intrinsic_model": (
            fitted[selected_config["name"]]
            if selected_config is not None
            else None
        ),
    }

    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    joblib.dump(final_bundle, args.output_dir / "model_bundle.joblib")

    lines = [
        "# Intrinsic cold-start residual",
        "",
        "All identity and metadata histories are strict `< t_decision`; all "
        "same-second events are excluded. Model and residual alpha selection "
        "use complete May only.",
        "",
        "| candidate | alpha | May PR-AUC | unseen PR-AUC | top-K F1 | admitted |",
        "|---|---:|---:|---:|---:|---|",
    ]
    admitted_names = {row["name"] for row in admissible}
    for row in candidate_rows:
        lines.append(
            f"| {row['name']} | {row['alpha']:.2f} | {row['pr_auc']:.6f} | "
            f"{row['unseen_pr_auc']:.6f} | "
            f"{row['top_positive_budget']['f1']:.6f} | "
            f"{'yes' if row['name'] in admitted_names else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"Frozen May-selected candidate: **{selected_name}**.",
            "",
            "Raw creator, create-user, fee-payer, name, symbol, and URI host "
            "categories are not label encoded. Their model inputs are causal "
            "prior counts, target-buy counts, recencies, and evidence rates.",
        ]
    )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
