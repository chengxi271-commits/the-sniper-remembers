"""Score the frozen champion from rebuilt deployment-time features.

Model selection and the May reranker gate are already frozen experiments.  This
entry point therefore does not fit a model or reopen that gate.  It verifies the
fresh May row universe against the frozen May predictions, applies the frozen
refit bundle once to June, and fills the prediction artifacts expected by the
public diagnostics and economic replays.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import train_known_deployer_reranker as reranker
import train_selection_model as selection


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "artifacts/features/intrinsic_history_features.parquet"
DEFAULT_FINAL_DIR = ROOT / "artifacts/models/selection_model"
DEFAULT_BASE_DIR = ROOT / "artifacts/models/selection_model_base"
TOP_K = (4195, 5077, 7330)
# Serialized LightGBM predictions can differ at the last native floating-point
# digits across Linux/Windows builds.  This tolerance applies only to reported
# PR-AUC values; row identity and every frozen cohort/TP count remain exact.
AP_ATOL = 1e-7


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen contract file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_contract(output_dir: Path, bundle: dict[str, Any]) -> dict[str, Any]:
    """Load, but never rewrite, the compact authoritative contract."""

    contract = {
        "metrics": read_json(output_dir / "metrics.json"),
        "recipe": read_json(output_dir / "scoring_recipe.json"),
        "gate": read_json(output_dir / "may_gate.json"),
        "june": read_json(output_dir / "frozen_june_result.json"),
    }
    if contract["metrics"].get("model") != contract["recipe"]:
        raise ValueError("metrics.json model and scoring_recipe.json disagree")
    if bundle.get("recipe") != contract["recipe"]:
        raise ValueError("Frozen bundle recipe and compact scoring recipe disagree")

    required_models = {
        "classifier05",
        "classifier20",
        "classifier20_recent",
        "ranker6h",
        "known_deployer_specialist",
    }
    models = bundle.get("models", {})
    missing_models = sorted(required_models - set(models))
    if missing_models:
        raise ValueError(f"Frozen bundle is missing models: {missing_models}")
    if list(bundle.get("features", [])) != selection.FEATURES:
        raise ValueError("Frozen base feature order differs from the scoring code")
    gap = bundle.get("scoring_gap", {})
    if list(gap.get("features", [])) != reranker.FEATURES:
        raise ValueError("Frozen specialist feature order differs from the scoring code")
    selected = contract["gate"].get("selected")
    if not selected or not selected.get("passes_gate"):
        raise ValueError("Compact contract does not contain an admitted May reranker")
    if gap.get("frozen_candidate") != selected:
        raise ValueError("Frozen bundle candidate and compact May gate disagree")
    return contract


def load_identity_period(features: Path, start: int, end: int) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute(
            """
            SELECT token_address, t_decision, label::TINYINT AS label,
                   target_previously_selected_deployer::TINYINT
                     AS target_memory_segment
            FROM read_parquet(?)
            WHERE t_decision >= ? AND t_decision < ?
            ORDER BY t_decision, token_address
            """,
            [str(features.resolve()), start, end],
        ).fetchdf()
    finally:
        con.close()


def assert_identity(fresh: pd.DataFrame, frozen: pd.DataFrame, period: str) -> None:
    identity = ["token_address", "t_decision", "label", "target_memory_segment"]
    missing = sorted(set(identity) - set(frozen.columns))
    if missing:
        raise ValueError(f"Frozen {period} predictions miss identity columns: {missing}")
    if len(fresh) != len(frozen):
        raise ValueError(
            f"{period} row count differs: fresh={len(fresh)}, frozen={len(frozen)}"
        )
    for column in identity:
        if not np.array_equal(fresh[column].to_numpy(), frozen[column].to_numpy()):
            raise ValueError(f"Fresh and frozen {period} row identity differs: {column}")


def top_flags(frame: pd.DataFrame, score: np.ndarray) -> dict[int, np.ndarray]:
    return {k: reranker.top_mask(frame, score, k) for k in TOP_K}


def set_score_columns(
    frame: pd.DataFrame,
    score: np.ndarray,
    threshold: float,
    *,
    include_aliases: bool,
    final_transform: bool,
) -> pd.DataFrame:
    result = frame.copy()
    result["score"] = score
    sigmoid = reranker.sigmoid if final_transform else selection.sigmoid
    result["probability"] = sigmoid(score)
    result["selected_online_threshold"] = score >= threshold
    for k, selected in top_flags(result, score).items():
        result[f"selected_top{k}_diagnostic"] = selected
        if include_aliases or f"selected_top{k}" in result.columns:
            result[f"selected_top{k}"] = selected
    return result


def core_metrics(
    frame: pd.DataFrame, score: np.ndarray, threshold: float
) -> dict[str, Any]:
    label = frame["label"].to_numpy(np.int8)
    known = frame["target_memory_segment"].to_numpy(np.int8) == 1
    online = score >= threshold
    result: dict[str, Any] = {
        "rows": len(frame),
        "positives": int(label.sum()),
        "pr_auc": float(average_precision_score(label, score)),
        "known_pr_auc": float(average_precision_score(label[known], score[known])),
        "unseen_pr_auc": float(
            average_precision_score(label[~known], score[~known])
        ),
        "may_threshold_operating_point": reranker.binary_metrics(label, online),
    }
    for k, selected in top_flags(frame, score).items():
        result[f"top{k}_diagnostic"] = reranker.binary_metrics(label, selected)
    return result


def assert_close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(float(actual), float(expected), rtol=0.0, atol=AP_ATOL):
        raise ValueError(f"{label} differs: observed={actual}, frozen={expected}")


def validate_core(
    observed: dict[str, Any], expected: dict[str, Any], label: str
) -> None:
    for key in ("rows", "positives"):
        if int(observed[key]) != int(expected[key]):
            raise ValueError(
                f"{label} {key} differs: observed={observed[key]}, frozen={expected[key]}"
            )
    for cohort in ("may_threshold_operating_point",) + tuple(
        f"top{k}_diagnostic" for k in TOP_K
    ):
        for key in ("selected", "true_positives"):
            if int(observed[cohort][key]) != int(expected[cohort][key]):
                raise ValueError(
                    f"{label} {cohort} {key} differs: "
                    f"observed={observed[cohort][key]}, frozen={expected[cohort][key]}"
                )
    for key in ("pr_auc", "known_pr_auc", "unseen_pr_auc"):
        assert_close(observed[key], expected[key], f"{label} {key}")


def validate_base_may(
    observed: dict[str, Any], gate_reference: dict[str, Any]
) -> None:
    threshold = observed["may_threshold_operating_point"]
    if int(threshold["selected"]) != reranker.MAY_BUDGET:
        raise ValueError("Frozen base May threshold no longer selects the May budget")
    if int(threshold["true_positives"]) != int(gate_reference["top5077_tp"]):
        raise ValueError("Frozen base May threshold TP differs from the May gate")
    top = observed["top5077_diagnostic"]
    if int(top["selected"]) != reranker.MAY_BUDGET or int(
        top["true_positives"]
    ) != int(gate_reference["top5077_tp"]):
        raise ValueError("Frozen base May top-5077 cohort differs from the May gate")
    mapping = {
        "pr_auc": "ap_all",
        "known_pr_auc": "ap_known",
        "unseen_pr_auc": "ap_unseen",
    }
    for actual_key, frozen_key in mapping.items():
        assert_close(
            observed[actual_key],
            gate_reference[frozen_key],
            f"base May {actual_key}",
        )


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def copy_bundle(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return
    temporary = destination.with_name(destination.name + ".part")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def ensure_importance(bundle: dict[str, Any], output_dir: Path) -> None:
    models = bundle["models"]
    base_path = output_dir / "feature_importance.csv"
    if not base_path.exists():
        base_models = {
            name: models[name]
            for name in ("classifier05", "classifier20", "classifier20_recent", "ranker6h")
        }
        selection.combined_importance(base_models).to_csv(base_path, index=False)
    specialist_path = output_dir / "specialist_feature_importance.csv"
    if not specialist_path.exists():
        model = models["known_deployer_specialist"]
        importance = pd.DataFrame(
            {
                "feature": reranker.FEATURES,
                "gain": model.booster_.feature_importance(importance_type="gain"),
            }
        ).sort_values(["gain", "feature"], ascending=[False, True])
        importance["gain_share"] = importance["gain"] / importance["gain"].sum()
        importance.to_csv(specialist_path, index=False)


def align_existing_intrinsic(june: pd.DataFrame) -> np.ndarray | None:
    path = ROOT / "artifacts/models/intrinsic_residual/june_frozen_predictions.parquet"
    if not path.exists():
        return None
    reference = pd.read_parquet(path, columns=["token_address", "probability"])
    aligned = june[["token_address"]].merge(
        reference, on="token_address", how="left", validate="one_to_one", sort=False
    )
    if aligned["probability"].isna().any():
        raise ValueError("Existing intrinsic predictions do not cover fresh June rows")
    return aligned["probability"].to_numpy(float)


def build_base_may(
    frozen_may: pd.DataFrame, threshold: float
) -> tuple[pd.DataFrame, np.ndarray]:
    required = {"base_champion_score", "score", "specialist_probability"}
    missing = sorted(required - set(frozen_may.columns))
    if missing:
        raise ValueError(f"Frozen May predictions miss champion columns: {missing}")
    base_score = frozen_may["base_champion_score"].to_numpy(float)
    base = frozen_may.drop(
        columns=["base_champion_score", "specialist_probability"]
    )
    base = set_score_columns(
        base,
        base_score,
        threshold,
        include_aliases=False,
        final_transform=False,
    )
    return base, base_score


def score_june(
    features: Path,
    bundle: dict[str, Any],
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    selection.FEATURE_PATH = features
    con = duckdb.connect()
    try:
        june = selection.load_period(
            con, selection.JUNE_START, selection.TEST_END, None
        )
    finally:
        con.close()

    models = bundle["models"]
    raw = selection.classifier_score(
        june,
        models["classifier05"],
        models["classifier20"],
        models["classifier20_recent"],
    )
    ranker_score = models["ranker6h"].predict(june[selection.FEATURES])
    base_score, _ = selection.selection_score(
        raw, ranker_score, bundle["may_calibrator"]
    )

    identity = [
        "token_address",
        "deployer",
        "t_decision",
        "label",
        "target_memory_segment",
    ]
    base = june[identity].copy()
    old_intrinsic = align_existing_intrinsic(june)
    if old_intrinsic is not None:
        base["existing_intrinsic_probability"] = old_intrinsic
    base["classifier_logit_mean"] = raw
    base["ranker_score"] = ranker_score
    base = set_score_columns(
        base,
        base_score,
        threshold,
        include_aliases=True,
        final_transform=False,
    )

    # The frozen specialist used the historical host/name/symbol metadata flag;
    # the base branch used the four-channel union.  Preserve both fitted schemas.
    metadata_flag = np.maximum.reduce(
        [
            june["uri_host_target_prior_buys"].to_numpy(float),
            june["name_target_prior_buys"].to_numpy(float),
            june["symbol_target_prior_buys"].to_numpy(float),
        ]
    )
    june["metadata_target_without_fee_payer"] = (
        (metadata_flag > 0)
        & (june["fee_payer_target_prior_buys"].to_numpy(float) == 0)
    ).astype(np.int8)
    specialist = models["known_deployer_specialist"].predict_proba(
        june[reranker.FEATURES]
    )[:, 1]
    selected_name = bundle["scoring_gap"]["frozen_candidate"]["name"]
    weight = float(selected_name.rsplit("_", 1)[1])
    final_score = reranker.apply_frozen_reranker(
        june,
        base_score,
        specialist,
        bundle["scoring_gap"]["may_calibrator"],
        weight,
    )
    known = june["target_memory_segment"].to_numpy(np.int8) == 1
    if not np.array_equal(final_score[~known], base_score[~known]):
        raise ValueError("Frozen reranker changed unseen-deployer scores")
    final = base.copy()
    final["base_champion_score"] = base_score
    final["specialist_probability"] = specialist
    final = set_score_columns(
        final,
        final_score,
        threshold,
        include_aliases=True,
        final_transform=True,
    )
    return june, base, final, base_score, final_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument(
        "--frozen-bundle",
        type=Path,
        default=DEFAULT_FINAL_DIR / "model_bundle.joblib",
    )
    parser.add_argument(
        "--frozen-may-predictions",
        type=Path,
        default=DEFAULT_FINAL_DIR / "may_predictions.parquet",
    )
    parser.add_argument("--base-output-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FINAL_DIR)
    args = parser.parse_args()

    features = args.features.resolve()
    frozen_bundle = args.frozen_bundle.resolve()
    frozen_may_path = args.frozen_may_predictions.resolve()
    base_output = args.base_output_dir.resolve()
    output = args.output_dir.resolve()
    if base_output == output:
        raise ValueError("--base-output-dir and --output-dir must differ")
    for path in (features, frozen_bundle, frozen_may_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=True)
    base_output.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(frozen_bundle)
    contract = load_contract(output, bundle)
    threshold = float(contract["recipe"]["may_score_threshold"])

    frozen_may = pd.read_parquet(frozen_may_path)
    fresh_may_identity = load_identity_period(
        features, selection.MAY_START, selection.JUNE_START
    )
    assert_identity(fresh_may_identity, frozen_may, "May")
    del fresh_may_identity

    final_may_score = frozen_may["score"].to_numpy(float)
    expected_probability = reranker.sigmoid(final_may_score)
    if not np.allclose(
        frozen_may["probability"].to_numpy(float),
        expected_probability,
        rtol=0.0,
        atol=1e-14,
    ):
        raise ValueError("Frozen May probability transform differs from the score")
    final_may = set_score_columns(
        frozen_may,
        final_may_score,
        threshold,
        include_aliases=False,
        final_transform=True,
    )
    base_may, base_may_score = build_base_may(frozen_may, threshold)

    base_may_metrics = core_metrics(base_may, base_may_score, threshold)
    final_may_metrics = core_metrics(final_may, final_may_score, threshold)
    validate_base_may(base_may_metrics, contract["gate"]["reference"])
    validate_core(
        final_may_metrics, contract["metrics"]["may_selection"], "final May"
    )

    june, base_june, final_june, base_june_score, final_june_score = score_june(
        features, bundle, threshold
    )
    base_june_metrics = core_metrics(june, base_june_score, threshold)
    final_june_metrics = core_metrics(june, final_june_score, threshold)
    validate_core(
        base_june_metrics, contract["june"]["base_reference"], "base June"
    )
    validate_core(
        final_june_metrics, contract["metrics"]["june_forward"], "final June"
    )

    # Validation precedes publication: a drifted rebuild leaves no new prediction files.
    atomic_parquet(base_may, base_output / "may_predictions.parquet")
    atomic_parquet(base_june, base_output / "june_predictions.parquet")
    atomic_parquet(final_may, output / "may_predictions.parquet")
    atomic_parquet(final_june, output / "june_predictions.parquet")
    copy_bundle(frozen_bundle, output / "model_bundle.joblib")
    ensure_importance(bundle, output)

    print(
        json.dumps(
            {
                "mode": "score_frozen_champion_without_reopening_gate",
                "row_identity": {"may": len(final_may), "june": len(final_june)},
                "base": {
                    "may_pr_auc": base_may_metrics["pr_auc"],
                    "june_pr_auc": base_june_metrics["pr_auc"],
                    "june_online": base_june_metrics[
                        "may_threshold_operating_point"
                    ],
                    "june_top5077": base_june_metrics["top5077_diagnostic"],
                },
                "final": {
                    "may_pr_auc": final_may_metrics["pr_auc"],
                    "june_pr_auc": final_june_metrics["pr_auc"],
                    "june_online": final_june_metrics[
                        "may_threshold_operating_point"
                    ],
                    "june_top5077": final_june_metrics["top5077_diagnostic"],
                },
                "ap_absolute_tolerance": AP_ATOL,
                "row_and_cohort_counts_exact": True,
                "compact_contract_files_rewritten": False,
                "base_output_dir": str(base_output),
                "output_dir": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
