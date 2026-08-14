"""Validate the prediction/model contract used by downstream replays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "artifacts/models/selection_model"
TOP_K = (4195, 5077, 7330)


def rank_mask(frame: pd.DataFrame, score: np.ndarray, k: int) -> np.ndarray:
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


def validate_period(path: Path, result: dict, period: str) -> dict:
    frame = pq.read_table(path).to_pandas()
    required = {
        "token_address",
        "t_decision",
        "label",
        "score",
        "probability",
        "selected_online_threshold",
        "selected_top4195_diagnostic",
        "selected_top5077_diagnostic",
        "selected_top7330_diagnostic",
    }
    if period == "june":
        required.update(
            {"deployer", "selected_top4195", "selected_top5077", "selected_top7330"}
        )
    missing = sorted(required - set(frame.columns))
    if missing:
        raise AssertionError(f"{period}: missing prediction columns {missing}")
    if len(frame) != int(result["rows"]):
        raise AssertionError(f"{period}: row count mismatch")
    if frame["token_address"].duplicated().any():
        raise AssertionError(f"{period}: duplicate token addresses")
    numeric = [
        "score",
        "probability",
        "base_champion_score",
        "specialist_probability",
    ]
    bad = {
        column: int((~np.isfinite(frame[column].to_numpy(float))).sum())
        for column in numeric
    }
    if any(bad.values()):
        raise AssertionError(f"{period}: non-finite values {bad}")
    expected_probability = 1.0 / (1.0 + np.exp(-frame["score"].to_numpy(float)))
    probability_error = float(
        np.max(np.abs(expected_probability - frame["probability"].to_numpy(float)))
    )
    if probability_error > 1e-14:
        raise AssertionError(f"{period}: probability transform mismatch")
    threshold = float(result["may_threshold_operating_point"]["score_threshold"])
    online = frame["score"].to_numpy(float) >= threshold
    if not np.array_equal(online, frame["selected_online_threshold"].to_numpy(bool)):
        raise AssertionError(f"{period}: online threshold flag mismatch")
    if int(online.sum()) != int(result["may_threshold_operating_point"]["selected"]):
        raise AssertionError(f"{period}: online selected count mismatch")
    label = frame["label"].to_numpy(np.int8)
    if int(label[online].sum()) != int(
        result["may_threshold_operating_point"]["true_positives"]
    ):
        raise AssertionError(f"{period}: online TP mismatch")
    flag_mismatches = {}
    for k in TOP_K:
        expected = rank_mask(frame, frame["score"].to_numpy(float), k)
        diagnostic = frame[f"selected_top{k}_diagnostic"].to_numpy(bool)
        flag_mismatches[f"top{k}"] = int(np.sum(expected != diagnostic))
        if flag_mismatches[f"top{k}"]:
            raise AssertionError(f"{period}: top-{k} flag mismatch")
        if int(label[expected].sum()) != int(
            result[f"top{k}_diagnostic"]["true_positives"]
        ):
            raise AssertionError(f"{period}: top-{k} TP mismatch")
    pr_auc = float(average_precision_score(label, frame["score"].to_numpy(float)))
    if not np.isclose(pr_auc, result["pr_auc"], rtol=0.0, atol=1e-12):
        raise AssertionError(f"{period}: PR-AUC mismatch {pr_auc}")
    return {
        "rows": len(frame),
        "positives": int(label.sum()),
        "pr_auc": pr_auc,
        "invalid_numeric": bad,
        "maximum_probability_error": probability_error,
        "flag_mismatches": flag_mismatches,
        "required_columns_present": sorted(required),
    }


def _assert_float(actual: float, expected: float, label: str) -> None:
    if not np.isclose(float(actual), float(expected), rtol=0.0, atol=1e-12):
        raise AssertionError(f"{label}: {actual} != {expected}")


def validate_stability(model_dir: Path, metrics: dict) -> dict:
    """Recompute the post-freeze reranker-vs-base daily/weekly evidence."""

    path = model_dir / "stability_diagnostic.json"
    stability = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "purpose",
        "weekly",
        "daily",
        "days_improved",
        "days_total",
        "median_delta",
        "min_delta",
        "max_delta",
    }
    if set(stability) != required:
        raise AssertionError(
            "stability diagnostic schema mismatch: "
            f"missing={sorted(required - set(stability))}, "
            f"extra={sorted(set(stability) - required)}"
        )
    if stability["purpose"] != "post-freeze reranker-vs-base stability description":
        raise AssertionError("stability diagnostic describes the wrong comparison")

    frame = pd.read_parquet(
        model_dir / "june_predictions.parquet",
        columns=["t_decision", "label", "score", "base_champion_score"],
    )
    dates = pd.to_datetime(frame["t_decision"], unit="s", utc=True)
    label = frame["label"].to_numpy(np.int8)
    score = frame["score"].to_numpy(float)
    base_score = frame["base_champion_score"].to_numpy(float)
    row_index = pd.Series(np.arange(len(frame)))

    def recompute(keys, names, key_name: str) -> list[dict]:
        rows = []
        for name, indices in row_index.groupby(keys):
            index = indices.to_numpy()
            candidate_ap = float(average_precision_score(label[index], score[index]))
            base_ap = float(average_precision_score(label[index], base_score[index]))
            rows.append(
                {
                    key_name: names(name),
                    "rows": len(index),
                    "positives": int(label[index].sum()),
                    "pr_auc": candidate_ap,
                    "base_pr_auc": base_ap,
                    "delta": candidate_ap - base_ap,
                }
            )
        return rows

    iso = dates.dt.isocalendar()
    expected_weekly = recompute(
        [iso["year"].to_numpy(), iso["week"].to_numpy()],
        lambda name: f"{int(name[0])}-W{int(name[1]):02d}",
        "week",
    )
    expected_daily = recompute(
        dates.dt.strftime("%Y-%m-%d"), lambda name: str(name), "day"
    )

    def compare_rows(actual: list[dict], expected: list[dict], key: str) -> None:
        if len(actual) != len(expected):
            raise AssertionError(f"stability {key} slice count mismatch")
        for observed, recalculated in zip(actual, expected, strict=True):
            for field in (key, "rows", "positives"):
                if observed[field] != recalculated[field]:
                    raise AssertionError(f"stability {key} {field} mismatch")
            for field in ("pr_auc", "base_pr_auc", "delta"):
                _assert_float(
                    observed[field],
                    recalculated[field],
                    f"stability {observed[key]} {field}",
                )

    compare_rows(stability["weekly"], expected_weekly, "week")
    compare_rows(stability["daily"], expected_daily, "day")
    deltas = np.asarray([row["delta"] for row in expected_daily], dtype=float)
    summary = {
        "days_improved": int(np.sum(deltas > 0)),
        "days_total": len(deltas),
        "median_delta": float(np.median(deltas)),
        "min_delta": float(np.min(deltas)),
        "max_delta": float(np.max(deltas)),
    }
    for field in ("days_improved", "days_total"):
        if int(stability[field]) != summary[field]:
            raise AssertionError(f"stability {field} mismatch")
    for field in ("median_delta", "min_delta", "max_delta"):
        _assert_float(stability[field], summary[field], f"stability {field}")

    june_metrics = metrics["june_forward"]
    compare_rows(june_metrics["weekly"], stability["weekly"], "week")
    compare_rows(june_metrics["daily"], stability["daily"], "day")
    for field in summary:
        if field in ("days_improved", "days_total"):
            if int(june_metrics["daily_stability"][field]) != summary[field]:
                raise AssertionError(f"metrics daily_stability {field} mismatch")
        else:
            _assert_float(
                june_metrics["daily_stability"][field],
                summary[field],
                f"metrics daily_stability {field}",
            )
    return {
        "schema": sorted(required),
        "weekly_slices": len(expected_weekly),
        "daily_slices": len(expected_daily),
        **summary,
        "matches_predictions_and_metrics": True,
    }


def compare_stability(model_dir: Path, reference_dir: Path) -> dict:
    actual = json.loads(
        (model_dir / "stability_diagnostic.json").read_text(encoding="utf-8")
    )
    reference = json.loads(
        (reference_dir / "stability_diagnostic.json").read_text(encoding="utf-8")
    )
    if set(actual) != set(reference) or actual["purpose"] != reference["purpose"]:
        raise AssertionError("stability equivalence schema/purpose mismatch")
    maximum_deltas = {}
    for period, key in (("weekly", "week"), ("daily", "day")):
        if len(actual[period]) != len(reference[period]):
            raise AssertionError(f"stability equivalence {period} length mismatch")
        numeric_deltas = []
        for left, right in zip(actual[period], reference[period], strict=True):
            for field in (key, "rows", "positives"):
                if left[field] != right[field]:
                    raise AssertionError(
                        f"stability equivalence {period} {field} mismatch"
                    )
            numeric_deltas.extend(
                abs(float(left[field]) - float(right[field]))
                for field in ("pr_auc", "base_pr_auc", "delta")
            )
        maximum_deltas[period] = max(numeric_deltas, default=0.0)
        if maximum_deltas[period] > 1e-12:
            raise AssertionError(f"stability equivalence {period} values differ")
    summary_deltas = {}
    for field in ("days_improved", "days_total"):
        if int(actual[field]) != int(reference[field]):
            raise AssertionError(f"stability equivalence {field} differs")
    for field in ("median_delta", "min_delta", "max_delta"):
        summary_deltas[field] = abs(float(actual[field]) - float(reference[field]))
        if summary_deltas[field] > 1e-12:
            raise AssertionError(f"stability equivalence {field} differs")
    return {
        "reference_dir": reference_dir.name,
        "schema_and_purpose_equal": True,
        "weekly_maximum_numeric_delta": maximum_deltas["weekly"],
        "daily_maximum_numeric_delta": maximum_deltas["daily"],
        "summary_absolute_deltas": summary_deltas,
        "days_improved": int(actual["days_improved"]),
        "days_total": int(actual["days_total"]),
        "median_delta": float(actual["median_delta"]),
    }


def compare_model_outputs(model_dir: Path, reference_dir: Path) -> dict:
    periods = {}
    flag_columns = [
        "selected_online_threshold",
        "selected_top4195_diagnostic",
        "selected_top5077_diagnostic",
        "selected_top7330_diagnostic",
    ]
    numeric_columns = ["score", "probability", "specialist_probability"]
    for period in ("may", "june"):
        left = pd.read_parquet(model_dir / f"{period}_predictions.parquet")
        right = pd.read_parquet(reference_dir / f"{period}_predictions.parquet")
        if len(left) != len(right) or not np.array_equal(
            left["token_address"].to_numpy(), right["token_address"].to_numpy()
        ):
            raise AssertionError(f"{period} prediction row alignment differs")
        numeric_deltas = {
            column: float(
                np.max(
                    np.abs(
                        left[column].to_numpy(float)
                        - right[column].to_numpy(float)
                    )
                )
            )
            for column in numeric_columns
        }
        flag_mismatches = {
            column: int(
                np.sum(
                    left[column].to_numpy(bool) != right[column].to_numpy(bool)
                )
            )
            for column in flag_columns
        }
        if any(value > 1e-12 for value in numeric_deltas.values()):
            raise AssertionError(f"{period} equivalent prediction values differ")
        if any(flag_mismatches.values()):
            raise AssertionError(f"{period} equivalent prediction flags differ")
        periods[period] = {
            "rows": len(left),
            "maximum_numeric_deltas": numeric_deltas,
            "flag_mismatches": flag_mismatches,
        }

    left_metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    right_metrics = json.loads(
        (reference_dir / "metrics.json").read_text(encoding="utf-8")
    )
    metric_paths = {
        "may_pr_auc": ("may_selection", "pr_auc"),
        "june_pr_auc": ("june_forward", "pr_auc"),
        "june_online_true_positives": (
            "june_forward",
            "may_threshold_operating_point",
            "true_positives",
        ),
        "june_top5077_true_positives": (
            "june_forward",
            "top5077_diagnostic",
            "true_positives",
        ),
    }
    metric_deltas = {}
    for label, path in metric_paths.items():
        left_value: Any = left_metrics
        right_value: Any = right_metrics
        for key in path:
            left_value = left_value[key]
            right_value = right_value[key]
        metric_deltas[label] = float(left_value) - float(right_value)
        if abs(metric_deltas[label]) > 1e-12:
            raise AssertionError(f"equivalent metric {label} differs")
    return {
        "reference_dir": reference_dir.name,
        "predictions": periods,
        "metric_deltas": metric_deltas,
        "stability": compare_stability(model_dir, reference_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--equivalent-to", type=Path)
    args = parser.parse_args()
    metrics = json.loads((args.model_dir / "metrics.json").read_text())
    threshold = float(metrics["model"]["may_score_threshold"])
    # Attach the one shared threshold locally so each period audit is standalone.
    for key in ("may_selection", "june_forward"):
        metrics[key]["may_threshold_operating_point"]["score_threshold"] = threshold
    report = {
        "model_dir": str(args.model_dir.resolve()),
        "may": validate_period(
            args.model_dir / "may_predictions.parquet",
            metrics["may_selection"],
            "may",
        ),
        "june": validate_period(
            args.model_dir / "june_predictions.parquet",
            metrics["june_forward"],
            "june",
        ),
        "stability": validate_stability(args.model_dir, metrics),
    }
    if args.equivalent_to:
        report["model_equivalence"] = compare_model_outputs(
            args.model_dir, args.equivalent_to
        )
    bundle = joblib.load(args.model_dir / "model_bundle.joblib")
    required_models = {
        "classifier05",
        "classifier20",
        "classifier20_recent",
        "ranker6h",
        "known_deployer_specialist",
    }
    present = set(bundle.get("models", {}))
    if not required_models.issubset(present):
        raise AssertionError(f"model bundle missing {sorted(required_models - present)}")
    if "scoring_gap" not in bundle:
        raise AssertionError("model bundle missing scoring-gap calibrator")
    recipe_path = json.loads((args.model_dir / "scoring_recipe.json").read_text())
    if bundle.get("recipe") != recipe_path:
        raise AssertionError("model bundle recipe differs from scoring_recipe.json")
    report["model_bundle"] = {
        "required_models_present": sorted(required_models),
        "scoring_gap_calibrator_present": True,
        "recipe_matches_scoring_recipe": True,
    }
    destination = args.output or args.model_dir / "contract_validation.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
