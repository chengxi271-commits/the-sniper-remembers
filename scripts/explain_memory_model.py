"""May-only permutation and empirical-rule explanation of the memory model.

Permutation importance is computed on a deterministic stratified May sample:
all positives plus a stable 5% hash sample of negatives. Negative rows receive
one common inverse-sampling weight so the represented population size exactly
matches complete May. No June row is read by this script.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import duckdb
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

try:
    from train_memory_baseline import (
        ALL_FEATURES,
        CANDIDATES,
        JUNE_START,
        MAY_START,
        RAW_FEATURES,
        add_engineered,
    )
except ModuleNotFoundError:  # Support ``python -m scripts.explain_memory_model``.
    from scripts.train_memory_baseline import (
        ALL_FEATURES,
        CANDIDATES,
        JUNE_START,
        MAY_START,
        RAW_FEATURES,
        add_engineered,
    )


EXPLANATION_FEATURES = [
    "target_previously_selected_deployer",
    "target_prior_buys",
    "seconds_since_target_buy",
    "target_selection_share",
    "target_prior_win_rate",
    "target_prior_roi_mean",
    "deployer_prior_launches",
]


def load_sample(
    con: duckdb.DuckDBPyConnection,
    path: pathlib.Path,
    negative_modulus: int,
    negative_buckets: int,
) -> tuple[pd.DataFrame, dict]:
    if not (0 < negative_buckets < negative_modulus):
        raise ValueError("negative_buckets must be between zero and modulus")
    total = con.execute(
        """
        SELECT count(*) AS rows, sum(label) AS positives
        FROM read_parquet(?)
        WHERE t_decision >= ? AND t_decision < ?
        """,
        [str(path.resolve()), MAY_START, JUNE_START],
    ).fetchone()
    columns = ", ".join(RAW_FEATURES)
    frame = con.execute(
        f"""
        SELECT token_address, deployer, t_decision, label, {columns}
        FROM read_parquet(?)
        WHERE t_decision >= ? AND t_decision < ?
          AND (label = 1 OR hash(token_address) % ? < ?)
        ORDER BY t_decision, token_address
        """,
        [
            str(path.resolve()),
            MAY_START,
            JUNE_START,
            negative_modulus,
            negative_buckets,
        ],
    ).fetchdf()
    sample_positives = int(frame["label"].sum())
    sample_negatives = len(frame) - sample_positives
    total_positives = int(total[1])
    total_negatives = int(total[0] - total[1])
    if sample_positives != total_positives:
        raise RuntimeError("stratified sample did not retain every May positive")
    negative_weight = total_negatives / sample_negatives
    frame["sample_weight"] = np.where(frame["label"] == 1, 1.0, negative_weight)
    represented = float(frame["sample_weight"].sum())
    if not np.isclose(represented, total[0]):
        raise RuntimeError("sample weights do not represent complete May")
    return add_engineered(frame), {
        "complete_may_rows": int(total[0]),
        "complete_may_positives": total_positives,
        "sample_rows": len(frame),
        "sample_positives": sample_positives,
        "sample_negatives": sample_negatives,
        "negative_weight": negative_weight,
        "represented_rows": represented,
        "hash_rule": f"all positives OR hash(token_address) % {negative_modulus} < {negative_buckets}",
    }


def permutation_importance(
    model,
    frame: pd.DataFrame,
    features: list[str],
    seed: int,
) -> tuple[float, pd.DataFrame]:
    x = frame[features].copy()
    y = frame["label"].to_numpy()
    weight = frame["sample_weight"].to_numpy(float)
    baseline_probability = model.predict_proba(x)[:, 1]
    baseline = float(
        average_precision_score(y, baseline_probability, sample_weight=weight)
    )
    rows = []
    for index, feature in enumerate(features):
        original = x[feature].copy()
        rng = np.random.default_rng(seed + 1009 * (index + 1))
        x[feature] = original.to_numpy()[rng.permutation(len(x))]
        probability = model.predict_proba(x)[:, 1]
        permuted = float(
            average_precision_score(y, probability, sample_weight=weight)
        )
        rows.append(
            {
                "feature": feature,
                "baseline_pr_auc": baseline,
                "permuted_pr_auc": permuted,
                "pr_auc_drop": baseline - permuted,
            }
        )
        x[feature] = original
    result = pd.DataFrame(rows).sort_values(
        ["pr_auc_drop", "feature"], ascending=[False, True], kind="mergesort"
    )
    result["rank"] = np.arange(1, len(result) + 1)
    return baseline, result


def make_bins(values: pd.Series, maximum_bins: int = 5) -> pd.Series:
    result = pd.Series("missing", index=values.index, dtype="object")
    finite = values.notna() & np.isfinite(values.astype(float))
    if not finite.any():
        return result
    observed = values.loc[finite].astype(float)
    unique = observed.nunique()
    if unique <= maximum_bins:
        result.loc[finite] = observed.map(lambda value: f"value={value:g}")
        return result
    quantiles = np.unique(
        np.quantile(observed, np.linspace(0, 1, maximum_bins + 1))
    )
    if len(quantiles) < 3:
        result.loc[finite] = "observed"
        return result
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    result.loc[finite] = pd.cut(
        observed, bins=quantiles, include_lowest=True, duplicates="drop"
    ).astype(str)
    return result


def weighted_bin_tables(
    frame: pd.DataFrame, model_features: list[str]
) -> tuple[pd.DataFrame, list[dict]]:
    tables = []
    summaries = []
    selected_explanation_features = [
        feature for feature in EXPLANATION_FEATURES if feature in model_features
    ]
    for feature in selected_explanation_features:
        bins = make_bins(frame[feature])
        work = pd.DataFrame(
            {
                "bin": bins,
                "label": frame["label"].to_numpy(),
                "weight": frame["sample_weight"].to_numpy(float),
            }
        )
        work["weighted_positive"] = work["label"] * work["weight"]
        table = (
            work.groupby("bin", sort=False, observed=True)
            .agg(
                sample_rows=("label", "size"),
                estimated_rows=("weight", "sum"),
                positives=("label", "sum"),
                weighted_positives=("weighted_positive", "sum"),
            )
            .reset_index()
        )
        table["estimated_buy_rate"] = (
            table["weighted_positives"] / table["estimated_rows"]
        )
        table.insert(0, "feature", feature)
        tables.append(table)
        eligible = table[table["estimated_rows"] >= 100].copy()
        highest = eligible.loc[eligible["estimated_buy_rate"].idxmax()]
        lowest = eligible.loc[eligible["estimated_buy_rate"].idxmin()]
        summaries.append(
            {
                "feature": feature,
                "highest_bin": str(highest["bin"]),
                "highest_buy_rate": float(highest["estimated_buy_rate"]),
                "lowest_bin": str(lowest["bin"]),
                "lowest_buy_rate": float(lowest["estimated_buy_rate"]),
                "max_to_min_rate_ratio": float(
                    highest["estimated_buy_rate"]
                    / max(lowest["estimated_buy_rate"], 1e-15)
                ),
            }
        )
    return pd.concat(tables, ignore_index=True), summaries


def plot_importance(table: pd.DataFrame, output: pathlib.Path) -> None:
    top = table.head(10).sort_values("pr_auc_drop")
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    colors = ["#2D6A9F" if value >= 0 else "#B0B0B0" for value in top["pr_auc_drop"]]
    ax.barh(top["feature"], top["pr_auc_drop"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Weighted May PR-AUC drop after permutation")
    ax.set_ylabel("")
    ax.set_title("Behavior-memory model: May-only permutation importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/target_memory_features.parquet"),
    )
    parser.add_argument(
        "--model",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/models/memory_baseline/may_selected_model.joblib"),
    )
    parser.add_argument(
        "--selected-candidate",
        default=None,
        help=(
            "Explicit candidate override. By default, read the candidate frozen "
            "by the preceding complete-May selection run from --metrics."
        ),
    )
    parser.add_argument(
        "--metrics",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/models/memory_baseline/metrics.json"),
        help="Metrics written by train_memory_baseline.py in the same run.",
    )
    parser.add_argument(
        "--output-dir", type=pathlib.Path, default=pathlib.Path("artifacts/part2")
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=pathlib.Path("reports/memory_model_explanation.md"),
    )
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--negative-modulus", type=int, default=1000)
    parser.add_argument("--negative-buckets", type=int, default=50)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    if args.selected_candidate is None:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        selected_name = metrics.get("selected_candidate")
        if not isinstance(selected_name, str):
            raise RuntimeError(
                f"Missing selected_candidate in memory metrics: {args.metrics}"
            )
    else:
        selected_name = args.selected_candidate
    selected_config = next(row for row in CANDIDATES if row["name"] == selected_name)
    expected_features = selected_config["features"]
    if not set(expected_features).issubset(ALL_FEATURES):
        raise RuntimeError("selected model has unknown feature columns")

    con = duckdb.connect()
    frame, sample_report = load_sample(
        con,
        args.features,
        args.negative_modulus,
        args.negative_buckets,
    )
    model = joblib.load(args.model)
    fitted_features = getattr(model, "feature_names_in_", None)
    if fitted_features is None:
        raise RuntimeError("Memory model does not expose fitted feature_names_in_")
    fitted_features = [str(feature) for feature in fitted_features]
    if fitted_features != expected_features:
        raise RuntimeError(
            "Frozen memory candidate and model feature contract disagree: "
            f"candidate={selected_name}, expected={expected_features}, "
            f"fitted={fitted_features}"
        )
    # The fitted model is the authoritative inference contract after the
    # candidate identity and its ordered feature list have been verified.
    model_features = fitted_features
    baseline, importance = permutation_importance(
        model, frame, model_features, args.seed
    )
    bin_table, empirical_rules = weighted_bin_tables(frame, model_features)

    importance.to_csv(args.output_dir / "permutation_importance_may.csv", index=False)
    bin_table.to_csv(args.output_dir / "feature_buy_rate_bins_may.csv", index=False)
    plot_importance(
        importance, args.output_dir / "permutation_importance_top10.png"
    )
    output = {
        "scope": {
            "period": [MAY_START, JUNE_START],
            "june_rows_read": 0,
            "selected_model": selected_name,
            "model_features": model_features,
            "model_fit_period": "March-April; selected by complete-May PR-AUC",
            "permutation_seed": args.seed,
            **sample_report,
        },
        "baseline_weighted_pr_auc": baseline,
        "top_10_permutation_importance": importance.head(10).to_dict("records"),
        "empirical_bin_summaries": empirical_rules,
        "interpretation_boundary": "Permutation drops describe this fitted model; weighted bin rates are descriptive associations, not causal effects.",
    }
    (args.output_dir / "explanation.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )

    known = bin_table[
        bin_table["feature"] == "target_previously_selected_deployer"
    ].copy()
    lines = [
        "# Behavior-memory model explanation (May only)",
        "",
        f"The March-April fitted, May-selected `{selected_name}` model has weighted stratified-sample May PR-AUC **{baseline:.6f}**. The sample represents all {sample_report['complete_may_rows']:,} May deployments and retains every positive.",
        "",
        "## Top permutation effects",
        "",
        "| rank | feature | PR-AUC drop | permuted PR-AUC |",
        "|---:|---|---:|---:|",
    ]
    for row in importance.head(10).itertuples():
        lines.append(
            f"| {row.rank} | `{row.feature}` | {row.pr_auc_drop:.6f} | {row.permuted_pr_auc:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Plain-language, checkable associations",
            "",
            "The following statements summarize weighted May buy-rate bins; they do not assert causality.",
            "",
        ]
    )
    for item in empirical_rules:
        lines.append(
            f"- `{item['feature']}`: highest-rate bin `{item['highest_bin']}` = {item['highest_buy_rate']:.3%}; lowest-rate bin `{item['lowest_bin']}` = {item['lowest_buy_rate']:.3%} (ratio {item['max_to_min_rate_ratio']:.1f}x)."
        )
    lines.extend(
        [
            "",
            "Correlated memory counts can share or mask permutation importance; a small or negative drop is not evidence that a feature is intrinsically useless. June was not read to choose directions.",
        ]
    )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
