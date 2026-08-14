"""Explain the frozen selection model on a weighted May sample."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor, export_text

import train_selection_model as selection


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "artifacts/models/selection_model"
PART2_DIR = ROOT / "artifacts/part2"
SAMPLE_MODULUS = 20

DISPLAY_NAMES = {
    "target_selection_share": "Target selection share",
    "creator_target_rate": "Creator target-buy rate",
    "create_user_target_rate": "Create-user target-buy rate",
    "create_user_deployment_recency_density": "Create-user deployment density",
    "seconds_since_target_close": "Seconds since target close",
    "fee_payer_deployment_recency_density": "Fee-payer deployment density",
    "inner_instruction_count": "Inner instruction count",
    "log_count": "Transaction log count",
    "static_account_count": "Static account count",
    "compute_units": "Compute units",
    "deployer_launches_1h": "Deployer launches (1 h)",
    "deployer_launches_7d": "Deployer launches (7 d)",
    "seconds_since_deployer_launch": "Seconds since deployer launch",
    "creator_balance_delta_sol": "Creator balance delta",
    "creator_same_tx_spend_sol": "Creator same-tx spend",
    "deployer_launches_24h": "Deployer launches (24 h)",
}


def representative_may_sample() -> pd.DataFrame:
    con = duckdb.connect()
    sample = con.execute(
        """
        SELECT token_address
        FROM read_parquet(?)
        WHERE t_decision >= ? AND t_decision < ?
          AND (label = 1 OR abs(hash(token_address)) % 1000 < 50)
        ORDER BY t_decision, token_address
        """,
        [str(selection.FEATURE_PATH.resolve()), selection.MAY_START, selection.JUNE_START],
    ).fetchdf()
    may = selection.load_period(con, selection.MAY_START, selection.JUNE_START, None)
    con.close()
    return may.merge(sample, on="token_address", how="inner", validate="one_to_one")


def weighted_shap(
    frame: pd.DataFrame,
    models: dict[str, object],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    y = frame["label"].to_numpy(np.int8)
    weights = np.where(y == 1, 1.0, float(SAMPLE_MODULUS))
    contributions = []
    for name in ("classifier05", "classifier20", "classifier20_recent"):
        values = models[name].booster_.predict(
            frame[selection.FEATURES], pred_contrib=True
        )[:, :-1]
        contributions.append(values)
    mean_contribution = np.mean(contributions, axis=0)
    rows = []
    for index, feature in enumerate(selection.FEATURES):
        values = mean_contribution[:, index]
        feature_values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(float)
        observed = np.isfinite(feature_values)
        if observed.sum() >= 10:
            low, high = np.nanquantile(feature_values[observed], [0.2, 0.8])
            low_mask = observed & (feature_values <= low)
            high_mask = observed & (feature_values >= high)
            low_shap = float(np.average(values[low_mask], weights=weights[low_mask]))
            high_shap = float(np.average(values[high_mask], weights=weights[high_mask]))
            high_minus_low = high_shap - low_shap
        else:
            low_shap = high_shap = high_minus_low = float("nan")
        rows.append(
            {
                "feature": feature,
                "mean_abs_shap": float(np.average(np.abs(values), weights=weights)),
                "mean_shap": float(np.average(values, weights=weights)),
                "positive_share": float(np.average(values > 0, weights=weights)),
                "low_value_mean_shap": low_shap,
                "high_value_mean_shap": high_shap,
                "high_minus_low_shap": high_minus_low,
                "direction": (
                    "higher values raise the score"
                    if high_minus_low > 0
                    else "higher values lower the score"
                ),
            }
        )
    importance = pd.DataFrame(rows).sort_values(
        ["mean_abs_shap", "feature"], ascending=[False, True]
    )
    return importance, mean_contribution, weights


def feature_bins(
    frame: pd.DataFrame,
    weights: np.ndarray,
    importance: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    y = frame["label"].to_numpy(np.int8)
    for feature in importance.head(10)["feature"]:
        values = pd.to_numeric(frame[feature], errors="coerce")
        nonmissing = values.notna()
        try:
            bins = pd.qcut(values[nonmissing], q=5, duplicates="drop")
        except ValueError:
            bins = pd.Series("observed", index=values[nonmissing].index)
        labels = pd.Series("missing", index=frame.index, dtype="object")
        labels.loc[nonmissing] = bins.astype(str)
        for label in sorted(labels.unique()):
            mask = labels.to_numpy() == label
            rows.append(
                {
                    "feature": feature,
                    "bin": label,
                    "sample_rows": int(mask.sum()),
                    "represented_rows": float(weights[mask].sum()),
                    "weighted_buy_rate": float(np.average(y[mask], weights=weights[mask])),
                }
            )
    return pd.DataFrame(rows)


def surrogate(
    frame: pd.DataFrame,
    weights: np.ndarray,
    features: list[str],
    model_score: np.ndarray,
) -> dict[str, object]:
    x = frame[features].replace([np.inf, -np.inf], np.nan).fillna(-1.0)
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=750, random_state=20260812)
    tree.fit(x, model_score, sample_weight=weights)
    prediction = tree.predict(x)
    rules = export_text(tree, feature_names=features, decimals=4).splitlines()
    leaves: list[dict[str, object]] = []

    def visit(node: int, conditions: list[str]) -> None:
        feature_index = tree.tree_.feature[node]
        if feature_index < 0:
            leaves.append(
                {
                    "conditions": conditions,
                    "score": float(tree.tree_.value[node].ravel()[0]),
                    "represented_weight": float(tree.tree_.weighted_n_node_samples[node]),
                }
            )
            return
        name = features[feature_index]
        threshold = float(tree.tree_.threshold[node])
        visit(tree.tree_.children_left[node], conditions + [f"{name} <= {threshold:.4g}"])
        visit(tree.tree_.children_right[node], conditions + [f"{name} > {threshold:.4g}"])

    visit(0, [])
    ordered = sorted(leaves, key=lambda item: float(item["score"]))
    selected_rules = ordered[:2] + ordered[-2:]
    return {
        "role": "readable approximation of the frozen classifier score; not used for prediction",
        "features": features,
        "weighted_r2": float(r2_score(model_score, prediction, sample_weight=weights)),
        "weighted_mae": float(np.average(np.abs(model_score - prediction), weights=weights)),
        "plain_rules": [
            (
                " and ".join(item["conditions"])
                + f" -> approximate score {float(item['score']):.4f}"
            )
            for item in selected_rules
        ],
        "tree_text": rules,
    }


def plot_shap(importance: pd.DataFrame) -> None:
    top = importance.head(10).copy()
    top["display_name"] = top["feature"].map(DISPLAY_NAMES).fillna(top["feature"])
    chart = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    colors = ["#20a486" if "target" in name else "#3b6fb6" for name in chart["feature"]]
    ax.barh(chart["display_name"], chart["mean_abs_shap"], color=colors)
    ax.set_xlabel("Weighted mean |SHAP value| (classifier log-odds)")
    ax.set_title(
        "The base classifier combines transaction anatomy and remembered deployers",
        loc="left",
        weight="bold",
        pad=28,
    )
    ax.text(
        0,
        1.005,
        "Base three-classifier branch only; May positives plus a deterministic 1-in-20 negative sample",
        transform=ax.transAxes,
        color="#4a5568",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    fig.subplots_adjust(left=0.31, right=0.98, bottom=0.10, top=0.84)
    fig.savefig(PART2_DIR / "selection_model_shap_top10.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PART2_DIR.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(MODEL_DIR / "model_bundle.joblib")
    frame = representative_may_sample()
    importance, _, weights = weighted_shap(frame, bundle["models"])
    importance.to_csv(PART2_DIR / "selection_model_shap_importance.csv", index=False)
    bins = feature_bins(frame, weights, importance)
    bins.to_csv(PART2_DIR / "selection_model_feature_bins.csv", index=False)

    classifier_score = selection.classifier_score(
        frame,
        bundle["models"]["classifier05"],
        bundle["models"]["classifier20"],
        bundle["models"]["classifier20_recent"],
    )
    explanation = {
        "sample": {
            "rule": "all May positives plus the same deterministic 5% negative sample used by the first classifier",
            "rows": len(frame),
            "positives": int(frame["label"].sum()),
            "negative_weight": float(SAMPLE_MODULUS),
            "represented_rows": float(weights.sum()),
        },
        "shap_target": "mean classifier logit across the three frozen classifiers",
        "attribution_boundary": (
            "This SHAP table explains the base three-classifier branch only. "
            "It does not attribute the six-hour ranker or the final known-deployer "
            "specialist; specialist split-gain evidence is reported separately."
        ),
        "top_10": importance.head(10).to_dict(orient="records"),
        "surrogate": surrogate(
            frame,
            weights,
            importance.head(8)["feature"].tolist(),
            classifier_score,
        ),
        "ranker_explanation": (
            "The LambdaRank component is kept separate: six-hour groups, 25% "
            "of the base rank; its split/gain attribution is in feature_importance.csv."
        ),
        "specialist_explanation": (
            "The final known-deployer specialist is also kept separate. Its split-gain "
            "table is specialist-only and does not establish direction or causality."
        ),
    }
    (PART2_DIR / "selection_model_explanation.json").write_text(
        json.dumps(explanation, indent=2) + "\n", encoding="utf-8"
    )
    plot_shap(importance)
    print(
        json.dumps(
            {
                "sample_rows": len(frame),
                "top_feature": importance.iloc[0]["feature"],
                "surrogate_weighted_r2": explanation["surrogate"]["weighted_r2"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
