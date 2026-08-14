"""Build bounded explanation evidence for the known-deployer reranker.

This script deliberately keeps two explanation layers separate:

* the existing SHAP artifacts describe the base three-classifier score; and
* the split-gain table here describes only the final known-deployer specialist.

The score-shift and cohort tables are descriptive comparisons against the
base causal selector.  They are not feature attributions or causal effects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "artifacts/models/selection_model"
DEFAULT_OUTPUT = ROOT / "artifacts/part2"
TOP_K = (4195, 5077, 7330)
TOLERANCE = 1e-12

DISPLAY_NAMES = {
    "creator_target_rate": "Creator target-buy rate",
    "target_selection_share": "Target selection share",
    "seconds_since_target_close": "Seconds since target close",
    "seconds_since_creator_target_buy": "Seconds since creator target buy",
    "seconds_since_target_buy": "Seconds since target buy",
    "target_recency_per_buy": "Target recency per prior buy",
    "seconds_since_deployer_launch": "Seconds since deployer launch",
    "deployer_launches_24h": "Deployer launches (24 h)",
    "deployer_launches_7d": "Deployer launches (7 d)",
    "seconds_since_create_user_target_buy": "Seconds since create-user target buy",
    "seconds_since_creator_deployment": "Seconds since creator deployment",
    "deployer_launches_1h": "Deployer launches (1 h)",
}


def top_mask(frame: pd.DataFrame, score: np.ndarray, k: int) -> np.ndarray:
    """Match the public selector's deterministic score/address tie break."""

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


def load_predictions(path: Path) -> pd.DataFrame:
    columns = [
        "token_address",
        "label",
        "target_memory_segment",
        "score",
        "base_champion_score",
        "selected_online_threshold",
        *[f"selected_top{k}_diagnostic" for k in TOP_K],
    ]
    frame = pd.read_parquet(path, columns=columns)
    if frame["token_address"].duplicated().any():
        raise RuntimeError(f"Duplicate token addresses in {path}")
    if not set(frame["target_memory_segment"].unique()).issubset({0, 1}):
        raise RuntimeError(f"Unexpected target-memory segment in {path}")
    numeric = frame[["score", "base_champion_score"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise RuntimeError(f"Non-finite score in {path}")
    delta = frame["score"].to_numpy(float) - frame["base_champion_score"].to_numpy(float)
    unseen = frame["target_memory_segment"].to_numpy() == 0
    if np.max(np.abs(delta[unseen]), initial=0.0) > TOLERANCE:
        raise RuntimeError(f"Unseen-row score changed in {path}")
    return frame


def feature_evidence(model_dir: Path, output: Path) -> pd.DataFrame:
    importance = pd.read_csv(model_dir / "specialist_feature_importance.csv")
    required = {"feature", "gain", "gain_share"}
    if not required.issubset(importance.columns):
        raise RuntimeError("Specialist importance schema changed")
    if (
        importance["feature"].duplicated().any()
        or not np.isfinite(importance[["gain", "gain_share"]].to_numpy(float)).all()
        or (importance[["gain", "gain_share"]] < 0).any().any()
        or not np.isclose(importance["gain_share"].sum(), 1.0)
    ):
        raise RuntimeError("Invalid specialist split-gain table")
    importance = importance.sort_values(
        ["gain_share", "feature"], ascending=[False, True]
    ).reset_index(drop=True)
    top = importance.head(10).copy()
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    top.insert(
        2,
        "display_name",
        top["feature"].map(DISPLAY_NAMES).fillna(
            top["feature"].str.replace("_", " ").str.title()
        ),
    )
    top.to_csv(output / "known_reranker_gain_top10.csv", index=False)

    chart = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 7.0))
    colors = [
        "#20a486" if ("target" in name or "recency" in name) else "#3b6fb6"
        for name in chart["feature"]
    ]
    ax.barh(chart["display_name"], chart["gain_share"] * 100, color=colors)
    ax.set_xlabel("Share of specialist LightGBM split gain (%)")
    ax.set_title(
        "The specialist refines familiar deployers with affinity and recency",
        loc="left",
        weight="bold",
        pad=30,
    )
    ax.text(
        0,
        1.01,
        "Known-deployer specialist only; split gain gives magnitude, not direction or causality",
        transform=ax.transAxes,
        color="#4a5568",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    fig.subplots_adjust(left=0.34, right=0.98, bottom=0.11, top=0.82)
    fig.savefig(
        output / "known_reranker_gain_top10.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)
    return top


def score_shift_rows(period: str, frame: pd.DataFrame) -> list[dict[str, object]]:
    delta = frame["score"].to_numpy(float) - frame["base_champion_score"].to_numpy(float)
    rows: list[dict[str, object]] = []
    for value, name in ((0, "unseen_deployer"), (1, "known_deployer")):
        values = delta[frame["target_memory_segment"].to_numpy() == value]
        quantiles = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
        rows.append(
            {
                "period": period,
                "segment": name,
                "rows": int(len(values)),
                "changed_rows": int(np.sum(np.abs(values) > TOLERANCE)),
                "mean_score_delta": float(np.mean(values)),
                "median_score_delta": float(quantiles[2]),
                "p05_score_delta": float(quantiles[0]),
                "p25_score_delta": float(quantiles[1]),
                "p75_score_delta": float(quantiles[3]),
                "p95_score_delta": float(quantiles[4]),
                "mean_absolute_score_delta": float(np.mean(np.abs(values))),
                "p95_absolute_score_delta": float(np.quantile(np.abs(values), 0.95)),
                "maximum_absolute_score_delta": float(np.max(np.abs(values), initial=0.0)),
            }
        )
    return rows


def cohort_rows(
    period: str,
    frame: pd.DataFrame,
    threshold: float,
) -> list[dict[str, object]]:
    y = frame["label"].to_numpy(np.int8)
    base_score = frame["base_champion_score"].to_numpy(float)
    final_score = frame["score"].to_numpy(float)
    saved_threshold = frame["selected_online_threshold"].to_numpy(bool)
    if not np.array_equal(saved_threshold, final_score >= threshold):
        raise RuntimeError(f"Saved {period} threshold cohort does not match final score")
    rules: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "fixed_may_threshold",
            base_score >= threshold,
            saved_threshold,
        )
    ]
    for k in TOP_K:
        saved_top = frame[f"selected_top{k}_diagnostic"].to_numpy(bool)
        if not np.array_equal(saved_top, top_mask(frame, final_score, k)):
            raise RuntimeError(f"Saved {period} top-{k} cohort does not match final score")
        rules.append(
            (
                f"top_{k}_diagnostic",
                top_mask(frame, base_score, k),
                saved_top,
            )
        )

    rows: list[dict[str, object]] = []
    positives = int(y.sum())
    for rule, base, final in rules:
        retained = base & final
        added = ~base & final
        dropped = base & ~final
        base_tp = int(y[base].sum())
        final_tp = int(y[final].sum())
        final_selected = int(final.sum())
        precision = final_tp / final_selected if final_selected else 0.0
        recall = final_tp / positives if positives else 0.0
        rows.append(
            {
                "period": period,
                "rule": rule,
                "base_selected": int(base.sum()),
                "final_selected": final_selected,
                "retained": int(retained.sum()),
                "added": int(added.sum()),
                "dropped": int(dropped.sum()),
                "base_true_positives": base_tp,
                "final_true_positives": final_tp,
                "added_true_positives": int(y[added].sum()),
                "dropped_true_positives": int(y[dropped].sum()),
                "true_positive_delta": final_tp - base_tp,
                "final_precision": float(precision),
                "final_recall": float(recall),
                "final_f1": float(
                    2 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0.0
                ),
            }
        )
    return rows


def plot_shift_and_cohort(
    shift: pd.DataFrame,
    cohort: pd.DataFrame,
    output: Path,
) -> None:
    known = shift[shift["segment"] == "known_deployer"].copy()
    known["period_label"] = known["period"].str.title()

    fig, (left, right) = plt.subplots(1, 2, figsize=(15.5, 6.8))
    y = np.arange(len(known))
    left.hlines(
        y,
        known["p05_score_delta"],
        known["p95_score_delta"],
        color="#8ca0b3",
        linewidth=3,
        label="5th–95th percentile",
    )
    left.hlines(
        y,
        known["p25_score_delta"],
        known["p75_score_delta"],
        color="#3b6fb6",
        linewidth=10,
        label="25th–75th percentile",
    )
    left.scatter(
        known["median_score_delta"], y, color="#152238", s=55, zorder=3, label="Median"
    )
    left.axvline(0, color="#202936", linewidth=1)
    left.set_yticks(y, known["period_label"])
    left.invert_yaxis()
    left.set_xlabel("Final score − base selector score")
    left.set_title("Known-deployer score shifts", loc="left", weight="bold", pad=18)
    left.text(
        0,
        1.01,
        "Unseen-deployer scores remain exactly unchanged",
        transform=left.transAxes,
        color="#4a5568",
    )
    left.spines[["top", "right"]].set_visible(False)
    left.grid(axis="x", alpha=0.2)
    left.legend(frameon=False, loc="lower left")

    labels = {
        "fixed_may_threshold": "May threshold",
        "top_4195_diagnostic": "Top 4,195",
        "top_5077_diagnostic": "Top 5,077",
        "top_7330_diagnostic": "Top 7,330",
    }
    view = cohort.copy()
    view["label"] = view.apply(
        lambda row: f"{row['period'].title()} · {labels[row['rule']]}", axis=1
    )
    y2 = np.arange(len(view))
    right.barh(y2, view["added"], color="#20a486", label="Added")
    right.barh(y2, -view["dropped"], color="#e76f51", label="Dropped")
    limit = max(int(view[["added", "dropped"]].to_numpy().max()), 1)
    for index, row in view.reset_index(drop=True).iterrows():
        right.text(
            limit * 1.04,
            index,
            f"{int(row['true_positive_delta']):+d} TP",
            va="center",
            color="#152238",
            fontsize=9,
        )
    right.axvline(0, color="#202936", linewidth=1)
    right.set_yticks(y2, view["label"])
    right.invert_yaxis()
    right.set_xlabel("Rows added (+) or dropped (−)")
    right.set_title("Small cohort swaps improve overlap", loc="left", weight="bold", pad=18)
    right.set_xlim(-limit * 1.25, limit * 1.65)
    right.spines[["top", "right"]].set_visible(False)
    right.grid(axis="x", alpha=0.2)
    right.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
    )

    fig.suptitle(
        "The reranker changes only the familiar-deployer neighborhood",
        x=0.04,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.19, top=0.82, wspace=0.40)
    fig.savefig(
        output / "known_reranker_shift_and_cohort.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_report(
    metrics: dict[str, object],
    top: pd.DataFrame,
    shift: pd.DataFrame,
    cohort: pd.DataFrame,
    output: Path,
) -> None:
    may = metrics["may_selection"]
    june = metrics["june_forward"]
    references = metrics["references"]
    june_threshold = cohort[
        (cohort["period"] == "june")
        & (cohort["rule"] == "fixed_may_threshold")
    ].iloc[0]
    june_top5077 = cohort[
        (cohort["period"] == "june")
        & (cohort["rule"] == "top_5077_diagnostic")
    ].iloc[0]
    known_shift = shift[shift["segment"] == "known_deployer"]
    unseen_shift = shift[shift["segment"] == "unseen_deployer"]

    summary = {
        "scope": (
            "The final 25% specialist reranks known-deployer rows only; "
            "unseen-deployer scores are unchanged."
        ),
        "attribution_boundary": (
            "specialist_feature_importance is LightGBM split-gain share for the "
            "known-deployer specialist only; it is not SHAP, direction, or causality. "
            "The existing base-model SHAP chart must not be relabeled as an explanation "
            "of the entire final reranked score."
        ),
        "model_result": {
            "may_pr_auc": may["pr_auc"],
            "may_gain_vs_base": (
                may["pr_auc"] - references["base_selection_model_may_pr_auc"]
            ),
            "june_pr_auc": june["pr_auc"],
            "june_gain_vs_base": (
                june["pr_auc"] - references["base_selection_model_june_pr_auc"]
            ),
            "june_known_pr_auc": june["known_pr_auc"],
            "june_unseen_pr_auc": june["unseen_pr_auc"],
        },
        "top_specialist_features": top[
            ["rank", "feature", "display_name", "gain_share"]
        ].to_dict(orient="records"),
        "score_shift": shift.to_dict(orient="records"),
        "cohort_change": cohort.to_dict(orient="records"),
    }
    (output / "known_reranker_explanation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    feature_names = ", ".join(top.head(5)["display_name"].str.lower())
    lines = [
        "# Known-deployer reranker: bounded explanation",
        "",
        "The final addition is a 25% LightGBM specialist applied only when the "
        "deployer has target-wallet history. The base selector remains the other "
        "75%, and unseen-deployer scores are unchanged.",
        "",
        "## What the specialist uses",
        "",
        f"Its five largest split-gain shares are {feature_names}. This is model-structure "
        "attribution for the specialist only: gain does not give effect direction or a "
        "causal rule. The existing SHAP chart still explains the base classifier branch, "
        "not the entire final reranked score.",
        "",
        "## What changed",
        "",
        f"May PR-AUC moves from {references['base_selection_model_may_pr_auc']:.6f} "
        f"to {may['pr_auc']:.6f}; the one-shot June score moves from "
        f"{references['base_selection_model_june_pr_auc']:.6f} to "
        f"{june['pr_auc']:.6f}. The June unseen score remains "
        f"{june['unseen_pr_auc']:.6f}.",
        "",
        f"At the fixed May threshold, June adds {int(june_threshold['added'])} rows "
        f"and drops {int(june_threshold['dropped'])}; the selected set changes from "
        f"{int(june_threshold['base_selected']):,} to "
        f"{int(june_threshold['final_selected']):,} rows and gains "
        f"{int(june_threshold['true_positive_delta']):+d} target buys. At top 5,077, "
        f"{int(june_top5077['added'])} names replace the same number and target-buy "
        f"overlap gains {int(june_top5077['true_positive_delta']):+d}.",
        "",
        f"Across known rows, the median score shift is "
        f"{known_shift.loc[known_shift['period'] == 'may', 'median_score_delta'].iloc[0]:+.4f} "
        f"in May and "
        f"{known_shift.loc[known_shift['period'] == 'june', 'median_score_delta'].iloc[0]:+.4f} "
        "in June. Every unseen-row score shift is zero within the saved numeric "
        f"contract (maximum absolute shift "
        f"{unseen_shift['maximum_absolute_score_delta'].max():.1e}).",
        "",
        "## Files",
        "",
        "- `known_reranker_gain_top10.csv` / `.png`: specialist split-gain attribution.",
        "- `known_reranker_score_shift.csv`: score-delta quantiles by month and segment.",
        "- `known_reranker_cohort_change.csv`: exact additions, drops and target-buy deltas.",
        "- `known_reranker_shift_and_cohort.png`: compact descriptive view.",
    ]
    (output / "known_reranker_explanation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    threshold = float(metrics["model"]["may_score_threshold"])
    top = feature_evidence(model_dir, output)

    shift_rows: list[dict[str, object]] = []
    cohort_change_rows: list[dict[str, object]] = []
    for period in ("may", "june"):
        frame = load_predictions(model_dir / f"{period}_predictions.parquet")
        shift_rows.extend(score_shift_rows(period, frame))
        cohort_change_rows.extend(cohort_rows(period, frame, threshold))

    shift = pd.DataFrame(shift_rows)
    cohort = pd.DataFrame(cohort_change_rows)
    shift.to_csv(output / "known_reranker_score_shift.csv", index=False)
    cohort.to_csv(output / "known_reranker_cohort_change.csv", index=False)
    plot_shift_and_cohort(shift, cohort, output)
    write_report(metrics, top, shift, cohort, output)

    print(
        json.dumps(
            {
                "output": str(output),
                "specialist_features": len(top),
                "score_shift_rows": len(shift),
                "cohort_rows": len(cohort),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
