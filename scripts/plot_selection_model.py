"""Create the compact Part 2 tables and figures for the final selection model."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "artifacts/models/selection_model"
PART2_DIR = ROOT / "artifacts/part2"

DISPLAY_NAMES = {
    "target_selection_share": "Target selection share",
    "creator_target_rate": "Creator target-buy rate",
    "create_user_target_rate": "Create-user target-buy rate",
    "create_user_deployment_recency_density": "Create-user deployment density",
    "seconds_since_target_close": "Seconds since target close",
    "fee_payer_deployment_recency_density": "Fee-payer deployment density",
    "inner_instruction_count": "Inner instruction count",
    "deployer_launches_1h": "Deployer launches (1 h)",
    "seconds_since_deployer_launch": "Seconds since deployer launch",
    "creator_balance_delta_sol": "Creator balance delta",
    "creator_same_tx_spend_sol": "Creator same-tx spend",
    "deployer_launches_24h": "Deployer launches (24 h)",
}


def plot_importance(importance: pd.DataFrame) -> pd.DataFrame:
    top = importance.head(10).copy()
    top["display_name"] = top["feature"].map(DISPLAY_NAMES).fillna(top["feature"])
    top.to_csv(PART2_DIR / "selection_model_importance_top10.csv", index=False)

    chart = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    colors = ["#20a486" if "target" in name else "#3b6fb6" for name in chart["feature"]]
    ax.barh(chart["display_name"], chart["mean_normalized_gain"] * 100, color=colors)
    ax.set_xlabel("Mean share of LightGBM gain (%)")
    ax.set_title(
        "The base score is led by remembered identities, then launch context",
        loc="left",
        weight="bold",
        pad=28,
    )
    ax.text(
        0,
        1.005,
        "Base branch only: normalized gain across three classifiers and the six-hour ranker",
        transform=ax.transAxes,
        color="#4a5568",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    fig.subplots_adjust(left=0.31, right=0.98, bottom=0.10, top=0.84)
    fig.savefig(PART2_DIR / "selection_model_importance_top10.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return top


def plot_stability(stability: dict) -> None:
    daily = pd.DataFrame(stability["daily"])
    values = daily["delta"].to_numpy(float)
    x = np.arange(1, len(daily) + 1)
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    colors = np.where(values >= 0, "#20a486", "#e76f51")
    ax.bar(x, values, color=colors, width=0.78)
    ax.axhline(0, color="#202936", linewidth=1)
    ax.set_xlabel("June day")
    ax.set_ylabel("PR-AUC gain over base selector")
    ax.set_title(
        "The specialist helps every June week despite daily noise",
        loc="left",
        weight="bold",
        pad=28,
    )
    ax.text(
        0,
        1.005,
        (
            f"{sum(row['delta'] > 0 for row in stability['weekly'])}/"
            f"{len(stability['weekly'])} ISO weeks and "
            f"{stability['days_improved']}/{stability['days_total']} days improve; "
            f"median daily gain {stability['median_delta']:+.4f}"
        ),
        transform=ax.transAxes,
        color="#4a5568",
    )
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.13, top=0.82)
    fig.savefig(PART2_DIR / "selection_model_daily_gain.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PART2_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    stability = json.loads(
        (MODEL_DIR / "stability_diagnostic.json").read_text(encoding="utf-8")
    )
    importance = pd.read_csv(MODEL_DIR / "feature_importance.csv")
    top = plot_importance(importance)
    plot_stability(stability)

    june = metrics["june_forward"]
    previous_intrinsic = metrics["references"].get(
        "previous_intrinsic_june_pr_auc"
    )
    summary = {
        "scoring_recipe": metrics["model"],
        "may_selection": metrics["may_selection"],
        "june_forward": june,
        "gain_vs_previous_intrinsic": (
            june["pr_auc"] - previous_intrinsic
            if previous_intrinsic is not None
            else None
        ),
        "stability": {k: v for k, v in stability.items() if k != "daily"},
        "top_10_features": top[
            ["feature", "display_name", "mean_normalized_gain", "models_with_gain"]
        ].to_dict(orient="records"),
    }
    (PART2_DIR / "selection_model_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"june_pr_auc": june["pr_auc"], "figures": 2}, indent=2))


if __name__ == "__main__":
    main()
