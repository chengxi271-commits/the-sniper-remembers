"""Describe frozen June rankings at fixed per-UTC-day budgets.

This is a post-freeze operating diagnostic, not a model-selection gate.  It
reads only the already-produced deployment-time scores and labels; it does not
fit a model, choose a budget, or introduce post-decision features.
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
DEFAULT_BUDGETS = (10, 50, 100)


def read_predictions(model_dir: Path, score_name: str) -> pd.DataFrame:
    path = model_dir / "june_predictions.parquet"
    frame = pd.read_parquet(
        path,
        columns=["token_address", "t_decision", "label", "score"],
    ).rename(columns={"score": score_name})
    if frame["token_address"].duplicated().any():
        raise ValueError(f"duplicate token addresses in {path}")
    if not np.isfinite(frame[score_name].to_numpy(dtype=float)).all():
        raise ValueError(f"non-finite scores in {path}")
    return frame


def aligned_scores(base_dir: Path, candidate_dir: Path) -> pd.DataFrame:
    base = read_predictions(base_dir, "base_score")
    candidate = read_predictions(candidate_dir, "candidate_score")
    joined = candidate.merge(
        base,
        on="token_address",
        how="outer",
        suffixes=("_candidate", "_base"),
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("base and candidate token universes differ")
    if not joined["t_decision_candidate"].eq(joined["t_decision_base"]).all():
        raise ValueError("base and candidate decision timestamps differ")
    if not joined["label_candidate"].eq(joined["label_base"]).all():
        raise ValueError("base and candidate labels differ")
    joined = joined.rename(
        columns={
            "t_decision_candidate": "t_decision",
            "label_candidate": "label",
        }
    )
    joined["utc_day"] = pd.to_datetime(
        joined["t_decision"], unit="s", utc=True
    ).dt.floor("D")
    return joined[
        ["token_address", "t_decision", "utc_day", "label", "base_score", "candidate_score"]
    ]


def evaluate_budget(frame: pd.DataFrame, score_column: str, budget: int) -> dict:
    picked = (
        frame.sort_values(
            ["utc_day", score_column, "token_address"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        .groupby("utc_day", sort=True, group_keys=False)
        .head(budget)
    )
    daily_tp = picked.groupby("utc_day", sort=True)["label"].sum()
    selected = int(len(picked))
    true_positives = int(picked["label"].sum())
    return {
        "selected": selected,
        "true_positives": true_positives,
        "precision": true_positives / selected,
        "days_with_at_least_one_hit": int((daily_tp > 0).sum()),
        "days_evaluated": int(frame["utc_day"].nunique()),
        "minimum_daily_true_positives": int(daily_tp.min()),
    }


def build_results(frame: pd.DataFrame, budgets: tuple[int, ...]) -> pd.DataFrame:
    rows = []
    for budget in budgets:
        base = evaluate_budget(frame, "base_score", budget)
        candidate = evaluate_budget(frame, "candidate_score", budget)
        rows.append(
            {
                "budget_per_utc_day": budget,
                "base_selected": base["selected"],
                "base_true_positives": base["true_positives"],
                "base_precision": base["precision"],
                "base_days_with_hit": base["days_with_at_least_one_hit"],
                "candidate_selected": candidate["selected"],
                "candidate_true_positives": candidate["true_positives"],
                "candidate_precision": candidate["precision"],
                "candidate_days_with_hit": candidate["days_with_at_least_one_hit"],
                "days_evaluated": candidate["days_evaluated"],
                "true_positive_delta": candidate["true_positives"] - base["true_positives"],
                "precision_delta": candidate["precision"] - base["precision"],
                "days_with_hit_delta": (
                    candidate["days_with_at_least_one_hit"]
                    - base["days_with_at_least_one_hit"]
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_results(results: pd.DataFrame, output: Path) -> None:
    budgets = results["budget_per_utc_day"].astype(str).tolist()
    x = np.arange(len(budgets), dtype=float)
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    axes[0].bar(
        x - width / 2,
        results["base_precision"],
        width,
        label="Base",
        color="#9AA6B2",
    )
    axes[0].bar(
        x + width / 2,
        results["candidate_precision"],
        width,
        label="Candidate",
        color="#2457D6",
    )
    axes[0].set_xticks(x, budgets)
    axes[0].set_ylim(0, max(results["candidate_precision"].max(), results["base_precision"].max()) * 1.22)
    axes[0].set_xlabel("Selections per UTC day")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision at fixed daily budgets")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.2)
    for column, offset in (("base_precision", -width / 2), ("candidate_precision", width / 2)):
        for xi, value in zip(x + offset, results[column]):
            axes[0].text(xi, value + 0.008, f"{value:.1%}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(
        x - width / 2,
        results["base_true_positives"],
        width,
        label="Base",
        color="#9AA6B2",
    )
    axes[1].bar(
        x + width / 2,
        results["candidate_true_positives"],
        width,
        label="Candidate",
        color="#2457D6",
    )
    axes[1].set_xticks(x, budgets)
    axes[1].set_xlabel("Selections per UTC day")
    axes[1].set_ylabel("True positives")
    axes[1].set_title("Hits across all 30 June UTC days")
    axes[1].grid(axis="y", alpha=0.2)
    for column, offset in (("base_true_positives", -width / 2), ("candidate_true_positives", width / 2)):
        for xi, value in zip(x + offset, results[column]):
            axes[1].text(xi, value + 14, f"{int(value):,}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Frozen June ranking: post-freeze daily-budget diagnostic", fontsize=13)
    fig.text(
        0.5,
        0.01,
        "Budgets were not used for model selection or tuning; scores use deployment-time features only.",
        ha="center",
        fontsize=9,
        color="#4B5563",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_report(results: pd.DataFrame, base_dir: Path, candidate_dir: Path) -> str:
    lines = [
        "# Frozen June daily-budget diagnostic",
        "",
        "This is a **post-freeze descriptive diagnostic**, not a gate or tuning result. "
        "The fixed 10/50/100 budgets were evaluated in full. Ranking uses already-frozen "
        "deployment-time scores only; no post-decision feature enters either model.",
        "",
        f"- Base artifact: `{base_dir.name}`",
        f"- Candidate artifact: `{candidate_dir.name}`",
        "- Tie break: score descending, token address ascending within each UTC day",
        "",
        "| Daily budget | Base TP / selected | Base precision | Candidate TP / selected | Candidate precision | TP delta | Days with hit (base/candidate) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results.itertuples(index=False):
        lines.append(
            f"| {row.budget_per_utc_day} | {row.base_true_positives}/{row.base_selected} | "
            f"{row.base_precision:.2%} | {row.candidate_true_positives}/{row.candidate_selected} | "
            f"{row.candidate_precision:.2%} | {row.true_positive_delta:+d} | "
            f"{row.base_days_with_hit}/{row.candidate_days_with_hit} of {row.days_evaluated} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=ROOT / "artifacts/models/selection_model_base",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=ROOT / "artifacts/models/selection_model",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts/part2",
    )
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    args = parser.parse_args()

    budgets = tuple(args.budgets)
    if budgets != DEFAULT_BUDGETS:
        raise ValueError("public diagnostic contract requires budgets exactly: 10 50 100")

    base_dir = args.base_dir.resolve()
    candidate_dir = args.candidate_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = aligned_scores(base_dir, candidate_dir)
    results = build_results(frame, budgets)
    if results["days_evaluated"].nunique() != 1 or int(results["days_evaluated"].iloc[0]) != 30:
        raise ValueError("expected all 30 June UTC days")

    csv_path = output_dir / "selection_daily_budget_diagnostic.csv"
    png_path = output_dir / "selection_daily_budget_diagnostic.png"
    json_path = output_dir / "selection_daily_budget_diagnostic.json"
    md_path = output_dir / "selection_daily_budget_diagnostic.md"
    results.to_csv(csv_path, index=False)
    plot_results(results, png_path)

    payload = {
        "status": "post_freeze_descriptive_diagnostic_only",
        "used_for_model_selection_or_tuning": False,
        "post_decision_features_introduced": False,
        "period": "2026-06-01T00:00:00Z/2026-07-01T00:00:00Z",
        "rows": int(len(frame)),
        "positives": int(frame["label"].sum()),
        "days": int(frame["utc_day"].nunique()),
        "budgets_evaluated_in_full": list(budgets),
        "ranking": "within UTC day: score descending, token address ascending",
        "base_model_artifact": base_dir.name,
        "candidate_model_artifact": candidate_dir.name,
        "results": results.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown_report(results, base_dir, candidate_dir), encoding="utf-8")
    print(results.to_string(index=False))
    print(f"wrote {csv_path}")
    print(f"wrote {png_path}")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
