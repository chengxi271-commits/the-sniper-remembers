"""Bounded, time-stable ensemble search for the three frozen memory models.

Selection protocol
------------------
1. Fit the already-declared stable-selection, capacity-selection, and
   past-closed-outcome HGB models on March 12--April 30 only.
2. Score complete May once.  The ensemble design is fixed below: single
   models plus score/rank blends between the outcome model and the mean of
   the two selection-memory models, with outcome weights 0.25/0.50/0.75.
3. Require both chronological May halves to retain at least 99.5% of the
   current outcome model's PR-AUC.  A candidate is material only if it gains
   >=0.001 complete-May AP, or >=10 true positives at the fixed top-5077
   budget with no early/late positive-budget TP loss.
4. Only a stable, material May winner is refit through May and evaluated on
   June.  June is therefore unavailable to candidate/weight selection.

The script writes to a new artifact directory and never overwrites the
existing memory-baseline headline.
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
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from train_memory_baseline import (
    CANDIDATES,
    JUNE_START,
    MAY_START,
    TEST_END,
    TRAIN_START,
    binary_metrics,
    build_hgb,
    load_period,
    top_k_mask,
)


MAY_MIDPOINT = MAY_START + (JUNE_START - MAY_START) // 2
OUTCOME_WEIGHTS = (0.25, 0.50, 0.75)
STABILITY_RATIO = 0.995
MATERIAL_AP_DELTA = 0.001
MATERIAL_TOPK_TP_DELTA = 10
REFERENCE_BUDGET = 7330
BASELINE_NAME = "outcome_hgb_stable"


def average_rank(score: np.ndarray) -> np.ndarray:
    """Tie-aware percentile rank; larger model score receives larger rank."""

    return pd.Series(score, copy=False).rank(method="average", pct=True).to_numpy()


def candidate_scores(base: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the complete, predeclared candidate set."""

    stable = base["memory_hgb_stable"]
    capacity = base["memory_hgb_capacity"]
    outcome = base[BASELINE_NAME]
    selection_mean = 0.5 * (stable + capacity)

    ranks = {name: average_rank(score) for name, score in base.items()}
    selection_rank_mean = 0.5 * (
        ranks["memory_hgb_stable"] + ranks["memory_hgb_capacity"]
    )
    outcome_rank = ranks[BASELINE_NAME]

    result = {
        "memory_hgb_stable": stable,
        "memory_hgb_capacity": capacity,
        BASELINE_NAME: outcome,
    }
    for alpha in OUTCOME_WEIGHTS:
        suffix = f"{int(round(alpha * 100)):02d}"
        result[f"score_outcome_{suffix}"] = (
            alpha * outcome + (1.0 - alpha) * selection_mean
        )
        result[f"rank_outcome_{suffix}"] = (
            alpha * outcome_rank + (1.0 - alpha) * selection_rank_mean
        )
    return result


def period_metrics(
    frame: pd.DataFrame, score: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    y = frame.loc[mask, "label"].to_numpy(dtype=np.int8)
    local = frame.loc[mask]
    local_score = score[mask]
    budget = int(y.sum())
    selected = top_k_mask(local, local_score, budget)
    return {
        "rows": int(mask.sum()),
        "positives": budget,
        "pr_auc": float(average_precision_score(y, local_score)),
        "top_positive_budget": binary_metrics(y, selected),
    }


def complete_metrics(frame: pd.DataFrame, score: np.ndarray) -> dict[str, Any]:
    all_mask = np.ones(len(frame), dtype=bool)
    early_mask = frame["t_decision"].to_numpy() < MAY_MIDPOINT
    return {
        "complete": period_metrics(frame, score, all_mask),
        "early": period_metrics(frame, score, early_mask),
        "late": period_metrics(frame, score, ~early_mask),
    }


def add_selection_gates(rows: list[dict[str, Any]]) -> None:
    baseline = next(row for row in rows if row["name"] == BASELINE_NAME)
    baseline_complete = baseline["metrics"]["complete"]
    for row in rows:
        metrics = row["metrics"]
        early_ratio = metrics["early"]["pr_auc"] / baseline["metrics"]["early"]["pr_auc"]
        late_ratio = metrics["late"]["pr_auc"] / baseline["metrics"]["late"]["pr_auc"]
        ap_delta = metrics["complete"]["pr_auc"] - baseline_complete["pr_auc"]
        tp_delta = (
            metrics["complete"]["top_positive_budget"]["true_positives"]
            - baseline_complete["top_positive_budget"]["true_positives"]
        )
        early_tp_delta = (
            metrics["early"]["top_positive_budget"]["true_positives"]
            - baseline["metrics"]["early"]["top_positive_budget"]["true_positives"]
        )
        late_tp_delta = (
            metrics["late"]["top_positive_budget"]["true_positives"]
            - baseline["metrics"]["late"]["top_positive_budget"]["true_positives"]
        )
        stable = early_ratio >= STABILITY_RATIO and late_ratio >= STABILITY_RATIO
        material_ap = ap_delta >= MATERIAL_AP_DELTA
        material_topk = (
            tp_delta >= MATERIAL_TOPK_TP_DELTA
            and early_tp_delta >= 0
            and late_tp_delta >= 0
        )
        row["gate"] = {
            "early_ap_ratio_vs_headline": float(early_ratio),
            "late_ap_ratio_vs_headline": float(late_ratio),
            "complete_ap_delta_vs_headline": float(ap_delta),
            "complete_topk_tp_delta_vs_headline": int(tp_delta),
            "early_topk_tp_delta_vs_headline": int(early_tp_delta),
            "late_topk_tp_delta_vs_headline": int(late_tp_delta),
            "time_stable": bool(stable),
            "material_ap": bool(material_ap),
            "material_topk": bool(material_topk),
            "may_admissible": bool(stable and (material_ap or material_topk)),
        }


def june_metrics(frame: pd.DataFrame, score: np.ndarray, budget: int) -> dict[str, Any]:
    y = frame["label"].to_numpy(dtype=np.int8)
    selected = top_k_mask(frame, score, budget)
    diagnostic = top_k_mask(frame, score, int(y.sum()))
    reference = top_k_mask(frame, score, REFERENCE_BUDGET)
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "top_may_positive_budget": binary_metrics(y, selected),
        "top_test_positive_count_diagnostic": binary_metrics(y, diagnostic),
        "fixed_public_reference_budget": {
            "budget": REFERENCE_BUDGET,
            **binary_metrics(y, reference),
        },
    }


def save_models(models: dict[str, Any], directory: pathlib.Path, prefix: str) -> None:
    for name, model in models.items():
        joblib.dump(model, directory / f"{prefix}_{name}.joblib")


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Time-stable memory ensemble",
        "",
        "Candidate weights and gates were declared before evaluation. Models train on March--April; complete May selects. June is loaded only if May admits a material ensemble.",
        "Early May is May 1 00:00--May 16 12:00 UTC; late May is May 16 12:00--June 1 00:00 UTC (equal-duration halves).",
        "",
        "## May selection",
        "",
        "| candidate | complete AP | early AP | late AP | top-5077 TP/F1 | early ratio | late ratio | AP delta | admissible |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in summary["may_candidates"]:
        m = row["metrics"]
        g = row["gate"]
        top = m["complete"]["top_positive_budget"]
        lines.append(
            f"| {row['name']} | {m['complete']['pr_auc']:.6f} | "
            f"{m['early']['pr_auc']:.6f} | {m['late']['pr_auc']:.6f} | "
            f"{top['true_positives']}/{top['f1']:.6f} | "
            f"{g['early_ap_ratio_vs_headline']:.4f} | "
            f"{g['late_ap_ratio_vs_headline']:.4f} | "
            f"{g['complete_ap_delta_vs_headline']:+.6f} | "
            f"{'yes' if g['may_admissible'] else 'no'} |"
        )

    lines.extend(
        [
            "",
            "The stability gate requires early- and late-May AP to be at least 99.5% of the outcome-model headline. Materiality requires +0.001 AP, or +10 top-budget TP with no early/late TP loss.",
            "",
        ]
    )
    if summary["may_winner"] is None:
        lines.extend(
            [
                "**Decision: no ensemble passed the May stability-and-materiality gate.** June was not loaded; retain the existing outcome-memory headline.",
                "",
            ]
        )
        return "\n".join(lines)

    lines.append(f"Frozen May winner: **{summary['may_winner']}**.")
    lines.extend(["", "## One-shot frozen June evaluation", ""])
    jm = summary["june"]["ensemble"]
    jb = summary["june"]["headline"]
    top = jm["top_may_positive_budget"]
    top_b = jb["top_may_positive_budget"]
    lines.extend(
        [
            f"- Ensemble PR-AUC: **{jm['pr_auc']:.6f}** versus headline **{jb['pr_auc']:.6f}** ({summary['june']['ap_delta_vs_headline']:+.6f}).",
            f"- Top-{summary['rows']['may_positives']}: ensemble **{top['true_positives']} TP / {top['f1']:.6f} F1** versus headline **{top_b['true_positives']} TP / {top_b['f1']:.6f} F1**.",
            f"- Top-{summary['rows']['june_positives']} diagnostic: **{jm['top_test_positive_count_diagnostic']['true_positives']} TP / {jm['top_test_positive_count_diagnostic']['f1']:.6f} F1**.",
            f"- Fixed top-{REFERENCE_BUDGET}: **{jm['fixed_public_reference_budget']['true_positives']} TP / {jm['fixed_public_reference_budget']['f1']:.6f} F1**.",
            "",
        ]
    )
    if summary["june"]["promote_over_headline"]:
        lines.append("**Decision: the frozen ensemble clears June admission and may replace the headline.**")
    else:
        lines.append("**Decision: the frozen ensemble does not clear June admission; retain the existing outcome-memory headline. This is a bounded negative result.**")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/features/target_memory_features.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/models/memory_ensemble"),
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=pathlib.Path("reports/memory_ensemble.md"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    train = load_period(con, args.features, TRAIN_START, MAY_START, sample_negatives=True)
    may = load_period(con, args.features, MAY_START, JUNE_START, sample_negatives=False)

    base_models: dict[str, Any] = {}
    base_may_scores: dict[str, np.ndarray] = {}
    config_by_name = {config["name"]: config for config in CANDIDATES}
    for config in CANDIDATES:
        model = build_hgb(config)
        model.fit(train[config["features"]], train["label"].to_numpy())
        base_models[config["name"]] = model
        base_may_scores[config["name"]] = model.predict_proba(
            may[config["features"]]
        )[:, 1]

    scores = candidate_scores(base_may_scores)
    may_rows = [
        {"name": name, "metrics": complete_metrics(may, score)}
        for name, score in scores.items()
    ]
    add_selection_gates(may_rows)
    admissible = [row for row in may_rows if row["gate"]["may_admissible"]]
    winner = max(
        admissible,
        key=lambda row: (
            row["metrics"]["complete"]["pr_auc"],
            row["metrics"]["complete"]["top_positive_budget"]["true_positives"],
            row["name"],
        ),
        default=None,
    )

    may_predictions = may[["token_address", "deployer", "t_decision", "label"]].copy()
    for name, score in scores.items():
        may_predictions[name] = score
    may_predictions.to_parquet(args.output_dir / "may_predictions.parquet", index=False)
    save_models(base_models, args.output_dir, "march_april")

    summary: dict[str, Any] = {
        "protocol": {
            "candidate_train": [TRAIN_START, MAY_START],
            "complete_may_selection": [MAY_START, JUNE_START],
            "may_early": [MAY_START, MAY_MIDPOINT],
            "may_late": [MAY_MIDPOINT, JUNE_START],
            "training_negative_sampling_rate": 0.05,
            "candidate_set": list(scores),
            "outcome_weights": list(OUTCOME_WEIGHTS),
            "stability_ratio": STABILITY_RATIO,
            "material_ap_delta": MATERIAL_AP_DELTA,
            "material_topk_tp_delta": MATERIAL_TOPK_TP_DELTA,
            "june_access": "only after a May-admissible winner is frozen",
        },
        "rows": {
            "train_sample": len(train),
            "train_positives": int(train["label"].sum()),
            "may_complete": len(may),
            "may_positives": int(may["label"].sum()),
        },
        "may_candidates": may_rows,
        "may_winner": None if winner is None else winner["name"],
    }

    if winner is not None:
        # June remains unopened until this point.  Refit the three constituents
        # through May, then evaluate the frozen blend and its headline control.
        refit = load_period(con, args.features, TRAIN_START, JUNE_START, sample_negatives=True)
        refit_models: dict[str, Any] = {}
        for config in CANDIDATES:
            model = build_hgb(config)
            model.fit(refit[config["features"]], refit["label"].to_numpy())
            refit_models[config["name"]] = model

        june = load_period(con, args.features, JUNE_START, TEST_END, sample_negatives=False)
        base_june_scores = {
            name: refit_models[name].predict_proba(june[config_by_name[name]["features"]])[:, 1]
            for name in refit_models
        }
        june_scores = candidate_scores(base_june_scores)
        ensemble_score = june_scores[winner["name"]]
        headline_score = june_scores[BASELINE_NAME]
        budget = int(may["label"].sum())
        ensemble_metrics = june_metrics(june, ensemble_score, budget)
        headline_metrics = june_metrics(june, headline_score, budget)
        ap_delta = ensemble_metrics["pr_auc"] - headline_metrics["pr_auc"]
        tp_delta = (
            ensemble_metrics["top_may_positive_budget"]["true_positives"]
            - headline_metrics["top_may_positive_budget"]["true_positives"]
        )
        ap_ratio = ensemble_metrics["pr_auc"] / headline_metrics["pr_auc"]
        material_june = ap_delta >= MATERIAL_AP_DELTA or (
            tp_delta >= MATERIAL_TOPK_TP_DELTA and ap_ratio >= STABILITY_RATIO
        )

        june_predictions = june[["token_address", "deployer", "t_decision", "label"]].copy()
        june_predictions["ensemble_probability"] = ensemble_score
        june_predictions["headline_probability"] = headline_score
        june_predictions.to_parquet(
            args.output_dir / "june_frozen_predictions.parquet", index=False
        )
        save_models(refit_models, args.output_dir, "march_may_refit")
        (args.output_dir / "frozen_ensemble.json").write_text(
            json.dumps(
                {
                    "candidate": winner["name"],
                    "constituents": list(base_june_scores),
                    "outcome_weights": list(OUTCOME_WEIGHTS),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        summary["rows"].update(
            {
                "refit_sample": len(refit),
                "refit_positives": int(refit["label"].sum()),
                "june_complete": len(june),
                "june_positives": int(june["label"].sum()),
            }
        )
        summary["june"] = {
            "ensemble": ensemble_metrics,
            "headline": headline_metrics,
            "ap_delta_vs_headline": float(ap_delta),
            "top_may_budget_tp_delta_vs_headline": int(tp_delta),
            "ap_ratio_vs_headline": float(ap_ratio),
            "promote_over_headline": bool(material_june),
        }

    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    args.report.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
