"""Plot the frozen May-only intrinsic model's diagnostic split gains."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd


INPUT = pathlib.Path(
    "artifacts/models/intrinsic_residual/may_model_split_gain_importance.csv"
)
OUTPUT = pathlib.Path("artifacts/part2/intrinsic_split_gain_top10.png")
REPORT = pathlib.Path("reports/intrinsic_split_gain_top10.md")

DISPLAY_NAMES = {
    "creator_deployment_recency_density": "Creator deployment recency density",
    "deployer_launches_24h": "Deployer launches (24 h)",
    "inner_instruction_count": "Inner instruction count",
    "creator_same_tx_spend_sol": "Creator same-tx spend (SOL)",
    "dev_buy_token_amount": "Dev-buy token amount",
    "deployer_launches_1h": "Deployer launches (1 h)",
    "seconds_since_deployer_launch": "Time since deployer launch",
    "fee_lamports": "Transaction fee (lamports)",
    "log_count": "Log count",
    "static_account_count": "Static account count",
}


def main() -> None:
    frame = pd.read_csv(INPUT).head(10).copy()
    frame["gain_pct"] = 100.0 * frame["normalized_gain"]
    frame["display_name"] = frame["feature"].map(DISPLAY_NAMES)
    if frame["display_name"].isna().any():
        missing = frame.loc[frame["display_name"].isna(), "feature"].tolist()
        raise ValueError(f"Missing display names: {missing}")

    # Reverse so the largest feature appears at the top of barh.
    plot_frame = frame.iloc[::-1].reset_index(drop=True)
    colors = ["#3775BA"] * len(plot_frame)
    colors[-1] = "#0F4D92"

    plt.rcParams.update(
        {
            "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 13,
            "axes.titlesize": 19,
            "axes.labelsize": 14,
            "axes.linewidth": 1.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(11.5, 7.2), facecolor="white")
    bars = ax.barh(
        plot_frame["display_name"],
        plot_frame["gain_pct"],
        color=colors,
        edgecolor="#1E293B",
        linewidth=0.65,
        height=0.68,
    )

    ax.set_title(
        "May-selected unseen-deployer HGB: top split gains",
        loc="left",
        pad=20,
        fontweight="bold",
        color="#172033",
    )
    ax.text(
        0.0,
        1.015,
        "Diagnostic model attribution, not a causal effect",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12.5,
        color="#596579",
    )
    ax.set_xlabel("Share of positive split gain (%)", labelpad=10)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(2.5))
    ax.grid(axis="x", which="major", color="#D9DEE7", linewidth=0.8)
    ax.grid(axis="x", which="minor", color="#EEF1F5", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(20.5, frame["gain_pct"].max() + 2.0))
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", colors="#4D596B")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#8A94A6")

    for bar, value in zip(bars, plot_frame["gain_pct"]):
        ax.text(
            bar.get_width() + 0.28,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center",
            ha="left",
            fontsize=12.5,
            fontweight="bold",
            color="#172033",
        )

    top10_share = frame["gain_pct"].sum()
    fig.text(
        0.985,
        0.018,
        (
            f"Top 10 account for {top10_share:.2f}% of total positive split gain.  "
            "Frozen on complete May; no June labels used."
        ),
        ha="right",
        va="bottom",
        fontsize=10.5,
        color="#596579",
    )
    fig.subplots_adjust(left=0.34, right=0.965, top=0.85, bottom=0.15)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# May-only intrinsic split-gain diagnostic",
        "",
        "Frozen unseen-deployer HGB selected on complete May. Split gain is a "
        "model diagnostic, not a causal effect. No June labels are used.",
        "",
        "| Rank | Exact feature | Split gain | Share | Splits |",
        "|---:|---|---:|---:|---:|",
    ]
    for rank, row in frame.reset_index(drop=True).iterrows():
        lines.append(
            f"| {rank + 1} | `{row['feature']}` | {row['split_gain']:.6f} | "
            f"{row['gain_pct']:.6f}% | {int(row['split_count'])} |"
        )
    lines.extend(
        [
            "",
            f"Top-10 share: **{top10_share:.6f}%**.",
            "",
            f"Figure: `{OUTPUT.as_posix()}`.",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT)
    print(REPORT)


if __name__ == "__main__":
    main()
