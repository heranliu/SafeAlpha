#!/usr/bin/env python3
"""Rebuild Figures 2 and 3 from the saved experiment results and check the plot data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BLUE = "#0F4D92"
BLUE_2 = "#3775BA"
GREEN = "#5A9E62"
ORANGE = "#D28E44"
RED = "#B64342"
GRAY = "#737373"
LIGHT_GRAY = "#B8B8B8"
REGIONS = [
    "North America",
    "Europe",
    "Japan",
    "Asia Pacific ex Japan",
]
REGION_COLORS = {
    "North America": "#0F4D92",
    "Europe": "#D28E44",
    "Japan": "#6B6B6B",
    "Asia Pacific ex Japan": "#5A9E62",
}
REGION_MARKERS = {
    "North America": "o",
    "Europe": "s",
    "Japan": "^",
    "Asia Pacific ex Japan": "D",
}
INTERVAL_COLORS = {
    **REGION_COLORS,
    "Europe": "#AB5B17",
    "Asia Pacific ex Japan": "#377943",
}


def check_values(frame: pd.DataFrame, filename: str) -> None:
    """Compare every column to the archived plot data before saving either figure."""
    expected = pd.read_csv(HERE / filename)
    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True), expected,
        check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12,
        obj=filename,
    )
    print(f"Verified {len(frame)} rows in {filename}")


def bold_font(size):
    return mpl.font_manager.FontProperties(weight="bold", size=size)


def style_axis(ax, grid_color="#D9D9D9") -> None:
    ax.grid(axis="y", color=grid_color, linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#444444")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(axis="both", labelsize=9.2, width=0.75, length=3)


def one(frame: pd.DataFrame, **conditions) -> pd.Series:
    mask = np.ones(len(frame), dtype=bool)
    for column, value in conditions.items():
        mask &= frame[column].eq(value).to_numpy()
    rows = frame.loc[mask]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {conditions}; found {len(rows)}")
    return rows.iloc[0]


def synthetic_figure():
    frame = pd.read_csv(ROOT / "results/paired/revision_summary.csv")
    required = {
        "benchmark", "method", "contamination", "candidates", "budget",
        "gamma", "fdp", "fdp_lo", "fdp_hi", "power", "power_lo",
        "power_hi", "evaluations",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    fig, axes = plt.subplots(
        2, 2, figsize=(7.05, 4.45),
        gridspec_kw={"wspace": 0.30, "hspace": 0.52},
    )
    plotted: list[pd.DataFrame] = []

    # (a) Fair, paired valid baselines.
    ax = axes[0, 0]
    methods = [
        ("SafeAlpha allocation + audit", "Safe-\nAlpha", BLUE),
        ("Uniform e-LOND + audit", "Uniform\n$e$-LOND", GRAY),
        ("Fresh BH-42 + audit", "BH-42", ORANGE),
        ("Fresh BY-42 + audit", "BY-42", GREEN),
        ("Fresh e-BH-42 + audit", "$e$-BH\n42", BLUE_2),
        ("Fresh e-BH-80 + audit", "$e$-BH\n80", LIGHT_GRAY),
    ]
    rows = [
        one(
            frame,
            benchmark="paired-core",
            method=method,
            contamination=False,
        )
        for method, _, _ in methods
    ]
    values = np.array([row["power"] for row in rows], dtype=float)
    lo = np.array([row["power_lo"] for row in rows], dtype=float)
    hi = np.array([row["power_hi"] for row in rows], dtype=float)
    x = np.arange(len(rows))
    ax.bar(
        x, values, width=0.68, color=[color for _, _, color in methods],
        edgecolor="#262626", linewidth=0.65, zorder=3,
    )
    ax.errorbar(
        x, values, yerr=np.vstack([values - lo, hi - values]),
        fmt="none", ecolor="#262626", elinewidth=0.8, capsize=2.0, zorder=4,
    )
    for xpos, value, row in zip(x, values, rows):
        ax.text(
            xpos, value + 0.045, f"{row['evaluations'] / 1000:.2f}k",
            ha="center", va="bottom", fontsize=9.2, color="#333333",
        )
    ax.text(
        0.02, 0.98, "labels: evaluations",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=9.2, color="#555555",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label, _ in methods], fontsize=9.2)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Power")
    ax.set_title("(a) Valid methods, paired stream", loc="left",
                 fontproperties=bold_font(10.0), pad=4)
    style_axis(ax)
    part = pd.DataFrame(rows)
    part["panel"] = "valid_methods"
    plotted.append(part)

    # (b) Leakage Auditor ablation.
    ax = axes[0, 1]
    audit_methods = [
        ("SafeAlpha allocation + audit", "SafeAlpha\n+ audit", BLUE),
        ("SafeAlpha allocation, no audit", "SafeAlpha\nno audit", RED),
        ("Uniform e-LOND + audit", "Uniform\n+ audit", GRAY),
        ("Uniform e-LOND, no audit", "Uniform\nno audit", ORANGE),
    ]
    audit_rows = [
        one(
            frame,
            benchmark="paired-core",
            method=method,
            contamination=True,
        )
        for method, _, _ in audit_methods
    ]
    fdp = np.array([row["fdp"] for row in audit_rows], dtype=float)
    fdp_lo = np.array([row["fdp_lo"] for row in audit_rows], dtype=float)
    fdp_hi = np.array([row["fdp_hi"] for row in audit_rows], dtype=float)
    x = np.arange(len(audit_rows))
    ax.bar(
        x, fdp, width=0.64, color=[color for _, _, color in audit_methods],
        edgecolor="#262626", linewidth=0.65, zorder=3,
    )
    ax.errorbar(
        x, fdp, yerr=np.vstack([fdp - fdp_lo, fdp_hi - fdp]),
        fmt="none", ecolor="#262626", elinewidth=0.8, capsize=2.0, zorder=4,
    )
    for xpos, value, upper in zip(x, fdp, fdp_hi):
        if np.isclose(value, 0.0, atol=1e-12):
            ax.scatter(
                xpos, 0.0, s=24, marker="D", facecolors="white",
                edgecolors="#262626", linewidths=0.8, zorder=6,
                clip_on=False,
            )
        label = f"{value:.4f}" if value < 0.01 else f"{value:.3f}"
        label_y = 0.040 if value < 0.01 else upper + 0.024
        ax.text(
            xpos, label_y, label, ha="center", va="bottom",
            fontsize=9.2, color="#262626", zorder=6,
        )
    ax.axhline(0.10, color="#222222", linewidth=0.9,
               linestyle=(0, (4, 2)), zorder=2)
    ax.text(-0.38, 0.112, r"$\alpha=.10$", ha="left", va="bottom",
            fontsize=9.2, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label, _ in audit_methods], fontsize=9.2)
    ax.set_ylim(0, 0.70)
    ax.set_ylabel("Empirical FDR")
    ax.set_title("(b) Provenance attack", loc="left",
                 fontproperties=bold_font(10.0), pad=4)
    style_axis(ax)
    part = pd.DataFrame(audit_rows)
    part["panel"] = "auditor_ablation"
    plotted.append(part)

    # (c) Allocation power-cost frontier.
    ax = axes[1, 0]
    for method, label, color, marker in [
        ("SafeAlpha allocation", "SafeAlpha", BLUE, "o"),
        ("Uniform e-LOND", "Uniform $e$-LOND", GRAY, "s"),
    ]:
        sub = frame[
            (frame["benchmark"] == "budget-ablation")
            & (frame["method"] == method)
            & (~frame["contamination"].astype(bool))
        ].sort_values("budget")
        if len(sub) != 6:
            raise ValueError(f"Expected six budget rows for {method}")
        ax.plot(
            sub["evaluations"], sub["power"], label=label,
            color=color, marker=marker, markersize=4.2,
            markeredgecolor="#222222", markeredgewidth=0.55,
            linewidth=1.45, zorder=3,
        )
        ax.fill_between(
            sub["evaluations"].to_numpy(float),
            sub["power_lo"].to_numpy(float),
            sub["power_hi"].to_numpy(float),
            color=color, alpha=0.12, linewidth=0, zorder=1,
        )
        part = sub.copy()
        part["panel"] = "budget_frontier"
        plotted.append(part)
    ax.set_xlim(800, 4800)
    ax.set_ylim(0, 0.64)
    ax.set_xlabel("Candidate-block evaluations")
    ax.set_ylabel("Power")
    ax.set_title("(c) Predictable allocation", loc="left",
                 fontproperties=bold_font(10.0), pad=4)
    # Keep the legend in the gap between the two curves, clear of the last point.
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.048, 0.192),
        frameon=False, fontsize=9.2, handlelength=1.8, borderaxespad=0.2,
    )
    style_axis(ax)

    # (d) Long-stream gamma schedules.
    ax = axes[1, 1]
    schemes = [
        ("telescoping", "Original", GRAY),
        ("log-tail", "Log-tail", BLUE_2),
        ("capped-harmonic", "Capped harm.", GREEN),
    ]
    candidate_counts = [1000, 5000]
    centers = np.arange(len(candidate_counts), dtype=float)
    width = 0.24
    for j, (scheme, label, color) in enumerate(schemes):
        scheme_rows = [
            one(
                frame,
                benchmark="scale",
                method="SafeAlpha allocation",
                candidates=count,
                gamma=scheme,
                contamination=False,
            )
            for count in candidate_counts
        ]
        val = np.array([row["power"] for row in scheme_rows], dtype=float)
        lower = np.array([row["power_lo"] for row in scheme_rows], dtype=float)
        upper = np.array([row["power_hi"] for row in scheme_rows], dtype=float)
        xpos = centers + (j - 1) * width
        ax.bar(
            xpos, val, width=width * 0.88, label=label, color=color,
            edgecolor="#262626", linewidth=0.65, zorder=3,
        )
        ax.errorbar(
            xpos, val, yerr=np.vstack([val - lower, upper - val]),
            fmt="none", ecolor="#262626", elinewidth=0.8,
            capsize=2.0, zorder=4,
        )
        part = pd.DataFrame(scheme_rows)
        part["panel"] = "scale"
        plotted.append(part)
    ax.set_xticks(centers)
    ax.set_xticklabels(["1,000\ncandidates", "5,000\ncandidates"])
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Power")
    ax.set_title("(d) Alpha mass at scale", loc="left",
                 fontproperties=bold_font(10.0), pad=4)
    ax.legend(
        loc="upper center", frameon=False, fontsize=9.2, ncol=3,
        columnspacing=0.45, handlelength=0.75, handletextpad=0.3,
        borderaxespad=0.2,
    )
    style_axis(ax)

    fig.subplots_adjust(left=0.078, right=0.992, bottom=0.11, top=0.955)
    plotted_frame = pd.concat(plotted, ignore_index=True)
    check_values(plotted_frame, "fig2_synthetic_plotted_values.csv")
    return fig


def newey_west_mean_interval(values: np.ndarray, lag: int = 6):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n <= lag + 1:
        raise ValueError(f"Need more than {lag + 1} observations; got {n}")
    mean = float(values.mean())
    residual = values - mean
    long_run_var = float(np.dot(residual, residual) / n)
    for ell in range(1, lag + 1):
        gamma = float(np.dot(residual[ell:], residual[:-ell]) / n)
        weight = 1.0 - ell / (lag + 1.0)
        long_run_var += 2.0 * weight * gamma
    se = float(np.sqrt(max(long_run_var, 0.0) / n))
    return mean, mean - 1.96 * se, mean + 1.96 * se, se, n


def market_figure():
    results_dir = ROOT / "results/market"
    candidates = pd.read_csv(results_dir / "market_candidates.csv")
    monthly = pd.read_csv(results_dir / "market_audit_monthly.csv")

    primary = candidates[
        (candidates["scheduler"] == "evidence-ucb")
        & candidates["legal"].astype(bool)
    ].copy()
    if int(primary["discovery"].sum()) == 0:
        raise ValueError("Expected at least one primary discovery")
    primary["log_threshold"] = -np.log(primary["online_level"].to_numpy(float))

    audit = monthly[
        (monthly["proposer"] == "AlphaRouter")
        & (monthly["method"] == "SafeAlpha-primary")
    ].copy()
    audit["date"] = pd.PeriodIndex(audit["date"], freq="M").to_timestamp()
    if set(audit["region"]) != set(REGIONS):
        raise ValueError(f"Unexpected audit regions: {audit['region'].unique()}")

    region_rows = []
    for region in REGIONS:
        values = audit.loc[audit["region"] == region, "rank_ic"].to_numpy()
        mean, lo, hi, se, n = newey_west_mean_interval(values, lag=6)
        region_rows.append(
            {
                "region": region,
                "rank_ic": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "newey_west_se": se,
                "lag": 6,
                "months": n,
            }
        )
    cross_region = pd.DataFrame(region_rows)

    net_wide = audit.pivot(index="date", columns="region", values="net_return")
    net_wide = net_wide[REGIONS].sort_index()
    if net_wide.isna().any().any():
        raise ValueError("Missing a regional net return in the locked audit")
    equal_weight_net = net_wide.mean(axis=1)
    cumulative_net = (1.0 + equal_weight_net).cumprod() - 1.0
    selected_names = primary.loc[primary["discovery"], "candidate"].tolist()
    portfolio = pd.DataFrame(
        {
            "date": cumulative_net.index,
            "equal_weight_net_return": equal_weight_net.to_numpy(),
            "cumulative_net_return": cumulative_net.to_numpy(),
            "cost_bps": 10.0,
            "selected_candidates": "|".join(selected_names),
        }
    )

    check_values(
        primary[["candidate", "log_e", "log_threshold", "discovery",
                 "alpha_weight", "evaluations"]],
        "fig3_market_evidence_plotted_values.csv",
    )
    check_values(cross_region, "fig3_market_cross_region_plotted_values.csv")
    check_values(
        portfolio.assign(date=portfolio["date"].dt.strftime("%Y-%m")),
        "fig3_market_portfolio_plotted_values.csv",
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(7.05, 2.25),
        gridspec_kw={"width_ratios": [1.10, 1.0, 1.18]},
    )

    # (a) Terminal evidence against each routed online boundary.
    ax = axes[0]
    lo = float(
        min(primary["log_e"].min(), primary["log_threshold"].min()) - 0.45
    )
    hi = float(
        max(primary["log_e"].max(), primary["log_threshold"].max()) + 0.45
    )
    ax.plot([lo, hi], [lo, hi], color="#555555", linewidth=0.9,
            linestyle=(0, (4, 2)), zorder=1)
    retained = primary[~primary["discovery"].astype(bool)]
    discovered = primary[primary["discovery"].astype(bool)]
    ax.scatter(
        retained["log_threshold"], retained["log_e"],
        s=24, marker="o", facecolor="#C8C8C8", edgecolor="#444444",
        linewidth=0.55, alpha=0.85, label="retained", zorder=2,
    )
    ax.scatter(
        discovered["log_threshold"], discovered["log_e"],
        s=34, marker="o", facecolor="#0F4D92", edgecolor="#222222",
        linewidth=0.65, label="released", zorder=3,
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("log online threshold")
    ax.set_ylabel("terminal log $e$")
    ax.set_title("(a) Global claim ledger", loc="left",
                 fontproperties=bold_font(10.0), pad=4)
    ax.legend(
        loc="upper left", frameon=False, fontsize=9.2,
        handletextpad=0.35, borderaxespad=0.2,
    )
    style_axis(ax, "#D8D8D8")
    ax.grid(axis="both", color="#D8D8D8", linewidth=0.55, alpha=0.7)

    # (b) Cross-market RankIC with HAC intervals.
    ax = axes[1]
    ypos = np.arange(len(REGIONS))[::-1]
    for y, region in zip(ypos, REGIONS):
        row = cross_region.loc[cross_region["region"] == region].iloc[0]
        x = float(row["rank_ic"])
        ax.errorbar(
            x, y,
            xerr=np.array(
                [[x - float(row["ci_lo"])], [float(row["ci_hi"]) - x]]
            ),
            fmt=REGION_MARKERS[region], markersize=5.4,
            markerfacecolor=REGION_COLORS[region],
            markeredgecolor="#222222", markeredgewidth=0.65,
            ecolor=INTERVAL_COLORS[region], elinewidth=1.1,
            capsize=2.4, capthick=1.0, zorder=3,
        )
    ax.axvline(0.0, color="#777777", linewidth=0.8, zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(
        ["North\nAmerica", "Europe", "Japan", "Asia Pacific\nex Japan"],
        fontsize=9.2,
    )
    ax.set_ylim(-0.55, 3.55)
    ax.set_xlim(-0.02, 0.25)
    ax.set_xticks([0.0, 0.1, 0.2])
    ax.set_xlabel("RankIC")
    ax.set_title("(b) 2019--26 transfer", loc="left",
                 fontproperties=bold_font(10.0), pad=4)
    ax.text(
        0.98, 0.03, "95% NW CI",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=9.2, color="#555555",
    )
    style_axis(ax, "#D8D8D8")
    ax.grid(axis="x", color="#D8D8D8", linewidth=0.55, alpha=0.8)
    ax.grid(axis="y", visible=False)

    # (c) Locked, cost-adjusted, equal-weight four-region audit.
    ax = axes[2]
    start_date = portfolio["date"].min() - pd.DateOffset(months=1)
    plot_dates = pd.DatetimeIndex([start_date]).append(
        pd.DatetimeIndex(portfolio["date"])
    )
    plot_values = np.r_[0.0, portfolio["cumulative_net_return"].to_numpy()]
    ax.plot(plot_dates, plot_values, color="#0F4D92", linewidth=1.8, zorder=3)
    ax.fill_between(
        plot_dates, 0.0, plot_values,
        color="#3775BA", alpha=0.12, linewidth=0, zorder=1,
    )
    ax.axhline(0.0, color="#777777", linewidth=0.8, zorder=2)
    ax.set_title("(c) Net portfolio audit", loc="left",
                 fontproperties=bold_font(10.0), pad=4)
    ax.set_ylabel("Cumulative net return")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_xlim(pd.Timestamp("2018-09-01"), pd.Timestamp("2026-09-01"))
    ax.set_xticks(
        [
            pd.Timestamp("2019-01-01"),
            pd.Timestamp("2022-01-01"),
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2026-01-01"),
        ]
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.text(
        0.04, 0.96, "10 bps one-way cost",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=9.2, color="#555555",
    )
    style_axis(ax, "#D8D8D8")

    fig.subplots_adjust(
        left=0.075, right=0.992, bottom=0.238, top=0.850, wspace=0.55
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "build/figures",
        help="Where to save PDFs and editable SVGs (default: repository build/figures)",
    )
    dest = parser.parse_args().out_dir.resolve()
    if dest in (ROOT / "figures", HERE):
        parser.error("Choose a separate output directory to preserve the reference files.")
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 9.3,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    figures = {"figure2": synthetic_figure(), "figure3": market_figure()}
    dest.mkdir(parents=True, exist_ok=True)
    for stem, fig in figures.items():
        for extension in ("pdf", "svg"):
            path = dest / f"{stem}.{extension}"
            if path.is_symlink():
                parser.error(f"Refusing to write through symbolic link {path}")
            fig.savefig(path)
            print(f"Wrote {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
