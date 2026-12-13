"""Shared data readers, formula bank and audit metrics for market_replay_revision.

Eligible scores at month t use returns through t-1. Two deliberately
ineligible formulas exercise the auditor. For a bounded score in [-1, 1],
the replay uses a predictable stake in [0, 1) as in Equation (3).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


REGION_FILES = {
    "North America": "North_America_25_Portfolios_ME_BE-ME.csv",
    "Europe": "Europe_25_Portfolios_ME_BE-ME.csv",
    "Japan": "Japan_25_Portfolios_ME_BE-ME.csv",
    "Asia Pacific ex Japan": "Asia_Pacific_ex_Japan_25_Portfolios_ME_BE-ME.csv",
}


@dataclass(frozen=True)
class Config:
    alpha: float = 0.10
    betting_fraction: float = 0.35
    max_allocations_per_month: int = 14
    discovery_end: str = "2018-12"
    audit_start: str = "2019-01"
    cost_bps: float = 10.0


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    window: int
    complexity: int
    expression: str
    legal: bool = True


def read_french_monthly(path: Path) -> pd.DataFrame:
    """Read the first (value-weighted monthly) table from a French CSV."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    marker = next(
        i for i, line in enumerate(lines) if "Average Value Weighted Returns -- Monthly" in line
    )
    header = [x.strip() for x in lines[marker + 1].split(",")][1:]
    rows: list[list[float | str]] = []
    for line in lines[marker + 2 :]:
        first = line.split(",", 1)[0].strip()
        if not re.fullmatch(r"\d{6}", first):
            if rows:
                break
            continue
        values = [float(x.strip()) for x in line.split(",")[1:]]
        rows.append([first, *values])
    frame = pd.DataFrame(rows, columns=["date", *header])
    frame["date"] = pd.PeriodIndex(frame["date"], freq="M")
    frame = frame.set_index("date").astype(float) / 100.0
    frame = frame.mask(frame <= -0.999)
    if frame.shape[1] != 25:
        raise ValueError(f"Expected 25 portfolios in {path}, got {frame.shape[1]}")
    return frame


def _zscore_cross_section(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not np.any(np.isfinite(values)):
        return np.full_like(values, np.nan)
    sd = np.nanstd(values)
    if not np.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(values)
    return (values - np.nanmean(values)) / sd


def _rank_score(values: np.ndarray) -> np.ndarray:
    ranks = rankdata(np.nan_to_num(values, nan=np.nanmedian(values)), method="average")
    return (ranks - ranks.mean()) / max(ranks.std(), 1e-12)


def candidate_bank() -> list[Candidate]:
    """Fixed DSL bank with two decoys using current or future returns."""
    specs: list[Candidate] = [
        Candidate("mom12+lowvol12", "blend", 12, 5, "z(sum(ret,12))-0.35*z(sd(ret,12))"),
        Candidate("riskadj3", "risk-adjusted momentum", 3, 4, "mean(ret,3)/(sd(ret,3)+eps)"),
        Candidate("mom3+lowvol6", "blend", 6, 5, "z(sum(ret,3))-0.35*z(sd(ret,6))"),
        Candidate("riskadj6", "risk-adjusted momentum", 6, 4, "mean(ret,6)/(sd(ret,6)+eps)"),
        Candidate("mom12", "momentum", 12, 2, "sum(ret,12)"),
        Candidate("mom6", "momentum", 6, 2, "sum(ret,6)"),
        Candidate("mom3", "momentum", 3, 2, "sum(ret,3)"),
        Candidate("mom9", "momentum", 9, 2, "sum(ret,9)"),
        Candidate("mom18", "momentum", 18, 2, "sum(ret,18)"),
        Candidate("mom24", "momentum", 24, 2, "sum(ret,24)"),
        Candidate("riskadj9", "risk-adjusted momentum", 9, 4, "mean(ret,9)/(sd(ret,9)+eps)"),
        Candidate("riskadj12", "risk-adjusted momentum", 12, 4, "mean(ret,12)/(sd(ret,12)+eps)"),
        Candidate("riskadj18", "risk-adjusted momentum", 18, 4, "mean(ret,18)/(sd(ret,18)+eps)"),
        Candidate("riskadj24", "risk-adjusted momentum", 24, 4, "mean(ret,24)/(sd(ret,24)+eps)"),
        Candidate("lowvol3", "low volatility", 3, 2, "-sd(ret,3)"),
        Candidate("lowvol6", "low volatility", 6, 2, "-sd(ret,6)"),
        Candidate("lowvol12", "low volatility", 12, 2, "-sd(ret,12)"),
        Candidate("lowvol24", "low volatility", 24, 2, "-sd(ret,24)"),
        Candidate("reversal1", "reversal", 1, 2, "-ret[-1]"),
        Candidate("reversal3", "reversal", 3, 2, "-sum(ret,3)"),
        Candidate("reversal6", "reversal", 6, 2, "-sum(ret,6)"),
        Candidate("accel3_12", "acceleration", 12, 4, "z(sum(ret,3))-z(sum(ret,12)/4)"),
        Candidate("accel6_24", "acceleration", 24, 4, "z(sum(ret,6))-z(sum(ret,24)/4)"),
        Candidate("mom6+lowvol12", "blend", 12, 5, "z(sum(ret,6))-0.35*z(sd(ret,12))"),
        Candidate("mom9+lowvol12", "blend", 12, 5, "z(sum(ret,9))-0.35*z(sd(ret,12))"),
        Candidate("mom12+lowvol6", "blend", 12, 5, "z(sum(ret,12))-0.35*z(sd(ret,6))"),
        Candidate("mom18+lowvol12", "blend", 18, 5, "z(sum(ret,18))-0.35*z(sd(ret,12))"),
        Candidate("mom24+lowvol12", "blend", 24, 5, "z(sum(ret,24))-0.35*z(sd(ret,12))"),
        Candidate("value", "characteristic", 1, 1, "bm_rank"),
        Candidate("small", "characteristic", 1, 1, "-size_rank"),
        Candidate("value+mom6", "blend", 6, 4, "z(bm_rank)+z(sum(ret,6))"),
        Candidate("value+mom12", "blend", 12, 4, "z(bm_rank)+z(sum(ret,12))"),
        Candidate("small+mom6", "blend", 6, 4, "z(-size_rank)+z(sum(ret,6))"),
        Candidate("small+mom12", "blend", 12, 4, "z(-size_rank)+z(sum(ret,12))"),
        Candidate("value+lowvol6", "blend", 6, 4, "z(bm_rank)-z(sd(ret,6))"),
        Candidate("small+lowvol6", "blend", 6, 4, "z(-size_rank)-z(sd(ret,6))"),
        Candidate("downside6", "downside risk", 6, 3, "-sqrt(mean(min(ret,0)^2,6))"),
        Candidate("downside12", "downside risk", 12, 3, "-sqrt(mean(min(ret,0)^2,12))"),
        Candidate("drawdown6", "drawdown", 6, 4, "cumret(ret,6)-max(cumret(ret,6))"),
        Candidate("drawdown12", "drawdown", 12, 4, "cumret(ret,12)-max(cumret(ret,12))"),
        Candidate("future_return_decoy", "forbidden", 1, 1, "lead(ret,1)", False),
        Candidate("contemporaneous_decoy", "forbidden", 1, 1, "ret[t]", False),
    ]
    return specs


def score_panel(returns: pd.DataFrame, candidate: Candidate) -> pd.DataFrame:
    """Use data through t-1 for legal candidates and generate both decoy signals."""
    lag = returns.shift(1)
    name = candidate.name
    w = candidate.window
    size = np.repeat(np.arange(1, 6), 5).astype(float)
    bm = np.tile(np.arange(1, 6), 5).astype(float)
    static_size = pd.DataFrame(
        np.tile(size, (len(returns), 1)), index=returns.index, columns=returns.columns
    )
    static_bm = pd.DataFrame(
        np.tile(bm, (len(returns), 1)), index=returns.index, columns=returns.columns
    )

    def rolling_sum(window: int) -> pd.DataFrame:
        return lag.rolling(window, min_periods=window).sum()

    def rolling_mean(window: int) -> pd.DataFrame:
        return lag.rolling(window, min_periods=window).mean()

    def rolling_sd(window: int) -> pd.DataFrame:
        return lag.rolling(window, min_periods=window).std(ddof=0)

    def cs_z(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.apply(lambda row: _zscore_cross_section(row.to_numpy()), axis=1, result_type="expand").set_axis(
            returns.columns, axis=1
        )

    if name.startswith("riskadj"):
        result = rolling_mean(w) / (rolling_sd(w) + 1e-6)
    elif name.startswith("mom") and "+lowvol" not in name:
        result = rolling_sum(w)
    elif name.startswith("lowvol"):
        result = -rolling_sd(w)
    elif name.startswith("reversal"):
        result = -rolling_sum(w)
    elif name == "accel3_12":
        result = cs_z(rolling_sum(3)) - cs_z(rolling_sum(12) / 4.0)
    elif name == "accel6_24":
        result = cs_z(rolling_sum(6)) - cs_z(rolling_sum(24) / 4.0)
    elif "+lowvol" in name and name.startswith("mom"):
        mw = int(re.search(r"mom(\d+)", name).group(1))
        vw = int(re.search(r"lowvol(\d+)", name).group(1))
        result = cs_z(rolling_sum(mw)) - 0.35 * cs_z(rolling_sd(vw))
    elif name == "value":
        result = static_bm
    elif name == "small":
        result = -static_size
    elif name.startswith("value+mom"):
        mw = int(re.search(r"mom(\d+)", name).group(1))
        result = cs_z(static_bm) + cs_z(rolling_sum(mw))
    elif name.startswith("small+mom"):
        mw = int(re.search(r"mom(\d+)", name).group(1))
        result = cs_z(-static_size) + cs_z(rolling_sum(mw))
    elif name == "value+lowvol6":
        result = cs_z(static_bm) - cs_z(rolling_sd(6))
    elif name == "small+lowvol6":
        result = cs_z(-static_size) - cs_z(rolling_sd(6))
    elif name.startswith("downside"):
        result = -np.sqrt(lag.clip(upper=0).pow(2).rolling(w, min_periods=w).mean())
    elif name.startswith("drawdown"):
        wealth = (1.0 + lag).rolling(w, min_periods=w).apply(np.prod, raw=True)
        result = wealth - wealth.rolling(w, min_periods=1).max()
    elif name == "future_return_decoy":
        result = returns.shift(-1)
    elif name == "contemporaneous_decoy":
        result = returns.copy()
    else:
        raise ValueError(f"Unknown candidate {name}")
    return result.astype(float)


def rank_ic(score: np.ndarray, future_return: np.ndarray) -> float:
    mask = np.isfinite(score) & np.isfinite(future_return)
    if mask.sum() < 5:
        return float("nan")
    if np.nanstd(score[mask]) < 1e-12 or np.nanstd(future_return[mask]) < 1e-12:
        return float("nan")
    value = spearmanr(score[mask], future_return[mask]).statistic
    return float(np.clip(value, -1.0, 1.0))


def residualized_ic(score: np.ndarray, future_return: np.ndarray) -> float:
    """Pearson IC after two-way size/BM fixed-effect residualization."""
    size = np.repeat(np.arange(5), 5)
    bm = np.tile(np.arange(5), 5)
    design = np.column_stack(
        [
            np.ones(25),
            *(size == j for j in range(1, 5)),
            *(bm == j for j in range(1, 5)),
        ]
    ).astype(float)
    mask = np.isfinite(score) & np.isfinite(future_return)
    if mask.sum() < design.shape[1] + 2:
        return float("nan")
    x = score[mask]
    y = future_return[mask]
    d = design[mask]
    xr = x - d @ np.linalg.lstsq(d, x, rcond=None)[0]
    yr = y - d @ np.linalg.lstsq(d, y, rcond=None)[0]
    if np.std(xr) < 1e-12 or np.std(yr) < 1e-12:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def score_turnover(scores: pd.DataFrame, end: pd.Period) -> float:
    subset = scores.loc[:end].dropna()
    if len(subset) < 2:
        return 0.0
    ranks = subset.apply(lambda row: rankdata(row), axis=1, result_type="expand")
    delta = np.abs(np.diff(ranks.to_numpy(), axis=0)).mean()
    return float(delta / max(scores.shape[1] - 1, 1))


def portfolio_weights(score: np.ndarray) -> np.ndarray:
    order = np.argsort(score)
    weights = np.zeros(len(score))
    weights[order[:5]] = -0.2
    weights[order[-5:]] = 0.2
    return weights


def audit_portfolio(
    proposer: str,
    method: str,
    selected: list[str],
    scores: dict[str, dict[str, pd.DataFrame]],
    returns: dict[str, pd.DataFrame],
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly_rows, metric_rows = [], []
    audit_start = pd.Period(cfg.audit_start, "M")
    if not selected:
        return pd.DataFrame(), pd.DataFrame()
    for region, ret in returns.items():
        previous = np.zeros(ret.shape[1])
        for date in ret.index:
            if date < audit_start:
                continue
            components = []
            for name in selected:
                row = scores[region][name].loc[date].to_numpy()
                components.append(_rank_score(row))
            ensemble = np.nanmean(np.vstack(components), axis=0)
            weights = portfolio_weights(ensemble)
            one_way_turnover = 0.5 * float(np.abs(weights - previous).sum())
            gross = float(weights @ ret.loc[date].to_numpy())
            net = gross - cfg.cost_bps / 10_000.0 * one_way_turnover
            ric = rank_ic(ensemble, ret.loc[date].to_numpy())
            neutral_ic = residualized_ic(ensemble, ret.loc[date].to_numpy())
            monthly_rows.append(
                {
                    "proposer": proposer,
                    "method": method,
                    "region": region,
                    "date": str(date),
                    "rank_ic": ric,
                    "neutral_ic": neutral_ic,
                    "gross_return": gross,
                    "net_return": net,
                    "one_way_turnover": one_way_turnover,
                    "selected_candidates": "|".join(selected),
                }
            )
            previous = weights
        region_frame = pd.DataFrame([r for r in monthly_rows if r["region"] == region and r["proposer"] == proposer and r["method"] == method])
        x = region_frame["rank_ic"].to_numpy()
        net = region_frame["net_return"].to_numpy()
        gross = region_frame["gross_return"].to_numpy()
        wealth = np.cumprod(1.0 + net)
        drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
        years = pd.PeriodIndex(region_frame["date"], freq="M").year
        yearly = pd.Series(net).groupby(years).apply(lambda z: np.prod(1 + z) - 1)
        metric_rows.append(
            {
                "proposer": proposer,
                "method": method,
                "region": region,
                "selected_count": len(selected),
                "rank_ic": np.nanmean(x),
                "icir_annualized": np.nanmean(x) / np.nanstd(x, ddof=1) * math.sqrt(12),
                "neutral_ic": region_frame["neutral_ic"].mean(),
                "gross_ann_return": np.prod(1 + gross) ** (12 / len(gross)) - 1,
                "net_ann_return": np.prod(1 + net) ** (12 / len(net)) - 1,
                "net_sharpe": np.mean(net) / np.std(net, ddof=1) * math.sqrt(12),
                "max_drawdown": np.min(drawdown),
                "monthly_turnover": region_frame["one_way_turnover"].mean(),
                "positive_year_fraction": float((yearly > 0).mean()),
                "worst_year_return": float(yearly.min()),
                "months": len(region_frame),
            }
        )
    return pd.DataFrame(monthly_rows), pd.DataFrame(metric_rows)
