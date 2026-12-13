#!/usr/bin/env python3
"""Single-ledger SafeAlpha replay with predictable alpha routing.

The replay registers one formal claim per factor:

    both the conditional mean of the equally weighted four-region RankIC and
    the conditional mean of bounded, cost-adjusted long-short utility are
    positive.

Candidates arrive in five chronological waves.  Every wave receives a
predeclared share of the global alpha budget.  Within a wave, the Alpha Router
uses only the pre-registration history to assign predictable candidate
weights.  Formal evidence begins in the next month.  The primary scheduler is
an evidence-UCB policy. A uniform scheduler provides the comparison.
The replay requires all four original May 2026 CSVs. It checks their
SHA-256 digests before creating output files.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from download_data import verified_csv_hashes
import market_replay as legacy


WAVE_DATES = [
    pd.Period("1992-01", "M"),
    pd.Period("1997-01", "M"),
    pd.Period("2002-01", "M"),
    pd.Period("2007-01", "M"),
    pd.Period("2012-01", "M"),
]
WAVE_MASS = np.array([0.30, 0.25, 0.20, 0.15, 0.10], dtype=float)
NET_RETURN_SCALE = 0.05
NET_RETURN_STAKE = 0.50
ROUTER_RANKIC_CAP_MONTHS = 60
ROUTER_TEMPERATURE = 8.0
ROUTER_TURNOVER_PENALTY = 0.010
ROUTER_COMPLEXITY_PENALTY = 0.0015


def proposal_dates(n: int) -> list[pd.Period]:
    return [WAVE_DATES[min(i // 8, len(WAVE_DATES) - 1)] for i in range(n)]


def regional_mean_ic(
    candidate: legacy.Candidate,
    date: pd.Period,
    scores: dict[str, dict[str, pd.DataFrame]],
    returns: dict[str, pd.DataFrame],
) -> tuple[float, dict[str, float]]:
    component = {
        region: legacy.rank_ic(
            scores[region][candidate.name].loc[date].to_numpy(),
            returns[region].loc[date].to_numpy(),
        )
        for region in returns
    }
    values = np.asarray(list(component.values()), dtype=float)
    return float(np.mean(values)) if np.all(np.isfinite(values)) else float("nan"), component


def regional_net_utility(
    candidate: legacy.Candidate,
    date: pd.Period,
    scores: dict[str, dict[str, pd.DataFrame]],
    returns: dict[str, pd.DataFrame],
    previous_weights: np.ndarray,
    cost_bps: float,
) -> tuple[float, dict[str, float], np.ndarray]:
    """Cost-adjusted factor return and updated holdings for one evidence block."""
    component: dict[str, float] = {}
    updated = previous_weights.copy()
    for region_id, region in enumerate(returns):
        signal = scores[region][candidate.name].loc[date].to_numpy()
        weights = legacy.portfolio_weights(signal)
        turnover = 0.5 * float(
            np.abs(weights - previous_weights[region_id]).sum()
        )
        gross = float(weights @ returns[region].loc[date].to_numpy())
        component[region] = gross - cost_bps / 10_000.0 * turnover
        updated[region_id] = weights
    values = np.asarray(list(component.values()), dtype=float)
    return (
        float(np.mean(values)) if np.all(np.isfinite(values)) else float("nan"),
        component,
        updated,
    )


def proposal_score(
    candidate: legacy.Candidate,
    date: pd.Period,
    scores: dict[str, dict[str, pd.DataFrame]],
    returns: dict[str, pd.DataFrame],
    turnover: float,
) -> float:
    """Proposal-time score using finite RankIC in an up-to-60-month window."""
    start = max(
        returns["North America"].index.min(),
        date - ROUTER_RANKIC_CAP_MONTHS,
    )
    values = []
    for month in returns["North America"].loc[start : date - 1].index:
        x, _ = regional_mean_ic(candidate, month, scores, returns)
        if np.isfinite(x):
            values.append(x)
    mean_ic = float(np.mean(values)) if values else -1.0
    return (
        mean_ic
        - ROUTER_TURNOVER_PENALTY * turnover
        - ROUTER_COMPLEXITY_PENALTY * candidate.complexity
    )


def alpha_router(
    bank: list[legacy.Candidate],
    dates: list[pd.Period],
    scores: dict[str, dict[str, pd.DataFrame]],
    returns: dict[str, pd.DataFrame],
    turnover: np.ndarray,
    temperature: float = ROUTER_TEMPERATURE,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate a pathwise unit alpha budget using proposal-time information."""
    weights = np.zeros(len(bank), dtype=float)
    prior = np.full(len(bank), np.nan, dtype=float)
    for wave_id, date in enumerate(WAVE_DATES):
        members = np.array(
            [
                i
                for i, (candidate, proposal_date) in enumerate(zip(bank, dates))
                if candidate.legal and proposal_date == date
            ],
            dtype=int,
        )
        if not len(members):
            continue
        scores_wave = np.array(
            [
                proposal_score(bank[i], date, scores, returns, turnover[i])
                for i in members
            ],
            dtype=float,
        )
        prior[members] = scores_wave
        logits = temperature * (scores_wave - scores_wave.max())
        share = np.exp(np.clip(logits, -40.0, 0.0))
        share /= share.sum()
        weights[members] = WAVE_MASS[wave_id] * share
    if not np.isclose(weights.sum(), 1.0):
        raise AssertionError(f"alpha weights sum to {weights.sum()}")
    return weights, prior


def run_scheduler(
    mode: str,
    bank: list[legacy.Candidate],
    dates: list[pd.Period],
    gamma: np.ndarray,
    prior: np.ndarray,
    turnover: np.ndarray,
    scores: dict[str, dict[str, pd.DataFrame]],
    returns: dict[str, pd.DataFrame],
    cfg: legacy.Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a predictable evidence-UCB or uniform allocation policy."""
    if mode not in {"evidence-ucb", "uniform"}:
        raise ValueError(mode)
    n = len(bank)
    loge = np.zeros((n, 2), dtype=float)
    used = np.zeros(n, dtype=int)
    active = np.array([candidate.legal for candidate in bank], dtype=bool)
    stop_date: list[str | None] = [
        None if candidate.legal else "quarantined" for candidate in bank
    ]
    stop_reason: list[str | None] = [
        None if candidate.legal else "future-reference" for candidate in bank
    ]
    history: list[dict[str, object]] = []
    previous_weights = np.zeros(
        (n, len(returns), returns["North America"].shape[1]), dtype=float
    )
    end = pd.Period(cfg.discovery_end, "M")
    warmup = 12
    futility_after = 24
    futility_loge = -4.0

    for date in returns["North America"].index:
        if date > end:
            break
        eligible = np.array(
            [
                i
                for i, candidate in enumerate(bank)
                if candidate.legal and active[i] and dates[i] < date
            ],
            dtype=int,
        )
        if not len(eligible):
            continue

        if mode == "uniform":
            priority = -used[eligible].astype(float)
        else:
            growth = loge[eligible].min(axis=1) / np.maximum(
                used[eligible], 1
            )
            optimism = 0.15 / np.sqrt(1.0 + used[eligible])
            priority = (
                growth
                + optimism
                - ROUTER_TURNOVER_PENALTY * turnover[eligible]
                - ROUTER_COMPLEXITY_PENALTY
                * np.array([bank[i].complexity for i in eligible])
            )
            priority[used[eligible] < warmup] += 1_000.0
        order = np.lexsort((eligible, -priority))
        chosen = eligible[order[: cfg.max_allocations_per_month]]

        for i in chosen:
            x_ic, ic_components = regional_mean_ic(
                bank[i], date, scores, returns
            )
            net_return, net_components, updated = regional_net_utility(
                bank[i],
                date,
                scores,
                returns,
                previous_weights[i],
                cfg.cost_bps,
            )
            if not np.isfinite(x_ic) or not np.isfinite(net_return):
                continue
            x_net = float(
                np.clip(net_return / NET_RETURN_SCALE, -1.0, 1.0)
            )
            loge[i, 0] += math.log1p(cfg.betting_fraction * x_ic)
            loge[i, 1] += math.log1p(NET_RETURN_STAKE * x_net)
            previous_weights[i] = updated
            used[i] += 1
            joint_loge = float(loge[i].min())
            history.append(
                {
                    "scheduler": mode,
                    "date": str(date),
                    "candidate_index": i + 1,
                    "candidate": bank[i].name,
                    "regional_mean_rank_ic": x_ic,
                    "regional_mean_net_return": net_return,
                    "bounded_net_utility": x_net,
                    "ic_log_e": loge[i, 0],
                    "net_log_e": loge[i, 1],
                    "log_e": joint_loge,
                    "alpha_weight": gamma[i],
                    "allocation_index": float(priority[np.flatnonzero(eligible == i)[0]]),
                    **{
                        f"rank_ic_{region}": value
                        for region, value in ic_components.items()
                    },
                    **{
                        f"net_return_{region}": value
                        for region, value in net_components.items()
                    },
                }
            )
            sufficient = math.log(1.0 / (cfg.alpha * gamma[i]))
            if joint_loge >= sufficient:
                active[i] = False
                stop_date[i] = str(date)
                stop_reason[i] = "threshold"
            elif used[i] >= futility_after and joint_loge < futility_loge:
                active[i] = False
                stop_date[i] = str(date)
                stop_reason[i] = "futility"

    for i, candidate in enumerate(bank):
        if candidate.legal and active[i]:
            active[i] = False
            stop_date[i] = cfg.discovery_end
            stop_reason[i] = "horizon"

    discoveries = 0
    rows = []
    for i, candidate in enumerate(bank):
        level = cfg.alpha * gamma[i] * (discoveries + 1) if candidate.legal else 0.0
        joint_loge = float(loge[i].min())
        reject = bool(
            candidate.legal
            and level > 0
            and joint_loge >= math.log(1.0 / level)
        )
        discoveries += int(reject)
        rows.append(
            {
                "scheduler": mode,
                "candidate_index": i + 1,
                "candidate": candidate.name,
                "family": candidate.family,
                "expression": candidate.expression,
                "proposal_date": str(dates[i]),
                "legal": candidate.legal,
                "audit_status": "pass" if candidate.legal else "quarantined",
                "alpha_weight": gamma[i],
                "proposal_score": prior[i],
                "evaluations": int(used[i]),
                "stop_date": stop_date[i],
                "stop_reason": stop_reason[i],
                "turnover_proxy": turnover[i],
                "complexity": candidate.complexity,
                "ic_log_e": loge[i, 0] if candidate.legal else float("-inf"),
                "net_log_e": loge[i, 1] if candidate.legal else float("-inf"),
                "log_e": joint_loge if candidate.legal else float("-inf"),
                "e_value": (
                    math.exp(min(joint_loge, 700.0))
                    if candidate.legal
                    else 0.0
                ),
                "online_level": level,
                "discovery": reject,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(history)


def commit_permutation_sensitivity(
    candidates: pd.DataFrame,
    bank: list[legacy.Candidate],
    dates: list[pd.Period],
    alpha: float,
    repetitions: int = 500,
    seed: int = 20270728,
) -> pd.DataFrame:
    """Permute commit order within proposal waves, holding evidence fixed."""
    rng = np.random.default_rng(seed)
    legal = candidates["legal"].astype(bool).to_numpy()
    loge = candidates["log_e"].to_numpy(float)
    gamma = candidates["alpha_weight"].to_numpy(float)
    primary = set(candidates.loc[candidates["discovery"], "candidate"])
    rows = []
    groups = [
        np.array([i for i, d in enumerate(dates) if d == wave and legal[i]], dtype=int)
        for wave in WAVE_DATES
    ]
    for rep in range(repetitions):
        order = np.concatenate([rng.permutation(group) for group in groups if len(group)])
        selected: list[str] = []
        for i in order:
            level = alpha * gamma[i] * (len(selected) + 1)
            if loge[i] >= math.log(1.0 / level):
                selected.append(bank[i].name)
        chosen = set(selected)
        union = primary | chosen
        jaccard = len(primary & chosen) / len(union) if union else 1.0
        rows.append(
            {
                "repetition": rep,
                "discoveries": len(selected),
                "jaccard_to_primary": jaccard,
                "selected_candidates": "|".join(sorted(selected)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data/french/raw",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "reproduced/market",
    )
    args = parser.parse_args()
    try:
        panel_hashes = verified_csv_hashes(args.data_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if set(panel_hashes) != set(legacy.REGION_FILES.values()):
        parser.error("The panel manifest and replay region files disagree.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = legacy.Config()

    returns = {
        region: legacy.read_french_monthly(args.data_dir / filename)
        for region, filename in legacy.REGION_FILES.items()
    }
    common = returns["North America"].index
    for frame in returns.values():
        common = common.intersection(frame.index)
    returns = {region: frame.loc[common] for region, frame in returns.items()}
    bank = legacy.candidate_bank()
    dates = proposal_dates(len(bank))
    scores = {
        region: {candidate.name: legacy.score_panel(frame, candidate) for candidate in bank}
        for region, frame in returns.items()
    }
    turnover = np.array(
        [
            float(
                np.mean(
                    [
                        legacy.score_turnover(
                            scores[region][candidate.name],
                            min(date, pd.Period(cfg.discovery_end, "M")),
                        )
                        for region in returns
                    ]
                )
            )
            for candidate, date in zip(bank, dates)
        ]
    )
    gamma, prior = alpha_router(bank, dates, scores, returns, turnover)

    candidate_frames = []
    evidence_frames = []
    for mode in ("evidence-ucb", "uniform"):
        candidates, evidence = run_scheduler(
            mode, bank, dates, gamma, prior, turnover, scores, returns, cfg
        )
        candidate_frames.append(candidates)
        evidence_frames.append(evidence)
    candidates = pd.concat(candidate_frames, ignore_index=True)
    evidence = pd.concat(evidence_frames, ignore_index=True)
    primary = candidates[candidates["scheduler"] == "evidence-ucb"].copy()
    selected = primary.loc[primary["discovery"], "candidate"].tolist()

    monthly, metrics = legacy.audit_portfolio(
        "AlphaRouter", "SafeAlpha-primary", selected, scores, returns, cfg
    )
    sensitivity = commit_permutation_sensitivity(
        primary, bank, dates, cfg.alpha
    )
    summary = pd.DataFrame(
        [
            {
                "scheduler": mode,
                "searched_candidates": len(bank),
                "legal_candidates": int(frame["legal"].sum()),
                "discoveries": int(frame["discovery"].sum()),
                "evaluations": int(frame["evaluations"].sum()),
                "selected_candidates": "|".join(
                    frame.loc[frame["discovery"], "candidate"].tolist()
                ),
            }
            for mode, frame in candidates.groupby("scheduler", sort=False)
        ]
    )

    candidates.to_csv(args.out_dir / "market_candidates.csv", index=False)
    evidence.to_csv(args.out_dir / "market_evidence_paths.csv", index=False)
    monthly.to_csv(args.out_dir / "market_audit_monthly.csv", index=False)
    metrics.to_csv(args.out_dir / "market_audit_metrics.csv", index=False)
    sensitivity.to_csv(args.out_dir / "market_order_sensitivity.csv", index=False)
    summary.to_csv(args.out_dir / "market_governance_summary.csv", index=False)
    pd.DataFrame([asdict(candidate) for candidate in bank]).to_csv(
        args.out_dir / "candidate_bank.csv", index=False
    )

    first_prefix_start = max(
        common.min(), WAVE_DATES[0] - ROUTER_RANKIC_CAP_MONTHS
    )
    first_prefix_end = WAVE_DATES[0] - 1
    metadata = {
        "formal_claim": (
            "positive conditional means for equally weighted four-region "
            "RankIC and bounded cost-adjusted long-short utility"
        ),
        "net_return_scale": NET_RETURN_SCALE,
        "net_return_stake": NET_RETURN_STAKE,
        "alpha": cfg.alpha,
        "wave_dates": [str(x) for x in WAVE_DATES],
        "wave_mass": WAVE_MASS.tolist(),
        "router": {
            "rankic_calendar_cap_months": ROUTER_RANKIC_CAP_MONTHS,
            "first_wave_calendar_prefix": [
                str(first_prefix_start),
                str(first_prefix_end),
            ],
            "first_wave_calendar_months": int(
                len(common[(common >= first_prefix_start) & (common <= first_prefix_end)])
            ),
            "rankic_aggregation": "mean of finite observations within the capped window",
            "turnover_window": "expanding prefix through the proposal-month signal",
            "proposal_month_signal_cutoff": "returns through t-1",
            "softmax_temperature": ROUTER_TEMPERATURE,
            "turnover_penalty": ROUTER_TURNOVER_PENALTY,
            "complexity_penalty": ROUTER_COMPLEXITY_PENALTY,
        },
        "alpha_weight_sum": float(gamma.sum()),
        "selected_candidates": selected,
        "data_range": [str(common.min()), str(common.max())],
        "discovery_end": cfg.discovery_end,
        "audit_start": cfg.audit_start,
        "source": "Kenneth R. French Data Library, May 2026 vintage",
        "sha256": panel_hashes,
    }
    (args.out_dir / "market_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    legal_map = primary.set_index("candidate")["legal"].astype(bool)
    proposal_map = {
        candidate.name: date for candidate, date in zip(bank, dates)
    }
    primary_evidence = evidence[evidence["scheduler"] == "evidence-ucb"]
    validation = {
        "alpha_weight_sum_is_one": bool(np.isclose(gamma.sum(), 1.0)),
        "decoys_received_zero_evaluations": bool(
            primary.loc[~primary["legal"].astype(bool), "evaluations"].eq(0).all()
        ),
        "all_evidence_candidates_legal": bool(
            primary_evidence["candidate"].map(legal_map).all()
        ),
        "all_evidence_strictly_post_registration": bool(
            all(
                pd.Period(row.date, "M") > proposal_map[row.candidate]
                for row in primary_evidence.itertuples(index=False)
            )
        ),
        "bounded_net_utility_within_unit_interval": bool(
            primary_evidence["bounded_net_utility"].abs().le(1.0).all()
        ),
        "every_discovery_crosses_joint_boundary": bool(
            (
                primary.loc[primary["discovery"], "log_e"]
                >= -np.log(
                    primary.loc[primary["discovery"], "online_level"]
                )
            ).all()
        ),
        "uniform_and_evidence_ucb_costs_match": bool(
            summary.set_index("scheduler")["evaluations"].nunique() == 1
        ),
    }
    validation["all_required_checks_pass"] = bool(all(validation.values()))
    (args.out_dir / "market_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(metrics.to_string(index=False))
    print(sensitivity[["discoveries", "jaccard_to_primary"]].describe().to_string())
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
