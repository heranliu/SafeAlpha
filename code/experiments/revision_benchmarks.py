#!/usr/bin/env python3
"""Paired validity, allocation, contamination, and scale benchmarks.

Every method in a replicate receives the same registered candidate sequence and
the same post-registration Gaussian block stream.  The benchmark separates:

* online evidence governance (e-LOND) from fixed-horizon batch testing;
* evidence-aware allocation from uniform allocation at the same average budget;
* leakage auditing from statistical testing; and
* finite-stream gamma design from the original telescoping gamma sequence.

The benchmark counts a release as a true discovery when all three planted
gate means are positive. The contamination experiment shifts decoy scores
while preserving the original labels. Innovations are independent across
calendar blocks and dependent within a block.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import norm


NULL = 0
CORRELATED_NULL = 1
ROBUST = 2
REGIME = 3
DECOY = 4
TYPE_NAMES = np.array(
    ["null", "correlated-null", "robust", "regime", "lookahead-decoy"],
    dtype=object,
)


@dataclass(frozen=True)
class Config:
    alpha: float = 0.10
    candidates: int = 60
    gates: int = 3
    max_blocks: int = 80
    initial_blocks: int = 8
    average_budget: int = 42
    delta: float = 0.40
    families: int = 10
    global_rho: float = 0.18
    family_rho: float = 0.30
    correlated_null_rho: float = 0.68
    robust_rate: float = 0.12
    regime_rate: float = 0.08
    decoy_rate: float = 0.05
    correlated_null_rate: float = 0.25
    contamination_shift: float = 0.82
    futility_after: int = 20
    futility_loge: float = -4.0


@dataclass(frozen=True)
class RunPlan:
    core_repetitions: int = 1000
    budget_repetitions: int = 500
    scale_1000_repetitions: int = 200
    scale_5000_repetitions: int = 80
    base_seed: int = 314159
    jobs: int = 1


def gamma_weights(m: int, scheme: str) -> np.ndarray:
    """Return a nonnegative gamma sequence whose first m terms sum to <= 1."""
    i = np.arange(1, m + 1, dtype=float)
    if scheme == "telescoping":
        return 1.0 / (i * (i + 1.0))
    if scheme == "log-tail":
        # Infinite-horizon telescoping schedule:
        # sum_i log(2)[1/log(i+1)-1/log(i+2)] = 1.
        return math.log(2.0) * (
            1.0 / np.log(i + 1.0) - 1.0 / np.log(i + 2.0)
        )
    if scheme == "capped-harmonic":
        # Valid when the registered search epoch has a predeclared cap m.
        harmonic = np.sum(1.0 / i)
        return 1.0 / (i * harmonic)
    raise ValueError(f"unknown gamma scheme: {scheme}")


def _candidate_types(rng: np.random.Generator, cfg: Config) -> np.ndarray:
    probs = np.array(
        [
            1.0
            - cfg.correlated_null_rate
            - cfg.robust_rate
            - cfg.regime_rate
            - cfg.decoy_rate,
            cfg.correlated_null_rate,
            cfg.robust_rate,
            cfg.regime_rate,
            cfg.decoy_rate,
        ]
    )
    if np.any(probs < 0) or not np.isclose(probs.sum(), 1.0):
        raise ValueError(f"invalid candidate-type probabilities: {probs}")
    return rng.choice(len(probs), size=cfg.candidates, p=probs).astype(np.int8)


def generate_stream(
    seed: int, cfg: Config
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one base stream and return (scores, kinds, family ids).

    `scores` excludes contamination.  Adding the documented shift to DECOY
    candidates creates the paired contaminated condition without redrawing any
    candidate or innovation.
    """
    rng = np.random.default_rng(seed)
    m, g, n, f = cfg.candidates, cfg.gates, cfg.max_blocks, cfg.families
    kinds = _candidate_types(rng, cfg)
    families = rng.integers(0, f, size=m, dtype=np.int16)

    means = np.zeros((m, g, 1), dtype=np.float32)
    means[kinds == ROBUST, :, 0] = np.array([0.62, 0.56, 0.50])
    means[kinds == REGIME, :, 0] = np.array([0.62, 0.42, -0.12])

    global_shock = rng.normal(size=(1, g, n)).astype(np.float32)
    family_shock = rng.normal(size=(f, g, n)).astype(np.float32)
    residual = rng.normal(size=(m, g, n)).astype(np.float32)
    residual_scale = math.sqrt(1.0 - cfg.global_rho - cfg.family_rho)
    scores = (
        means
        + math.sqrt(cfg.global_rho) * global_shock
        + math.sqrt(cfg.family_rho) * family_shock[families]
        + residual_scale * residual
    )

    corr = np.flatnonzero(kinds == CORRELATED_NULL)
    if len(corr):
        candidate_common = rng.normal(size=(len(corr), 1, n)).astype(np.float32)
        corr_residual = rng.normal(size=(len(corr), g, n)).astype(np.float32)
        corr_scale = math.sqrt(
            1.0 - cfg.global_rho - cfg.correlated_null_rho
        )
        scores[corr] = (
            math.sqrt(cfg.global_rho) * global_shock
            + math.sqrt(cfg.correlated_null_rho) * candidate_common
            + corr_scale * corr_residual
        )
    return scores.astype(np.float32, copy=False), kinds, families


def robust_loge(scores: np.ndarray, blocks: int, delta: float) -> np.ndarray:
    """Final robust log e-value using the first `blocks` fresh observations."""
    gate_loge = (
        delta * scores[:, :, :blocks].sum(axis=2, dtype=np.float64)
        - 0.5 * delta**2 * blocks
    )
    return gate_loge.min(axis=1)


def _online_elond(
    loge: np.ndarray,
    eligible: np.ndarray,
    alpha: float,
    gamma: np.ndarray,
) -> np.ndarray:
    selected = np.zeros(len(loge), dtype=bool)
    rejections = 0
    for i in range(len(loge)):
        level = alpha * gamma[i] * (rejections + 1)
        if eligible[i] and loge[i] >= math.log(1.0 / level):
            selected[i] = True
            rejections += 1
    return selected


def _bh(pvalues: np.ndarray, level: float) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    eligible = ranked <= level * np.arange(1, len(ranked) + 1) / len(ranked)
    selected = np.zeros(len(pvalues), dtype=bool)
    if eligible.any():
        k = int(np.flatnonzero(eligible)[-1])
        selected[order[: k + 1]] = True
    return selected


def _ebh(loge: np.ndarray, eligible: np.ndarray, alpha: float) -> np.ndarray:
    """e-BH at level alpha; all registered hypotheses remain in denominator."""
    safe_loge = np.where(eligible, loge, -np.inf)
    order = np.argsort(-safe_loge)
    ranked = safe_loge[order]
    k = np.arange(1, len(ranked) + 1)
    valid = ranked >= np.log(len(ranked) / (alpha * k))
    selected = np.zeros(len(ranked), dtype=bool)
    if valid.any():
        cutoff = int(np.flatnonzero(valid)[-1])
        selected[order[: cutoff + 1]] = True
    return selected


def _fixed_horizon(
    scores: np.ndarray,
    eligible: np.ndarray,
    blocks: int,
    cfg: Config,
    procedure: str,
) -> np.ndarray:
    if procedure == "e-BH":
        loge = robust_loge(scores, blocks, cfg.delta)
        return _ebh(loge, eligible, cfg.alpha)
    z = scores[:, :, :blocks].sum(axis=2, dtype=np.float64) / math.sqrt(blocks)
    robust_p = norm.sf(z).max(axis=1)
    robust_p[~eligible] = 1.0
    if procedure == "BH":
        return _bh(robust_p, cfg.alpha)
    if procedure == "BY":
        harmonic = np.sum(1.0 / np.arange(1, len(robust_p) + 1))
        return _bh(robust_p, cfg.alpha / harmonic)
    raise ValueError(procedure)


def _adaptive_allocation(
    scores: np.ndarray,
    eligible: np.ndarray,
    cfg: Config,
    budget: int,
    gamma_scheme: str,
    futility: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Predictable calendar-time allocation with no backfilling."""
    m, g, nmax = scores.shape
    gamma = gamma_weights(m, gamma_scheme)
    target = np.log(1.0 / (cfg.alpha * gamma))
    gate_loge = np.zeros((m, g), dtype=np.float64)
    used = np.zeros(m, dtype=np.int32)
    active = eligible.copy()

    initial = min(cfg.initial_blocks, budget, nmax)
    eligible_count = int(eligible.sum())
    target_total = budget * eligible_count
    initial_total = initial * eligible_count
    remaining_calendar = max(1, nmax - initial)
    slots = int(math.ceil(max(0, target_total - initial_total) / remaining_calendar))
    spent = 0

    for block in range(nmax):
        available = np.flatnonzero(active)
        if not len(available):
            break
        if block < initial:
            chosen = available
        else:
            slots_now = min(slots, len(available), max(0, target_total - spent))
            if slots_now <= 0:
                break
            robust = gate_loge[available].min(axis=1)
            growth = robust / np.maximum(used[available], 1)
            optimism = 0.38 / np.sqrt(1.0 + used[available])
            score = growth + optimism
            if slots_now == len(available):
                chosen = available
            else:
                local = np.argpartition(score, -slots_now)[-slots_now:]
                chosen = available[local]

        gate_loge[chosen] += (
            cfg.delta * scores[chosen, :, block] - 0.5 * cfg.delta**2
        )
        used[chosen] += 1
        spent += len(chosen)
        robust_now = gate_loge[chosen].min(axis=1)
        stop = robust_now >= target[chosen]
        if futility:
            stop |= (used[chosen] >= cfg.futility_after) & (
                robust_now < cfg.futility_loge
            )
        active[chosen[stop]] = False

    loge = gate_loge.min(axis=1)
    selected = _online_elond(loge, eligible, cfg.alpha, gamma)
    return selected, used, spent


def _record(
    *,
    benchmark: str,
    seed: int,
    method: str,
    selected: np.ndarray,
    kinds: np.ndarray,
    evaluations: int,
    evidence_blocks: np.ndarray | int,
    contamination: bool,
    candidates: int,
    budget: int,
    gamma_scheme: str,
) -> dict[str, float | int | str | bool]:
    truth = kinds == ROBUST
    r = int(selected.sum())
    v = int(np.logical_and(selected, ~truth).sum())
    s = int(np.logical_and(selected, truth).sum())
    ntrue = int(truth.sum())
    selected_true = np.logical_and(selected, truth)
    if np.isscalar(evidence_blocks):
        delay = float(evidence_blocks) if selected_true.any() else float("nan")
    else:
        blocks = np.asarray(evidence_blocks)
        delay = (
            float(np.median(blocks[selected_true]))
            if selected_true.any()
            else float("nan")
        )
    return {
        "benchmark": benchmark,
        "seed": seed,
        "method": method,
        "contamination": contamination,
        "candidates": candidates,
        "budget": budget,
        "gamma": gamma_scheme,
        "discoveries": r,
        "false_discoveries": v,
        "true_discoveries": s,
        "true_candidates": ntrue,
        "fdp": v / max(r, 1),
        "power": s / max(ntrue, 1),
        "delay": delay,
        "evaluations": evaluations,
        "eval_fraction": evaluations / (candidates * 80),
        "eval_per_true_discovery": evaluations / max(s, 1),
        "decoys": int(np.sum(kinds == DECOY)),
    }


def _evaluate_core_one(seed: int, cfg: Config) -> list[dict]:
    base, kinds, _ = generate_stream(seed, cfg)
    audited = kinds != DECOY
    raw = np.ones(cfg.candidates, dtype=bool)
    gamma = gamma_weights(cfg.candidates, "telescoping")
    rows: list[dict] = []
    for contamination in (False, True):
        scores = base.copy()
        if contamination:
            scores[kinds == DECOY] += cfg.contamination_shift

        safe, used, cost = _adaptive_allocation(
            scores,
            audited,
            cfg,
            cfg.average_budget,
            "telescoping",
            futility=True,
        )
        rows.append(
            _record(
                benchmark="paired-core",
                seed=seed,
                method="SafeAlpha allocation + audit",
                selected=safe,
                kinds=kinds,
                evaluations=cost,
                evidence_blocks=used,
                contamination=contamination,
                candidates=cfg.candidates,
                budget=cfg.average_budget,
                gamma_scheme="telescoping",
            )
        )

        safe_raw, used_raw, cost_raw = _adaptive_allocation(
            scores,
            raw,
            cfg,
            cfg.average_budget,
            "telescoping",
            futility=True,
        )
        rows.append(
            _record(
                benchmark="paired-core",
                seed=seed,
                method="SafeAlpha allocation, no audit",
                selected=safe_raw,
                kinds=kinds,
                evaluations=cost_raw,
                evidence_blocks=used_raw,
                contamination=contamination,
                candidates=cfg.candidates,
                budget=cfg.average_budget,
                gamma_scheme="telescoping",
            )
        )

        loge_budget = robust_loge(scores, cfg.average_budget, cfg.delta)
        for label, mask in (
            ("Uniform e-LOND + audit", audited),
            ("Uniform e-LOND, no audit", raw),
        ):
            selected = _online_elond(loge_budget, mask, cfg.alpha, gamma)
            cost_uniform = int(mask.sum()) * cfg.average_budget
            rows.append(
                _record(
                    benchmark="paired-core",
                    seed=seed,
                    method=label,
                    selected=selected,
                    kinds=kinds,
                    evaluations=cost_uniform,
                    evidence_blocks=cfg.average_budget,
                    contamination=contamination,
                    candidates=cfg.candidates,
                    budget=cfg.average_budget,
                    gamma_scheme="telescoping",
                )
            )

        for proc in ("BH", "BY", "e-BH"):
            selected = _fixed_horizon(
                scores, audited, cfg.average_budget, cfg, proc
            )
            rows.append(
                _record(
                    benchmark="paired-core",
                    seed=seed,
                    method=f"Fresh {proc}-{cfg.average_budget} + audit",
                    selected=selected,
                    kinds=kinds,
                    evaluations=int(audited.sum()) * cfg.average_budget,
                    evidence_blocks=cfg.average_budget,
                    contamination=contamination,
                    candidates=cfg.candidates,
                    budget=cfg.average_budget,
                    gamma_scheme="batch",
                )
            )

        selected_full = _fixed_horizon(
            scores, audited, cfg.max_blocks, cfg, "e-BH"
        )
        rows.append(
            _record(
                benchmark="paired-core",
                seed=seed,
                method=f"Fresh e-BH-{cfg.max_blocks} + audit",
                selected=selected_full,
                kinds=kinds,
                evaluations=int(audited.sum()) * cfg.max_blocks,
                evidence_blocks=cfg.max_blocks,
                contamination=contamination,
                candidates=cfg.candidates,
                budget=cfg.max_blocks,
                gamma_scheme="batch",
            )
        )
    return rows


def _evaluate_budget_one(
    seed: int, cfg: Config, budgets: tuple[int, ...]
) -> list[dict]:
    scores, kinds, _ = generate_stream(seed, cfg)
    audited = kinds != DECOY
    gamma = gamma_weights(cfg.candidates, "telescoping")
    rows: list[dict] = []
    for budget in budgets:
        for futility, label in (
            (True, "SafeAlpha allocation"),
            (False, "SafeAlpha allocation, no futility"),
        ):
            selected, used, cost = _adaptive_allocation(
                scores,
                audited,
                cfg,
                budget,
                "telescoping",
                futility=futility,
            )
            rows.append(
                _record(
                    benchmark="budget-ablation",
                    seed=seed,
                    method=label,
                    selected=selected,
                    kinds=kinds,
                    evaluations=cost,
                    evidence_blocks=used,
                    contamination=False,
                    candidates=cfg.candidates,
                    budget=budget,
                    gamma_scheme="telescoping",
                )
            )

        loge = robust_loge(scores, budget, cfg.delta)
        selected = _online_elond(loge, audited, cfg.alpha, gamma)
        rows.append(
            _record(
                benchmark="budget-ablation",
                seed=seed,
                method="Uniform e-LOND",
                selected=selected,
                kinds=kinds,
                evaluations=int(audited.sum()) * budget,
                evidence_blocks=budget,
                contamination=False,
                candidates=cfg.candidates,
                budget=budget,
                gamma_scheme="telescoping",
            )
        )
        selected_ebh = _ebh(loge, audited, cfg.alpha)
        rows.append(
            _record(
                benchmark="budget-ablation",
                seed=seed,
                method="Fresh e-BH",
                selected=selected_ebh,
                kinds=kinds,
                evaluations=int(audited.sum()) * budget,
                evidence_blocks=budget,
                contamination=False,
                candidates=cfg.candidates,
                budget=budget,
                gamma_scheme="batch",
            )
        )
    return rows


def _evaluate_scale_one(seed: int, cfg: Config) -> list[dict]:
    scores, kinds, _ = generate_stream(seed, cfg)
    audited = kinds != DECOY
    rows: list[dict] = []
    loge = robust_loge(scores, cfg.average_budget, cfg.delta)
    for scheme in ("telescoping", "log-tail", "capped-harmonic"):
        gamma = gamma_weights(cfg.candidates, scheme)
        uniform = _online_elond(loge, audited, cfg.alpha, gamma)
        rows.append(
            _record(
                benchmark="scale",
                seed=seed,
                method="Uniform e-LOND",
                selected=uniform,
                kinds=kinds,
                evaluations=int(audited.sum()) * cfg.average_budget,
                evidence_blocks=cfg.average_budget,
                contamination=False,
                candidates=cfg.candidates,
                budget=cfg.average_budget,
                gamma_scheme=scheme,
            )
        )
        safe, used, cost = _adaptive_allocation(
            scores,
            audited,
            cfg,
            cfg.average_budget,
            scheme,
            futility=True,
        )
        rows.append(
            _record(
                benchmark="scale",
                seed=seed,
                method="SafeAlpha allocation",
                selected=safe,
                kinds=kinds,
                evaluations=cost,
                evidence_blocks=used,
                contamination=False,
                candidates=cfg.candidates,
                budget=cfg.average_budget,
                gamma_scheme=scheme,
            )
        )

    for proc in ("BY", "e-BH"):
        selected = _fixed_horizon(
            scores, audited, cfg.average_budget, cfg, proc
        )
        rows.append(
            _record(
                benchmark="scale",
                seed=seed,
                method=f"Fresh {proc}",
                selected=selected,
                kinds=kinds,
                evaluations=int(audited.sum()) * cfg.average_budget,
                evidence_blocks=cfg.average_budget,
                contamination=False,
                candidates=cfg.candidates,
                budget=cfg.average_budget,
                gamma_scheme="batch",
            )
        )
    return rows


def _map_jobs(function, jobs: int, args: Iterable[tuple]) -> list[dict]:
    packed = list(args)
    if jobs <= 1:
        nested = [function(*item) for item in packed]
    else:
        try:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(function, *item) for item in packed]
                nested = [future.result() for future in futures]
        except (OSError, PermissionError):
            # Some managed runners disable POSIX semaphores used by
            # ProcessPoolExecutor.  Deterministic sequential execution gives
            # identical results.
            nested = [function(*item) for item in packed]
    return [row for group in nested for row in group]


def _mean_ci(series: pd.Series) -> tuple[float, float, float]:
    values = series.dropna().to_numpy(dtype=float)
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    half = (
        1.96 * float(values.std(ddof=1)) / math.sqrt(len(values))
        if len(values) > 1
        else 0.0
    )
    return mean, mean - half, mean + half


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "benchmark",
        "method",
        "contamination",
        "candidates",
        "budget",
        "gamma",
    ]
    rows: list[dict] = []
    for values, group in raw.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, values))
        row["repetitions"] = len(group)
        for metric in (
            "fdp",
            "power",
            "discoveries",
            "true_discoveries",
            "delay",
            "evaluations",
            "eval_fraction",
            "eval_per_true_discovery",
        ):
            mean, lo, hi = _mean_ci(group[metric])
            if metric in ("fdp", "power", "eval_fraction"):
                lo, hi = max(0.0, lo), min(1.0, hi)
            else:
                lo = max(0.0, lo)
            row[metric] = mean
            row[f"{metric}_lo"] = lo
            row[f"{metric}_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_differences(raw: pd.DataFrame) -> pd.DataFrame:
    """Paired SafeAlpha-minus-uniform effects for the core and budget studies."""
    eligible = raw[
        raw["method"].isin(
            ["SafeAlpha allocation + audit", "Uniform e-LOND + audit"]
        )
        | (
            (raw["benchmark"] == "budget-ablation")
            & raw["method"].isin(["SafeAlpha allocation", "Uniform e-LOND"])
        )
    ]
    if eligible.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    group_keys = ["benchmark", "contamination", "candidates", "budget", "gamma"]
    for values, group in eligible.groupby(group_keys, sort=False):
        pivot = group.pivot(index="seed", columns="method")
        if group["benchmark"].iloc[0] == "paired-core":
            safe_name, uniform_name = (
                "SafeAlpha allocation + audit",
                "Uniform e-LOND + audit",
            )
        else:
            safe_name, uniform_name = "SafeAlpha allocation", "Uniform e-LOND"
        if safe_name not in pivot["power"] or uniform_name not in pivot["power"]:
            continue
        row = dict(zip(group_keys, values))
        row["comparison"] = f"{safe_name} minus {uniform_name}"
        row["pairs"] = len(pivot)
        for metric in ("fdp", "power", "true_discoveries", "evaluations"):
            difference = pivot[metric][safe_name] - pivot[metric][uniform_name]
            mean, lo, hi = _mean_ci(difference)
            row[f"delta_{metric}"] = mean
            row[f"delta_{metric}_lo"] = lo
            row[f"delta_{metric}_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def validate_results(
    raw: pd.DataFrame, summary: pd.DataFrame, plan: RunPlan
) -> dict[str, bool | int | float]:
    """Check pairing, row counts, validity targets, and benchmark coverage."""
    expected_rows = (
        plan.core_repetitions * 2 * 8
        + plan.budget_repetitions * 6 * 4
        + plan.scale_1000_repetitions * 8
        + plan.scale_5000_repetitions * 8
    )
    audited_methods = [
        "SafeAlpha allocation + audit",
        "Uniform e-LOND + audit",
        "Fresh BH-42 + audit",
        "Fresh BY-42 + audit",
        "Fresh e-BH-42 + audit",
        "Fresh e-BH-80 + audit",
    ]
    core = raw[raw["benchmark"] == "paired-core"]
    clean = core[~core["contamination"]].set_index(["seed", "method"])
    contaminated = core[core["contamination"]].set_index(["seed", "method"])
    invariant_columns = [
        "discoveries",
        "false_discoveries",
        "true_discoveries",
        "evaluations",
    ]
    audited_pairing_exact = all(
        clean.loc[(slice(None), method), invariant_columns]
        .droplevel("method")
        .equals(
            contaminated.loc[(slice(None), method), invariant_columns].droplevel(
                "method"
            )
        )
        for method in audited_methods
    )
    audited_summary = summary[
        (summary["benchmark"] == "paired-core")
        & summary["method"].isin(audited_methods)
    ]
    valid_fdr_max = float(audited_summary["fdp"].max())
    raw_contaminated = summary[
        (summary["benchmark"] == "paired-core")
        & summary["contamination"]
        & summary["method"].isin(
            ["SafeAlpha allocation, no audit", "Uniform e-LOND, no audit"]
        )
    ]
    checks = {
        "rows_expected": expected_rows,
        "rows_observed": len(raw),
        "row_count_exact": len(raw) == expected_rows,
        "audited_clean_contaminated_pairing_exact": audited_pairing_exact,
        "all_metric_bounds_valid": bool(
            raw["fdp"].between(0, 1).all() and raw["power"].between(0, 1).all()
        ),
        "maximum_audited_core_empirical_fdr": valid_fdr_max,
        "audited_core_fdr_below_alpha": valid_fdr_max <= Config.alpha,
        "no_audit_contamination_detected": bool(
            (raw_contaminated["fdp"] > Config.alpha).all()
        ),
        "scale_1000_present": bool(
            ((summary["benchmark"] == "scale") & (summary["candidates"] == 1000)).any()
        ),
        "scale_5000_present": bool(
            ((summary["benchmark"] == "scale") & (summary["candidates"] == 5000)).any()
        ),
        "telescoping_gamma_sum_5000": float(
            gamma_weights(5000, "telescoping").sum()
        ),
        "log_tail_gamma_sum_5000": float(
            gamma_weights(5000, "log-tail").sum()
        ),
        "capped_harmonic_gamma_sum_5000": float(
            gamma_weights(5000, "capped-harmonic").sum()
        ),
    }
    required = [
        checks["row_count_exact"],
        checks["audited_clean_contaminated_pairing_exact"],
        checks["all_metric_bounds_valid"],
        checks["audited_core_fdr_below_alpha"],
        checks["no_audit_contamination_detected"],
        checks["scale_1000_present"],
        checks["scale_5000_present"],
    ]
    checks["all_required_checks_pass"] = all(required)
    if not checks["all_required_checks_pass"]:
        raise RuntimeError(f"revision benchmark validation failed: {checks}")
    return checks


def run_all(out_dir: Path, plan: RunPlan) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    core_cfg = Config()
    budgets = (16, 24, 32, 42, 56, 80)

    core_args = [
        (plan.base_seed + rep, core_cfg) for rep in range(plan.core_repetitions)
    ]
    core = _map_jobs(_evaluate_core_one, plan.jobs, core_args)

    budget_args = [
        (plan.base_seed + 100_000 + rep, core_cfg, budgets)
        for rep in range(plan.budget_repetitions)
    ]
    budget = _map_jobs(_evaluate_budget_one, plan.jobs, budget_args)

    scale_rows: list[dict] = []
    for m, reps, offset in (
        (1000, plan.scale_1000_repetitions, 200_000),
        (5000, plan.scale_5000_repetitions, 300_000),
    ):
        scale_cfg = replace(core_cfg, candidates=m)
        scale_args = [
            (plan.base_seed + offset + rep, scale_cfg) for rep in range(reps)
        ]
        scale_rows.extend(_map_jobs(_evaluate_scale_one, plan.jobs, scale_args))

    raw = pd.DataFrame(core + budget + scale_rows)
    summary = summarize(raw)
    paired = _paired_differences(raw)
    validation = validate_results(raw, summary, plan)
    raw.to_csv(out_dir / "revision_runs.csv", index=False)
    summary.to_csv(out_dir / "revision_summary.csv", index=False)
    paired.to_csv(out_dir / "revision_paired_differences.csv", index=False)
    (out_dir / "revision_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )

    metadata = {
        "config": asdict(core_cfg),
        "plan": asdict(plan),
        "budgets": list(budgets),
        "runtime_seconds": time.time() - started,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count_visible": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "method_definitions": {
            "SafeAlpha allocation + audit": (
                "predictable evidence-growth allocation, threshold/futility "
                "stopping, decoy quarantine, FIFO e-LOND"
            ),
            "Uniform e-LOND + audit": (
                "same average fresh-block budget for every audited candidate, "
                "fixed stop, FIFO e-LOND"
            ),
            "Fresh BH/BY": (
                "one use of the first B post-registration blocks; intersection-"
                "union p=max gate p; BH or dependence-robust BY"
            ),
            "Fresh e-BH": (
                "one use of stopped robust e=min gate e; batch e-BH"
            ),
            "no-audit variants": (
                "same test/allocation with contaminated decoys left eligible"
            ),
            "capped-harmonic gamma": (
                "gamma_i=1/(i H_M) for a preregistered epoch cap M"
            ),
            "log-tail gamma": (
                "gamma_i=log(2)[1/log(i+1)-1/log(i+2)], an infinite-horizon "
                "sequence with total mass one"
            ),
        },
    }
    (out_dir / "revision_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "reproduced/paired",
    )
    parser.add_argument("--core-repetitions", type=int, default=1000)
    parser.add_argument("--budget-repetitions", type=int, default=500)
    parser.add_argument("--scale-1000-repetitions", type=int, default=200)
    parser.add_argument("--scale-5000-repetitions", type=int, default=80)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--jobs", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    args = parser.parse_args()
    plan = RunPlan(
        core_repetitions=args.core_repetitions,
        budget_repetitions=args.budget_repetitions,
        scale_1000_repetitions=args.scale_1000_repetitions,
        scale_5000_repetitions=args.scale_5000_repetitions,
        base_seed=args.seed,
        jobs=args.jobs,
    )
    run_all(args.out_dir, plan)


if __name__ == "__main__":
    main()
