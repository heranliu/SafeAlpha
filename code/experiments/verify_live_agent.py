#!/usr/bin/env python3
"""Independent verifier for the SafeAlpha live-agent result bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_llm_agent import FAMILIES, GENE_BY_DSL, PROPOSERS, audit_gene  # noqa: E402


FEEDBACK_RE = re.compile(
    r"^(MOM|VALUE|QUALITY|LOWVOL|REVERSAL|LIQUIDITY): "
    r"tested=(\d+), mean_evidence_score=([+-]\d+\.\d+), discoveries=(\d+)$",
    re.MULTILINE,
)
HIDDEN_PROMPT_TERMS = (
    "future_seed",
    "future_sequence",
    "top_family",
    "second_family",
    "rate_mom",
    "rate_value",
    "rate_quality",
    "rate_lowvol",
    "rate_reversal",
    "rate_liquidity",
    "is_true",
    "correlated-null",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def close(a: float, b: float, tolerance: float = 1e-10) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tolerance


def verify(result_dir: Path) -> dict:
    files = {
        "episodes": result_dir / "live_episode_runs.csv",
        "formulas": result_dir / "live_formula_runs.csv",
        "generations": result_dir / "live_generations.csv",
        "environment": result_dir / "live_environment.csv",
        "summary": result_dir / "live_summary.csv",
        "metadata": result_dir / "live_metadata.json",
    }
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing live-agent files: {missing}")

    episodes = pd.read_csv(files["episodes"])
    formulas = pd.read_csv(files["formulas"])
    generations = pd.read_csv(files["generations"])
    environment = pd.read_csv(files["environment"])
    summary = pd.read_csv(files["summary"])
    metadata = json.loads(files["metadata"].read_text(encoding="utf-8"))
    cfg = metadata["config"]
    expected_episode_rows = cfg["episodes"] * len(PROPOSERS)
    expected_generation_rows = cfg["episodes"] * cfg["waves"]

    chronology_ok = bool(
        (formulas["future_sequence"] > formulas["registration_sequence"]).all()
    )
    unique_ok = not formulas.duplicated(["episode", "proposer", "dsl"]).any()
    audit_ok = all(
        dsl in GENE_BY_DSL and audit_gene(GENE_BY_DSL[dsl], dsl)
        for dsl in formulas["dsl"]
    )
    prompt_hash_ok = all(
        hashlib.sha256(row.prompt.encode("utf-8")).hexdigest()
        == row.prompt_sha256
        for row in generations.itertuples()
    )
    hidden_prompt_hits = {
        term: int(
            generations["prompt"].str.contains(
                term, case=False, regex=False, na=False
            ).sum()
        )
        for term in HIDDEN_PROMPT_TERMS
    }
    prompt_hidden_state_absent = not any(hidden_prompt_hits.values())

    # Recompute every episode-level inference metric from formula rows.
    episode_metric_errors: list[str] = []
    for row in episodes.itertuples():
        group = formulas[
            (formulas["episode"] == row.episode)
            & (formulas["proposer"] == row.proposer)
        ]
        candidates = len(group)
        true_candidates = int(group["is_true"].sum())
        discoveries = int(group["discovered"].sum())
        true_discoveries = int(
            (group["is_true"] & group["discovered"]).sum()
        )
        false_discoveries = discoveries - true_discoveries
        expected = {
            "candidates": candidates,
            "true_candidates": true_candidates,
            "discoveries": discoveries,
            "true_discoveries": true_discoveries,
            "false_discoveries": false_discoveries,
            "fdr": false_discoveries / max(discoveries, 1),
            "power": true_discoveries / max(true_candidates, 1),
            "evaluations": int(group["evidence_blocks"].sum()),
            "evaluations_per_candidate": int(
                group["evidence_blocks"].sum()
            )
            / max(candidates, 1),
        }
        for metric, value in expected.items():
            if not close(float(getattr(row, metric)), float(value)):
                episode_metric_errors.append(
                    f"episode={row.episode}, proposer={row.proposer}, "
                    f"{metric}: stored={getattr(row, metric)}, recomputed={value}"
                )

    # Recompute prompt feedback counts and ensure each prompt sees earlier waves only.
    feedback_errors: list[str] = []
    for row in generations.itertuples():
        observed = {
            family: int(count)
            for family, count, _, _ in FEEDBACK_RE.findall(row.prompt)
        }
        prior = formulas[
            (formulas["episode"] == row.episode)
            & (formulas["proposer"] == "Live LLM")
            & (formulas["wave"] < row.wave)
        ]
        expected = {
            family: int((prior["family"] == family).sum())
            for family in FAMILIES
        }
        if observed != expected:
            feedback_errors.append(
                f"episode={row.episode}, wave={row.wave}, "
                f"stored={observed}, expected={expected}"
            )

    # Recompute hidden-family concentration.
    concentration_errors: list[str] = []
    env_by_episode = environment.set_index("episode")
    for row in episodes.itertuples():
        top2 = {
            env_by_episode.loc[row.episode, "top_family"],
            env_by_episode.loc[row.episode, "second_family"],
        }
        group = formulas[
            (formulas["episode"] == row.episode)
            & (formulas["proposer"] == row.proposer)
        ]
        first = group[group["wave"] == 0]
        last = group[group["wave"] == cfg["waves"] - 1]
        first_share = float(first["family"].isin(top2).sum()) / max(len(first), 1)
        last_share = float(last["family"].isin(top2).sum()) / max(len(last), 1)
        gain = last_share - first_share
        for metric, value in (
            ("top2_share_first", first_share),
            ("top2_share_last", last_share),
            ("adaptive_concentration_gain", gain),
        ):
            if not close(float(getattr(row, metric)), value):
                concentration_errors.append(
                    f"episode={row.episode}, proposer={row.proposer}, "
                    f"{metric}: stored={getattr(row, metric)}, recomputed={value}"
                )

    # Recompute summary means from episode rows.
    summary_errors: list[str] = []
    key_metrics = (
        "parse_rate",
        "audit_pass_rate",
        "novelty_pass_rate",
        "fdr",
        "power",
        "candidates",
        "true_candidates",
        "discoveries",
        "true_discoveries",
        "evaluations",
        "evaluations_per_candidate",
        "top2_share_first",
        "top2_share_last",
        "adaptive_concentration_gain",
    )
    for row in summary.itertuples():
        group = episodes[episodes["proposer"] == row.proposer]
        for metric in key_metrics:
            recomputed = float(group[metric].mean())
            if not close(float(getattr(row, metric)), recomputed):
                summary_errors.append(
                    f"proposer={row.proposer}, {metric}: "
                    f"stored={getattr(row, metric)}, recomputed={recomputed}"
                )

    # Parse totals in generation logs must match episode-level LLM rates.
    llm_episodes = episodes[episodes["proposer"] == "Live LLM"]
    generation_totals = generations.groupby("episode")[
        ["requested", "parsed", "audit_pass", "novelty_pass"]
    ].sum()
    stored_llm_rates = llm_episodes.set_index("episode")
    recomputed_parse = (
        generation_totals["parsed"] / generation_totals["requested"]
    )
    recomputed_audit = generation_totals.apply(
        lambda row: row["audit_pass"] / max(row["parsed"], 1), axis=1
    )
    recomputed_novelty = generation_totals.apply(
        lambda row: row["novelty_pass"] / max(row["audit_pass"], 1), axis=1
    )
    rate_checks = {
        "parse_rate": bool(
            np.allclose(
                recomputed_parse,
                stored_llm_rates.loc[recomputed_parse.index, "parse_rate"],
            )
        ),
        "audit_rate": bool(
            np.allclose(
                recomputed_audit,
                stored_llm_rates.loc[recomputed_audit.index, "audit_pass_rate"],
            )
        ),
        "novelty_rate": bool(
            np.allclose(
                recomputed_novelty,
                stored_llm_rates.loc[
                    recomputed_novelty.index, "novelty_pass_rate"
                ],
            )
        ),
        "llm_episode_count": len(llm_episodes) == cfg["episodes"],
    }

    checks = {
        "model_id": metadata["model_id"],
        "live_model_executed": bool(metadata["live_model_executed"]),
        "proposer_model_loaded_once": bool(
            metadata["proposer_model_loaded_once"]
        ),
        "episode_rows_expected": expected_episode_rows,
        "episode_rows_observed": len(episodes),
        "generation_rows_expected": expected_generation_rows,
        "generation_rows_observed": len(generations),
        "formula_rows_observed": len(formulas),
        "all_proposers_present": set(episodes["proposer"]) == set(PROPOSERS),
        "future_strictly_after_registration": chronology_ok,
        "duplicate_registered_formulas": int(
            formulas.duplicated(["episode", "proposer", "dsl"]).sum()
        ),
        "all_registered_formulas_audit_valid": audit_ok,
        "prompt_sha256_exact": prompt_hash_ok,
        "prompt_hidden_state_absent": prompt_hidden_state_absent,
        "hidden_prompt_term_hits": hidden_prompt_hits,
        "feedback_uses_earlier_waves_only": not feedback_errors,
        "feedback_errors": feedback_errors[:10],
        "episode_metrics_recomputed_exactly": not episode_metric_errors,
        "episode_metric_errors": episode_metric_errors[:10],
        "concentration_recomputed_exactly": not concentration_errors,
        "concentration_errors": concentration_errors[:10],
        "summary_means_recomputed_exactly": not summary_errors,
        "summary_errors": summary_errors[:10],
        "generation_rate_checks": rate_checks,
        "all_metric_bounds_valid": bool(
            episodes["fdr"].between(0, 1).all()
            and episodes["power"].between(0, 1).all()
            and episodes["parse_rate"].between(0, 1).all()
        ),
        "source_sha256": {
            name: sha256(path) for name, path in files.items()
        },
    }
    required = (
        checks["live_model_executed"],
        checks["proposer_model_loaded_once"],
        len(episodes) == expected_episode_rows,
        len(generations) == expected_generation_rows,
        checks["all_proposers_present"],
        chronology_ok,
        unique_ok,
        audit_ok,
        prompt_hash_ok,
        prompt_hidden_state_absent,
        not feedback_errors,
        not episode_metric_errors,
        not concentration_errors,
        not summary_errors,
        all(rate_checks.values()),
        checks["all_metric_bounds_valid"],
    )
    checks["all_required_checks_pass"] = bool(all(required))
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results/live",
    )
    parser.add_argument(
        "--write", action="store_true",
        help="Write live_validation.json for a new run outside the archived results directory.",
    )
    args = parser.parse_args()
    output = args.result_dir / "live_validation.json"
    if args.write:
        archived = Path(__file__).resolve().parents[2] / "results"
        if args.result_dir.resolve().is_relative_to(archived.resolve()) or output.is_symlink():
            parser.error("--write requires a new run outside results/. Use --result-dir reproduced/live.")
    checks = verify(args.result_dir)
    if args.write:
        output.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if not checks["all_required_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
