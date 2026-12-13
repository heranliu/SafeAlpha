"""Recompute Figure 3(a) decisions from archived monthly measurements."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/experiments"))
from market_replay import Config
from market_replay_revision import NET_RETURN_SCALE, NET_RETURN_STAKE
from revision_benchmarks import _online_elond


def replay():
    cfg = Config()
    folder = ROOT / "results/market"
    ledger = pd.read_csv(folder / "market_candidates.csv", usecols=[
        "scheduler", "candidate_index", "candidate", "legal", "alpha_weight"
    ])
    paths = pd.read_csv(folder / "market_evidence_paths.csv", usecols=[
        "scheduler", "candidate_index", "regional_mean_rank_ic", "regional_mean_net_return"
    ])
    # Net returns already include trading costs. Accumulate each gate separately.
    net = (paths.regional_mean_net_return / NET_RETURN_SCALE).clip(-1, 1)
    paths["ic"] = np.log1p(cfg.betting_fraction * paths.regional_mean_rank_ic)
    paths["net"] = np.log1p(NET_RETURN_STAKE * net)
    results = []
    for mode, group in ledger.groupby("scheduler", sort=False):
        claims = group[group.legal].sort_values("candidate_index").copy()
        obs = paths[paths.scheduler == mode].groupby("candidate_index")
        totals = obs[["ic", "net"]].sum().loc[claims.candidate_index]
        log_e = totals.min(axis=1).to_numpy()
        weights = claims.alpha_weight.to_numpy()
        # Review the whole ledger in registration order before selecting one example.
        selected = _online_elond(log_e, np.ones(len(claims), bool), cfg.alpha, weights)
        earlier = selected.cumsum() - selected
        claims["updates"] = obs.size().loc[claims.candidate_index].to_numpy()
        claims["prior_releases"] = earlier
        claims["e_value"] = np.exp(log_e)
        claims["threshold"] = 1 / (cfg.alpha * weights * (1 + earlier))
        claims["release"] = selected
        results.append(claims)
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factor", nargs="?", default="mom3", help="Eligible name or all")
    args = parser.parse_args()
    rows = replay()
    if args.factor != "all":
        rows = rows[rows.candidate == args.factor]
    if rows.empty:
        parser.error("Unknown or ineligible factor. Use 'all' to list eligible factors.")
    columns = ["candidate", "scheduler", "updates", "prior_releases",
               "e_value", "threshold", "release"]
    print(rows[columns].to_string(index=False, float_format="{:.2f}".format))
