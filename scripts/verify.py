"""Offline consistency checks for the archived runs and plotted CSVs.

Run with python scripts/verify.py. The only outputs go to stdout and a
temporary directory. Paper values below are reference values at print precision.
The live experiment is replayed from saved responses, without model inference.
Market checks start from the saved regional measurements and monthly returns.
"""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "code/figures"
MARKET = RESULTS / "market"
REGIONS = ["North America", "Europe", "Japan", "Asia Pacific ex Japan"]
RELEASED = "mom12+lowvol12|mom3+lowvol6|mom3|riskadj9|riskadj12|mom6+lowvol12"
sys.path.insert(0, str(ROOT / "code/experiments"))


def indexed(frame, keys):
    result = frame.set_index(keys)
    require(result.index.is_unique, f"Duplicate keys: {keys}")
    return result


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check(actual, expected, label):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-11, err_msg=label)


def same_table(actual, expected):
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-11, atol=1e-10)


def interval(x):
    require(np.isfinite(x).all(), "Missing paired observation")
    return x.mean() + np.array([0, -1.96, 1.96]) * x.std(ddof=1) / math.sqrt(len(x))


def paired():
    import revision_benchmarks as study

    folder = RESULTS / "paired"
    raw = pd.read_csv(folder / "revision_runs.csv")
    keys = ["benchmark", "method", "contamination", "candidates", "budget", "gamma"]
    require(len(raw) == 30240 and not raw.duplicated(keys + ["seed"]).any(), "Run keys")
    check(raw.discoveries, raw.false_discoveries + raw.true_discoveries, "Counts")
    check(raw.fdp, raw.false_discoveries / raw.discoveries.clip(lower=1), "Run FDP")
    check(raw.power, raw.true_discoveries / raw.true_candidates.clip(lower=1), "Run power")
    summary = study.summarize(raw)
    same_table(summary, pd.read_csv(folder / "revision_summary.csv"))
    same_table(study._paired_differences(raw), pd.read_csv(folder / "revision_paired_differences.csv"))
    plotted = pd.read_csv(FIGURES / "fig2_synthetic_plotted_values.csv")
    require(len(summary) == 56 and plotted.panel.value_counts().to_dict() == {
        "valid_methods": 6, "auditor_ablation": 4, "budget_frontier": 12, "scale": 6
    }, "Figure 2 panel sizes")
    points = indexed(plotted.drop(columns="panel"), keys)
    same_table(points, summary.set_index(keys).loc[points.index])

    core = raw[raw.benchmark == "paired-core"]
    valid = core[core.method.str.endswith("+ audit")].set_index(["method", "seed"])
    same_table(valid[~valid.contamination].drop(columns="contamination").sort_index(),
               valid[valid.contamination].drop(columns="contamination").sort_index())
    safe, uniform = "SafeAlpha allocation + audit", "Uniform e-LOND + audit"
    order = [safe, uniform] + [f"Fresh {name} + audit" for name in ("BH-42", "BY-42", "e-BH-42", "e-BH-80")]
    clean = core[~core.contamination]
    means = clean.groupby("method").mean(numeric_only=True).loc[order]
    check(means.power.round(4), [.5436, .0414, .6562, .3424, .1835, .8810], "Power")
    check(means.fdp.round(5), [.00046, 0, .00318, .00044, .00011, .00051], "FDR")
    check(means.true_discoveries.iloc[:2].round(2), [3.96, .29], "True discoveries")
    cost = means.evaluations
    check(cost.iloc[[0, 1, -1]].round(), [2116, 2396, 4564], "Evaluations")
    check(round(100 * (1 - cost[safe] / cost[uniform]), 1), 11.7, "Cost reduction (%)")
    check(round(cost.iloc[-1] / cost[safe], 2), 2.16, "Full-horizon cost ratio")
    pairs = clean.pivot(index="seed", columns="method", values=["power", "evaluations"])
    require(len(pairs) == 1000, "Core pairs")
    gain = interval(pairs.power[safe] - pairs.power[uniform])
    saved = interval(pairs.evaluations[uniform] - pairs.evaluations[safe])
    check(gain.round(4), [.5022, .4861, .5183], "Power gain and 95% CI")
    check(saved.round(), [280, 269, 291], "Evaluations saved and 95% CI")
    attack = core[core.contamination].groupby("method").fdp.mean()
    check(attack.loc[["SafeAlpha allocation, no audit", "Uniform e-LOND, no audit"]].round(3),
          [.426, .612], "Contaminated streams")
    budget = summary[summary.benchmark == "budget-ablation"].set_index(["budget", "method"])
    ablation = budget.loc[[(b, "SafeAlpha allocation" + suffix)
                          for b in (42, 80) for suffix in (", no futility", "")]]
    require(ablation.repetitions.eq(500).all(), "Ablation sample size")
    check(ablation.evaluations.round(), [2391, 2102, 4495, 2141], "Futility cost")
    check(ablation.power.round(3), [.548, .561, .572, .572], "Futility power")
    scale = summary[summary.benchmark == "scale"].set_index(["method", "gamma", "candidates"])
    settings = scale.loc[[("SafeAlpha allocation", gamma, size)
                         for gamma in ("telescoping", "log-tail", "capped-harmonic")
                         for size in (1000, 5000)]]
    check(settings.power.round(3), [.126, .041, .356, .276, .661, .635], "Scale power")
    check(settings.fdp, 0, "Scale FDR")
    check(np.round([scale.loc[(m, "log-tail", 5000), "evaluations"]
                    for m in ("SafeAlpha allocation", "Uniform e-LOND")]),
          [179795, 199555], "Scale evaluations")
    print("Figure 2 passed (30,240 runs, 56 summaries, 28 plotted rows).")
    print(f"  Power gain {gain[0]:.4f} [{gain[1]:.4f}, {gain[2]:.4f}], "
          f"evaluations saved {saved[0]:.3f} [{saved[1]:.3f}, {saved[2]:.3f}].")


def replay_live():
    import live_llm_agent as live

    folder = RESULTS / "live"
    cfg = live.Config(**json.loads((folder / "live_metadata.json").read_text())["config"])
    saved = indexed(pd.read_csv(folder / "live_generations.csv"), "generation_seed")
    require(len(saved) == 96 and saved.wave.gt(0).sum() == 72, "Live batches")

    def saved_response(self, prompt, seed):
        row = saved.loc[seed]
        require(row.prompt == prompt, f"Prompt mismatch at seed {seed}")
        return row.raw_output

    with TemporaryDirectory() as temp:
        with patch.object(live.MockLiveProposer, "propose", saved_response), redirect_stdout(io.StringIO()):
            live.run_experiment(Path(temp), "offline-replay", cfg, mock_llm=True)
        for stem in ("generations", "environment", "episode_runs", "formula_runs", "summary"):
            name = f"live_{stem}.csv"
            same_table(pd.read_csv(Path(temp) / name), pd.read_csv(folder / name))

    formulas = pd.read_csv(folder / "live_formula_runs.csv")
    require(len(formulas) == 1710 and (formulas.future_sequence > formulas.registration_sequence).all(),
            "Registration chronology")
    check(saved[["requested", "parsed", "audit_pass", "novelty_pass"]].sum(),
          [576, 574, 572, 558], "Llama registration counts")
    prompts = indexed(saved, ["episode", "wave"])
    outside = []
    for row in formulas[formulas.proposer == "Live LLM"].itertuples():
        prompt = prompts.loc[(row.episode, row.wave), "prompt"]
        if row.dsl not in prompt.splitlines():
            outside.append(row.discovered)
    require((len(outside), sum(outside)) == (22, 3), "Off-menu Llama registrations")
    for key, group in formulas.groupby(["episode", "proposer"]):
        count = 0
        require(group.dsl.is_unique, f"Duplicate formula in {key}")
        for j, row in enumerate(group.sort_values(["wave", "slot"]).itertuples(), 1):
            weight = math.log(2) * (1 / math.log(j + 1) - 1 / math.log(j + 2))
            decision = row.stopped_loge >= -math.log(.1 * weight * (1 + count))
            require(decision == row.discovered, f"Live FIFO decision {key}, position {j}")
            count += int(decision)

    episodes = pd.read_csv(folder / "live_episode_runs.csv")
    llm, gp, random = "Live LLM", "Genetic programming", "Random"
    means = episodes.groupby("proposer").mean(numeric_only=True).loc[[llm, gp, random]]
    check(means.parse_rate.round(3), [.997, 1, 1], "Table 1 parse rate")
    check(means.adaptive_concentration_gain.round(3), [.235, .090, 0], "Table 1 change")
    check(means.fdr, 0, "Table 1 FDR")
    check(means.power.round(3), [.927, .974, .957], "Table 1 power")
    check(means.evaluations.round(), [642, 671, 659], "Table 1 cost")
    check(means.true_discoveries.round(2), [4.67, 5.17, 4.08], "Live true discoveries")
    check(means.loc[llm, ["top2_share_first", "top2_share_last", "novelty_pass_rate"]].round(3),
          [.333, .568, .975], "Llama allocation and novelty")
    changes = episodes.pivot(index="episode", columns="proposer", values="adaptive_concentration_gain")
    require(changes.shape == (24, 3), "Live episodes")
    check(interval(changes[llm] - changes[random]).round(3), [.235, .093, .377], "Llama vs random")
    check(interval(changes[llm]).round(3), [.235, .117, .353], "Llama change")
    check(interval(changes[gp]).round(3), [.090, .002, .178], "GP change")
    print("Table 1 passed (96 saved responses, 72 episode rows, 1,710 FIFO decisions).")


def verify_schedule(ledger, history, mode):
    """Reconstruct monthly choices from previous updates, then apply stopping rules."""
    count = np.zeros(len(ledger), dtype=int)
    log_e = np.zeros(len(ledger))
    dates = ledger.proposal_date.to_numpy()
    penalties = (.01 * ledger.turnover_proxy + .0015 * ledger.complexity).to_numpy()
    active = np.ones(len(ledger), dtype=bool)
    positions = {name: i for i, name in enumerate(ledger.index)}
    updates = {date: group for date, group in history.groupby("date")}
    allocations = 0
    for month in pd.period_range("1992-02", "2018-12", freq="M").astype(str):
        eligible = np.flatnonzero(active & (dates < month))
        if mode == "uniform":
            index = -count
        else:
            index = log_e / np.maximum(count, 1) + .15 / np.sqrt(1 + count) - penalties
            index[count < 12] += 1000
        order = np.lexsort((eligible, -index[eligible]))
        chosen = eligible[order[:14]]
        allocations += len(chosen)
        # The log records updates only when both regional measurements were finite.
        if month not in updates:
            continue
        group = updates[month]
        observed = group.candidate.map(positions).to_numpy()
        require(len(set(observed)) == len(observed), "Duplicate monthly update")
        require(set(observed).issubset(chosen), f"Unexpected update in {mode}, {month}")
        check(group.allocation_index, index[observed], f"Priorities in {mode}, {month}")
        for row in group.itertuples():
            i = positions[row.candidate]
            count[i] += 1
            log_e[i] = row.log_e
            reason = None
            if log_e[i] >= -math.log(.1 * row.alpha_weight):
                reason = "threshold"
            elif count[i] >= 24 and log_e[i] < -4:
                reason = "futility"
            if reason:
                active[i] = False
                terminal = ledger.loc[row.candidate]
                require((terminal.stop_date, terminal.stop_reason) == (month, reason), "Stop rule")
    require(ledger.loc[active].stop_date.eq("2018-12").all()
            and ledger.loc[active].stop_reason.eq("horizon").all(), "Horizon")
    require(allocations == 4162 and allocations - len(history) == 14, f"Allocation count: {mode}")
    check(count, ledger.evaluations, "Valid updates per formula")
    check(log_e, ledger.log_e, "Terminal log evidence")


def order_sensitivity(ledger):
    rng = np.random.default_rng(20270728)
    groups = list(ledger.groupby("proposal_date", sort=True).indices.values())
    rules = list(zip(ledger.index, ledger.log_e, ledger.alpha_weight))
    primary = set(RELEASED.split("|"))
    rows = pd.read_csv(MARKET / "market_order_sensitivity.csv")
    require(rows.repetition.tolist() == list(range(500)), "Permutation IDs")
    for row in rows.itertuples():
        selected = set()
        for j in np.concatenate([rng.permutation(g) for g in groups]):
            name, evidence, weight = rules[j]
            if evidence >= -math.log(.1 * weight * (1 + len(selected))):
                selected.add(name)
        require(row.selected_candidates == "|".join(sorted(selected))
                and row.discoveries == len(selected), f"Permutation {row.repetition}")
        check(row.jaccard_to_primary, len(primary & selected) / len(primary | selected), "Jaccard")
    check([rows.discoveries.min(), rows.discoveries.max(), round(rows.discoveries.mean(), 2),
           round(rows.jaccard_to_primary.mean(), 3)], [5, 7, 5.41, .878], "Order sensitivity")


def market_evidence():
    from dataclasses import asdict
    from download_data import FILES
    import market_replay as market
    import market_replay_revision as simulation

    formulas = market.candidate_bank()
    dates = simulation.proposal_dates(len(formulas))
    same_table(pd.DataFrame([asdict(item) for item in formulas]),
               pd.read_csv(MARKET / "candidate_bank.csv"))
    metadata = json.loads((MARKET / "market_metadata.json").read_text(encoding="utf-8"))
    digests = {item["csv"]: item["csv_sha256"] for item in FILES.values()}
    require(metadata["sha256"] == digests, "Market input digests")
    manifest = (ROOT / "data/DATA_MANIFEST.md").read_text(encoding="utf-8")
    require(all(f"`{name}` | `{digest}`" in manifest for name, digest in digests.items()),
            "Market data manifest")
    require(metadata["selected_candidates"] == RELEASED.split("|"), "Market metadata")
    candidates = pd.read_csv(MARKET / "market_candidates.csv")
    evidence = pd.read_csv(MARKET / "market_evidence_paths.csv")
    summary = pd.read_csv(MARKET / "market_governance_summary.csv", keep_default_na=False)
    modes = {"evidence-ucb": RELEASED, "uniform": ""}
    for table in (candidates, evidence, summary):
        require(set(table.scheduler) == set(modes), "Market schedulers")
    for mode, expected in modes.items():
        bank = candidates[candidates.scheduler == mode].sort_values("candidate_index")
        require(bank.candidate.tolist() == [c.name for c in formulas] and
                bank.proposal_date.tolist() == [str(t) for t in dates], "Market registration order")
        if mode == "evidence-ucb":
            same_table(simulation.commit_permutation_sensitivity(bank, formulas, dates, .1),
                       pd.read_csv(MARKET / "market_order_sensitivity.csv"))
        ledger = indexed(bank[bank.legal], "candidate")
        require(len(bank) == 42 and len(ledger) == 40 and bank[~bank.legal].audit_status.eq("quarantined").all()
                and not bank[~bank.legal].discovery.any(), "Market bank and decoys")
        waves = ledger.groupby("proposal_date")
        require(sorted(waves.groups) == [f"{year}-01" for year in range(1992, 2013, 5)], "Wave dates")
        for (_, wave), mass in zip(waves, [.30, .25, .20, .15, .10]):
            shares = np.exp(8 * (wave.proposal_score - wave.proposal_score.max()))
            check(wave.alpha_weight, mass * shares / shares.sum(), "Router softmax")
        first = waves.get_group("1992-01").alpha_weight
        check(np.round([first.min(), first.max()], 4), [.0149, .0623], "First wave")
        path = evidence[evidence.scheduler == mode].sort_values(["date", "candidate"])
        require(len(path) == 4148 and not path.duplicated(["date", "candidate"]).any(), "Market updates")
        names = path.candidate
        require((path.date > names.map(ledger.proposal_date)).all() and path.date.max() <= "2018-12",
                "Evidence window")
        check(path.alpha_weight, names.map(ledger.alpha_weight), "Routed shares")
        ic = path[[f"rank_ic_{r}" for r in REGIONS]].mean(axis=1, skipna=False)
        net = path[[f"net_return_{r}" for r in REGIONS]].mean(axis=1, skipna=False)
        utility = (net / .05).clip(-1, 1)
        check(ic, path.regional_mean_rank_ic, "Regional IC")
        check(net, path.regional_mean_net_return, "Regional return")
        check(utility, path.bounded_net_utility, "Bounded utility")
        ic_path = np.log1p(.35 * ic).groupby(names).cumsum()
        net_path = np.log1p(.5 * utility).groupby(names).cumsum()
        for values, field in [(ic_path, "ic_log_e"), (net_path, "net_log_e"),
                              (np.minimum(ic_path, net_path), "log_e")]:
            check(values, path[field], field)
            check(values.groupby(names).last().reindex(ledger.index), ledger[field], f"Terminal {field}")
        check(np.exp(ledger.log_e), ledger.e_value, "Terminal e-values")
        verify_schedule(ledger, path, mode)

        # FIFO review can credit earlier discoveries, unlike the sufficient stopping threshold.
        selected = []
        for name, row in ledger.iterrows():
            level = .1 * row.alpha_weight * (1 + len(selected))
            check(level, row.online_level, f"FIFO level for {name}")
            decision = row.log_e >= -math.log(level)
            require(row.discovery == decision, f"FIFO decision for {name}")
            if decision:
                selected.append(name)
        record = indexed(summary, "scheduler").loc[mode]
        check([record.searched_candidates, record.legal_candidates, record.discoveries, record.evaluations],
              [42, 40, len(selected), 4148], "Market totals")
        require("|".join(selected) == expected == record.selected_candidates, "Release list")
        if mode == "evidence-ucb":
            fig = pd.read_csv(FIGURES / "fig3_market_evidence_plotted_values.csv")
            values = indexed(fig, "candidate").sort_index()
            source = ledger.assign(log_threshold=-np.log(ledger.online_level))
            same_table(values, source[values.columns].sort_index())
            order_sensitivity(ledger)
    print("Figure 3(a) passed (4,148 updates per scheduler, 6 vs 0 releases, 500 permutations).")


def performance(net):
    wealth = np.r_[1., (1 + net).cumprod()]
    annual = wealth[-1] ** (12 / len(net)) - 1
    sharpe = math.sqrt(12) * net.mean() / net.std(ddof=1)
    drawdown = (wealth / np.maximum.accumulate(wealth) - 1).min()
    return annual, sharpe, drawdown


def market_audit():
    monthly = pd.read_csv(MARKET / "market_audit_monthly.csv")
    metrics = indexed(pd.read_csv(MARKET / "market_audit_metrics.csv"), "region")
    regional = pd.read_csv(FIGURES / "fig3_market_cross_region_plotted_values.csv")
    regional = indexed(regional, "region")
    dates = list(pd.period_range("2019-01", "2026-05", freq="M").astype(str))
    require(set(monthly.region) == set(metrics.index) == set(regional.index) == set(REGIONS),
            "Four audit regions")
    require(monthly.selected_candidates.eq(RELEASED).all(), "Frozen release set")
    table = []
    for name in REGIONS:
        group = monthly[monthly.region == name].sort_values("date")
        require(group.date.tolist() == dates, f"Audit months for {name}")
        net = group.net_return
        check(net, group.gross_return - .001 * group.one_way_turnover, "Turnover cost")
        annual, sharpe, drawdown = performance(net)
        yearly = (1 + net).groupby(group.date.str[:4]).prod() - 1
        y = group.rank_ic.to_numpy()
        mean, residual = y.mean(), group.neutral_ic.mean()
        row = metrics.loc[name]
        check([row.selected_count, row.months, row.rank_ic, row.neutral_ic, row.net_ann_return,
               row.net_sharpe, row.max_drawdown, row.monthly_turnover, row.positive_year_fraction,
               row.icir_annualized, row.worst_year_return, row.gross_ann_return],
              [6, 89, mean, residual, annual, sharpe, drawdown, group.one_way_turnover.mean(),
               (yearly > 0).mean(), np.sqrt(12) * mean / y.std(ddof=1), yearly.min(),
               performance(group.gross_return)[0]], name)
        table.append([round(mean, 3), round(residual, 3), round(100 * annual, 1), round(sharpe, 2)])
        z = y - mean
        variance = z @ z + 2 * sum((1 - j / 7) * (z[j:] @ z[:-j]) for j in range(1, 7))
        se = math.sqrt(variance) / len(y)
        f = regional.loc[name]
        check([f.rank_ic, f.ci_lo, f.ci_hi, f.newey_west_se, f.lag, f.months],
              [mean, mean - 1.96 * se, mean + 1.96 * se, se, 6, 89], f"Figure 3(b) {name}")
    check(table, [[.085, -.015, 5.2, .45], [.162, .072, 8.7, 1.08],
                  [.103, .023, 9.1, .84], [.087, .015, 6.9, .78]], "Table 2")
    portfolio = pd.read_csv(FIGURES / "fig3_market_portfolio_plotted_values.csv").sort_values("date")
    require(portfolio.date.tolist() == dates and portfolio.selected_candidates.eq(RELEASED).all(),
            "Figure 3(c) dates and formula list")
    check(portfolio.cost_bps, 10., "Figure 3(c) cost")
    net = monthly.groupby("date").net_return.mean()
    cumulative = (1 + net).cumprod() - 1
    check(net, portfolio.equal_weight_net_return, "Figure 3(c) net returns")
    check(cumulative, portfolio.cumulative_net_return, "Figure 3(c) cumulative path")
    annual, sharpe, drawdown = performance(net)
    check([round(100 * annual, 1), round(sharpe, 2), round(100 * cumulative.iloc[-1], 1),
           round(100 * drawdown, 1)], [7.8, 1.05, 74.2, -9.1], "Equal-region portfolio")
    print("Table 2 and Figure 3(b,c) passed (4 regions, 89 months, lag-6 Newey-West intervals).")


if __name__ == "__main__":
    paired()
    replay_live()
    market_evidence()
    market_audit()
    import appendix_tables
    require(appendix_tables.generate() == appendix_tables.TARGET.read_text(encoding="utf-8"),
            "Appendix differs from the CSVs. Check scripts/appendix_tables.py.")
    print("Appendix Tables 1-7 passed (all typeset rows match the saved CSV sources).")
    print("All offline checks passed.")
