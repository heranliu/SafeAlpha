# SafeAlpha

This is the official repository for the AAAI-27 paper **SafeAlpha: Always-Valid Statistical Governance for Autonomous Factor Discovery**.

[Technical appendix (PDF)](appendix/SafeAlpha_Appendix.pdf) · [Quick start](#replay-one-decision) · [Paper guide](#paper-guide) · [Reproduction guide](REPRODUCING.md) · [Figures](figures/README.md) · [Market data](data/DATA_MANIFEST.md) · [Citation](#citation)

After inspecting a backtest, a factor-search agent may extend a formula’s lookback from three months to six. SafeAlpha registers the revision as a new claim and tests it on later observations. Under the conditions of Theorem 1, it bounds the expected maximum false discovery proportion throughout the search.

The **router** assigns each claim a share of the error budget. The **scheduler** chooses which claims to evaluate before the next block arrives. The ledger reviews claims in registration order, even when a later claim stops first.

[![Figure 1. SafeAlpha registers each claim before testing it. In the timeline, B stops first but A is reviewed first.](figures/figure1.svg)](figures/figure1.pdf)

## Experiments

**Paired simulations · Figure 2.** In 1,000 paired runs on clean streams, SafeAlpha detected **54.36%** of planted robust factors on average, compared with **4.14%** for uniform e-LOND with the same auditor. SafeAlpha used [280 fewer evaluations per run](results/paired/revision_paired_differences.csv) on average. See the [individual runs](results/paired/revision_runs.csv) and [summary](results/paired/revision_summary.csv) under `benchmark = paired-core` and `contamination = False`.

**Adaptive proposals · Table 1.** Across 24 simulated markets, the mean share of Llama’s registered formulas from the two families most likely to produce a robust signal rose from **33.3% to 56.8%** between the first and fourth waves. Compare the [prompts and replies](results/live/live_generations.csv) with the [per-market results](results/live/live_episode_runs.csv).

**Market replay · Figure 3 and Table 2.** With 4,148 valid updates per scheduler, the evidence-based scheduler released **six factors** and the uniform scheduler released none. We held the six formulas fixed for an [89-month audit across four regions](results/market/market_audit_metrics.csv).

## Paper guide

Start with a figure, table or theorem from the paper. The last column points to the [technical appendix](appendix/SafeAlpha_Appendix.pdf), which has its own table numbers.

| In the paper | Code and proofs | Records and instructions | Appendix |
| --- | --- | --- | --- |
| [Figure 1](figures/figure1.pdf) · Algorithm 1 | [Router](code/experiments/market_replay_revision.py#L124) and [scheduler](code/experiments/market_replay_revision.py#L163) in the market replay | [Protocol diagram](figures/figure1.svg) · [Example ledger](results/market/market_candidates.csv) | [Sections 1–3](appendix/SafeAlpha_Appendix.pdf#page=1) |
| Theorem 1 · Error control | [Theorem A1 and proof](appendix/theory.tex#L75) | [Registration and evidence](appendix/theory.tex) | [§2, p. 3](appendix/SafeAlpha_Appendix.pdf#page=3) |
| [Figure 2](figures/figure2.pdf) · Paired simulations | [Benchmark](code/experiments/revision_benchmarks.py) · [Run](REPRODUCING.md#paired-benchmark) | [Summary](results/paired/revision_summary.csv) · [Paired differences](results/paired/revision_paired_differences.csv) · [Plot inputs](figures/README.md#figure-2) | [§7, Tables 2–5](appendix/SafeAlpha_Appendix.pdf#page=8) |
| Table 1 · Adaptive proposals | [Agent loop](code/experiments/live_llm_agent.py#L660) · [Replay](REPRODUCING.md#replay-the-published-trajectory) | [96 prompts and replies](results/live/live_generations.csv) · [Summary](results/live/live_summary.csv) | [§6, Table 1](appendix/SafeAlpha_Appendix.pdf#page=7) |
| [Figure 3(a)](figures/figure3.pdf) · Discovery | [Market replay](code/experiments/market_replay_revision.py) · [Verify](REPRODUCING.md#verify-the-archived-study) | [Candidate ledger](results/market/market_candidates.csv) · [Scheduler comparison](results/market/market_governance_summary.csv) | [§8.2, Table 6](appendix/SafeAlpha_Appendix.pdf#page=10) |
| Table 2 · [Figure 3(b–c)](figures/figure3.pdf) · Locked audit | [Portfolio functions](code/experiments/market_replay.py) · [Rebuild](REPRODUCING.md#rebuild-the-signals-from-source-panels) | [Regional metrics](results/market/market_audit_metrics.csv) · [Monthly returns](results/market/market_audit_monthly.csv) | [§8.3, Table 7](appendix/SafeAlpha_Appendix.pdf#page=11) |

## Reproduce the results

Use Python 3.12 in the repository root. After installing the [dependencies](requirements.txt), you can reproduce the summaries offline from the saved records.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify.py
```

The [replay script](scripts/verify.py) recomputes the simulation summaries, replays Llama’s recorded replies and reconstructs the market decisions and audit metrics.

- **Repeat the simulations.** [Run the paired benchmark](REPRODUCING.md#paired-benchmark) and compare the new outputs with the archived results.
- **Run Llama.** [Replay saved replies](REPRODUCING.md#replay-the-published-trajectory) without a model or [generate new replies](REPRODUCING.md#generate-new-replies) with the specified checkpoint.
- **Rebuild market signals.** The [archived study](REPRODUCING.md#verify-the-archived-study) can be checked offline. Rebuilding signals from returns requires the [four May 2026 source files](data/DATA_MANIFEST.md).
- **Recreate the paper materials.** [Redraw Figures 2 and 3](figures/README.md#redraw-figures-2-and-3) or [check the tables and compile the appendix](REPRODUCING.md#figures-and-appendix).

### Replay one decision

After setup, run the [offline example](examples/quickstart.py) to see why the three-month momentum factor (`mom3`) passed under one scheduler in Figure 3(a). It uses archived measurements and routing weights, so you can run it without a model or the original market files.

```sh
python examples/quickstart.py
```

| Scheduler | Updates | Prior releases | e-value | Threshold | Released |
| --- | ---: | ---: | ---: | ---: | --- |
| Evidence-UCB | 283 | 2 | 126.08 | 89.28 | Yes |
| Uniform | 117 | 0 | 9.87 | 267.85 | No |

The example reviews all 40 eligible formulas in registration order before displaying `mom3`. With evidence-based scheduling, two earlier releases lower the threshold to 89.28. The e-value of 126.08 clears it. Pass a different formula name or `all` to inspect the [two ledgers](results/market/market_candidates.csv).

## Citation

```bibtex
@inproceedings{liu2027safealpha,
  author    = {Liu, Heran},
  title     = {{SafeAlpha}: Always-Valid Statistical Governance for Autonomous Factor Discovery},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

[Machine-readable citation](CITATION.cff)

## License

The code and accompanying documentation are released under the [MIT License](LICENSE). The paper and its figures are subject to AAAI’s publication terms. Third-party materials retain their respective licenses.
