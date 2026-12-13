# Paper figures

[Paper guide](../README.md#paper-guide) · [Reproduction guide](../REPRODUCING.md) · [Technical appendix](../appendix/SafeAlpha_Appendix.pdf) · [Redraw the plots](#redraw-figures-2-and-3)

The three PDFs are the figures used in the camera-ready paper. The tables below link each panel to the experiment, its data and the corresponding appendix table. The [plotting script](../code/figures/redraw.py) redraws Figures 2 and 3.

## Figure 1

[Figure PDF](figure1.pdf) · [Editable SVG](figure1.svg) · [Theory and proofs](../appendix/theory.tex)

Figure 1 follows two claims evaluated in parallel. The [router](../code/experiments/market_replay_revision.py#L124) divides the error budget among claims. The [scheduler](../code/experiments/market_replay_revision.py#L163) selects claims for the next block. The editable SVG uses Times New Roman with a serif fallback.

## Figure 2

[Figure PDF](figure2.pdf) · [Simulation commands](../REPRODUCING.md#paired-benchmark) · [Summary](../results/paired/revision_summary.csv) · [28 plotted rows](../code/figures/fig2_synthetic_plotted_values.csv)

| Panel | Comparison | Appendix |
| --- | --- | --- |
| 2(a) | Power and evaluation counts on clean streams | [§7.2, Table 2](../appendix/SafeAlpha_Appendix.pdf#page=8) |
| 2(b) | False discovery rate with and without the auditor | [§7.3, Table 3](../appendix/SafeAlpha_Appendix.pdf#page=9) |
| 2(c) | Power and cost at six budgets. Table 4 shows selected comparisons at 16, 42 and 80. | [§7.3, Table 4](../appendix/SafeAlpha_Appendix.pdf#page=9) |
| 2(d) | Routing at 1,000 and 5,000 candidates | [§7.4, Table 5](../appendix/SafeAlpha_Appendix.pdf#page=9) |

The [run records](../results/paired/revision_runs.csv) preserve the individual replicates. The [paired differences](../results/paired/revision_paired_differences.csv) give confidence intervals for the contrasts reported in the text.

## Figure 3

[Figure PDF](figure3.pdf) · [Market replay](../REPRODUCING.md#market-replay) · [Source data](../data/DATA_MANIFEST.md) · [Audit metrics for Table 2](../results/market/market_audit_metrics.csv)

| Panel | Input | Plotted values | Appendix |
| --- | --- | --- | --- |
| 3(a) | [Candidate ledger](../results/market/market_candidates.csv) | [40 eligible candidates](../code/figures/fig3_market_evidence_plotted_values.csv) with terminal log evidence, thresholds and decisions | [§8.2, Table 6](../appendix/SafeAlpha_Appendix.pdf#page=10) lists the six releases |
| 3(b) | [Monthly audit](../results/market/market_audit_monthly.csv) | [Four regional mean RankICs](../code/figures/fig3_market_cross_region_plotted_values.csv) with 95% Newey–West intervals using six lags | [§8.3, Table 7](../appendix/SafeAlpha_Appendix.pdf#page=11) |
| 3(c) | [Monthly audit](../results/market/market_audit_monthly.csv) | [89 monthly net returns](../code/figures/fig3_market_portfolio_plotted_values.csv) and their compounded path, with equal weights across regions | [§8.3, portfolio results](../appendix/SafeAlpha_Appendix.pdf#page=11) |

Panel 3(c) compounds the monthly net returns already recorded after trading costs. It adds a zero starting point one month before the first observation.

## Redraw Figures 2 and 3

From the repository root, after [installing the dependencies](../README.md#reproduce-the-results), run

```sh
python code/figures/redraw.py
```

The [script](../code/figures/redraw.py) reads the four plotting tables offline and writes PDF and editable SVG files to `build/figures/`. Use `--out-dir PATH` to choose another directory.

The redraw uses Matplotlib’s STIXGeneral font. Use the PDFs in this directory for the original typesetting.

[Back to the paper guide](../README.md#paper-guide)
