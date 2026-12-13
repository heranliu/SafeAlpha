# Market data and results

[Paper guide](../README.md#paper-guide) · [Replay the study](../REPRODUCING.md#verify-the-archived-study) · [Rebuild the signals](../REPRODUCING.md#rebuild-the-signals-from-source-panels) · [Figure 3](../figures/README.md#figure-3)

The market replay uses four sets of 25 portfolios formed on size and book-to-market equity from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The May 2026 vintage covers July 1990 through May 2026 for North America, Europe, Japan and Asia Pacific excluding Japan.

## Archived results

We searched for factors through December 2018, then held the six released formulas fixed for the next 89 months. The records below let you trace the decisions in Figure 3(a) and reconstruct the regional and portfolio results in Table 2 and Figure 3(b–c) offline.

| Study | Records | Paper |
| --- | --- | --- |
| Discovery through December 2018 | [Formula bank](../results/market/candidate_bank.csv) · [Candidate ledger](../results/market/market_candidates.csv) · [Valid updates](../results/market/market_evidence_paths.csv) | [Figure 3(a)](../figures/figure3.pdf) |
| Scheduler and order comparisons | [Release counts](../results/market/market_governance_summary.csv) · [Order permutations](../results/market/market_order_sensitivity.csv) | [Appendix §8.2](../appendix/SafeAlpha_Appendix.pdf#page=10) |
| Locked audit from January 2019 through May 2026 | [Monthly observations](../results/market/market_audit_monthly.csv) · [Regional metrics](../results/market/market_audit_metrics.csv) | Table 2 and [Figure 3(b–c)](../figures/README.md#figure-3) |

[Run settings](../results/market/market_metadata.json) · [Validation report](../results/market/market_validation.json)

## Source files

Rebuilding signals from the original returns requires four external CSVs. Place the unmodified May 2026 files in `data/french/raw/` or pass their directory to the [market replay script](../code/experiments/market_replay_revision.py). The [download script](../code/experiments/download_data.py) stops if the provider has replaced that vintage.

| Source file | SHA-256 |
|---|---|
| `North_America_25_Portfolios_ME_BE-ME.csv` | `08839319ea97fd73427ed4d9fe2fad00138184de3b3f936b7788e81af5933318` |
| `Europe_25_Portfolios_ME_BE-ME.csv` | `d53dd4e9e940a40567bc1e42c1f64fdba981dde91ebfb8d8d87232137cb7b7f1` |
| `Japan_25_Portfolios_ME_BE-ME.csv` | `2533d60028a03dfcda11e8b90d6d25618bbaf0599c3f4664e8165897cad7f1b9` |
| `Asia_Pacific_ex_Japan_25_Portfolios_ME_BE-ME.csv` | `49befae4e0ed37c5bbe8c6b66793834238d5c8ab83f5043791307c746267bff6` |

[Back to the paper guide](../README.md#paper-guide)
