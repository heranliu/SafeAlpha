# Reproducing SafeAlpha

[Paper guide](README.md#paper-guide) · [Technical appendix (PDF)](appendix/SafeAlpha_Appendix.pdf) · [Figure guide](figures/README.md) · [Market data](data/DATA_MANIFEST.md) · [Citation](README.md#citation)

Follow the [setup instructions](README.md#reproduce-the-results) for Python 3.12 and [requirements.txt](requirements.txt). You can run the paired simulations, replay the 96 saved replies and redraw the figures offline. Only fresh Llama inference needs MLX.

| Operation | External inputs after setup | Destination |
| --- | --- | --- |
| [`python examples/quickstart.py`](README.md#replay-one-decision) | None | Console comparison for one factor |
| [`python scripts/verify.py`](scripts/verify.py) | None | Console and a temporary replay directory |
| [Full simulation run](#paired-benchmark) | None | `reproduced/paired/` |
| [Fresh Llama inference](#generate-new-replies) | Local MLX model and runtime | `reproduced/live/` |
| [Market replay from returns](#rebuild-the-signals-from-source-panels) | Four matching source CSVs | `reproduced/market/` |
| [Redraw statistical figures](#figures-and-appendix) | None | `build/figures/` |

The paper’s results are in `results/`. Use a separate output directory for each new run.

## Paired benchmark

[Figure 2](figures/figure2.pdf) · [Appendix §7, Tables 2–5](appendix/SafeAlpha_Appendix.pdf#page=8) · [Simulation code](code/experiments/revision_benchmarks.py) · [Run settings](results/paired/revision_metadata.json)

```sh
python code/experiments/revision_benchmarks.py --out-dir reproduced/paired \
  --core-repetitions 1000 --budget-repetitions 500 \
  --scale-1000-repetitions 200 --scale-5000-repetitions 80 \
  --seed 314159 --jobs 1
python scripts/compare_paired.py reproduced/paired
```

The [comparison script](scripts/compare_paired.py) compares your results and settings with the archived runs and the [benchmark report](results/paired/revision_validation.json).

- [Run records](results/paired/revision_runs.csv) contain 16,000 core rows, 12,000 budget rows and 2,240 scale rows. The replicate seed identifies a draw shared by methods within each benchmark.
- [Summary](results/paired/revision_summary.csv) contains 56 configurations. Figure 2 uses [28 selected rows](code/figures/fig2_synthetic_plotted_values.csv). Appendix Table 4 reports selected comparisons at budgets 16, 42 and 80. The summary includes all six budgets.
- [Paired contrasts](results/paired/revision_paired_differences.csv) report SafeAlpha minus uniform e-LOND. The clean core mean cost difference is −279.927 with a 95% interval of [−290.591, −269.263]. Expressed as evaluations saved, the rounded result is 280 [269, 291].

The 42-block core comparison uses 1,000 replicates. The 42-block futility contrast uses the separate 500-replicate budget study. The cost unit is one candidate on one block, covering all gates. Contamination shifts the observations of premarked decoys while keeping the original labels. Auditing removes them from eligibility.

## Adaptive proposals

Paper Table 1 · [Appendix §6, Table 1](appendix/SafeAlpha_Appendix.pdf#page=7) · [Agent code](code/experiments/live_llm_agent.py) · [Validation report](results/live/live_validation.json)

Table 1 reports the original run across 24 simulated markets, with four waves per market. Llama’s mean power was **0.927**. For each market, divide the number of detected robust factors by the number of registered robust factors (use zero if there are none), then average across markets.

### Replay the published trajectory

```sh
python scripts/verify.py
python code/experiments/verify_live_agent.py
```

The [offline replay](scripts/verify.py) reconstructs each prompt in sequence and uses its recorded reply without loading Llama. It repeats parsing, registration, simulation and release decisions for the three proposers. The [log reader](code/experiments/verify_live_agent.py) summarizes the saved records directly.

- [Generations](results/live/live_generations.csv) contain each prompt, prompt digest, raw output, seed and registration counts. The 96 prompts include 72 with prior-wave feedback. Llama supplied 574 parsed records for 576 requests. Of 572 grammar-valid records, 558 were distinct within proposer and episode. The grammar accepted 22 registrations outside the displayed menu, three of which were released.
- [Environment](results/live/live_environment.csv) stores hidden family rates. [Formula records](results/live/live_formula_runs.csv) include 1,710 registered instances across proposers. The column `stopped_loge` stores the feedback score clipped to [−10, 14] after the decision. The review uses the unclipped minimum log evidence. Clipping preserves every recorded decision in this study.
- [Episode records](results/live/live_episode_runs.csv) and [summary](results/live/live_summary.csv) report 24 episodes per proposer. The GP, random and Llama arms have distinct ledgers with identical rules. The reported novelty rate averages episode fractions. The Llama change in top-two family share and the paired difference against random both round to 0.235, with respective 95% intervals [0.117, 0.353] and [0.093, 0.377].

In Table 1, DSL and ΔTop2 correspond to `parse_rate` and `adaptive_concentration_gain` in the [summary](results/live/live_summary.csv). The [appendix table](appendix/SafeAlpha_Appendix.pdf#page=7) labels them Parse and Adapt.

### Generate new replies

For fresh inference use an Apple Silicon environment with [requirements-live.txt](requirements-live.txt) in addition to the core packages. Obtain the [four-bit Llama checkpoint](https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit/tree/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e) separately. Set `MODEL_PATH` to its local snapshot. The path below assumes the standard Hugging Face cache.

```sh
python -m pip install -r requirements-live.txt
REV=7f0dc925e0d0afb0322d96f9255cfddf2ba5636e
MODEL_PATH="$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/$REV"
python code/experiments/live_llm_agent.py --out-dir reproduced/live \
  --model-path "$MODEL_PATH" --episodes 24 --waves 4 --proposals-per-wave 6 \
  --seed 8675309 --temperature 0.10 --top-p 0.90
python code/experiments/verify_live_agent.py --result-dir reproduced/live --write
```

[Model and sampling metadata](results/live/live_metadata.json) document the paper run. Fresh decoding can vary with the runtime. Earlier replies affect later prompts, so a difference in one wave can propagate. Record the actual snapshot and runtime for any new results.

The paper uses six proposals per wave. Changing `--proposals-per-wave` adjusts the prompt, the simulated reply length and the parser limit. Each wave must offer at least that many distinct formulas.

To test the pipeline without loading a model, run the command below. Simulated replies go to `reproduced/mock/` by default. Fresh model runs use `reproduced/live/`. Choose a fresh `--out-dir` for each repeat to avoid overwriting existing run files.

```sh
python code/experiments/live_llm_agent.py --mock-llm --episodes 2
```

## Market replay

Paper Table 2 and [Figure 3](figures/figure3.pdf) · [Appendix §8, Tables 6–7](appendix/SafeAlpha_Appendix.pdf#page=10) · [Run settings](results/market/market_metadata.json) · [Validation report](results/market/market_validation.json)

### Verify the archived study

Run `python scripts/verify.py` from the repository root. The [offline verifier](scripts/verify.py) uses [candidate records](results/market/market_candidates.csv), [regional measurements](results/market/market_evidence_paths.csv), [review permutations](results/market/market_order_sensitivity.csv) and [monthly audit data](results/market/market_audit_monthly.csv). It checks both schedulers' priorities, the two component evidence paths, FIFO releases, the 500 order permutations, regional performance, six-lag Newey–West intervals and the equal-region portfolio.

The evidence file contains valid updates. For each scheduler, 4,162 allocations gave 4,148 updates. Turnover depends on holdings at the previous valid update. Discovery ends in December 2018. The audit freezes the six released formulas for January 2019 through May 2026. In [regional metrics](results/market/market_audit_metrics.csv), `rank_ic` and `neutral_ic` correspond to RankIC and residual IC. Annualized returns are stored as decimals. Round directly from the CSV when comparing tables with different precision.

### Rebuild the signals from source panels

Place the four May 2026 CSVs listed in the [data manifest](data/DATA_MANIFEST.md) in `data/french/raw/`. The optional [download script](code/experiments/download_data.py) installs the files only if the provider still serves that vintage.

```sh
python code/experiments/download_data.py --out-dir data/french
```

The provider may revise earlier months. Run the command below only if you have all four May 2026 CSVs. Otherwise, use `python scripts/verify.py` to replay the archived decisions and audit offline.

```sh
python code/experiments/market_replay_revision.py \
  --data-dir data/french/raw --out-dir reproduced/market
```

The [replay script](code/experiments/market_replay_revision.py) rebuilds the signals from these panels. [market_replay.py](code/experiments/market_replay.py) contains the shared signal and portfolio functions. Compare new outputs with the [governance summary](results/market/market_governance_summary.csv) and [audit metrics](results/market/market_audit_metrics.csv). The reference release counts are six for evidence-aware allocation and zero for uniform allocation.

## Figures and appendix

The [figure guide](figures/README.md) maps [Figure 2](figures/README.md#figure-2) and [Figure 3](figures/README.md#figure-3) to their panels, source records and appendix tables. The [redraw script](code/figures/redraw.py) checks 161 rows in four CSVs and exports PDF and editable SVG files for Figures 2 and 3.

```sh
python code/figures/redraw.py
python scripts/appendix_tables.py
```

The appendix includes [main.tex](appendix/main.tex), [theory.tex](appendix/theory.tex), [experiments.tex](appendix/experiments.tex) and [tables.tex](appendix/tables.tex). The [table script](scripts/appendix_tables.py) compares the typeset rows with the saved CSVs. Its optional `--write` flag regenerates `tables.tex` for maintainers and changes the file if the inputs differ.

For a local PDF build use a full TeX Live installation with pdfLaTeX, New TX and Source Sans Pro. From the repository root run

```sh
mkdir -p build/appendix
(
  cd appendix
  for pass in 1 2 3
  do
    pdflatex -halt-on-error -interaction=nonstopmode -output-directory=../build/appendix \
      -jobname=SafeAlpha_Appendix main.tex || exit 1
  done
)
```

The result is `build/appendix/SafeAlpha_Appendix.pdf`. The [distributed PDF](appendix/SafeAlpha_Appendix.pdf) stays in place.

Optional file check · [`python scripts/check_files.py`](scripts/check_files.py) compares the local files with the [file list](checksums.sha256).

[Back to the paper guide](README.md#paper-guide)
