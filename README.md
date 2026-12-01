# Kolmogorov-Arnold Networks for claim frequency modeling: reproduction code

This repository reproduces the results of the paper *Between GAMs and Neural Networks: Kolmogorov-Arnold Networks
for Claim Frequency Modeling*: the 13 models of the paper, fitted on the French motor third-party liability portfolio
freMTPL2freq, from the raw data to the result tables.

| Family | Models |
|---|---|
| Generalized linear models | `GLM2` (reference GLM), `GLM3` (`GLM2` plus `Region` and `Area`) |
| Generalized additive model | `GAM-val` (Poisson GAM with P-splines) |
| Neural networks | `FNN-onehot` (feed-forward network), `CANN-onehot` (`GLM2` with a network correction) |
| Additive KAN | `KAN-additive`, its pruned version `KAN-additive-pruned` and its closed form `KAN-additive-pruned-symbolic-r2` |
| KAN with one hidden layer | `KAN-onehot`, its pruned versions `KAN-pruned-attr` and `KAN-pruned-dev` and their closed forms `KAN-pruned-attr-symbolic-r2` and `KAN-pruned-dev-symbolic-r2` |

The repository covers the fits, the pruning paths and their selection rules, the symbolic regression, the result
tables of the paper (Tables 2 to 6) and every paired bootstrap test quoted in it. It does not include the
architecture searches, the sensitivity analyses (appendix of the paper) and the figures of the paper, nor the
analysis of the retained graph behind them (edge functions and the bonus-malus by driver age interaction of
Section 6.3).

## Installation

Python 3.10 or later (the paper used Python 3.12.9 on Windows 11, CPU only). From the repository root:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

The last command makes the package `kanfreq` importable from anywhere; without it, the notebooks add the repository
root to the Python path themselves.

## Data

`data/raw/freMTPL2freq.parquet` is included in the repository. It comes from the R package CASdatasets and keeps
its own license (GNU GPL, version 2 or later). Its origin, citation and checksum are given in
[data/README.md](data/README.md).

## Running the notebooks

Run the notebooks of `notebooks/` in order, in Jupyter or from the command line. Each one reads the outputs of the
previous ones in `results/` and runs from top to bottom without manual steps.

| Notebook | Content | Run time |
|---|---|---|
| `00_data.ipynb` | checksum of the raw file, train / validation / test splits, feature sets, Table 2 | 1 min |
| `01_glm_gam.ipynb` | `GLM2`, `GLM3` (coefficients, likelihood-ratio tests), `GAM-val` | 5 min |
| `02_fnn_cann.ipynb` | `FNN-onehot`, `CANN-onehot`, 5 seeds | 10-15 min |
| `03_kan_fit.ipynb` | `KAN-additive`, `KAN-onehot`, 5 seeds each | 50 min |
| `04_kan_additive_pruning.ipynb` | pruning paths of `KAN-additive`, selection, retained model, two-edge model, Table 6 | 3.5 h |
| `05_kan_onehot_pruning.ipynb` | pruning paths of `KAN-onehot`, selection, retained models | 3 h |
| `06_kan_symbolic.ipynb` | closed forms of the three pruned models, formulas, centered terms of the additive one | 1.5 h |
| `07_results.ipynb` | Tables 3, 4 and 5, comparison with the published numbers, bootstrap tests | 15 min |

The run times are those of the authors' machine (Intel CPU with 20 logical processors, 16 GB of memory). The
KAN notebooks run their jobs in parallel worker processes (`n_workers` in `config.yaml`, 3 threads each); with fewer
cores, lower `n_workers` (the results do not change, only the run time). To run everything from the command line:

```bash
cd notebooks
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"; done
```

**Resuming.** Every fit, pruning path and symbolic job is saved in `results/models/` as soon as it finishes. If a
long notebook is interrupted, run it again: finished jobs are loaded instead of being refitted. Each saved job
records a fingerprint of the settings it depends on, so a job saved with other settings of `config.yaml` is
recomputed rather than reused. The progress of the running jobs is written to `results/logs/`.

**Quick mode.** Set `QUICK = True` in the first cell of each notebook (or the environment variable
`KANFREQ_QUICK=1`) to check in about 40 minutes that the whole chain runs: two seeds, a few epochs, short
pruning paths and few bootstrap resamples (the `quick` section of `config.yaml`). The outputs go to
`results_quick/`, so the full results are never overwritten; their numbers are meaningless.

## Reproducibility

All settings are in [config.yaml](config.yaml), with the values used in the paper. The splits, the seeds, the
order of the mini-batches and the selection rules are fixed, and PyTorch runs in deterministic mode. On the
authors' machine the notebooks reproduce the published metrics exactly; `07_results.ipynb` compares every
reproduced metric with [reference/metrics_paper.csv](reference/metrics_paper.csv).

On another machine, expect small differences in the last digits of the networks, since floating-point results
depend on the CPU, the BLAS library and the number of threads. Keep 3 threads per KAN job (`torch_threads`) to stay
as close as possible to the paper; the FNN and CANN use PyTorch's default number of threads (14 in the paper).
Training and the selection rules can amplify these differences. In particular, the `attr` pruning criterion of
`KAN-onehot` retains the threshold 0.03 with a mean validation deviance of 45.079 (x 100) against a limit of
45.0794, so another machine may retain a neighboring point.

## Outputs

`results/tables/` holds the tables of the paper, each as CSV (full precision) and, for Tables 3 to 5, LaTeX:

| File | Paper | Notebook |
|---|---|---|
| `table2_data.csv` | Table 2: the portfolio and its learn/test split | 00 |
| `table3_performance.{csv,tex}` | Table 3: deviances, difference from `GLM2`, calibration and Gini index | 07 |
| `table4_bootstrap.{csv,tex}` | Table 4: paired bootstrap on the test set | 07 |
| `table5_simplified.{csv,tex}` | Table 5: the simplified KANs | 07 |
| `table6_tariff.csv` | Table 6: tariff factors of the pruned additive KAN and `GLM2` relativities | 04 |
| `bootstrap_tests.csv`, `bootstrap_summary.csv` | every bootstrap test quoted in Sections 5 and 6, by seed and summarized | 07 |
| `kan_additive_pruned_secondary_bootstrap_val.csv` | the two-edge model of Section 6.2 (validation only) | 04 |
| `symbolic_additive_terms.csv` | centered closed-form terms of the additive KAN (Section 6.4) | 06 |
| `model_summary_paper.{csv,tex}`, `comparison_with_paper.csv` | the 13 models, and the comparison with the published metrics | 07 |

It also holds, for each model, the per-seed metrics on the three sets (`*_metrics.csv`) and the training histories;
the pruning paths, selection tables and removal orders (`kan_*_pruned_*.csv`); and the symbolic edges and formulas
(`symbolic_*.csv`). `results/predictions/` holds the validation and test predictions of every model and seed.

The tariff factors are relative frequencies with respect to the exposure-weighted training mean of each term
(Section 5.2 of the paper), computed exactly here. The paper centered saved curves by interpolation, within 5e-4 of
the exact value on the log scale; at two decimals this moves three bonus-malus factors of Table 6 by 0.01.

## Code

| Module | Content |
|---|---|
| `kanfreq/data.py` | splits and the two feature sets (common set for the GAM and the networks, actuarial set for the GLMs) |
| `kanfreq/metrics.py` | Poisson deviance, calibration, Gini index, paired bootstrap |
| `kanfreq/glm.py`, `kanfreq/gam.py` | Poisson GLM (statsmodels), penalized Poisson GAM with P-splines |
| `kanfreq/fnn.py` | FNN with one-hot inputs, training loop, balance adjustment, CANN |
| `kanfreq/kan.py` | KAN with one-hot inputs (pykan), fits |
| `kanfreq/pruning.py` | edge removal, attribution and deviance criteria, pruning paths, selection rules |
| `kanfreq/symbolic.py` | symbolic regression of the edges, closed-form formulas |
| `kanfreq/tariff.py` | tariff factors of the additive KAN and of `GLM2`, centered closed-form terms |
| `kanfreq/report.py` | tables of the paper, comparison with the published numbers, bootstrap tests |
| `kanfreq/utils.py` | configuration, seeds, logging, process pool with job cache |

Unit tests: `pytest` from the repository root (about 2 minutes).

## License and citation

The code is released under the MIT license ([LICENSE](LICENSE)). The data file keeps its own license (see
[data/README.md](data/README.md)). If you use this code, please cite the paper ([CITATION.cff](CITATION.cff)).
