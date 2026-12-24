# FairFront: Pareto selection of trees for fairness-aware random forests

Code for the paper *Post-hoc Pareto selection of trees for fairness-aware random forests*
by Guilherme Dean Pelegrina, Edward Abel and Sajid Siraj.

FairFront takes a random forest that is already trained, scores every tree on predictive
performance and on a group fairness measure, sorts the trees into Pareto fronts and keeps
the trees of the first fronts. The result is a smaller forest, obtained without retraining.

## Set-up

Python 3.11 or later.

```bash
git clone https://github.com/prioritisation/fairfront.git
cd fairfront
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
python scripts/fetch_data.py        # once: downloads the five datasets into data/
```

The datasets are not stored in this repository. `fetch_data.py` downloads them from the
sources below, prepares them as in the paper, and checks that the result is the same data
the paper used. `python scripts/fetch_data.py --check` repeats the check at any time.

## Try it

A short run on COMPAS (5 splits):

```bash
python scripts/precompute_results.py --datasets compas --n-sims 5
```

This writes one JSON file to `results/`, with the performance and fairness of the full
forest and of each selection (Fronts 1 to 3, and the top 10%, 30% and 50% of the trees),
for forests of 20 to 200 trees. Split `i` uses seed + `i`, so a rerun with the same seed,
data and package versions gives the same numbers. `--help` lists the options.

Tests: `pip install pytest`, then `python -m pytest tests`.

## Datasets

| Name | Sensitive attribute | Source |
|---|---|---|
| `adult` | gender | [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) |
| `compas` | race | [ProPublica](https://github.com/propublica/compas-analysis), two-year file with ProPublica's filter; five rows without a charge description are left out |
| `lsac_new` | race | [Law school data](https://github.com/tailequy/fairness_dataset) as shared by Le Quy et al. (2022) |
| `tcred` | sex | [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) |
| `hmda` | race | [FFIEC HMDA](https://ffiec.cfpb.gov/data-browser/), 2022, Rhode Island, loans originated and applications denied, one-year edition |

Each dataset stays under the terms of its own source. In `fetch_data.py`, `lsac_new` is called `lsac`.

The HMDA Data Browser now returns a later edition of the 2022 data, with some records
revised, so a new download from its web page will not give exactly the numbers in the paper.

## Reproducing the paper

| Result | How |
|---|---|
| Pareto structure of the trees (Figure `fig_pareto_compas`) | `python scripts/fig_pareto_scatter.py --dataset compas --metric equalized_odds --perf accuracy --n-trees 200 --max-depth 0 --min-samples-leaf 5 --seed 20260930 --stratify --out fig_pareto_compas.pdf` |
| Effect of the forest size (Figure S1) | `python scripts/fig_ensemble_size.py results_experiments/leaf5/timing/results_compas_1791304212.persim.npz fig_compas_size.pdf` |
| Computing times | `python scripts/timing_table.py` |
| Main comparison, comparison with other methods and the Supplementary Material | [`analysis/multiseed/`](analysis/multiseed/README.md) |

The stored runs in `results_experiments/leaf5/timing/` are the ones behind the second and
third rows (30 splits, seed 20260930, minimum leaf size 5, one core). They were made with

```bash
python scripts/precompute_results.py --datasets adult compas lsac_new tcred hmda \
    --perf-metrics accuracy balanced_accuracy --min-samples-leaf 5 --n-jobs 1 --results-dir OUT
```

Versions used: Python 3.13.3 for the illustrative analyses and 3.14.4 for the main
comparison, both with scikit-learn 1.8.0 and numpy 2.4.6. Other versions of scikit-learn may
grow slightly different trees.

## Layout

```
src/                  datasets, forest, tree selection, fairness and performance measures, experiment
scripts/              data download, experiment runner, figures, timing table
analysis/multiseed/   main comparison: 5 datasets, 8 tree settings, 150 splits; tables of the paper
results_experiments/  stored runs behind the illustrative figure and the timing table
tests/                checks of the measures, the seeding and the selection
```

## Licence and citation

The code is under the [MIT licence](LICENSE). The datasets are not covered by it; each stays under the terms of its own source.
If you use the code in your research, please cite the paper (see `CITATION.cff`).
