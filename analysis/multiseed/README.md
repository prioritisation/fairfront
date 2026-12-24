# Multi-seed analysis (paper Sections 4.6, 5.4 onwards and the Supplementary Material)

This folder holds every script that produced the multi-seed numbers and tables in the paper, in the order they were run. Nothing here changes `src/`; the scripts import it from the repository root.

## Design

- 5 datasets: compas, adult, hmda, lsac_new, tcred.
- 8 tree settings: none, leaf5, leaf25, leaf100, depth3, depth5, depth10, depth5_leaf5.
- 5 base seeds: 20260930, 20261930, 20262930, 20263930, 20264930. Split `i` of seed `s` uses random state `s+i` for both the split and the forest, so the 150 splits per dataset are all different.
- 30 splits per seed, 200 trees, accuracy and balanced-accuracy objectives, 7 fairness metrics.
- Two grids: trees scored on training rows (`--selection-scores train`, the default) and on out-of-bag rows (`--selection-scores oob`). The forests and splits are the same in both.

## Software used

Python 3.14.4, numpy 2.4.6, scikit-learn 1.8.0, pandas 3.0.2, scipy 1.18.0, joblib 1.5.3, and fairlearn 0.15.0 (for `posthoc.py` group thresholds and the `fairlearn_eg.py` baseline). Run every command with that Python, for example `PY=python`.

## Steps

All paths below are relative to a working folder `WORK` that holds the grid outputs (`results_ablation/`, `results_ablation_oob/`). `HERE` is this folder. The output folders are not tracked by git.

1. **Grids** (about 40 jobs each; each job is one setting and one seed). `grid/jobs.txt` lists all 40; split it to share the work between machines.

   ```
   bash analysis/multiseed/grid/run_grid.sh     analysis/multiseed/grid/jobs.txt N_PARALLEL "$PY"   # -> results_ablation/<setting>/seed<seed>/
   bash analysis/multiseed/grid/run_grid_oob.sh analysis/multiseed/grid/jobs.txt N_PARALLEL "$PY"   # -> results_ablation_oob/<setting>/seed<seed>/
   ```

   Each job writes, per dataset, `results_<dataset>_<time>.json`, `.persim.npz` and `.trees.npz` (`--save-trees`: every tree's predictions and scores). Move both result folders into `WORK`.

2. **Per-split analyses from the saved trees** (no forest is refitted). Each output file is checked against the stored selection: the script stops if the selection is not reproduced exactly.

   ```
   cd WORK
   PY=$PY bash $HERE/run_posthoc.sh results_ablation     N posthoc/train
   PY=$PY bash $HERE/run_posthoc.sh results_ablation_oob N posthoc/oob --scores oob --no-hardt
   ```

   `posthoc.py` gives, for every split: the full forest, every selection rule, random subsets of the same size (100 draws), the most accurate and the fairest trees of the same size, the out-of-bag accuracy of the forest, and group thresholds (Hardt et al.) fitted on training and on out-of-bag vote shares.

3. **Tuning rule** (best out-of-bag accuracy of the standard forest, per split):

   ```
   $PY $HERE/tune.py results_ablation [MORE_ROOTS ...]   # -> tuned.csv, oob_accuracy_all.csv in the current folder
   ```

4. **Reweighing** (Kamiran and Calders), refitted only for the tuned setting of each split, with the same bootstrap samples and tree seeds:

   ```
   PY=$PY bash $HERE/run_reweigh.sh results_ablation N posthoc/reweigh --tuned tuned.csv
   ```

4b. **In-processing baseline: fairlearn ExponentiatedGradient** (exploratory). Around the same forest as reweighing: for the tuned setting of each split, the same
   bootstrap samples and tree seeds, refitted with the row weights the reductions method gives; five measures
   (the paper's measures that fairlearn supports). One output file per split, `SEED_DATASET_SIM.csv.gz`
   (10 rows: randomised and deterministic prediction x 5 measures).

   ```
   cd WORK
   PY=$PY TUNED=tuned.csv SCRIPT=$HERE/fairlearn_eg.py NICE=19 TREES_DIRS=results_ablation \
     bash $HERE/run_fairlearn.sh N results_fairlearn          # 750 files: 5 seeds x 5 datasets x 30 splits
   python $HERE/check_fairlearn_results.py results_fairlearn tuned.csv
   $PY $HERE/fairlearn_summary.py WORK   # needs posthoc/train, posthoc/reweigh, tables/tuned_setting.csv
   ```

   `fairlearn_summary.py` compares the reductions model with the full forest, Front 1, group thresholds and
   reweighing (`tables/fairlearn_cells.csv`), and with the whole set of forests that one FairFront run offers
   for the same measure: the full forest, Fronts 1, 1-2 and 1-3, Top 10%, 30% and 50% (`tables/fairlearn_set.csv`).
   It also writes Table S14 of the Supplementary Material (`tables/fairlearn_table.tex`). The set is the six selection rules without the full
   forest, and dominance is strict.

   Finished splits are skipped, so the runner can be restarted. `SEEDS` and `SKIP_PAIRS` (seed_dataset pairs)
   restrict a run, so that several machines can share the work without a shared disk; the outputs are then
   copied into one folder. `check_fairlearn_results.py` must report 750 good files and 0 bad: it decompresses
   each file in full and checks the columns, the 10 rows, the split named in the file and its tuned setting,
   and that every value is a finite number in range.

4c. **Further baselines and diagnostics** (exploratory):

   ```
   PY=$PY bash $HERE/run_extra.sh       N posthoc/extra tuned.csv results_ablation   # weighted ranking, greedy selection, deterministic thresholds
   PY=$PY bash $HERE/run_diagnostics.sh N posthoc/diag results_ablation              # rates by group, agreement of tree scores
   $PY $HERE/extra_summary.py       WORK   # -> tables/extra_cells.csv, tables/extra_reliability.csv
   $PY $HERE/diagnostics_summary.py WORK   # -> tables/diag_rates.csv, tables/diag_check.csv
   ```

4d. **Supplementary tables from results already computed** (no new fitting):

   ```
   $PY $HERE/review_tables.py WORK   # after aggregate.py, extra_summary.py and diagnostics_summary.py
   ```

   Writes `tables/controls.csv` (Front 1 against the same-size controls), `tables/seed_replication.csv` (the main
   comparison within each base seed), `tables/extra_summary_table.csv` (weighted score, greedy selection and
   deterministic thresholds against Front 1), `tables/agreement_bins.csv` (the split-half agreement analysis),
   `tables/front_size.csv` (size of Front 1 by tree setting) and `tables/supp_review.tex` (Tables S15 to S19 of the
   Supplementary Material).

5. **Tables**:

   ```
   $PY $HERE/aggregate.py      WORK   # primary, out-of-bag, baselines, appendix, tuned setting -> WORK/tables/*.csv
   $PY $HERE/fronts_table.py   WORK   # Fronts 1, 1-2, 1-3 -> tables/fronts.csv, tables/fronts_table.tex
   $PY $HERE/oob_by_setting.py WORK   # training against out-of-bag scores per tree setting -> tables/oob_by_setting.csv
   $PY $HERE/controls_acc.py   WORK   # accuracy of the same-size controls (printed only)
   $PY $HERE/make_tables.py    WORK/tables tables_draft.tex   # LaTeX tables for the paper
   ```

   Then:

   ```
   $PY $HERE/appendix_tables.py WORK          # every selection rule, the balanced-accuracy objective and out-of-bag
                                               # scores, per cell -> tables/rules.csv, tables/appendix_tables.tex
   $PY $HERE/fig_baselines.py                 # main-text figure: Front 1, group thresholds, reweighing -> tables/fig_baselines.pdf
   $PY $HERE/fig_alternatives.py WORK tables/fig_alternatives.pdf   # Section 5.5 figure: every rule, thresholds and
                                               # reweighing per dataset, equalised odds -> tables/fig_alternatives.csv (+ .pdf if matplotlib)
   $PY $HERE/cross_measures.py  WORK          # effect of the selection on the other measures, needs posthoc/diag
                                               # (step 4c) -> tables/cross_measures.csv, tables/cross_measures.tex
   $PY $HERE/build_paper_tables.py            # -> tables/main_table7.tex (compact Table 6 of main.tex) and
                                               #    tables/supp_tables.tex (Supplementary Material, Tables S1 to S13)
   ```

   `fig_alternatives.py` also accepts its own CSV instead of `WORK`, so the figure can be redrawn from the stored tables:
   `$PY $HERE/fig_alternatives.py $HERE/tables/fig_alternatives.csv OUT.pdf equalized_odds $HERE/tables/extra_cells.csv`.

## Stored outputs

`tables/` holds the CSV files and LaTeX tables that the paper uses, as produced by step 5. A rerun of steps 2 to 5 must give the same files.
