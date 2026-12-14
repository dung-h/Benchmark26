# Neural models with tuned training settings

The main neural errors in the paper (MLP and Graph+MLP, each without and with the shot count) come from models whose learning rate, weight decay and batch size were chosen inside each outer training partition, in the same way as the configuration of the Qonductor model. This page describes the procedure and lists the files.

## Procedure

In the random, unseen-circuit and unseen-backend splits (`E2`, `E1`, `E3`), for every outer fold and model, each candidate configuration is trained four times for 500 epochs with seed 42, once on each combination of three inner folds, and validated on the fourth inner fold after every epoch. The four validation R² curves are averaged epoch by epoch. A configuration's score is the highest value of this mean curve, and its epoch count is the epoch where that value is reached. The configuration with the highest score is then trained on the whole outer training partition for its epoch count with seeds 42, 1234 and 31415, and the reported prediction is the median of the three networks.

| Model | Candidates |
| --- | --- |
| MLP, MLP + shots (`M0`, `M1`) | 33 configurations: learning rate 3×10⁻⁵ to 3×10⁻³, weight decay 0 to 10⁻³, batch size 16 to 128 |
| Graph+MLP, Graph+MLP + shots (`G0`, `G1`) | learning rate 2.5×10⁻⁴, 5×10⁻⁴ or 10⁻³, weight decay 10⁻⁴, batch size 32 |

Graph+MLP tries fewer configurations because one of its fits takes far more GPU time than an MLP fit. The inner folds are formed as for the Qonductor model: circuit groups stay together in the unseen-circuit (`E1`) and unseen-backend (`E3`) splits, and the folds are random, stratified by source, in the random split (`E2`).

In the family-withheld split (`E4`), each model reuses the configuration chosen most often in the five `E1` outer folds and the median of their chosen epochs, and is then trained on each case's outer training partition with the same three seeds.

The experiments on graph edges, compiled inputs and simulator pretraining use the default configuration instead (learning rate 5×10⁻⁴, weight decay 10⁻⁴, batch size 32, epoch count chosen on one inner fold); their predictions are in the `results/retrained_*` folders listed in the [README](../README.md).

## Files

| Folder | Contents |
| --- | --- |
| [`results/tuned_neural/`](../results/tuned_neural/) | `predictions.csv`: seed predictions and medians for `E1`, `E2`, `E3`; `metrics.csv`: GB-MAE, MAE and R² over all runs and by source and backend; `selected_configurations.csv`: the chosen learning rate, weight decay, batch size and epoch count of every outer fold, with its mean validation R² |
| [`results/tuned_family_split/`](../results/tuned_family_split/) | `predictions.csv` and `metrics.csv` for `E4`, the Qonductor model and the training median in `baselines.csv`, and the held-out case of each run in `cases.csv`; the configuration used comes from the `E1` rows of `results/tuned_neural/selected_configurations.csv` |

GB-MAE in seconds (lower is better):

| Model | Random (`E2`) | Unseen circuit (`E1`) | Unseen backend (`E3`) | Family withheld (`E4`) |
| --- | ---: | ---: | ---: | ---: |
| MLP | 0.682 | 0.928 | | 1.487 |
| MLP + shots | 0.562 | 0.820 | 0.722 | 2.138 |
| Graph+MLP | 0.649 | 0.793 | | 5.839 |
| Graph+MLP + shots | 0.541 | 0.805 | 0.946 | 11.188 |
| Qonductor model | 0.638 | 0.797 | 0.867 | 1.206 |

The unseen-backend split (`E3`) has only the models with shots. The Qonductor model is shown for reference: its `E1`–`E3` predictions are in the study files of the data folder (see the [README](../README.md)), its `E4` predictions in `results/tuned_family_split/baselines.csv`.

## Rerun and check

`experiments/qpu/tune_neural.py` runs the procedure in four stages: `rounds` (inner training, the expensive part), `select` (chooses the configuration from the saved curves, no GPU), `refit` (final training) and `family` (`E4`). Run it with `--help` for the options; it needs the study files from the data folder and a GPU. The `family` stage also needs the three tables that define the family-withheld cases and their inner folds (`E4_outer.csv`, `E4_inner.csv`, `family_map.csv`), which are not part of this repository or the data folder; `results/tuned_family_split/cases.csv` gives the held-out case of every test run.

```bash
python experiments/qpu/verify_retrained.py                    # file hashes, row counts and seed medians
python experiments/qpu/verify_retrained.py --runs runs.csv    # also recomputes metrics.csv from the runtimes
```
