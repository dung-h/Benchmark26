# Family-withheld split and simulator pretraining

The paper reports two further checks of the neural estimators: holding out whole algorithm families, and pretraining on simulator runtimes. This page lists their predictions with the default training configuration. The family-withheld numbers in the paper come from the tuned models described in [Neural models with tuned training settings](TUNED_NEURAL.md); the default-configuration results below are kept for comparison. Both use the 3,443 observations and 203 circuit groups of the main benchmark, and both report the group-balanced mean absolute error (GB-MAE): the absolute errors are averaged within each circuit group, then over the groups.

With the default configuration, each network is first fitted on inner folds 1–3 of the outer training partition, its epoch count is the one with the lowest validation error on inner fold 0 (at most 500 epochs), and it is then trained again on the whole outer training partition for that many epochs. Each prediction is the median of three networks trained with seeds 42, 1234 and 31415.

## Family-withheld split

The unseen-circuit split holds out circuit structures, so other circuits of the same algorithm family can stay in training. This split instead holds out one algorithm family at a time, from Ma–Li and the Qonductor dataset together. Two pairs of families share logical circuits and are held out together (`realamprandom` with `twolocalrandom`, `qpeexact` with `qpeinexact`). `graphstate`, with five observations, and QPack, with a single workflow type, are never held out. This gives 13 held-out cases covering 3,393 observations; each of them is a test observation in exactly one case. Inside each case, the four inner folds also hold whole families, so the epoch count is chosen on families the network was not fitted on.

The files are in [`results/retrained_family_split/`](../results/retrained_family_split/) and use the code `E4` for this split.

| File | Contents |
| --- | --- |
| `predictions.csv` | MLP and Graph+MLP, without and with shots (`M0`, `M1`, `G0`, `G1`): the three seed predictions and their median for every test observation |
| `baselines.csv` | The Qonductor model (`R0`, with the model family it selected) and the training median (`C0`) |
| `cases.csv` | The algorithm family of each test observation and the case in which it is held out |
| `metrics.csv` | GB-MAE, MAE and R² over all test observations and by source and backend |

GB-MAE over the 3,393 test observations, in seconds:

| Estimator | All | Ma–Li | Qonductor dataset |
| --- | ---: | ---: | ---: |
| Qonductor model | 1.206 | 1.196 | 1.233 |
| Training median | 3.685 | 4.231 | 2.002 |
| MLP | 2.682 | 2.885 | 2.055 |
| MLP + shots | 8.034 | 10.155 | 1.494 |
| Graph+MLP | 4.218 | 5.085 | 1.544 |
| Graph+MLP + shots | 7.175 | 9.074 | 1.320 |

The Qonductor model has the lowest error in every column. On Ma–Li, three of the four neural estimators have a higher error than the training median.

## Simulator pretraining

Ma and Li pretrain their model on simulator runtimes before training it on QPU runtimes. To test this, each network is pretrained on 2,112 Ma–Li simulator runtimes, leaving out circuits identical to Ma–Li QPU circuits, and then trained on the QPU data. It is compared with the same network trained only on the QPU data. Both use no shot count and mask the T1 and T2 node features.

The files are in [`results/retrained_pretraining/`](../results/retrained_pretraining/) (`predictions.csv`, `metrics.csv`). The codes are:

| Code | Model |
| --- | --- |
| `M-S`, `G-S` | MLP and Graph+MLP trained only on QPU data |
| `M-P`, `G-P` | The same models pretrained on simulator runtimes |

GB-MAE in seconds:

| Split | MLP | MLP, pretrained | Graph+MLP | Graph+MLP, pretrained |
| --- | ---: | ---: | ---: | ---: |
| Unseen circuit (`E1`) | 1.014 | 1.013 | 0.930 | 0.927 |
| Random (`E2`) | 0.695 | 0.681 | 0.729 | 0.688 |

Pretraining lowers the error by less than 0.01 s on unseen circuits, and by 0.01 s (MLP) and 0.04 s (Graph+MLP) in the random split.

## Check the numbers

```bash
python experiments/qpu/verify_retrained.py                    # file hashes, row counts and seed medians
python experiments/qpu/verify_retrained.py --runs runs.csv    # also recomputes metrics.csv from the runtimes
```

`runs.csv` is the public runtime table described in the [README](../README.md).

## What is not included

The networks on this page were trained with the study's own training code, which also reads the simulator runtimes and the tables that define the family-withheld cases. That code, the simulator runtimes, these tables and the saved networks are not in this repository, so these runs cannot be repeated from it; their predictions can be checked against the public runtimes as shown above. The tuned family-withheld models can be retrained with `experiments/qpu/tune_neural.py family` once the case tables are supplied ([details](TUNED_NEURAL.md)).
