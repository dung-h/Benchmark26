# Neural models with compiled-circuit inputs

Neural runtime models given the compiled circuit had a lower group-balanced mean absolute error (GB-MAE) than the logical-circuit models when test and training circuits could share a group (E2). On held-out groups (E1), with every model retrained on the whole training partition, they are level with Graph+MLP + shots. The study does not show that compilation causes a difference, because the compiled-input models also use different training code and shot encoding. Treat every comparison here as exploratory.

The study uses the same 3,443 observations in 203 circuit-structure groups as the main benchmark, with the original E1 (held-out groups) and E2 (random observations) splits. It adapts the Ma–Li models. It is inspired by [Azizov et al.](https://arxiv.org/abs/2609.12980), who predict simulator time, and it does not reproduce that study. All models start from fresh initialization, so these are not transfer-learning results.

## Methods

The file and column names use short codes, listed here. A DAG (directed acyclic graph) has one node per operation of the compiled circuit and one edge per dependency between operations.

| Code | Name | Inputs |
| --- | --- | --- |
| `TM_structural` | Compiled-feature MLP | 51 logical + 51 compiled global features, 18 log1p compiled descriptors, log1p shots (121 inputs) |
| `TG_structural` | Compiled-DAG Graph+MLP | DAG of the whole compiled circuit with the Ma–Li 178-feature node encoding, 51 logical features, log1p shots |
| `TGF_structural` | Compiled-DAG + global Graph+MLP | The same DAG with the 121 global inputs |
| `M1`, `G1`, `R0` | MLP + shots, Graph+MLP + shots, Qonductor | Saved results from the main benchmark |

"Compiled" and "transpiled" mean the same thing here. The study adds no gate-error, readout-error or gate-duration node features. For Ma–Li and QPack we compiled the circuits again, for the same backend, using the backend description shipped with `qiskit_ibm_runtime` 0.49.0; that description is not dated to the day of the run. For Qonductor the compiled inputs are the circuits that were submitted. Each outer training partition is split into four inner folds: models are fitted on inner folds 1–3 and choose their epoch on inner fold 0 (see [Methodology](METHODOLOGY.md)). Each prediction is the median of three models trained with different seeds (42, 1234, 31415). The first run trained 90 models: three methods, two settings, five outer folds and three seeds.

## Accuracy

The tables give GB-MAE in seconds, with every group weighted equally (148 Ma–Li, 49 Qonductor, 6 QPack).

### Numbers reported in the paper

All neural networks in this table, including the logical-circuit models MLP + shots and Graph+MLP + shots, use the default configuration (learning rate 5×10⁻⁴, weight decay 10⁻⁴, batch size 32), not the tuned settings of the main neural results. Each neural network is trained again on all four inner folds for the number of epochs selected in the first run below (`experiments/compiled_input/retrain_structural_mlp.py` and `retrain_compiled_dag.py`; `experiments/qpu/retrain_neural.py` for the two logical-circuit models). Predictions are in [`results/retrained_neural/`](../results/retrained_neural/), [`results/retrained_compiled_mlp/`](../results/retrained_compiled_mlp/) and [`results/retrained_compiled_dag/`](../results/retrained_compiled_dag/). The Qonductor row is the same in both tables.

| Method | E1 | E2 |
| --- | ---: | ---: |
| MLP + shots | 0.828817 | 0.529366 |
| Graph+MLP + shots | 0.778842 | 0.528245 |
| Qonductor | 0.796531 | 0.637630 |
| Compiled-feature MLP | 0.780495 | 0.512049 |
| Compiled-DAG Graph+MLP | 0.763286 | 0.490262 |
| Compiled-DAG + global Graph+MLP | 0.753886 | 0.488979 |

In E1 the three compiled-input models are level with Graph+MLP + shots. In E2 they have lower error than the two logical-circuit models.

### First run, with intervals

The neural models in this table, including `M1` and `G1`, are fitted on inner folds 1–3. The paper does not report their errors.

| Method | E1 | E2 |
| --- | ---: | ---: |
| MLP + shots | 0.880015 | 0.598162 |
| Graph+MLP + shots | 0.846774 | 0.584411 |
| Qonductor | 0.796531 | 0.637630 |
| Compiled-feature MLP | 0.706774 | 0.512320 |
| Compiled-DAG Graph+MLP | 0.787098 | 0.518370 |
| Compiled-DAG + global Graph+MLP | 0.696063 | 0.505408 |

`contrasts.csv` gives seven comparisons per setting, each with a 99.2857% interval from resampling whole groups. The intervals treat the trained models as fixed. Two points about this run:

- The compiled-DAG + global model has the lowest GB-MAE, but its difference from the compiled-feature MLP has an interval containing zero in both settings. That leaves the value of the DAG branch unresolved; it does not show equivalence.
- In E1, Qonductor keeps the lowest MAE when every observation counts equally instead of every group (0.931825 s), and on the Qonductor-source groups the compiled-feature MLP has higher error than Qonductor.

## Backend indicator and shot scale

A compiled circuit also identifies the backend it was compiled for. Four further MLPs on the unseen-circuit split (`E1`) separate this from the compiled values and from the shot scale. All use the default configuration and are retrained on the whole outer-training partition with the three seeds; the files are in [`results/retrained_input_controls/`](../results/retrained_input_controls/).

| Code | Inputs | GB-MAE (s) |
| --- | --- | ---: |
| `M1` (in `results/retrained_neural/`) | Logical features, raw shot count | 0.829 |
| `M1_backend` | As `M1`, plus one indicator per backend | 0.690 |
| `M1_log` | As `M1`, with log(1+s) instead of the raw shot count | 0.853 |
| `TM_backend` | Logical features, one indicator per backend, log(1+s) | 0.716 |
| `TM_backend_compiled` | As `TM_backend`, plus the 69 compiled-circuit values | 0.739 |

The backend indicator lowers the error of the MLP with shots by 0.14 s, whereas log(1+s) does not lower it. Once the backend is given, the compiled values do not lower the error.

## Device-ready prediction time

The clock starts with normalized inputs already on the GPU and stops after the CPU median of three seed predictions. It excludes parsing, compilation, feature extraction, normalization, input transfer and model loading, so it is not the latency from a logical circuit to a prediction. It cannot be compared with the timings in [PREDICTION_LATENCY.md](PREDICTION_LATENCY.md).

Two sessions on one NVIDIA GeForce RTX 5070 Ti timed every observation for each method and setting. These timings use the models of the first run. The group-balanced mean is about 0.34 ms for the compiled-feature MLP and about 140 ms for each graph model, dominated by large Ma–Li DAGs. See `results/compiled_input/ready_prediction_latency/`.

## Check the results

Run `make check`, or the two scripts directly:

```bash
python experiments/compiled_input/verify_summary.py        # MAE and the 14 accuracy intervals
python experiments/compiled_input/verify_ready_prediction.py  # timing summary and intervals
python experiments/qpu/verify_retrained.py --runs runs.csv    # errors of the retrained models
```

The first two scripts recompute the published summaries from anonymous per-group values in this repository. The third recomputes the errors from the row-level predictions here and `runs.csv` from the [data folder](../README.md). None of them repeats training, checkpoint replay or timing. Rerunning the training scripts needs the study files, the compiled inputs and a GPU; set `B26_ARTIFACTS` and `B26_RUN_DIR`.

## What was run and what is not included

Two scripts were renamed after the run, and imports were updated to match: `train_compiled_dag.py` was `train_physical_graph_v4.py`, and `build_structural_features.py` was `materialize_structural.py`. The folder was `transpiled_input`. Their logic is unchanged. Names such as `canonical_observation_id` and `structural_features_draft.csv` are spellings inside the saved study files. Labels, circuits, graphs and checkpoints are not in this repository. Row-level predictions are included only for the retrained models.

The first graph cell (E1, fold 0, compiled-DAG Graph+MLP, seed 42) continued from a model saved after epoch 11 by an earlier version of the training code; `cells.csv` marks it. For the first run it was not rerun from scratch. The retrained model of that cell starts from a fresh initialization. A full inference replay from the saved checkpoints matched all 61,974 predictions to within 5.8e-6 s; that replay used private inputs and is not independent retraining.

The four models of the backend-indicator check were trained with the study's own training code, which is not in this repository. Their predictions can be checked against the public runtimes with `python experiments/qpu/verify_retrained.py --runs runs.csv`.
