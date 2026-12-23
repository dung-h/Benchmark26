# Benchmark26

Benchmark26 compares analytical, regression-based and neural estimators of the runtime of a quantum circuit on an IBM QPU. The benchmark has 3,443 observations in 203 circuit groups from three public sources: Ma–Li, the Qonductor dataset and QPack. This repository holds the code to train and score every estimator and the test predictions behind the error tables of the paper.

## Check the numbers in a minute

Download `runs.csv` (the runtime of every observation) from the [benchmark26-data folder](https://drive.google.com/drive/folders/1lXiRepBX3S7rzdscwnVyqXfis1qcp8-K), then run:

```bash
python3 experiments/score_predictions.py --runs runs.csv --tables
```

This recomputes every error and correlation from the saved predictions and prints the result tables of the paper. It needs only Python.

## Reproduce the study

[Reproduction](docs/REPRODUCTION.md) gives the commands from the data to the tables, one step per estimator. [Methodology](docs/METHODOLOGY.md) defines the splits, the metrics and the training procedure.

## Predictions

All files are in [`results/predictions/`](results/predictions/). Each neural row holds the prediction of every training seed and their median, which is the prediction used in the paper.

| File | Paper content | Seeds |
| --- | --- | ---: |
| `tuned.csv` | MLP and Graph+MLP, without and with shots: random, unseen-circuit and unseen-backend splits | 10 |
| `held_out_families.csv` | The same models with algorithm families held out | 10 |
| `extended_search.csv` | Graph+MLP with six more candidate configurations | 3 |
| `default_configuration.csv` | Graph edges, compiled-circuit inputs and backend indicator | 3 |
| `pretraining.csv` | Training from scratch and after pretraining on simulator runtimes | 10 |
| `baselines.csv` | Qonductor-based regression, training median, and the Qiskit, QCRE and Scholten-style estimates | |
| `selected_configurations.csv` | Learning rate, weight decay, batch size and epochs chosen in every outer fold | |
| `regression_families.csv` | Model family chosen by the regression procedure in every fold or case | |
| `metrics.csv` | GB-MAE, MAE, R² and correlations of every model, overall and by source and backend | |

The files use these codes:

| Code | Split | | Code | Model |
| --- | --- | --- | --- | --- |
| `E2` | Random | | `M0`, `M1` | MLP, without and with shots |
| `E1` | Unseen circuits | | `G0`, `G1` | Graph+MLP, without and with shots |
| `E3` | Unseen backends | | `G1e` | Graph+MLP with shots, without graph edges |
| `E4` | Held-out algorithm families | | `TM_structural` | Compiled-feature MLP |
| | | | `TG_structural`, `TGF_structural` | Compiled-DAG Graph+MLP, without and with compiled features |
| | | | `M1_backend`, `M1_log` | MLP with shots and a backend indicator; MLP with log-scaled shots |
| | | | `TM_backend`, `TM_backend_compiled` | MLP with backend indicator and log-scaled shots, without and with compiled features |
| | | | `M-S`, `M-P`, `G-S`, `G-P` | MLP and Graph+MLP, from scratch (`S`) and pretrained (`P`) |
| | | | `R0`, `C0` | Regression, training median |
| | | | `A-Qiskit`, `A-QCRE`, `A-Scholten` | Qiskit and QCRE durations times shots; Scholten-style estimate |

## Code

| File in `experiments/` | What it does |
| --- | --- |
| `train_regression.py` | Qonductor-based regression and training median |
| `tune_neural.py` | MLP and Graph+MLP: configuration search, ten networks per fold, held-out families |
| `train_default_neural.py` | MLP and Graph+MLP with the default configuration, with and without graph edges |
| `prepare_compiled_inputs.py`, `train_compiled_neural.py` | Models that take the compiled circuit |
| `estimate_analytical.py` | Qiskit, QCRE and Scholten-style estimates |
| `score_predictions.py` | Errors, correlations and tables for the saved or your own predictions |

The four modules in `benchmark26/` hold what these scripts share: data and splits, neural models, regression models, and compiled-circuit features.

## License

The code is released under the MIT license. It loads the Ma–Li model and feature code and the Qonductor regression settings from their own repositories. Qonductor uses MIT, QPack MPL-2.0 and MQT Bench MIT; the runtime data and the Ma–Li code keep the terms of their sources.
