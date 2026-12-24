# Methodology

## Definitions

These terms are used the same way in every document and in the code.

- **Observation**: one row of the study dataset: one archived QPU run, or for QPack the mean over the timings of one workflow. It has a circuit, a shot count, a backend and one archived runtime label.
- **Label**: the archived runtime of an observation, in seconds, taken from the `time_taken` field of IBM job results.
- **Source**: where the observation comes from. There are three: Ma–Li, Qonductor and QPack.
- **Logical circuit**: the circuit before it is compiled to a backend's native gates. The neural estimators take it as input. For Qonductor it is reconstructed from the circuit family and width, not recovered byte for byte.
- **Physical circuit**: the circuit after compilation to a backend's native gates. The analytical estimators score the saved physical circuit of each observation. For Qonductor this is the circuit that was submitted.
- **Logical-circuit group**: observations whose circuits differ only in gate angles. Details below.
- **Estimator**: anything that maps an input to a predicted runtime: a neural model, the regression selector (the Qonductor model in the paper), or an analytical duration formula.
- **Group-balanced MAE (GB-MAE)**: the mean absolute error in seconds, averaged within each group and then over groups, so every group counts once. It is the primary metric.

## Dataset

The study uses 3,443 archived QPU observations in 203 logical-circuit groups.

| Source | Observations | Groups | Runtime label |
| --- | ---: | ---: | --- |
| Ma–Li | 340 | 148 | Mean of three executions at 1,024 shots |
| Qonductor | 3,058 | 49 | One single-circuit job, 1 to 20,000 shots |
| QPack | 45 | 6 | Mean over the optimizer steps of one workflow at 4,096 shots (3,854 values in all) |

A label covers all shots and may include per-shot and per-job components besides gate execution. The sources differ in how a label is aggregated, so errors are also reported per source.

A logical-circuit group collects circuits that differ only in gate angles, so that closely related inputs never fall on both sides of a group-disjoint split. A group is an evaluation unit, not necessarily one QASM file, job or physical circuit. Code and tables call it `group_id` or `structural_group`.

## Evaluation settings

| Setting | Name in the paper | Held out | Folds |
| --- | --- | --- | --- |
| E1 | Unseen-circuit split | Logical-circuit groups (unseen structures) | 5 outer × 4 inner |
| E2 | Random split | Random observations, stratified by source; groups may repeat | 5 outer × 4 inner |
| E3 | Unseen-backend split | One backend at a time; structures may appear on other backends | 10 outer × 4 inner |
| E4 | Held-out algorithm families | One family, or one pair of families with the same circuits, at a time | 13 cases, 3,393 observations |

In E4, `realamprandom` is held out with `twolocalrandom` and `qpeexact` with `qpeinexact`, because these pairs share logical circuits. QPack and `graphstate` always stay in training. `experiments/algorithm_families.csv` lists the family and case of every observation.

## Training

Feature transformations and model selection use the outer training partition only.

**Regression.** The procedure scores 307 candidates from six model families by their mean R² over the four inner folds and refits the best one on the outer training partition.

**Tuned neural models.** Every candidate configuration is trained for 500 epochs on three inner folds and validated on the fourth, four times. The four validation R² curves are averaged epoch by epoch; the configuration with the highest value of this mean curve is chosen, with the epoch at which it occurs. The chosen configuration is trained on the outer training partition with ten seeds, and the prediction is the median of the ten networks.

| Model | Candidates |
| --- | --- |
| MLP | 33 configurations: learning rate 3×10⁻⁵ to 3×10⁻³, weight decay 0 to 10⁻³, batch size 16 to 128 |
| Graph+MLP | Learning rate 2.5×10⁻⁴, 5×10⁻⁴ or 10⁻³, weight decay 10⁻⁴, batch size 32 |
| Graph+MLP, extended search | The three above and six more: learning rate 5×10⁻⁴ or 10⁻³ with weight decay 0 or 10⁻³, and 2×10⁻³ with 0 or 10⁻⁴ |

Graph+MLP has fewer candidates because one of its fits takes far more GPU time than an MLP fit. In E4, each model uses the configuration chosen most often in the five E1 folds and the median of their epochs.

**Default configuration.** The experiments on graph edges, compiled inputs, the backend indicator and pretraining use learning rate 5×10⁻⁴, weight decay 10⁻⁴ and batch size 32. The number of epochs has the lowest validation error on one inner fold, and the network is then trained on the whole outer training partition. They use three seeds, except pretraining, which uses ten.

**Pretraining.** The networks are pretrained on 2,112 Ma–Li simulator runtimes, without circuits identical to Ma–Li QPU circuits. They take no shot count, and T1 and T2 are masked.

## Metrics

Errors are absolute errors in seconds. Three weightings answer different questions and are reported separately:

- pooled MAE weights every observation equally;
- source-weighted MAE averages the errors within each source, then the three sources;
- group-balanced MAE weights every logical-circuit group equally (primary metric).

## Analytical estimators

- **IBM usage formula:** 2 s + shots × (250 µs + circuit duration), as in [IBM's documentation](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/estimate-job-run-time). The 2 s are the documented overhead of a job. The 250 µs are the default delay between shots of all ten backends. The circuit duration is the critical path of the compiled circuit, readout included: the quantity that Qiskit's `estimate_duration` returns.
- **Scholten-style:** shots × compiled layer depth / CLOPS, for one circuit per job. CLOPS values come from the fake backends of qiskit-ibm-runtime 0.49.0. Belem, Lima and Quito report none, so 2,289 observations are covered.

Neither is fitted, so an observation has the same estimate in every split.
