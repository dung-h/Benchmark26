# Reproduction

The steps go from the published data to the result tables. After steps 1 and 2, each estimator can be reproduced on its own.

## 1. Install

Use Python 3.10 to 3.12 and an empty environment. The package versions are fixed to a tested set; the newest PyTorch does not work with this code.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python3 -m pip install -e .
python3 -m pip install --no-deps qiskit-ibm-runtime==0.49.0    # backend properties for step 5
```

Neural training needs a CUDA GPU with 16 GB of memory. If the GPU is newer than the default PyTorch build supports (for example the RTX 50 series), run `python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128`.

## 2. Get the data

From the [benchmark26-data folder](https://drive.google.com/drive/folders/1lXiRepBX3S7rzdscwnVyqXfis1qcp8-K), download `runs.csv` and `benchmark26-study-files.zip`, and check them with `sha256sum -c --ignore-missing SHA256SUMS`. The zip file holds the circuit features, graphs, splits and labels of the 3,443 observations. The models that take compiled circuits also need `benchmark26-feature-inputs.zip`, unzipped into the same place.

Clone the two repositories from which the model code is loaded, and set the paths:

```bash
git clone https://github.com/mooselab/Quantum-Execution-Time-Prediction
git clone https://github.com/manosgior/Qonductor-SC25
export B26_ARTIFACTS=/path/to/benchmark26-study-files/artifacts
export B26_MALI_SOURCE=/path/to/Quantum-Execution-Time-Prediction
export B26_QONDUCTOR_SOURCE=/path/to/Qonductor-SC25
```

The scripts read both repositories at the revisions used in the study and stop if a file differs.

## 3. Regression and training median

```bash
python3 experiments/train_regression.py --output work/regression
```

This takes a few hours on a CPU; `--evals E1` runs one split. The model families chosen in the study are in `results/predictions/regression_families.csv`. For the held-out families, the repository gives the regression predictions but no command.

## 4. Neural models

```bash
python3 experiments/tune_neural.py rounds     # inner training of all candidates; --shard i/n splits it
python3 experiments/tune_neural.py select     # choose configuration and epochs, no GPU
python3 experiments/tune_neural.py refit      # ten networks per outer fold
python3 experiments/tune_neural.py family     # ten networks per held-out family case
python3 experiments/tune_neural.py collect    # predictions.csv and family_predictions.csv in work/tuned_neural/
```

The first command takes most of the time. The configurations chosen in the study are in `results/predictions/selected_configurations.csv`. The extended Graph+MLP search adds `--extended-graph --evals E1,E2 --treatments G0,G1 --seeds 42,1234,31415` and a separate `--output`.

## 5. Experiments with the default configuration

```bash
python3 experiments/train_default_neural.py --output work/default          # graph edges
python3 experiments/prepare_compiled_inputs.py --output work/compiled_inputs
python3 experiments/train_compiled_neural.py --inputs work/compiled_inputs --output work/compiled
```

`--cell E1:0:M1:42` trains a single network. For the backend indicator and for pretraining, the repository gives the predictions but no command.

## 6. Analytical estimates

```bash
python3 experiments/estimate_analytical.py --output work/analytical.csv --runs runs.csv
```

## 7. Compare with the paper

Score your own predictions, then print the tables from the saved ones:

```bash
python3 experiments/score_predictions.py --runs runs.csv --score work/regression/predictions.csv work/analytical.csv
python3 experiments/score_predictions.py --runs runs.csv --tables
```

On the GPU of the study, retrained MLP networks give the saved predictions exactly. Graph+MLP networks vary between runs, because their GPU operations are not deterministic: two runs of one network differed by up to 0.09 s in single predictions. Other hardware or package versions add further differences.
