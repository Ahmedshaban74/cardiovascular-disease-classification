# Cardiovascular Disease Classification

Deep Learning course project re-implementing a published ANN (MLP) model with Weighted Binary Cross-Entropy loss and applying it to the Cardiovascular Disease tabular dataset, compared against a simpler Baseline MLP and Normal Binary Cross-Entropy.

## Dataset

- **Source:** Cardiovascular Disease dataset (`data/raw/cardio_train.csv`, 70,000 raw records) — *https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset*.
- **Target:** `cardio` (binary: `0` = no cardiovascular disease, `1` = cardiovascular disease).
- **Features (11):** `age`, `gender`, `height`, `weight`, `ap_hi`, `ap_lo`, `cholesterol`, `gluc`, `smoke`, `alco`, `active`.
- **Data Splits (after cleaning/preprocessing):**
  - Train: `54,886` rows (`data/processed/train.csv`)
  - Validation: `6,861` rows (`data/processed/val.csv`)
  - Test: `6,861` rows (`data/processed/test.csv`)

## Setup

1. Create and activate a Python virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Training & Evaluation Notebooks
Run the notebooks in order from the `notebooks/` directory:
1. `notebooks/EDA.ipynb` — Inspects `data/raw/cardio_train.csv` and creates train/val/test splits.
2. `notebooks/Preprocessing.ipynb` — Converts `age` from days to years (`age / 360`), maps `gender` (`{1: 0, 2: 1}`), fits `StandardScaler` on numerical features, and saves processed CSVs plus `app/artifacts/`.
3. `notebooks/Baseline_MLP.ipynb` — Trains the baseline MLP model.
4. `notebooks/Paper_model.ipynb` — Trains the paper MLP architecture with Weighted BCE (`SEED = 42`, `LR = 1e-4`, `BATCH_SIZE = 32`).
5. `notebooks/Loss_comparison.ipynb` — Compares Weighted BCE vs. Normal BCE on validation metrics.
6. `notebooks/Evaluation.ipynb` — Evaluates the saved models once on the held-out test set.

### 2. Streamlit Demo App
From the repository root, launch the GUI:

```bash
streamlit run app/app.py
```
