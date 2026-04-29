# IoMT Ransomware Detection

Early detection of ransomware attacks on Internet of Medical Things (IoMT) devices using a multi-model machine learning pipeline. The framework combines an **Autoencoder** for feature compression and anomaly scoring with a suite of classifiers that detect attack patterns in network traffic from simulated ICU devices.

> Course project for **CEN 3078 Computer Security**, Spring 2026.

---

## Models

The repository currently ships five models. The first three were the original deep learning pipeline. The last two are tree based ensemble baselines that I added to extend the framework.

| Model | Type | Source |
|---|---|---|
| Autoencoder | Feature compressor + anomaly score | Original |
| LSTM | Recurrent sequence classifier | Original |
| Mamba | Selective state space classifier | Original |
| **Random Forest** | Tree ensemble (200 trees, bagging) | **Added by Manuel Rosales** |
| **XGBoost** | Gradient boosted trees (300 trees, boosting) | **Added by Manuel Rosales** |

### Branches

Each new model lives on its own feature branch so the original pipeline is never disturbed.

- `master`, original pipeline (Autoencoder, LSTM, Mamba)
- `feature/rf-classifier`, adds the Random Forest model
- `feature/xgb-classifier`, adds the XGBoost model

---

## Datasets

### Simulated ICU (included)
Located at `data/raw/sim_raw/icu_simulation.csv`. If it is missing, regenerate it:
```bash
python -m src.simulation.simulate_icu
```
80 devices (ventilators, infusion pumps, patient monitors, IoMT gateways), 500 timesteps each. Attack onset at t=200. Five classes: `normal`, `encryption_heavy`, `exfiltration_first`, `wiper`, `slow_burn`.

### TON-IoT (download separately)
Download the **Network dataset** from the [TON-IoT dataset page](https://research.unsw.edu.au/projects/toniot-datasets) and place it at:
```
data/raw/ton_raw/Network_dataset_Bro/
    normal_Bro/
    normal_attack_Bro/
```

---

## Installation

```bash
pip install torch numpy pandas scikit-learn scipy matplotlib joblib xgboost
```

---

## Project Structure

```
IoMT_ransom/
├── data/
│   ├── raw/
│   │   ├── sim_raw/          # Simulated ICU data (included)
│   │   └── ton_raw/          # TON-IoT data (download separately)
│   ├── processed/            # Scalers saved after preprocessing
│   └── splits/               # Train/test numpy arrays
├── models/                   # Saved model weights (.pt and .joblib files)
├── results/
│   ├── figures/              # Generated plots
│   └── losses/               # Training loss histories
└── src/
    ├── config.py             # All hyperparameters and paths
    ├── utils.py
    ├── simulation/
    │   └── simulate_icu.py   # Generate the ICU dataset
    ├── preprocess/
    │   ├── preprocess_sim.py
    │   └── preprocess_ton.py
    ├── datasets/
    │   └── sequence_dataset.py
    ├── models/
    │   ├── autoencoder.py
    │   ├── mamba_classifier.py
    │   ├── lstm_classifier.py
    │   ├── rf_classifier.py        # Added
    │   └── xgb_classifier.py       # Added
    ├── train/
    │   ├── train_autoencoder.py
    │   ├── train_mamba.py
    │   ├── train_lstm.py
    │   ├── train_rf.py             # Added
    │   └── train_xgb.py            # Added
    └── evaluate/
        ├── evaluate_ton.py
        ├── evaluate_sim.py
        ├── evaluate_rf.py          # Added
        ├── evaluate_xgb.py         # Added
        ├── ablation.py
        ├── early_detection.py
        ├── significance.py
        ├── visualize.py
        ├── plot_loss_curves.py
        └── sanity_check.py
```

---

## Running the Pipeline

All commands are run from the project root directory.

### Step 1, Preprocess

**Simulated ICU:**
```bash
python -m src.preprocess.preprocess_sim
```

**TON-IoT:**
```bash
python -m src.preprocess.preprocess_ton
```

### Step 2, Train Autoencoder

```bash
python -m src.train.train_autoencoder sim
python -m src.train.train_autoencoder ton
```

### Step 3, Train Classifiers

Original models:
```bash
python -m src.train.train_mamba sim
python -m src.train.train_lstm  sim
```

Added models (checkout the matching branch first):
```bash
git checkout feature/rf-classifier
python -m src.train.train_rf sim

git checkout feature/xgb-classifier
python -m src.train.train_xgb sim
```

### Step 4, Evaluate

**Standard metrics (accuracy, precision, recall, F1, AUC-ROC):**
```bash
python -m src.evaluate.evaluate_sim
python -m src.evaluate.evaluate_ton
```

**Random Forest, on `feature/rf-classifier`:**
```bash
python -m src.evaluate.evaluate_rf sim
```

**XGBoost, on `feature/xgb-classifier`:**
```bash
python -m src.evaluate.evaluate_xgb sim
```

**Ablation study (AE Only vs AE+LR vs AE+LSTM vs AE+Mamba):**
```bash
python -m src.evaluate.ablation
```

**Early detection analysis (detection lag after attack onset):**
```bash
python -m src.evaluate.early_detection
```

**Statistical significance testing (McNemar's test):**
```bash
python -m src.evaluate.significance
```

**Generate all figures:**
```bash
python -m src.evaluate.visualize
python -m src.evaluate.plot_loss_curves
```

---

## Results on Simulated ICU

Test split: 7,696 sequences across 5 classes (normal + 4 attack types).

| Model | Accuracy | Macro F1 | Best at |
|---|---|---|---|
| Mamba | 0.850 | 0.580 | Wiper attacks |
| LSTM  | 0.820 | 0.530 | Baseline coverage |
| **Random Forest** | **0.866** | **0.674** | Slow burn attacks |
| **XGBoost** | 0.850 | 0.630 | Normal traffic precision (0.99 F1) |

Only 192 of 2,400 attack samples slipped past the Random Forest as normal traffic, an 8% miss rate.

---

## Configuration

All hyperparameters and file paths are in `src/config.py`. Key settings:

| Parameter | Default | Description |
|---|---|---|
| `seq_len` | 20 | Sliding window length |
| `latent_dim` | 32 | Autoencoder bottleneck size |
| `d_model` | 64 | Mamba/LSTM hidden dimension |
| `num_layers` | 2 | Number of Mamba/LSTM layers |
| `clf_epochs` | 15 | Classifier training epochs |
| `ae_epochs` | 15 | Autoencoder training epochs |
| `threshold` | 0.5 | Classification decision threshold |
| `rf_n_estimators` | 200 | Number of Random Forest trees |
| `xgb_n_estimators` | 300 | Number of XGBoost trees |
| `xgb_max_depth` | 6 | Maximum depth per XGBoost tree |
| `xgb_learning_rate` | 0.1 | XGBoost shrinkage rate |
