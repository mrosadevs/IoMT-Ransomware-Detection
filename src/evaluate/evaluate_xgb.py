import os
import numpy as np
import torch

from src.config import Config
from src.utils import set_seed, get_device
from src.datasets.sequence_dataset import ArraySequenceDataset
from src.models.autoencoder import Autoencoder
from src.models.xgb_classifier import XGBClassifierModel
from src.evaluate.metrics import (
    compute_metrics,
    print_metrics,
    compute_metrics_multiclass,
    print_metrics_multiclass,
    SIM_CLASS_NAMES,
)


def extract_latent_and_error(model, X, device, batch_size=256):
    model.eval()
    combined_features = []

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.tensor(X[i:i + batch_size], dtype=torch.float32).to(device)
            z, x_hat = model(batch)
            recon_error = torch.mean((batch - x_hat) ** 2, dim=1, keepdim=True)
            combined_features.append(torch.cat([z, recon_error], dim=1).cpu().numpy())

    return np.vstack(combined_features)


def main(dataset_name: str = "sim"):
    cfg = Config()
    set_seed(cfg.random_seed)
    device = get_device()
    print("Using device:", device)
    print(f"Evaluating XGBoost on dataset: {dataset_name}")

    is_sim = dataset_name.lower() == "sim"

    if is_sim:
        split_dir = cfg.sim_splits_path
        ae_path   = cfg.sim_autoencoder_model_path
        xgb_path  = cfg.sim_xgb_model_path
        label_mode = "max"
        num_classes = cfg.sim_num_classes
    else:
        split_dir = cfg.ton_splits_path
        ae_path   = cfg.ton_autoencoder_model_path
        xgb_path  = cfg.ton_xgb_model_path
        label_mode = "last"
        num_classes = 1

    X_test         = np.load(os.path.join(split_dir, "X_test.npy"))
    y_test         = np.load(os.path.join(split_dir, "y_test.npy"))
    group_ids_test = np.load(os.path.join(split_dir, "group_ids_test.npy"), allow_pickle=True)

    ae = Autoencoder(
        input_dim=X_test.shape[1],
        hidden_dim1=cfg.ae_hidden_dim1,
        hidden_dim2=cfg.ae_hidden_dim2,
        latent_dim=cfg.latent_dim,
    ).to(device)
    ae.load_state_dict(torch.load(ae_path, map_location=device))
    ae.eval()

    Z_test = extract_latent_and_error(ae, X_test, device)

    test_dataset = ArraySequenceDataset(
        features=Z_test,
        labels=y_test,
        group_ids=group_ids_test,
        seq_len=cfg.seq_len,
        label_mode=label_mode,
    )
    print("Number of test sequences:", len(test_dataset))

    X_te = test_dataset.samples.numpy()
    y_te = test_dataset.labels.numpy().astype(int)

    xgb_model = XGBClassifierModel.load(xgb_path)
    y_pred = xgb_model.predict(X_te)

    if is_sim:
        metrics = compute_metrics_multiclass(y_te, y_pred, num_classes=num_classes)
        print_metrics_multiclass(
            metrics,
            dataset_label="Simulated ICU Test - XGBoost",
            class_names=SIM_CLASS_NAMES,
        )
    else:
        y_prob = xgb_model.attack_scores(X_te)
        metrics = compute_metrics(y_te, y_pred, y_prob)
        print_metrics(metrics, dataset_label="TON-IoT Test - XGBoost")


if __name__ == "__main__":
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else "sim"
    main(dataset)
