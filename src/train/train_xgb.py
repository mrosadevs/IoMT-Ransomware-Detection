import os
import numpy as np
import torch

from src.config import Config
from src.utils import set_seed, get_device, ensure_dir
from src.datasets.sequence_dataset import ArraySequenceDataset
from src.models.autoencoder import Autoencoder
from src.models.xgb_classifier import XGBClassifierModel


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
    ensure_dir(cfg.model_dir)

    if dataset_name.lower() == "ton":
        split_dir = cfg.ton_splits_path
        ae_path = cfg.ton_autoencoder_model_path
        save_path = cfg.ton_xgb_model_path
    elif dataset_name.lower() == "sim":
        split_dir = cfg.sim_splits_path
        ae_path = cfg.sim_autoencoder_model_path
        save_path = cfg.sim_xgb_model_path
    else:
        raise ValueError("dataset_name must be 'ton' or 'sim'")

    X_train = np.load(os.path.join(split_dir, "X_train.npy"))
    X_test  = np.load(os.path.join(split_dir, "X_test.npy"))
    y_train = np.load(os.path.join(split_dir, "y_train.npy"))
    y_test  = np.load(os.path.join(split_dir, "y_test.npy"))
    group_ids_train = np.load(os.path.join(split_dir, "group_ids_train.npy"), allow_pickle=True)
    group_ids_test  = np.load(os.path.join(split_dir, "group_ids_test.npy"),  allow_pickle=True)

    device = get_device()
    print("Using device:", device)
    print("Training XGBoost on dataset:", dataset_name)

    ae = Autoencoder(
        input_dim=X_train.shape[1],
        hidden_dim1=cfg.ae_hidden_dim1,
        hidden_dim2=cfg.ae_hidden_dim2,
        latent_dim=cfg.latent_dim,
    ).to(device)
    ae.load_state_dict(torch.load(ae_path, map_location=device))
    ae.eval()

    Z_train = extract_latent_and_error(ae, X_train, device)
    Z_test  = extract_latent_and_error(ae, X_test,  device)

    print("Encoded training shape:", Z_train.shape)
    print("Encoded testing shape :", Z_test.shape)

    is_sim = dataset_name.lower() == "sim"
    label_mode = "max" if is_sim else "last"
    num_classes = cfg.sim_num_classes if is_sim else 1

    train_dataset = ArraySequenceDataset(
        features=Z_train, labels=y_train,
        group_ids=group_ids_train, seq_len=cfg.seq_len, label_mode=label_mode,
    )
    test_dataset = ArraySequenceDataset(
        features=Z_test, labels=y_test,
        group_ids=group_ids_test, seq_len=cfg.seq_len, label_mode=label_mode,
    )

    print("Number of training sequences:", len(train_dataset))
    print("Number of testing sequences :", len(test_dataset))

    X_tr = train_dataset.samples.numpy()
    y_tr = train_dataset.labels.numpy().astype(int)
    X_te = test_dataset.samples.numpy()
    y_te = test_dataset.labels.numpy().astype(int)

    xgb_model = XGBClassifierModel(
        input_dim=cfg.latent_dim + 1,
        seq_len=cfg.seq_len,
        num_classes=num_classes,
        n_estimators=cfg.xgb_n_estimators,
        max_depth=cfg.xgb_max_depth,
        learning_rate=cfg.xgb_learning_rate,
        subsample=cfg.xgb_subsample,
        colsample_bytree=cfg.xgb_colsample_bytree,
        random_state=cfg.random_seed,
    )

    print(f"Fitting XGBoost (n_estimators={cfg.xgb_n_estimators}, "
          f"max_depth={cfg.xgb_max_depth}, lr={cfg.xgb_learning_rate})...")
    xgb_model.fit(X_tr, y_tr)

    train_acc = (xgb_model.predict(X_tr) == y_tr).mean()
    test_acc  = (xgb_model.predict(X_te) == y_te).mean()
    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test  accuracy: {test_acc:.4f}")

    xgb_model.save(save_path)
    print(f"XGBoost classifier saved to: {save_path}")


if __name__ == "__main__":
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else "sim"
    main(dataset)
