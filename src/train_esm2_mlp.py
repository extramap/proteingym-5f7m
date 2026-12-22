
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


# =========================
# 1. 路径与参数
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
EMBEDDING_DIR = PROJECT_ROOT / "results" / "embeddings"
RESULT_DIR = PROJECT_ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "A4_HUMAN_Seuma_2022.csv",
    "ACE2_HUMAN_Chan_2020.csv",
    "ADRB2_HUMAN_Jones_2020.csv",
    "AMFR_HUMAN_Tsuboyama_2023_4G3O.csv",
    "CAR11_HUMAN_Meitlis_2020_gof.csv",
]

SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def calculate_metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    result = {"spearman_rho": np.nan, "pearson_r": np.nan,
              "rmse": np.nan, "mae": np.nan}
    if len(y) >= 3 and np.unique(y).size > 1 and np.unique(p).size > 1:
        result["spearman_rho"] = float(spearmanr(y, p).statistic)
        result["pearson_r"] = float(pearsonr(y, p).statistic)
    if len(y) > 0:
        result["rmse"] = float(np.sqrt(mean_squared_error(y, p)))
        result["mae"] = float(mean_absolute_error(y, p))
    return result


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def spearman_rho(y_true, y_pred):
    valid = np.isfinite(y_true) & np.isfinite(y_pred)

    if valid.sum() < 3:
        return np.nan

    if np.unique(y_true[valid]).size < 2:
        return np.nan

    if np.unique(y_pred[valid]).size < 2:
        return np.nan

    return float(
        spearmanr(y_true[valid], y_pred[valid]).statistic
    )


class MLPRegressor(nn.Module):
    def __init__(self, input_dim, dropout=0.3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


def predict(model, X):
    model.eval()
    outputs = []

    with torch.inference_mode():
        for start in range(0, len(X), BATCH_SIZE):
            batch = torch.as_tensor(
                X[start:start + BATCH_SIZE],
                dtype=torch.float32,
                device=DEVICE,
            )
            outputs.append(model(batch).cpu().numpy())

    return np.concatenate(outputs)


def train_one_fold(X_train, y_train, X_test, seed):
    set_seed(seed)

    # 验证集只从当前外层训练折中划分
    indices = np.arange(len(y_train))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.15,
        random_state=seed,
    )

    X_fit = X_train[train_idx]
    y_fit = y_train[train_idx]

    X_val = X_train[val_idx]
    y_val = y_train[val_idx]

    # 标准化参数只由内部训练集拟合
    scaler = StandardScaler()
    X_fit = scaler.fit_transform(X_fit).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    train_dataset = TensorDataset(
        torch.from_numpy(X_fit),
        torch.from_numpy(y_fit.astype(np.float32)),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    model = MLPRegressor(
        input_dim=X_fit.shape[1],
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    loss_fn = nn.MSELoss()

    X_val_tensor = torch.from_numpy(X_val).to(DEVICE)
    y_val_tensor = torch.from_numpy(
        y_val.astype(np.float32)
    ).to(DEVICE)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            pred = model(xb)
            loss = loss_fn(pred, yb)

            loss.backward()
            optimizer.step()

        model.eval()

        with torch.inference_mode():
            val_pred = model(X_val_tensor)
            val_loss = loss_fn(
                val_pred, y_val_tensor
            ).item()

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1

        if wait >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("MLP training did not produce a checkpoint.")

    model.load_state_dict(best_state)

    y_pred = predict(model, X_test_scaled)

    return y_pred, best_epoch, best_val_loss


def main(split_column="fold_contiguous_5"):
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    fold_records = []
    prediction_records = []

    for filename in DATASETS:
        print(f"\n{'=' * 60}")
        print(f"Dataset: {filename}")

        raw_path = DATA_DIR / filename
        embedding_path = (
            EMBEDDING_DIR /
            f"{Path(filename).stem}_esm2_embeddings.npz"
        )

        if not raw_path.exists() or not embedding_path.exists():
            print("[SKIP] Missing input file.")
            continue

        df = pd.read_csv(raw_path)

        with np.load(embedding_path, allow_pickle=False) as data:
            X = data["embeddings"].astype(np.float32)
            saved_sequences = data["sequences"].astype(str)

        current_sequences = (
            df["mutated_sequence"]
            .astype(str)
            .str.upper()
            .to_numpy()
        )

        if len(X) != len(df):
            raise ValueError(f"{filename}: row count mismatch.")

        if not np.array_equal(saved_sequences, current_sequences):
            raise ValueError(f"{filename}: sequence order mismatch.")

        y = pd.to_numeric(
            df["DMS_score"], errors="coerce"
        ).to_numpy(dtype=np.float64)

        folds = pd.to_numeric(
            df[split_column], errors="coerce"
        ).to_numpy()

        valid = (
            np.isfinite(y)
            & pd.notna(folds)
            & np.isfinite(X).all(axis=1)
        )

        X = X[valid]
        y = y[valid]
        folds = folds[valid]
        valid_df = df.loc[valid].reset_index(drop=True)

        unique_folds = sorted(np.unique(folds).tolist())

        if len(unique_folds) != 5:
            raise ValueError(
                f"{filename}: expected 5 folds, "
                f"found {unique_folds}"
            )

        print(f"Samples: {len(y)}")
        print(f"Embedding dimension: {X.shape[1]}")

        for fold in tqdm(unique_folds, desc="MLP folds"):
            test_mask = folds == fold
            train_mask = ~test_mask

            X_train = X[train_mask]
            y_train = y[train_mask]
            X_test = X[test_mask]
            y_test = y[test_mask]

            y_pred, best_epoch, best_val_loss = train_one_fold(
                X_train,
                y_train,
                X_test,
                seed=SEED + int(fold),
            )

            metrics = calculate_metrics(y_test, y_pred)

            fold_records.append({
                "dataset": filename,
                                    "split": split_column.replace("fold_", "").replace("_5", ""),
"model": "ESM2_Embedding_MLP",
                "fold": int(fold),
                "n_train": int(train_mask.sum()),
                "n_test": int(test_mask.sum()),
                "best_epoch": int(best_epoch),
                "best_val_loss": float(best_val_loss),
                **metrics,
            })

            for local_idx, pred_value, actual in zip(
                np.flatnonzero(test_mask),
                y_pred,
                y_test,
            ):
                row = valid_df.iloc[local_idx]

                prediction_records.append({
                    "dataset": filename,
                                        "split": split_column.replace("fold_", "").replace("_5", ""),
"mutant": (
                        row["mutant"]
                        if "mutant" in row.index
                        else ""
                    ),
                    "DMS_score": float(actual),
                    "predicted_DMS_score": float(pred_value),
                    "fold": int(fold),
                })

            print(
                f"  Fold {fold}: "
                f"Spearman={metrics['spearman_rho']:.4f}, "
                f"Pearson={metrics['pearson_r']:.4f}, "
                f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, "
                f"best_epoch={best_epoch}"
            )

    if not fold_records:
        raise RuntimeError("No results generated.")

    fold_df = pd.DataFrame(fold_records)
    prediction_df = pd.DataFrame(prediction_records)

    fold_path = (
        RESULT_DIR / "esm2_embedding_mlp_fold_results.csv"
    )
    prediction_path = (
        RESULT_DIR / "esm2_embedding_mlp_predictions.csv"
    )
    summary_path = (
        RESULT_DIR / "esm2_embedding_mlp_summary.csv"
    )

    fold_df.to_csv(
        fold_path, index=False, encoding="utf-8-sig"
    )
    prediction_df.to_csv(
        prediction_path, index=False, encoding="utf-8-sig"
    )

    summary_df = fold_df.groupby("dataset").agg(
        n_folds=("spearman_rho", "count"),
        mean_spearman=("spearman_rho", "mean"),
        std_spearman=("spearman_rho", "std"),
        mean_pearson=("pearson_r", "mean"),
        std_pearson=("pearson_r", "std"),
        mean_rmse=("rmse", "mean"),
        std_rmse=("rmse", "std"),
        mean_mae=("mae", "mean"),
        std_mae=("mae", "std"),
    ).reset_index()

    summary_df.to_csv(
        summary_path, index=False, encoding="utf-8-sig"
    )

    print("\nSummary:")
    print(summary_df.to_string(index=False))

    print(f"\nSaved: {fold_path}")
    print(f"Saved: {prediction_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
