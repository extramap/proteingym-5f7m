from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tqdm import tqdm
from xgboost import XGBRegressor


# =========================
# 1. 路径和参数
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

RANDOM_SEED = 42
N_FOLDS = 5

MODEL_PARAMS = {
    "n_estimators": 500,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}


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


def calculate_spearman(y_true, y_pred):
    """计算 Spearman 相关系数，处理无效值和常数序列。"""
    valid = np.isfinite(y_true) & np.isfinite(y_pred)

    if valid.sum() < 3:
        return np.nan

    if np.unique(y_true[valid]).size < 2:
        return np.nan

    if np.unique(y_pred[valid]).size < 2:
        return np.nan

    return float(spearmanr(y_true[valid], y_pred[valid]).statistic)


def main(split_column="fold_contiguous_5"):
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

        if not raw_path.exists():
            print(f"[SKIP] Missing dataset: {raw_path}")
            continue

        if not embedding_path.exists():
            print(f"[SKIP] Missing embeddings: {embedding_path}")
            continue

        df = pd.read_csv(raw_path)

        required = ["DMS_score", split_column]
        missing = [col for col in required if col not in df.columns]

        if missing:
            print(f"[SKIP] Missing columns: {missing}")
            continue

        # 加载 ESM-2 embedding
        with np.load(embedding_path, allow_pickle=False) as data:
            X = data["embeddings"].astype(np.float32)

            # 防止特征与原始数据顺序不一致
            saved_sequences = data["sequences"].astype(str)

        current_sequences = (
            df["mutated_sequence"].astype(str).str.upper().to_numpy()
        )

        if len(X) != len(df):
            raise ValueError(
                f"{filename}: embedding rows {len(X)} "
                f"!= data rows {len(df)}"
            )

        if not np.array_equal(saved_sequences, current_sequences):
            raise ValueError(
                f"{filename}: sequence order mismatch. "
                "Please regenerate embeddings."
            )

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

        if len(unique_folds) != N_FOLDS:
            raise ValueError(
                f"{filename}: expected {N_FOLDS} folds, "
                f"found {unique_folds}"
            )

        print(f"Samples: {len(y)}")
        print(f"Embedding dimension: {X.shape[1]}")
        print(f"Folds: {unique_folds}")

        for fold in tqdm(unique_folds, desc="Cross-validation"):
            test_mask = folds == fold
            train_mask = ~test_mask

            X_train, X_test = X[train_mask], X[test_mask]
            y_train, y_test = y[train_mask], y[test_mask]

            model = XGBRegressor(**MODEL_PARAMS)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            metrics = calculate_metrics(y_test, y_pred)

            fold_records.append({
                "dataset": filename,
                                    "split": split_column.replace("fold_", "").replace("_5", ""),
"model": "ESM2_Embedding_XGBoost",
                "fold": int(fold),
                "n_train": int(train_mask.sum()),
                "n_test": int(test_mask.sum()),
                **metrics,
            })

            for local_idx, pred, actual in zip(
                np.flatnonzero(test_mask), y_pred, y_test
            ):
                row = valid_df.iloc[local_idx]

                prediction_records.append({
                    "dataset": filename,
                                        "split": split_column.replace("fold_", "").replace("_5", ""),
"mutant": row["mutant"] if "mutant" in row else "",
                    "DMS_score": float(actual),
                    "predicted_DMS_score": float(pred),
                    "fold": int(fold),
                })

            print(
                f"  Fold {fold}: "
                f"train={train_mask.sum()}, "
                f"test={test_mask.sum()}, "
                f"Spearman={metrics['spearman_rho']:.4f}, "
                f"Pearson={metrics['pearson_r']:.4f}, "
                f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}"
            )

    # 保存逐折结果
    fold_path = RESULT_DIR / "esm2_embedding_xgboost_fold_results.csv"
    pd.DataFrame(fold_records).to_csv(
        fold_path, index=False, encoding="utf-8-sig"
    )

    # 保存每条测试样本的预测结果
    prediction_path = (
        RESULT_DIR / "esm2_embedding_xgboost_predictions.csv"
    )
    pd.DataFrame(prediction_records).to_csv(
        prediction_path, index=False, encoding="utf-8-sig"
    )

    # 汇总五折平均值与标准差
    if fold_records:
        fold_df = pd.DataFrame(fold_records)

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

        summary_path = (
            RESULT_DIR / "esm2_embedding_xgboost_summary.csv"
        )
        summary_df.to_csv(
            summary_path, index=False, encoding="utf-8-sig"
        )

        print("\nSummary:")
        print(summary_df.to_string(index=False))
        print(f"\nSaved: {fold_path}")
        print(f"Saved: {prediction_path}")
        print(f"Saved: {summary_path}")
    else:
        print("No results generated. Please check the input files.")


if __name__ == "__main__":
    main()
