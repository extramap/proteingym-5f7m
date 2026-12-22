from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


# =========================
# 1. 项目路径与实验设置
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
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

# 氨基酸理化性质采用简化、固定的描述符。
# 这些数值用于构造基线特征，并非对蛋白质结构的完整描述。
AA_PROPERTIES = {
    "A": [1.8,  88.6,  0, 0, 0, 0.36],
    "R": [-4.5, 173.4, 1, 1, 0, 0.53],
    "N": [-3.5, 114.1, 0, 1, 0, 0.46],
    "D": [-3.5, 111.1, -1, 1, 0, 0.51],
    "C": [2.5,  108.5, 0, 1, 0, 0.35],
    "Q": [-3.5, 143.8, 0, 1, 0, 0.49],
    "E": [-3.5, 138.4, -1, 1, 0, 0.50],
    "G": [-0.4,  60.1, 0, 0, 0, 0.54],
    "H": [-3.2, 153.2, 0.1, 1, 1, 0.32],
    "I": [4.5,  166.7, 0, 0, 0, 0.46],
    "L": [3.8,  166.7, 0, 0, 0, 0.37],
    "K": [-3.9, 168.6, 1, 1, 0, 0.47],
    "M": [1.9,  162.9, 0, 0, 0, 0.30],
    "F": [2.8,  189.9, 0, 0, 1, 0.31],
    "P": [-1.6, 112.7, 0, 0, 0, 0.51],
    "S": [-0.8,  89.0, 0, 1, 0, 0.51],
    "T": [-0.7, 116.1, 0, 1, 0, 0.44],
    "W": [-0.9, 227.8, 0, 1, 1, 0.31],
    "Y": [-1.3, 193.6, 0, 1, 1, 0.42],
    "V": [4.2,  140.0, 0, 0, 0, 0.39],
}

PROPERTY_NAMES = [
    "hydrophobicity",
    "volume",
    "charge",
    "polarity",
    "aromaticity",
    "flexibility",
]


# =========================
# 2. 读取和解析突变数据
# =========================
def load_dataset(filename, split_column="fold_contiguous_5"):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件：{path}")

    df = pd.read_csv(path)

    required = {
        "mutant", "DMS_score", split_column
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{filename} 缺少列：{sorted(missing)}"
        )

    # 解析例如 A673C：野生型 A，位置 673，突变型 C
    parsed = df["mutant"].astype(str).str.extract(
        r"^([A-Z])(\d+)([A-Z])$"
    )
    parsed.columns = ["wt_aa", "position", "mut_aa"]

    data = pd.concat(
        [df[["mutant", "DMS_score", split_column]], parsed],
        axis=1,
    )

    data["position"] = pd.to_numeric(
        data["position"], errors="coerce"
    )
    data["DMS_score"] = pd.to_numeric(
        data["DMS_score"], errors="coerce"
    )
    data[split_column] = pd.to_numeric(
        data[split_column], errors="coerce"
    )

    data = data.dropna().copy()
    data["position"] = data["position"].astype(int)
    data[split_column] = data[split_column].astype(int)

    # 只保留标准 20 种氨基酸之间的单点突变
    valid_aa = set(AA_PROPERTIES)
    data = data[
        data["wt_aa"].isin(valid_aa)
        & data["mut_aa"].isin(valid_aa)
        & (data["wt_aa"] != data["mut_aa"])
    ].copy()

    if data.empty:
        raise ValueError(f"{filename} 解析后没有有效数据")

    return data.reset_index(drop=True)


# =========================
# 3. 构建两类特征
# =========================
def add_property_features(data):
    result = data.copy()

    for prefix, column in [
        ("wt", "wt_aa"),
        ("mut", "mut_aa"),
    ]:
        for i, prop in enumerate(PROPERTY_NAMES):
            result[f"{prefix}_{prop}"] = result[column].map(
                lambda aa: AA_PROPERTIES[aa][i]
            )

    for prop in PROPERTY_NAMES:
        result[f"delta_{prop}"] = (
            result[f"mut_{prop}"] - result[f"wt_{prop}"]
        )

    return result


def make_features(data, feature_type):
    if feature_type == "onehot":
        X = data[["wt_aa", "mut_aa", "position"]].copy()

        transformer = ColumnTransformer(
            transformers=[
                (
                    "aa",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["wt_aa", "mut_aa"],
                ),
                ("position", "passthrough", ["position"]),
            ]
        )
        return X, transformer

    if feature_type == "properties":
        enriched = add_property_features(data)
        columns = (
            ["position"]
            + [f"wt_{p}" for p in PROPERTY_NAMES]
            + [f"mut_{p}" for p in PROPERTY_NAMES]
            + [f"delta_{p}" for p in PROPERTY_NAMES]
        )
        return enriched[columns], "passthrough"

    raise ValueError(f"未知特征类型：{feature_type}")


# =========================
# 4. 定义四组实验
# =========================
EXPERIMENTS = [
    {
        "experiment": "E1_RF_onehot",
        "model": "RandomForest",
        "feature_type": "onehot",
    },
    {
        "experiment": "E2_RF_properties",
        "model": "RandomForest",
        "feature_type": "properties",
    },
    {
        "experiment": "E3_XGB_onehot",
        "model": "XGBoost",
        "feature_type": "onehot",
    },
    {
        "experiment": "E4_XGB_properties",
        "model": "XGBoost",
        "feature_type": "properties",
    },
]


def make_model(model_name):
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )

    if model_name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.9,
            reg_lambda=1,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0,
        )

    raise ValueError(f"未知模型：{model_name}")


# =========================
# 5. 执行五折实验
# =========================
def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[valid], y_pred[valid]
    result = {"spearman_rho": np.nan, "pearson_r": np.nan,
              "rmse": np.nan, "mae": np.nan}
    if len(y_true) >= 3 and np.unique(y_true).size > 1 and np.unique(y_pred).size > 1:
        from scipy.stats import pearsonr
        result["spearman_rho"] = float(spearmanr(y_true, y_pred).statistic)
        result["pearson_r"] = float(pearsonr(y_true, y_pred).statistic)
    if len(y_true) > 0:
        result["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        result["mae"] = float(mean_absolute_error(y_true, y_pred))
    return result


def run_experiments(split_column="fold_contiguous_5"):
    fold_rows = []
    prediction_rows = []

    for filename in DATASETS:
        data = load_dataset(filename, split_column)
        print(f"\n{'=' * 72}")
        print(f"数据集：{filename}，有效样本数：{len(data)}")

        folds = sorted(data[split_column].unique())
        print(f"检测到的官方 fold：{folds}")

        if len(folds) != N_FOLDS:
            raise ValueError(
                f"{filename} 检测到 {len(folds)} 个 fold，"
                f"预期为 {N_FOLDS} 个。"
            )

        for exp in EXPERIMENTS:
            X, transformer = make_features(
                data, exp["feature_type"]
            )
            y = data["DMS_score"]

            for fold in folds:
                train_mask = data[split_column] != fold
                test_mask = data[split_column] == fold

                X_train, X_test = (
                    X.loc[train_mask],
                    X.loc[test_mask],
                )
                y_train = y.loc[train_mask]
                y_test = y.loc[test_mask]

                if transformer == "passthrough":
                    model = make_model(exp["model"])
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)
                else:
                    model = Pipeline([
                        ("preprocess", transformer),
                        ("model", make_model(exp["model"])),
                    ])
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)

                metrics = calculate_metrics(y_test, predictions)
                fold_rows.append({
                    "dataset": filename,
                    "split": split_column.replace("fold_", "").replace("_5", ""),
                    "experiment": exp["experiment"],
                    "model": exp["model"],
                    "feature_type": exp["feature_type"],
                    "fold": int(fold),
                    "n_train": int(train_mask.sum()),
                    "n_test": int(test_mask.sum()),
                    **metrics,
                })
                for mutant, actual, predicted in zip(
                    data.loc[test_mask, "mutant"] if "mutant" in data.columns else [""] * len(predictions),
                    y_test.to_numpy(), predictions,
                ):
                    prediction_rows.append({
                        "dataset": filename,
                        "method": exp["experiment"],
                        "mutant": mutant,
                        "DMS_score": float(actual),
                        "predicted_DMS_score": float(predicted),
                        "fold": int(fold),
                    })

                print(
                    f"{exp['experiment']:20s} "
                    f"fold={fold} Spearman={metrics['spearman_rho']:.4f} "
                    f"Pearson={metrics['pearson_r']:.4f} "
                    f"RMSE={metrics['rmse']:.4f} MAE={metrics['mae']:.4f}"
                )

    fold_df = pd.DataFrame(fold_rows)
    fold_path = RESULT_DIR / "ablation_fold_results.csv"
    fold_df.to_csv(fold_path, index=False, encoding="utf-8-sig")
    prediction_path = RESULT_DIR / "ablation_predictions.csv"
    pd.DataFrame(prediction_rows).to_csv(prediction_path, index=False, encoding="utf-8-sig")

    summary = (
        fold_df.groupby(
            ["dataset", "experiment", "model", "feature_type"],
            as_index=False,
        )
        .agg(
            n_folds=("spearman_rho", "count"),
            spearman_mean=("spearman_rho", "mean"),
            spearman_std=("spearman_rho", "std"),
            pearson_mean=("pearson_r", "mean"),
            pearson_std=("pearson_r", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
        )
    )

    summary_path = RESULT_DIR / "ablation_summary.csv"
    summary.to_csv(summary_path, index=False)

    # 对每个数据集计算四组实验的平均分差异
    wide = summary.pivot(
        index="dataset",
        columns="experiment",
        values="spearman_mean",
    ).reset_index()

    wide["RF_property_minus_onehot"] = (
        wide["E2_RF_properties"] - wide["E1_RF_onehot"]
    )
    wide["XGB_property_minus_onehot"] = (
        wide["E4_XGB_properties"] - wide["E3_XGB_onehot"]
    )
    wide["XGB_onehot_minus_RF_onehot"] = (
        wide["E3_XGB_onehot"] - wide["E1_RF_onehot"]
    )
    wide["XGB_properties_minus_RF_properties"] = (
        wide["E4_XGB_properties"] - wide["E2_RF_properties"]
    )

    comparison_path = (
        RESULT_DIR / "ablation_comparison.csv"
    )
    wide.to_csv(comparison_path, index=False)

    print(f"\n{'=' * 72}")
    print("实验汇总：")
    print(summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    ))
    print("\n消融比较：")
    print(wide.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    ))

    print("\n结果文件已保存：")
    print(f"逐折结果：{fold_path}")
    print(f"测试集预测：{prediction_path}")
    print(f"汇总结果：{summary_path}")
    print(f"对照结果：{comparison_path}")


if __name__ == "__main__":
    run_experiments()
