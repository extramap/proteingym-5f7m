from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "results" / "embeddings"

SPLITS = {
    "random": "fold_random_5",
    "modulo": "fold_modulo_5",
    "contiguous": "fold_contiguous_5",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载脚本：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def discover_datasets(requested: list[str] | None) -> list[str]:
    names = requested if requested else sorted(p.name for p in DATA_DIR.glob("*.csv"))
    if not names:
        raise FileNotFoundError(f"{DATA_DIR} 中没有 CSV。请把 ProteinGym DMS 数据集放入 data/raw/。")

    problems, accepted = [], []
    required = {"mutant", "DMS_score", "mutated_sequence", *SPLITS.values()}
    for name in names:
        path = DATA_DIR / name
        if not path.is_file():
            problems.append(f"文件不存在：{name}")
            continue
        try:
            df = pd.read_csv(path, nrows=5)
        except Exception as exc:
            problems.append(f"无法读取 {name}: {exc}")
            continue
        missing = required - set(df.columns)
        if missing:
            problems.append(f"{name} 缺少列：{', '.join(sorted(missing))}")
            continue
        accepted.append(name)

    if problems:
        raise ValueError("数据集检查未通过：\n- " + "\n- ".join(problems))
    return accepted


def validate_full_dataset(filename: str) -> dict:
    df = pd.read_csv(DATA_DIR / filename)
    required = {"mutant", "DMS_score", "mutated_sequence", *SPLITS.values()}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{filename} 缺少必要列：{sorted(missing)}")

    df["DMS_score"] = pd.to_numeric(df["DMS_score"], errors="coerce")
    if df["DMS_score"].isna().any() or not np.isfinite(df["DMS_score"].to_numpy()).all():
        raise ValueError(f"{filename} 的 DMS_score 存在缺失或非有限值。")

    fold_summary = {}
    for split_name, fold_col in SPLITS.items():
        values = pd.to_numeric(df[fold_col], errors="coerce")
        if values.isna().any():
            raise ValueError(f"{filename} 的 {fold_col} 存在缺失或非数值。")
        numeric = values.to_numpy(dtype=float)
        if not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError(f"{filename} 的 {fold_col} 含非整数标签。")
        folds = sorted(values.astype(int).unique().tolist())
        if len(folds) != 5:
            raise ValueError(f"{filename} 的 {fold_col} 应有 5 个 fold，实际为 {folds}。")
        fold_summary[split_name] = folds

    if df["mutated_sequence"].isna().any():
        raise ValueError(f"{filename} 的 mutated_sequence 存在缺失值。")
    parsed = df["mutant"].astype(str).str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY][0-9]+[ACDEFGHIKLMNPQRSTVWY]")
    if not parsed.all():
        bad = df.loc[~parsed, "mutant"].astype(str).head(5).tolist()
        raise ValueError(f"{filename} 含非标准或非单点突变格式，示例：{bad}。")
    sequence_lengths = df["mutated_sequence"].astype(str).str.len().unique()
    if len(sequence_lengths) != 1:
        raise ValueError(f"{filename} 的 mutated_sequence 长度不一致：{sorted(sequence_lengths.tolist())}。")

    return {
        "dataset": filename,
        "n_mutations": len(df),
        "folds": fold_summary,
        "n_unique_sequences": int(df["mutated_sequence"].astype(str).str.upper().nunique()),
    }


def invalidate_stale_embedding(filename: str) -> None:
    path = CACHE_DIR / f"{Path(filename).stem}_esm2_embeddings.npz"
    if not path.exists():
        return
    current = pd.read_csv(DATA_DIR / filename)["mutated_sequence"].astype(str).str.upper().to_numpy()
    try:
        with np.load(path, allow_pickle=False) as saved:
            old = saved["sequences"].astype(str)
        if len(old) != len(current) or not np.array_equal(old, current):
            print(f"[缓存更新] {path.name} 与当前数据不一致，重新提取。")
            path.unlink()
    except Exception:
        print(f"[缓存损坏] 删除并重新提取：{path.name}")
        path.unlink(missing_ok=True)


def import_and_patch(module_name: str, filename: str, result_dir: Path, datasets: list[str]):
    module = load_module(module_name, SRC / filename)
    module.PROJECT_ROOT = ROOT
    module.DATA_DIR = DATA_DIR
    module.DATASETS = datasets
    module.RESULT_DIR = result_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(module, "EMBEDDING_DIR"):
        module.EMBEDDING_DIR = CACHE_DIR
    return module


def calculate_metrics(y_true, y_pred, include_error=True):
    from scipy.stats import pearsonr
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    y = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    valid = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[valid], pred[valid]
    result = {
        "n_samples": int(len(y)),
        "spearman_rho": np.nan,
        "pearson_r": np.nan,
        "rmse": np.nan,
        "mae": np.nan,
    }
    if len(y) >= 3 and np.unique(y).size > 1 and np.unique(pred).size > 1:
        result["spearman_rho"] = float(spearmanr(y, pred).statistic)
        result["pearson_r"] = float(pearsonr(y, pred).statistic)
    if include_error and len(y) > 0:
        result["rmse"] = float(np.sqrt(mean_squared_error(y, pred)))
        result["mae"] = float(mean_absolute_error(y, pred))
    return result


def _read_prediction_file(path: Path, method: str, dataset_col="dataset") -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"缺少逐突变预测文件：{path}")
    df = pd.read_csv(path)
    required = {dataset_col, "DMS_score", "predicted_DMS_score", "fold"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} 缺少列：{sorted(missing)}")
    if "method" not in df.columns:
        df["method"] = method
    return df


def aggregate_results(split_dir: Path, zero_path: Path, split_name: str, fold_column: str) -> None:
    """Combine fold metrics and held-out predictions for all seven methods."""
    metric_cols = ["spearman_rho", "pearson_r", "rmse", "mae"]
    fold_frames = []

    # Traditional ML: four models, with held-out predictions saved per fold.
    ab = pd.read_csv(split_dir / "ablation_fold_results.csv")
    ab = ab.rename(columns={"experiment": "method"})
    ab["source"] = "Traditional ML"
    for col in metric_cols:
        if col not in ab.columns:
            ab[col] = np.nan
    fold_frames.append(ab[["dataset", "method", "fold", "n_test", *metric_cols, "source"]])

    # ESM-2 supervised models.
    for filename, method in [
        ("esm2_embedding_xgboost_fold_results.csv", "ESM2_Embedding_XGBoost"),
        ("esm2_embedding_mlp_fold_results.csv", "ESM2_Embedding_MLP"),
    ]:
        df = pd.read_csv(split_dir / filename)
        df["method"] = method
        df["source"] = "ESM-2"
        for col in metric_cols:
            if col not in df.columns:
                df[col] = np.nan
        fold_frames.append(df[["dataset", "method", "fold", "n_test", *metric_cols, "source"]])

    # Zero-shot: one fixed set of predictions, evaluated on each split's fold subsets.
    zero = pd.read_csv(zero_path)
    if fold_column not in zero.columns:
        raise ValueError(f"Zero-shot 结果缺少 {fold_column}。")
    zero_rows = []
    for (dataset, fold), group in zero.groupby(["dataset", fold_column]):
        y = pd.to_numeric(group["DMS_score"], errors="coerce").to_numpy(float)
        pred = pd.to_numeric(group["esm2_masked_marginal"], errors="coerce").to_numpy(float)
        metrics = calculate_metrics(y, pred, include_error=False)
        zero_rows.append({
            "dataset": dataset,
            "method": "ESM2_ZeroShot",
            "fold": int(fold),
            "n_test": metrics["n_samples"],
            **{key: metrics[key] for key in metric_cols},
            "source": "ESM-2",
        })
    zero_fold = pd.DataFrame(zero_rows)
    zero_fold.to_csv(split_dir / "esm2_zero_shot_fold_results.csv", index=False, encoding="utf-8-sig")
    fold_frames.append(zero_fold)

    all_fold = pd.concat(fold_frames, ignore_index=True)
    all_fold["dataset"] = all_fold["dataset"].astype(str).str.removesuffix(".csv")
    all_fold["fold"] = pd.to_numeric(all_fold["fold"], errors="raise").astype(int)
    all_fold.insert(0, "split", split_name)
    all_fold = all_fold.sort_values(["dataset", "method", "fold"])
    all_fold.to_csv(split_dir / "all_models_fold_results.csv", index=False, encoding="utf-8-sig")

    summary_aggs = {
        "n_valid_folds": ("spearman_rho", "count"),
        "mean_spearman": ("spearman_rho", "mean"),
        "std_spearman": ("spearman_rho", "std"),
        "mean_pearson": ("pearson_r", "mean"),
        "std_pearson": ("pearson_r", "std"),
        "mean_rmse": ("rmse", "mean"),
        "std_rmse": ("rmse", "std"),
        "mean_mae": ("mae", "mean"),
        "std_mae": ("mae", "std"),
    }
    summary = (all_fold.groupby(["split", "dataset", "method", "source"])
               .agg(**summary_aggs).reset_index())
    summary.to_csv(split_dir / "all_models_summary.csv", index=False, encoding="utf-8-sig")

    cross = (summary.groupby(["split", "method", "source"])["mean_spearman"]
             .agg(mean_across_datasets="mean", std_across_datasets="std", n_datasets="count")
             .reset_index().sort_values("mean_across_datasets", ascending=False))
    cross.to_csv(split_dir / "all_models_cross_dataset_summary.csv", index=False, encoding="utf-8-sig")

    coverage = all_fold.groupby(["dataset", "method"])["fold"].nunique().reset_index(name="n_folds")
    coverage.to_csv(split_dir / "fold_coverage_check.csv", index=False, encoding="utf-8-sig")

    # Gather out-of-fold predictions. For supervised models, each mutation is
    # predicted only when it belongs to the held-out fold. Zero-shot is evaluated
    # on the complete dataset (same predictions regardless of split).
    prediction_frames = []
    pred_specs = [
        ("ablation_predictions.csv", None),
        ("esm2_embedding_xgboost_predictions.csv", "ESM2_Embedding_XGBoost"),
        ("esm2_embedding_mlp_predictions.csv", "ESM2_Embedding_MLP"),
    ]
    for filename, fixed_method in pred_specs:
        path = split_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"缺少监督模型逐突变预测文件：{path}")
        df = pd.read_csv(path)
        if fixed_method is not None:
            df["method"] = fixed_method
        elif "method" not in df.columns:
            raise ValueError(f"{filename} 缺少 method 列")
        required = {"dataset", "method", "mutant", "DMS_score", "predicted_DMS_score", "fold"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{filename} 缺少列：{sorted(missing)}")
        df["evaluation_type"] = "out_of_fold"
        prediction_frames.append(df[["dataset", "method", "mutant", "DMS_score", "predicted_DMS_score", "fold", "evaluation_type"]])

    # Include fixed zero-shot predictions once; retain the selected split's fold.
    zero_pred = zero.copy()
    zero_pred["fold"] = pd.to_numeric(zero_pred[fold_column], errors="coerce")
    zero_pred["method"] = "ESM2_ZeroShot"
    zero_pred["predicted_DMS_score"] = pd.to_numeric(zero_pred["esm2_masked_marginal"], errors="coerce")
    zero_pred["evaluation_type"] = "full_dataset_zero_shot"
    prediction_frames.append(zero_pred[["dataset", "method", "mutant", "DMS_score", "predicted_DMS_score", "fold", "evaluation_type"]])

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions["dataset"] = predictions["dataset"].astype(str).str.removesuffix(".csv")
    predictions["DMS_score"] = pd.to_numeric(predictions["DMS_score"], errors="coerce")
    predictions["predicted_DMS_score"] = pd.to_numeric(predictions["predicted_DMS_score"], errors="coerce")
    predictions.to_csv(split_dir / "all_models_oof_predictions.csv", index=False, encoding="utf-8-sig")

    pooled_rows = []
    for (dataset, method), group in predictions.groupby(["dataset", "method"]):
        is_zero = method == "ESM2_ZeroShot"
        metrics = calculate_metrics(
            group["DMS_score"], group["predicted_DMS_score"], include_error=not is_zero
        )
        pooled_rows.append({
            "split": split_name,
            "dataset": dataset,
            "method": method,
            "evaluation_type": "full_dataset_zero_shot" if is_zero else "pooled_out_of_fold",
            **metrics,
        })
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(split_dir / "all_models_pooled_oof_summary.csv", index=False, encoding="utf-8-sig")

    print("\n========== 模型比较：", split_name, "==========")
    print(cross.to_string(index=False))
    print(f"逐样本 OOF 预测：{split_dir / 'all_models_oof_predictions.csv'}")
    print(f"OOF/全数据集汇总：{split_dir / 'all_models_pooled_oof_summary.csv'}")


def create_three_split_comparison(run_dir: Path) -> Path:
    """Create a side-by-side comparison of fold metrics and pooled OOF metrics."""
    fold_metric_names = ["spearman", "pearson", "rmse", "mae"]
    summary_frames = []
    pooled_frames = []
    for split_name in SPLITS:
        summary_path = run_dir / split_name / "all_models_summary.csv"
        pooled_path = run_dir / split_name / "all_models_pooled_oof_summary.csv"
        if not summary_path.is_file() or not pooled_path.is_file():
            raise FileNotFoundError(f"{split_name} 缺少汇总文件，请确认三种 split 均已完成。")
        df = pd.read_csv(summary_path)
        df["split"] = split_name
        summary_frames.append(df)
        pooled = pd.read_csv(pooled_path)
        pooled["split"] = split_name
        pooled_frames.append(pooled)

    combined = pd.concat(summary_frames, ignore_index=True)
    index_cols = ["dataset", "method"]
    output = pd.DataFrame(index=combined[index_cols].drop_duplicates().set_index(index_cols).index).reset_index()
    for split_name in SPLITS:
        part = combined[combined["split"] == split_name].set_index(index_cols)
        for metric, source_col in [
            ("spearman_mean", "mean_spearman"), ("spearman_std", "std_spearman"),
            ("pearson_mean", "mean_pearson"), ("pearson_std", "std_pearson"),
            ("rmse_mean", "mean_rmse"), ("rmse_std", "std_rmse"),
            ("mae_mean", "mean_mae"), ("mae_std", "std_mae"),
            ("n_valid_folds", "n_valid_folds"),
        ]:
            output[f"{split_name}_{metric}"] = [
                part.loc[(row.dataset, row.method), source_col]
                if (row.dataset, row.method) in part.index else np.nan
                for row in output.itertuples(index=False)
            ]

    output["delta_random_vs_contiguous_spearman"] = output["random_spearman_mean"] - output["contiguous_spearman_mean"]
    output["delta_modulo_vs_contiguous_spearman"] = output["modulo_spearman_mean"] - output["contiguous_spearman_mean"]

    pooled_all = pd.concat(pooled_frames, ignore_index=True)
    pooled_metrics = ["spearman_rho", "pearson_r", "rmse", "mae"]
    for split_name in SPLITS:
        part = pooled_all[pooled_all["split"] == split_name].set_index(index_cols)
        for metric in pooled_metrics:
            col = f"{split_name}_pooled_{metric}"
            output[col] = [
                part.loc[(row.dataset, row.method), metric]
                if (row.dataset, row.method) in part.index else np.nan
                for row in output.itertuples(index=False)
            ]

    def highest_split(row):
        values = {name: row[f"{name}_spearman_mean"] for name in SPLITS}
        values = {name: value for name, value in values.items() if pd.notna(value)}
        return max(values, key=values.get) if values else np.nan

    output["highest_mean_spearman_split"] = output.apply(highest_split, axis=1)
    output = output.sort_values(index_cols).reset_index(drop=True)
    path = run_dir / "three_split_comparison.csv"
    output.to_csv(path, index=False, encoding="utf-8-sig")
    print("\n========== 三种 Split 对比 ==========")
    print(output.to_string(index=False))
    print(f"三种划分对比文件：{path}")
    return path

def main():
    parser = argparse.ArgumentParser(description="ProteinGym 七模型批量 Pipeline")
    parser.add_argument("--datasets", nargs="*", help="指定 CSV 文件名；不指定则自动读取 data/raw/*.csv")
    parser.add_argument("--split", choices=["random", "modulo", "contiguous", "all"],
                        default="contiguous", help="选择官方五折划分；默认 contiguous")
    parser.add_argument("--force-embeddings", action="store_true", help="强制重新提取 ESM-2 embedding")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    datasets = discover_datasets(args.datasets)
    checks = [validate_full_dataset(name) for name in datasets]

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = ROOT / "results" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "input_validation.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")

    selected_splits = list(SPLITS.items()) if args.split == "all" else [(args.split, SPLITS[args.split])]

    print("ProteinGym Pipeline：七种方法")
    print(f"数据集数量：{len(datasets)}")
    print(f"数据集：{datasets}")
    print(f"划分方式：{', '.join(name for name, _ in selected_splits)}")
    print(f"结果目录：{run_dir}")

    import torch
    print(f"PyTorch：{torch.__version__}")
    print(f"CUDA 可用：{torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU：{torch.cuda.get_device_name(0)}")

    for name in datasets:
        cache_file = CACHE_DIR / f"{Path(name).stem}_esm2_embeddings.npz"
        if args.force_embeddings:
            cache_file.unlink(missing_ok=True)
        else:
            invalidate_stale_embedding(name)

    # ESM-2 embedding 与划分方式无关，只提取/复用一次。
    missing_embeddings = [
        name for name in datasets
        if not (CACHE_DIR / f"{Path(name).stem}_esm2_embeddings.npz").exists()
    ]
    if missing_embeddings:
        print("\n[1/3] 提取缺失的 ESM-2 Embedding")
        embedding = import_and_patch("pg_embedding", "extract_esm2_embeddings.py", run_dir, datasets)
        embedding.EMBEDDING_DIR = CACHE_DIR
        embedding.main()
    else:
        print("\n[1/3] 所有 ESM-2 Embedding 缓存均存在，直接复用。")

    # Zero-shot 分数与划分方式无关，只计算一次；之后按所选 fold 列评估。
    print("\n[2/3] 计算/生成 ESM-2 Zero-shot 预测")
    zero = import_and_patch("pg_zero_shot", "run_esm2_zero_shot.py", run_dir, datasets)
    zero.OUTPUT_FILE = run_dir / "esm2_zero_shot_results.csv"
    zero.SUMMARY_FILE = run_dir / "esm2_zero_shot_summary.csv"
    zero.main()
    zero_path = run_dir / "esm2_zero_shot_results.csv"

    for split_name, fold_column in selected_splits:
        print(f"\n[3/3] 运行划分方式：{split_name}")
        split_dir = run_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        ablation = import_and_patch(f"pg_ablation_{split_name}", "run_ablation.py", split_dir, datasets)
        ablation.run_experiments(fold_column)

        esm_xgb = import_and_patch(f"pg_esm_xgb_{split_name}", "train_esm2_xgboost.py", split_dir, datasets)
        esm_xgb.main(fold_column)

        esm_mlp = import_and_patch(f"pg_esm_mlp_{split_name}", "train_esm2_mlp.py", split_dir, datasets)
        esm_mlp.main(fold_column)

        aggregate_results(split_dir, zero_path, split_name, fold_column)

    if args.split == "all":
        create_three_split_comparison(run_dir)

    print("\nPipeline 全部完成。")
    print("每种划分方式的结果保存在独立子目录中。")
    if args.split == "all":
        print("三种划分对比文件：", run_dir / "three_split_comparison.csv")


if __name__ == "__main__":
    main()
