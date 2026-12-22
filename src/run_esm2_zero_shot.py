from pathlib import Path
from collections import Counter
import re
import gc

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, pearsonr
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM


# ============================================================
# 1. 项目配置
# ============================================================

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

# ESM-2 650M
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 每个数据集完成后保存一次结果，便于中断后检查进度
OUTPUT_FILE = RESULT_DIR / "esm2_zero_shot_results.csv"
SUMMARY_FILE = RESULT_DIR / "esm2_zero_shot_summary.csv"

MUTATION_PATTERN = re.compile(r"^([A-Z])(\d+)([A-Z])$")


# ============================================================
# 2. 加载模型
# ============================================================

def load_model():
    print(f"设备：{DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU：{torch.cuda.get_device_name(0)}")

    print(f"正在加载模型：{MODEL_NAME}")
    print("首次运行需要下载模型权重，请耐心等待。")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME)

    model = model.to(DEVICE)
    model.eval()

    # 仅在 CUDA 下使用半精度，以减少显存占用
    if DEVICE.type == "cuda":
        model = model.half()

    print("模型加载完成。")
    return tokenizer, model


# ============================================================
# 3. 解析突变名称
# ============================================================

def parse_mutation(mutation):
    match = MUTATION_PATTERN.fullmatch(str(mutation).strip())

    if match is None:
        raise ValueError(f"暂不支持的突变格式：{mutation}")

    wt_aa, position, mut_aa = match.groups()

    return wt_aa, int(position), mut_aa


# ============================================================
# 4. 从突变序列重建野生型序列
# ============================================================

def reconstruct_wild_type(df):
    """
    ProteinGym 的 mutated_sequence 通常是包含突变的完整序列。

    对同一数据集逐位置统计氨基酸频率，以最常见的氨基酸
    重建野生型序列，然后逐行验证突变位置。

    如果序列长度不一致、突变格式不符或无法验证，
    则停止运行，避免生成不可靠的预测结果。
    """

    if "mutated_sequence" not in df.columns:
        raise ValueError("数据缺少 mutated_sequence 列。")

    if "mutant" not in df.columns:
        raise ValueError("数据缺少 mutant 列。")

    sequences = (
        df["mutated_sequence"]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )

    if not sequences:
        raise ValueError("没有可用的突变序列。")

    lengths = {len(seq) for seq in sequences}

    if len(lengths) != 1:
        raise ValueError(
            f"同一数据集出现不同序列长度：{sorted(lengths)}"
        )

    sequence_length = len(sequences[0])

    # 每个位点取最常见的氨基酸作为初步野生型
    wild_type = []

    for i in range(sequence_length):
        counts = Counter(seq[i] for seq in sequences)
        wild_type.append(counts.most_common(1)[0][0])

    wild_type = "".join(wild_type)

    if any(aa in wild_type for aa in ["X", "*", ":"]):
        raise ValueError(
            "重建序列包含 X、* 或 :，请检查数据格式后再运行。"
        )

    # 逐行验证：每条序列应当只与重建序列相差一个氨基酸
    row_positions = []

    for row_idx, row in df.iterrows():
        seq = str(row["mutated_sequence"]).strip()
        wt_aa, position, mut_aa = parse_mutation(row["mutant"])

        differences = [
            i for i, (a, b) in enumerate(zip(wild_type, seq))
            if a != b
        ]

        if len(differences) != 1:
            raise ValueError(
                f"行 {row_idx} 的序列与重建序列相差 "
                f"{len(differences)} 个位置；当前脚本只处理单点突变。"
            )

        idx = differences[0]

        if wild_type[idx] != wt_aa or seq[idx] != mut_aa:
            raise ValueError(
                f"突变验证失败：{row['mutant']}，"
                f"序列索引={idx}，"
                f"重建野生型={wild_type[idx]}，"
                f"突变序列氨基酸={seq[idx]}"
            )

        row_positions.append(idx)

    df = df.copy()
    df["sequence_index"] = row_positions

    print(f"野生型序列长度：{len(wild_type)}")
    print(f"唯一突变位置数：{df['sequence_index'].nunique()}")

    return wild_type, df


# ============================================================
# 5. 计算指定位置的 masked marginal 分数
# ============================================================

@torch.inference_mode()
def score_position(sequence, idx, wt_aa, tokenizer, model):
    """
    将突变位置替换为 mask token。

    分数 = log P(mutant AA | masked sequence)
           - log P(wild-type AA | masked sequence)
    """

    encoded = tokenizer(
        sequence,
        return_tensors="pt",
        add_special_tokens=True,
    )

    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    # ESM tokenizer 的第 0 个 token 是 BOS，
    # 因此序列索引 idx 对应 token 索引 idx + 1。
    token_idx = idx + 1

    if token_idx >= input_ids.shape[1] - 1:
        raise ValueError(f"序列索引超出范围：{idx}")

    original_token = tokenizer.convert_tokens_to_ids(wt_aa)

    # 验证 tokenizer 的氨基酸 token 映射
    actual_token = input_ids[0, token_idx].item()

    if actual_token != original_token:
        raise ValueError(
            f"token 验证失败：索引 {idx}，氨基酸 {wt_aa}"
        )

    input_ids[0, token_idx] = tokenizer.mask_token_id

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    logits = outputs.logits[0, token_idx].float()
    log_probs = torch.log_softmax(logits, dim=-1)

    del outputs, input_ids, attention_mask, encoded

    return log_probs.cpu()


# ============================================================
# 6. 处理单个数据集
# ============================================================

def process_dataset(filename, tokenizer, model):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"找不到数据文件：{file_path}")

    print("\n" + "=" * 65)
    print(f"处理数据集：{filename}")

    df = pd.read_csv(file_path)

    required_columns = {
        "mutant",
        "mutated_sequence",
        "DMS_score",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename} 缺少必要列：{sorted(missing)}"
        )

    df = df.dropna(
        subset=["mutant", "mutated_sequence", "DMS_score"]
    ).copy()

    df["DMS_score"] = pd.to_numeric(
        df["DMS_score"], errors="coerce"
    )

    df = df.dropna(subset=["DMS_score"]).reset_index(drop=True)

    wild_type, df = reconstruct_wild_type(df)

    # 缓存每个位置的 20 种氨基酸 log probability
    position_log_probs = {}

    unique_positions = sorted(df["sequence_index"].unique())

    for idx in tqdm(unique_positions, desc="计算突变位置"):
        wt_aa = wild_type[idx]

        log_probs = score_position(
            wild_type,
            int(idx),
            wt_aa,
            tokenizer,
            model,
        )

        position_log_probs[int(idx)] = log_probs

        # 每次只处理一个位置，避免积累 GPU 张量
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # 对每一条突变记录计算 masked marginal 分数
    predictions = []

    for _, row in df.iterrows():
        wt_aa, position, mut_aa = parse_mutation(row["mutant"])
        idx = int(row["sequence_index"])

        log_probs = position_log_probs[idx]

        wt_token = tokenizer.convert_tokens_to_ids(wt_aa)
        mut_token = tokenizer.convert_tokens_to_ids(mut_aa)

        score = (
            log_probs[mut_token].item()
            - log_probs[wt_token].item()
        )

        predictions.append(score)

    df["esm2_masked_marginal"] = predictions
    df["dataset"] = filename

    valid_scores = (
        np.isfinite(df["esm2_masked_marginal"].to_numpy(dtype=float))
        & np.isfinite(df["DMS_score"].to_numpy(dtype=float))
    )
    y_all = df.loc[valid_scores, "DMS_score"].to_numpy(dtype=float)
    pred_all = df.loc[valid_scores, "esm2_masked_marginal"].to_numpy(dtype=float)
    rho = np.nan
    pearson = np.nan
    if len(y_all) >= 3 and np.unique(y_all).size > 1 and np.unique(pred_all).size > 1:
        rho = float(spearmanr(y_all, pred_all).statistic)
        pearson = float(pearsonr(y_all, pred_all).statistic)

    print(f"样本数：{len(df)}")
    print(f"全数据集 Spearman：{rho:.4f}")
    print(f"全数据集 Pearson：{pearson:.4f}")

    # 保存逐突变预测结果
    output_columns = [
        "dataset",
        "mutant",
        "DMS_score",
        "esm2_masked_marginal",
        "sequence_index",
    ]

    # 如存在官方折信息，一并保留，方便后续公平比较
    for fold_col in ["fold_random_5", "fold_modulo_5", "fold_contiguous_5"]:
        if fold_col in df.columns:
            output_columns.append(fold_col)

    result = df[output_columns].copy()

    # 每完成一个数据集就写盘，避免中断后丢失所有结果
    if OUTPUT_FILE.exists():
        previous = pd.read_csv(OUTPUT_FILE)
        previous = previous[
            previous["dataset"] != filename
        ]
        result = pd.concat(
            [previous, result],
            ignore_index=True,
        )

    result.to_csv(OUTPUT_FILE, index=False)

    del position_log_probs
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "dataset": filename,
        "n_samples": len(df),
        "n_positions": len(unique_positions),
        "spearman": rho,
        "pearson": pearson,
    }


# ============================================================
# 7. 主程序
# ============================================================

def main():
    tokenizer, model = load_model()

    summaries = []

    for filename in DATASETS:
        try:
            summary = process_dataset(
                filename,
                tokenizer,
                model,
            )
            summaries.append(summary)

            pd.DataFrame(summaries).to_csv(
                SUMMARY_FILE,
                index=False,
            )

        except Exception as exc:
            print(f"\n处理失败：{filename}")
            print(f"原因：{exc}")
            raise

    print("\n" + "=" * 65)
    print("全部数据集处理完成！")
    print(f"逐突变结果：{OUTPUT_FILE}")
    print(f"汇总结果：{SUMMARY_FILE}")
    print("\n汇总：")
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
