
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


# =========================
# 1. 项目路径与参数
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULT_DIR = PROJECT_ROOT / "results"
EMBEDDING_DIR = RESULT_DIR / "embeddings"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"

DATASETS = [
    "A4_HUMAN_Seuma_2022.csv",
    "ACE2_HUMAN_Chan_2020.csv",
    "ADRB2_HUMAN_Jones_2020.csv",
    "AMFR_HUMAN_Tsuboyama_2023_4G3O.csv",
    "CAR11_HUMAN_Meitlis_2020_gof.csv",
]

# 每条蛋白质序列只提取一次特征
BATCH_SIZE = 1

# ESM-2 每个 token 的隐藏向量维度为 1280
# 使用平均池化，将整条序列转换成 1280 维向量
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    print(f"Loading model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model = model.to(DEVICE)
    model.eval()

    return tokenizer, model


@torch.inference_mode()
def extract_embedding(sequence, tokenizer, model):
    sequence = str(sequence).strip().upper()

    encoded = tokenizer(
        sequence,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
    )

    encoded = {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }

    outputs = model(**encoded)

    # 排除开头的 BOS 和末尾的 EOS
    hidden = outputs.last_hidden_state[0]
    residue_embeddings = hidden[1:len(sequence) + 1]

    # 对所有氨基酸位置取平均，得到整条序列的表示
    embedding = residue_embeddings.mean(dim=0)

    return embedding.cpu().numpy().astype(np.float32)


def main():
    tokenizer, model = load_model()

    for filename in DATASETS:
        input_path = DATA_DIR / filename
        output_path = (
            EMBEDDING_DIR /
            f"{Path(filename).stem}_esm2_embeddings.npz"
        )

        if not input_path.exists():
            print(f"[SKIP] File not found: {input_path}")
            continue

        if output_path.exists():
            print(f"[SKIP] Already exists: {output_path.name}")
            continue

        df = pd.read_csv(input_path)

        if "mutated_sequence" not in df.columns:
            print(f"[SKIP] Missing mutated_sequence: {filename}")
            continue

        # 相同序列只计算一次，再映射回每条突变记录
        sequences = df["mutated_sequence"].astype(str).str.upper()
        unique_sequences = sequences.drop_duplicates().tolist()

        print(f"\nDataset: {filename}")
        print(f"Mutation records: {len(df)}")
        print(f"Unique sequences: {len(unique_sequences)}")

        embedding_map = {}

        for start in tqdm(
            range(0, len(unique_sequences), BATCH_SIZE),
            desc=Path(filename).stem,
        ):
            batch = unique_sequences[start:start + BATCH_SIZE]

            for sequence in batch:
                embedding_map[sequence] = extract_embedding(
                    sequence, tokenizer, model
                )

        embeddings = np.stack(
            [embedding_map[sequence] for sequence in sequences]
        )

        np.savez_compressed(
            output_path,
            embeddings=embeddings,
            sequences=sequences.to_numpy(dtype=str),
            mutants=(
                df["mutant"].to_numpy(dtype=str)
                if "mutant" in df.columns
                else np.array([], dtype=str)
            ),
            DMS_score=(
                df["DMS_score"].to_numpy(dtype=np.float32)
                if "DMS_score" in df.columns
                else np.array([], dtype=np.float32)
            ),
            fold_contiguous_5=(
                df["fold_contiguous_5"].to_numpy()
                if "fold_contiguous_5" in df.columns
                else np.array([], dtype=np.int64)
            ),
        )

        print(f"Saved: {output_path}")
        print(f"Embedding shape: {embeddings.shape}")

    print("\nEmbedding extraction finished.")


if __name__ == "__main__":
    main()
