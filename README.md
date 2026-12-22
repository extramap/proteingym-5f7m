# ProteinGym Pipeline

基于 ESM-2 与传统机器学习方法的蛋白质单点突变效应预测流程。主程序支持选择 ProteinGym 官方五折划分方式，并对五种蛋白质 DMS 数据集运行七种预测方法。

## 1. 项目功能

本项目当前包含七种预测方法：

| 编号 | 方法名称 | 输入特征 | 预测方法 |
|---|---|---|---|
| 1 | RF + One-hot | 野生型氨基酸、突变型氨基酸 One-hot 编码及突变位置 | Random Forest |
| 2 | RF + Properties | 氨基酸理化性质及其变化量、突变位置 | Random Forest |
| 3 | XGBoost + One-hot | One-hot 编码及突变位置 | XGBoost |
| 4 | XGBoost + Properties | 氨基酸理化性质及其变化量、突变位置 | XGBoost |
| 5 | ESM-2 Embedding + XGBoost | ESM-2 序列平均池化 Embedding | XGBoost |
| 6 | ESM-2 Embedding + MLP | ESM-2 序列平均池化 Embedding | MLP |
| 7 | ESM-2 Zero-shot | ESM-2 Masked Marginal 突变评分 | Zero-shot |

其中，前六种方法中除 Zero-shot 外均使用目标数据集的 DMS_score 进行监督训练；Zero-shot 直接使用预训练 ESM-2 模型计算突变评分，不使用该数据集的 DMS_score 训练预测器。

## 2. 项目目录

```text
ProteinGym_Pipeline/
├── data/
│   └── raw/                         # ProteinGym 原始 CSV 数据
├── models_cache/                    # 可选：其他模型缓存目录
├── results/
│   ├── embeddings/                  # ESM-2 Embedding 缓存
│   └── run_时间戳/                   # 每次运行独立的结果目录
│       ├── input_validation.json
│       ├── esm2_zero_shot_results.csv
│       ├── esm2_zero_shot_summary.csv
│       ├── random/
│       ├── modulo/
│       └── contiguous/
├── src/
│   ├── extract_esm2_embeddings.py
│   ├── run_ablation.py
│   ├── run_esm2_zero_shot.py
│   ├── train_esm2_mlp.py
│   └── train_esm2_xgboost.py
├── run_pipeline.py                  # 主程序入口
├── requirements.txt
└── README.md
```

`results/embeddings/` 用于保存可复用的 ESM-2 Embedding 缓存；每次运行的评估结果保存在独立的 `results/run_时间戳/` 目录中，避免覆盖此前结果。

## 3. 当前数据集

当前项目默认使用以下五个数据集：

| 数据集 | 突变记录数 |
|---|---:|
| A4_HUMAN_Seuma_2022 | 796 |
| ACE2_HUMAN_Chan_2020 | 2,223 |
| ADRB2_HUMAN_Jones_2020 | 7,800 |
| AMFR_HUMAN_Tsuboyama_2023_4G3O | 820 |
| CAR11_HUMAN_Meitlis_2020_gof | 2,374 |
| **合计** | **14,013** |

将数据集 CSV 文件放入 `data/raw/`。主程序默认自动读取该目录下的全部 CSV 文件，而不是把数据集名称固定在主程序中。

### 必需字段

每个 CSV 必须包含以下列：

| 字段 | 含义 |
|---|---|
| `mutant` | 单点突变标识，例如 `A673C` |
| `mutated_sequence` | 突变后的完整蛋白质序列 |
| `DMS_score` | 实验测得的突变效应分数 |
| `fold_random_5` | Random 五折标签 |
| `fold_modulo_5` | Modulo 五折标签 |
| `fold_contiguous_5` | Contiguous 五折标签 |

当前主程序会在正式运行前检查数据文件、必要字段、DMS_score 有效性、突变格式、序列长度及三种划分列。三种划分列都必须存在，且每列均应包含五个 fold。

当前验证针对标准氨基酸之间的单点突变，`mutant` 格式应符合“野生型氨基酸 + 位置 + 突变型氨基酸”，例如 `A673C`。

## 4. 三种官方五折划分方式

主程序支持 ProteinGym 数据中的三种官方划分列：

| 参数 | 使用的数据列 | 划分特点 |
|---|---|---|
| `random` | `fold_random_5` | 按突变记录随机分组 |
| `modulo` | `fold_modulo_5` | 同一残基位置的突变归入同一折，测试位置交错分布 |
| `contiguous` | `fold_contiguous_5` | 同一残基位置的突变归入同一折，测试位置形成连续区域 |
| `all` | 以上三列 | 依次运行三种划分 |

三种划分对应不同的测试情境，结果应分开报告和比较，不应将它们当作同一种测试任务直接合并。

## 5. 环境配置

建议在 Conda 环境中运行。项目开发环境使用 Python 3.11。

```bash
conda create -n mutpredict python=3.11
conda activate mutpredict
```

进入项目根目录后安装依赖：

```bash
pip install -r requirements.txt
```

项目使用 PyTorch、Transformers、scikit-learn、XGBoost、NumPy、Pandas、SciPy 和 tqdm 等 Python 包。PyTorch 应根据本机 CUDA 环境安装合适的版本。

检查 PyTorch 和 GPU：

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

项目使用的预训练模型为：

```text
facebook/esm2_t33_650M_UR50D
```

首次运行需要从模型仓库加载模型权重；请确保网络、模型缓存空间和显存满足运行需要。

## 6. 命令行运行

所有命令均在项目根目录执行。

### 6.1 选择一种划分方式

连续划分（默认方式）：

```bash
python run_pipeline.py --split contiguous
```

随机划分：

```bash
python run_pipeline.py --split random
```

取模划分：

```bash
python run_pipeline.py --split modulo
```

### 6.2 一次运行全部三种划分

```bash
python run_pipeline.py --split all
```

程序会依次完成 Random、Modulo 和 Contiguous 三种划分的评估。三种划分的监督模型训练结果分别写入对应子目录。

### 6.3 不指定划分参数

```bash
python run_pipeline.py
```

默认使用：

```text
--split contiguous
```

### 6.4 指定数据集

`--datasets` 可以指定一个或多个位于 `data/raw/` 中的 CSV 文件名：

```bash
python run_pipeline.py --split contiguous --datasets A4_HUMAN_Seuma_2022.csv
```

指定多个数据集：

```bash
python run_pipeline.py --split random --datasets A4_HUMAN_Seuma_2022.csv ACE2_HUMAN_Chan_2020.csv
```

不指定 `--datasets` 时，程序自动读取 `data/raw/` 下的全部 CSV 文件。

### 6.5 强制重新提取 ESM-2 Embedding

```bash
python run_pipeline.py --split contiguous --force-embeddings
```

`--force-embeddings` 会删除本次所选数据集对应的旧 Embedding 缓存并重新提取。若不使用该参数，程序会检查缓存与当前数据序列是否一致；一致则复用，不一致或缓存损坏则重新生成。

### 6.6 查看参数说明

```bash
python run_pipeline.py --help
```

## 7. 程序运行流程

主程序 `run_pipeline.py` 按以下顺序执行：

1. **解析命令行参数**：确定数据集范围和需要运行的划分方式。
2. **数据检查**：检查 CSV 必需字段、突变格式、DMS_score 和三种 fold 标签。
3. **建立本次运行目录**：在 `results/` 下创建带时间戳的独立目录，并保存 `input_validation.json`。
4. **提取或复用 ESM-2 Embedding**：Embedding 与 fold 划分方式无关，因此不同划分可以复用同一份缓存。
5. **计算 ESM-2 Zero-shot 评分**：在本次运行中计算一次突变评分，随后按所选 fold 列分别计算五折 Spearman。
6. **运行监督模型**：对所选划分运行四组传统机器学习实验、ESM-2 + XGBoost 和 ESM-2 + MLP。
7. **汇总模型结果**：整合七种方法的逐折结果、测试集逐突变预测、pooled OOF 评价和跨数据集汇总。

因此，运行 `--split all` 时，Embedding 提取和 Zero-shot 突变评分不会因为三种划分而重复执行；四组传统模型、ESM-2 XGBoost 和 ESM-2 MLP 会分别针对三种划分进行评估。总耗时会明显高于只运行一种划分。

## 8. 结果文件说明

每次运行都会创建类似以下目录：

```text
results/
├── embeddings/
│   └── *_esm2_embeddings.npz
└── run_20261209_182400/
    ├── input_validation.json
    ├── esm2_zero_shot_results.csv
    ├── esm2_zero_shot_summary.csv
    ├── random/
    │   ├── ablation_fold_results.csv
    │   ├── ablation_summary.csv
    │   ├── ablation_comparison.csv
    │   ├── esm2_embedding_xgboost_fold_results.csv
    │   ├── esm2_embedding_xgboost_predictions.csv
    │   ├── esm2_embedding_xgboost_summary.csv
    │   ├── esm2_embedding_mlp_fold_results.csv
    │   ├── esm2_embedding_mlp_predictions.csv
    │   ├── esm2_embedding_mlp_summary.csv
    │   ├── esm2_zero_shot_fold_results.csv
    │   ├── ablation_predictions.csv
    │   ├── all_models_fold_results.csv
    │   ├── all_models_summary.csv
    │   ├── all_models_oof_predictions.csv
    │   ├── all_models_pooled_oof_summary.csv
    │   ├── all_models_cross_dataset_summary.csv
    │   └── fold_coverage_check.csv
    ├── modulo/
    ├── contiguous/
    └── three_split_comparison.csv  # 仅 --split all 时生成
```

实际只运行一种划分时，本次运行目录中只会生成对应的划分子目录；运行 `all` 时会生成三个子目录。

### 主要结果文件

| 文件 | 内容 |
|---|---|
| `input_validation.json` | 本次运行的数据集检查结果、突变数、唯一序列数及 fold 信息 |
| `esm2_zero_shot_results.csv` | ESM-2 Zero-shot 的突变级评分 |
| `ablation_fold_results.csv` | 四组传统模型的逐折结果 |
| `ablation_summary.csv` | 四组传统模型的五折汇总 |
| `ablation_comparison.csv` | 传统模型及特征类型之间的对照 |
| `esm2_embedding_xgboost_fold_results.csv` | ESM-2 + XGBoost 逐折结果 |
| `esm2_embedding_xgboost_predictions.csv` | ESM-2 + XGBoost 测试样本预测 |
| `esm2_embedding_mlp_fold_results.csv` | ESM-2 + MLP 逐折结果 |
| `esm2_embedding_mlp_predictions.csv` | ESM-2 + MLP 测试样本预测 |
| `esm2_zero_shot_fold_results.csv` | Zero-shot 按当前划分计算的逐折 Spearman / Pearson |
| `ablation_predictions.csv` | 四种传统模型的逐突变测试集预测 |
| `all_models_fold_results.csv` | 七种方法的统一逐折 Spearman / Pearson / RMSE / MAE |
| `all_models_summary.csv` | 各数据集、各方法的五折指标均值和标准差 |
| `all_models_oof_predictions.csv` | 六种监督模型的测试折预测，以及 Zero-shot 全数据集评分 |
| `all_models_pooled_oof_summary.csv` | 监督模型 pooled OOF 指标、Zero-shot 全数据集相关性 |
| `all_models_cross_dataset_summary.csv` | 各方法跨数据集的 Spearman 汇总比较 |
| `fold_coverage_check.csv` | 检查各数据集、各方法覆盖的 fold 数量 |
| `three_split_comparison.csv` | 三种 split 的横向指标对比，仅 `--split all` 生成 |

### 统一结果字段

`all_models_fold_results.csv` 主要包含：

- `split`：划分方式。
- `dataset`：数据集名称。
- `method`：预测方法或实验名称。
- `fold`：测试 fold 编号。
- `spearman_rho`：该 fold 的 Spearman 相关系数。
- `source`：方法类别（Traditional ML 或 ESM-2）。

`all_models_summary.csv` 包含每种方法在各数据集上的五折均值、标准差和有效 fold 数。

`all_models_cross_dataset_summary.csv` 对各数据集的 `mean_spearman` 再进行汇总，反映方法在当前纳入数据集上的整体表现。由于不同 DMS 实验的表型和评分体系可能不同，该跨数据集统计应作为当前数据集集合上的描述性比较，不应直接解释为统一实验尺度上的绝对性能。

### 三种划分对比文件：three_split_comparison.csv

当使用以下命令一次运行全部三种划分时：

```bash
python run_pipeline.py --split all
```

主程序会在本次运行目录的根目录额外生成：

```text
results/run_时间戳/three_split_comparison.csv
```

该文件以“数据集 × 预测方法”为一行，横向排列三种划分的结果，主要字段如下：

| 字段 | 含义 |
|---|---|
| `random_mean_spearman` / `random_std_spearman` | Random 五折 Spearman 均值 / 标准差 |
| `modulo_mean_spearman` / `modulo_std_spearman` | Modulo 五折 Spearman 均值 / 标准差 |
| `contiguous_mean_spearman` / `contiguous_std_spearman` | Contiguous 五折 Spearman 均值 / 标准差 |
| `delta_random_vs_contiguous` | Random 均值减去 Contiguous 均值 |
| `delta_modulo_vs_contiguous` | Modulo 均值减去 Contiguous 均值 |
| `highest_mean_split` | 该数据集、该方法下观测到的最高五折平均 Spearman 对应划分 |

差值大于 0 表示前者的平均 Spearman 高于 Contiguous；小于 0 则低于 Contiguous。`highest_mean_split` 仅表示当前结果中数值最高的划分，不代表该划分对所有研究任务都最好。

如果只运行一种划分（例如 `--split contiguous`），程序不会生成该文件，因为缺少另外两种划分结果，无法进行完整比较。

## 9. 评价指标与交叉验证

### 9.1 五折评价指标

项目报告以下指标：

| 指标 | 含义 | 方向 | 适用方法 |
|---|---|---|---|
| Spearman rho | 预测值与实验值的排序相关性 | 越大越好 | 七种方法 |
| Pearson r | 预测值与实验值的线性相关性 | 越大越好（正相关） | 七种方法 |
| RMSE | 均方根误差，对较大的误差更敏感 | 越小越好 | 六种监督模型 |
| MAE | 平均绝对误差 | 越小越好 | 六种监督模型 |

每个数据集、每种方法、每种 split 都会分别计算五个测试折的指标，并报告均值和标准差。若某一折的真实值或预测值为常数，相关系数可能未定义，会以 NaN 表示；误差指标仍可在有效样本上计算。

**Zero-shot 的 RMSE/MAE 不计算。** ESM-2 Masked Marginal 分数与实验 DMS_score 不保证处于相同数值尺度，未经校准的绝对误差不适合直接解释。因此 Zero-shot 报告 Spearman 和 Pearson。

### 9.2 Pooled OOF / 全数据集评价

除五折指标外，程序还会生成 `all_models_pooled_oof_summary.csv`：

- 六种监督模型：将每个突变仅在其所属测试折中的预测拼接起来，计算 pooled out-of-fold（OOF）Spearman、Pearson、RMSE 和 MAE。每条突变的预测均来自未使用该条记录训练的模型。
- ESM-2 Zero-shot：使用同一组完整数据集突变评分计算全数据集 Spearman 和 Pearson。它不是 OOF 预测，因为 Zero-shot 不训练监督模型，也不依赖 fold。

Pooled OOF 指标与“五折指标的算术平均”不同：前者先合并所有测试预测再计算一次指标，后者先逐折计算再对五个指标取平均。建议同时查看，不要相互替代。

### 9.3 三种 split 对比

运行 `python run_pipeline.py --split all` 后，主目录会生成 `three_split_comparison.csv`。该文件按 dataset × method 汇总：

- Random、Modulo、Contiguous 各自的五折 Spearman / Pearson / RMSE / MAE 均值和标准差；
- 各 split 的有效 fold 数；
- Random 与 Contiguous、Modulo 与 Contiguous 的 Spearman 均值差；
- 各 split 的 pooled OOF 指标（Zero-shot 对应全数据集指标）；
- `highest_mean_spearman_split`：本次数据中五折平均 Spearman 最高的划分方式。

不同 split 对应不同测试情境，结果应分别解释。`highest_mean_spearman_split` 仅是当前数据集和模型下的描述性结果，不代表某种划分方式普遍更好。

### 9.4 交叉验证边界

- Random、Modulo 和 Contiguous 对应不同的数据划分情境，应分别分析。
- 当前流程是**单个数据集内部的五折评估**，不是跨蛋白质训练、测试的泛化评估。
- ESM-2 Zero-shot 不使用目标数据集 DMS_score 训练预测模型；监督模型则使用对应数据集的训练折标签。
- MLP 在每个外层训练折内部再划分验证集，用于早停；外层测试折用于最终评价。

## 10. 研究边界与后续计划

当前项目主要回答：在给定蛋白质及其已有 DMS 数据的条件下，不同特征和预测方法对留出突变的排序预测能力如何。

后续可进一步开展：

1. 扩充不同蛋白质、不同实验类型的 DMS 数据集。
2. 设计跨蛋白质训练与测试方案，评估模型对未见蛋白质的迁移能力。
3. 选择代表性蛋白质开展全蛋白单点突变扫描。
4. 结合蛋白质结构、保守性和功能区域，对高影响突变进行生物学解释。

跨蛋白质预测属于后续扩展任务，不能将当前单蛋白内部五折结果等同于跨蛋白质泛化性能。

## 11. 常见问题

**Q1：运行 `--split all` 是否会重新提取三次 Embedding？**

不会。Embedding 缓存与划分方式无关，同一次运行中只会提取缺失缓存一次，或复用已有缓存。

**Q2：运行 `--split all` 是否会重复计算 Zero-shot？**

不会。Zero-shot 突变级评分在本次运行中计算一次，再根据 Random、Modulo 和 Contiguous 对应的 fold 列分别计算逐折评价结果。

**Q3：为什么程序提示数据集缺少划分列？**

当前主程序要求每个输入 CSV 同时包含 `fold_random_5`、`fold_modulo_5` 和 `fold_contiguous_5` 三列。请检查数据文件是否为包含 ProteinGym 官方划分信息的版本。

**Q4：为什么再次运行会生成新的 `run_时间戳` 目录？**

每次运行使用独立结果目录，防止新结果覆盖旧结果。Embedding 缓存则单独保存在 `results/embeddings/` 中。

**Q5：如何只重新计算 Embedding？**

当前主程序的 `--force-embeddings` 会在完整 Pipeline 运行前强制刷新所选数据集的 Embedding，并继续执行后续预测步骤；它不是单独的 Embedding-only 模式。

---

**项目名称：** ProteinGym Pipeline  
**主要语言：** Python  
**主要模型：** Random Forest、XGBoost、MLP、ESM-2  
**预训练模型：** `facebook/esm2_t33_650M_UR50D`  
**评估方式：** ProteinGym 官方五折划分  
**主要评价指标：** Spearman Rank Correlation
