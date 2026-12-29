# 01. 基线数据梳理、原论文流程审计与基线复现报告

## 1. 论文来源与数据获取记录

- **目标参考论文**：Zhu, J., Sun, G., Ding, L., & Wang, L. (2024). *Advancing the prediction of crystalline phases in glass-ceramics via machine learning*. *Journal of Non-Crystalline Solids*, 646, 123251.
  - **DOI**：`https://doi.org/10.1016/j.jnoncrysol.2024.123251`
- **论文公开 GitHub 仓库**：`https://github.com/JiaQianZhu/Advancing-the-prediction-of-crystalline-phases-in-glass-ceramics-via-Machine-Learning`
- **已获取至工作区 `data/raw/` 的原始数据文件**：
  1. `data/raw/data_merged.csv`（来源仓库 `(c) Data Processing/data_merged.csv`，与 `(b) Data Merging/data_merged.csv` 完全一致）
     - **SHA256**：`367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED`
     - **规模与完整性**：`751` 行 × `46` 列，`0` 缺失值（`NaN`），`drop_duplicates()` 后保留全部 `751` 行。
  2. `data/raw/data_generalization_test.csv`（来源仓库 `(a) Data Collection/data_generalization_test.csv`）
     - **SHA256**：`7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013`
     - **规模与完整性**：`29` 行 × `47` 列（前 46 列与 `data_merged.csv` 完全对齐，第 47 列为文献引用 `reference`），`0` 缺失值。

---

## 2. 数据集结构与探索性数据分析（EDA）

### 2.1 输入特征（`iloc[:, :33]`，共 33 列）与目标晶相（`iloc[:, 33:46]`，共 13 列）

- **29 个组分特征（wt%）**：
  `Al2O3`, `SiO2`, `Li2O`, `ZrO2`, `P2O5`, `Na2O`, `TiO2`, `K2O`, `MgO`, `ZnO`, `BaO`, `CaO`, `SnO2`, `Fe2O3`, `As2O3`, `Sb2O3`, `B2O3`, `SrO`, `Ta2O5`, `Nd2O3`, `V2O5`, `CeO2`, `CoO`, `Cl`, `MnO2`, `MoO3`, `F`, `La2O3`, `Cr2O3`。
  - **关键发现 1（全零与极端稀疏特征）**：论文正文称“27 个化学组分 + 4 个热处理 = 31 个特征”，但 CSV 实际包含 **29** 个组分列，其中 `F`（0 条非零样本）和 `Cr2O3`（0 条非零样本）在 Dataset C 与 `Gen-29` 中均为全零列（`27 有效 + 2 全零 = 29`）。此外多种微量添加剂极度稀疏：`La2O3`（2 条非零）、`MoO3`（6 条）、`MnO2`（7 条）、`Cl`（11 条）、`CoO`（12 条）、`CeO2`（15 条）。
- **4 个热处理工艺特征**：`T_nucleation`（°C，0–950）、`t1`（h，0–24）、`T_crystal`（°C，0–1160）、`t2`（h，0–6）。
- **13 个二值多标签晶相（Dataset C 正样本数，n=751）**：
  `β-spodumene`（219）、`β-quartz s.s.`（191）、`Li2Si2O5(LD)`（136）、`Li2SiO3(LM)`（128）、`Petalite`（66）、`Mullite`（46）、`Tridymite`（39）、`Keatite`（27）、`Cristobalite`（20）、`Li4SiO4`（19）、`LiAlSi3O8`（7）、`LiAlSi2O6`（7）、`KMK`（5）。
  - 样本标签基数分布：`0 个晶相`: 11 条；`1 个晶相`: 601 条；`2 个晶相`: 118 条；`3 个晶相`: 11 条；`4 个晶相`: 10 条。
  - **强不平衡与物理相关性**：正样本数从 `219` 跨度到 `5`，尾类（`KMK`、`LiAlSi3O8`、`LiAlSi2O6`、`Keatite`）极少，极易被全局 `micro_f1` 掩盖。

### 2.2 Dataset A 与 Dataset B 的双机制（Regime）构成

- **Dataset A（`iloc[0:449]`，449 条）**：文献与专利中的多组分 LAS 微晶玻璃数据，全部 `449` 条样本热处理参数均非零；包含 9 个晶相（`β-quartz s.s.` 191, `β-spodumene` 126, `Li2Si2O5(LD)` 122, `Petalite` 66, `Li2SiO3(LM)` 57, `Keatite` 27, `LiAlSi3O8` 7, `LiAlSi2O6` 7, `KMK` 5）。
- **Dataset B（`iloc[449:751]`，302 条）**：三元 `Li2O–Al2O3–SiO2` 相图数字化点，仅 `Al2O3`、`SiO2`、`Li2O` 非零（非 LAS 组分和为 `0.0`），且 4 个热处理特征全为 `0.0`；包含 7 个晶相（`β-spodumene` 93, `Li2SiO3(LM)` 71, `Mullite` 46, `Tridymite` 39, `Cristobalite` 20, `Li4SiO4` 19, `Li2Si2O5(LD)` 14）。
- **机制隔离现象**：`Mullite`、`Tridymite`、`Cristobalite`、`Li4SiO4` **仅**出现在 Dataset B；`β-quartz s.s.`、`Petalite`、`Keatite`、`LiAlSi3O8`、`LiAlSi2O6`、`KMK` **仅**出现在 Dataset A。

### 2.3 划分重叠特征与外部泛化集 `Gen-29` 的关键细节

- **Dataset C 内部分组与随机划分重叠**：在 `751` 条样本中，有 `262` 条样本共享相同的基础氧化物体积/质量配方（`X[:, :29].round(6)`），`16` 条样本存在完全相同的 `X[:, :33]` 但标签不同。采用论文的 `train_test_split(test_size=0.2, random_state=42)` 划分得到 `Train-600`（600 条）与 `Test-151`（151 条），两者共有 `32` 组共享基础配方和 `3` 个完全相同的特征向量 `X`。这意味着 `Test-151` 混杂了“同配方变热处理内插”与“新配方外推”。
- **外部泛化集 `Gen-29`（29 条）**：
  1. **零配方重叠**：与 Dataset C（保留 4 位小数）共有基础配方数为 `0`，属于纯粹的**未见配方外推**；仅 4 个晶相活跃（`β-quartz s.s.` 14、`Li2Si2O5(LD)` 11、`β-spodumene` 5、`Li2SiO3(LM)` 5），标签基数 `{1: 23, 2: 6}`。
  2. **热处理为 0 的多组分样本**：索引 `14, 15, 16, 27, 28` 共 5 行热处理全为 `0`，但非 LAS 组分含量达 `13.0–24.0 wt%`——代表文献未报道热处理制度的多组分玻璃，而非 Dataset B 相图数据（必须通过 `is_ternary_phase_diagram` 特征加以区分）。
  3. **组分加和偏差**：Dataset C 组分加和范围为 `99.9333–100.0000 wt%`，而 `Gen-29` 为 `99.99–110.00 wt%`（第 4 行 `100.11 wt%`，第 17 行 `110.00 wt%`）。基线复现保持原始 `X_raw` 不变；后续特征工程在计算物理化学描述符前对 `wt%` 做行归一化。
  4. **编码细节**：`Gen-29` 表头为 UTF-8，但 `reference` 列含 GBK 字节（`Maier V, Müller G.`），读取时采用 `encoding="utf-8", encoding_errors="replace"` 以确保 46 个特征与目标列名与 `data_merged.csv` 严格一致。

---

## 3. 原论文工作流梳理与关键代码审计

通过克隆并审查论文 GitHub 仓库脚本 `(d) Machine Learning/5 algorithms_Optuna.py`、`(e) Generalization Testing/generalization test.py` 与 `(f) Prediction of crystalline phases in SciGlass/sciglass_predictions.py`，确认以下核心事实与代码缺陷：

1. **Optuna 训练集过拟合缺陷（Training-Set Memorization Bug）**：
   尽管论文正文第 2.2 节表述在训练集上使用 10 折交叉验证调优，但仓库实际运行脚本 `5 algorithms_Optuna.py` 中的 `rf_objective`、`cart_objective`、`knn_objective`、`mlp_objective` 与 `xgb_objective` 均直接在 `X_train` 上拟合模型并对 `X_train` 预测计算 `f1_score(Y_train, Y_pred, average='micro')`！这导致 Optuna 优化目标是**训练集记忆度**（必然选出 `max_depth=None, min_samples_split=2, min_samples_leaf=1` 的无约束过拟合树），在样本仅 `600` 条且存在噪声/极稀少晶相时极易削弱泛化能力。
2. **随机种子缺失与环境版本差异**：
   原脚本 `optuna.create_study(direction='maximize')` 未固定 `TPESampler` 种子，且 `XGBClassifier` 未固定 `random_state`；仓库内 `rf_model.pkl` 由 `scikit-learn 1.0.2` 序列化，无法在现代 `scikit-learn 1.10.0` 下直接反序列化。
3. **API 兼容最小补丁（`Baseline-Paper-Repro`）**：
   我们在 `src/run_baseline.py` 中严格复现原论文 5 个算法与 50 轮 Optuna 逻辑，仅做最小版本适配（Optuna 5.1.0 将 `suggest_loguniform` 替换为 `suggest_float(..., log=True)`；XGBoost 3.4.1 移除 `use_label_encoder=False` 并使用 `eval_metric='logloss'` + `random_state=42`；统一固定 `TPESampler(seed=42)`）。
4. **SciGlass 推理脚本列序错位（记录备查）**：
   仓库 `(f)` 中 `sciglass_predictions.py` 硬编码的 `targets` 顺序与 `data_merged.csv` 实际目标列顺序不一致（该脚本不参与本项目的有监督建模与评估）。

---

## 4. 基线复现与清洁基线量化对比（对应 `outputs/baseline_*`）

我们在统一指标体系（`src/metrics.py`）下同时运行了 **Paper-Repro（复现原论文流程）** 与 **Baseline-Clean（严格 5 折 `MultilabelStratifiedKFold` 交叉验证，无训练集记忆泄漏）**，全部结果保存于 `outputs/baseline_metrics.json`、`outputs/baseline_comparison.csv` 与 `outputs/baseline_per_class.csv`。

### 4.1 论文报告值（Table 1 / Table 2）与本地 `Baseline-Paper-Repro`、`Baseline-Clean` 横向对比

#### (a) `Test-151`（Dataset C 80:20 测试集，n=151）

| 模型 / 来源 | `subset_accuracy` ↑ | `hamming_loss` ↓ | `micro_f1` ↑ | `macro_f1_present` ↑ | `samples_f1` ↑ | `macro_pr_auc_present` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 论文 Table 1 — RF | 0.8609 | 0.0142 | 0.9234 | — | — | — |
| 论文 Table 1 — XGBoost | 0.8411 | 0.0153 | 0.9171 | — | — | — |
| 论文 Table 1 — CART | 0.8411 | 0.0183 | 0.9022 | — | — | — |
| 论文 Table 1 — KNN | 0.7947 | 0.0259 | 0.8603 | — | — | — |
| 论文 Table 1 — MLP | 0.7351 | 0.0265 | 0.8531 | — | — | — |
| **PaperRepro-RF** | **0.8609** | **0.0148** | **0.9210** | **0.8278** | **0.9159** | **0.9317** |
| PaperRepro-XGBoost | 0.8212 | 0.0173 | 0.9061 | 0.7029 | 0.8839 | 0.8913 |
| PaperRepro-CART | 0.8411 | 0.0183 | 0.9022 | 0.7892 | 0.8982 | 0.7405 |
| PaperRepro-KNN | 0.7947 | 0.0260 | 0.8603 | 0.7107 | 0.8555 | 0.7195 |
| PaperRepro-MLP | 0.7351 | 0.0270 | 0.8524 | 0.6599 | 0.8262 | 0.7401 |
| **Clean-RF-Default** | **0.8609** | **0.0148** | **0.9210** | **0.8055** | **0.9159** | **0.9324** |
| **Clean-RF-CVTuned** | **0.8543** | **0.0148** | **0.9205** | **0.8055** | **0.9137** | **0.9708** |

#### (b) `Gen-29`（外部未见泛化测试集，n=29，活跃标签数=4）

| 模型 / 来源 | `subset_accuracy` ↑ | `hamming_loss` ↓ | `micro_f1` ↑ | `macro_f1_present` ↑ | `samples_f1` ↑ | `macro_pr_auc_present` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 论文 Table 2 — RF | 0.7586 | 0.0265 | 0.8387 | — | — | — |
| 论文 Table 2 — XGBoost | 0.6207 | 0.0424 | 0.7778 | — | — | — |
| 论文 Table 2 — MLP | 0.5172 | 0.0557 | 0.7273 | — | — | — |
| 论文 Table 2 — KNN | 0.5172 | 0.0610 | 0.6462 | — | — | — |
| 论文 Table 2 — CART | 0.3793 | 0.0981 | 0.5747 | — | — | — |
| **PaperRepro-RF** | **0.8276** | **0.0212** | **0.8750** | **0.8433** | **0.8506** | **0.8601** |
| PaperRepro-XGBoost | 0.5172 | 0.0504 | 0.7324 | 0.8354 | 0.7241 | 0.9045 |
| PaperRepro-MLP | 0.4828 | 0.0584 | 0.7179 | 0.7639 | 0.7552 | 0.8349 |
| PaperRepro-KNN | 0.5172 | 0.0610 | 0.6462 | 0.5950 | 0.6552 | 0.6164 |
| PaperRepro-CART | 0.3793 | 0.0981 | 0.5747 | 0.6696 | 0.6126 | 0.5609 |
| **Clean-RF-Default** | **0.8621** | **0.0186** | **0.8923** | **0.8780** | **0.8851** | **0.8899** |
| **Clean-RF-CVTuned** | **0.8276** | **0.0212** | **0.8750** | **0.8433** | **0.8506** | **0.8933** |

#### (c) `Train-CV-5 (OOF)`（`Train-600` 内部 5 折交叉验证，诚实评估基准）

| 模型 | `subset_accuracy` ↑ | `hamming_loss` ↓ | `micro_f1` ↑ | `macro_f1_present` ↑ | `samples_f1` ↑ | `macro_pr_auc_present` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PaperRepro-RF (Train In-Sample) | 0.9917 | 0.0006 | 0.9965 | 0.9987 | 0.9839 | 1.0000 |
| PaperRepro-RF (CV-5 OOF) | 0.9050 | 0.0095 | 0.9486 | 0.9338 | 0.9382 | 0.9721 |
| **Clean-RF-Default (CV-5 OOF)** | **0.9067** | **0.0094** | **0.9493** | **0.9448** | **0.9388** | **0.9731** |
| **Clean-RF-CVTuned (CV-5 OOF)** | **0.9100** | **0.0087** | **0.9528** | **0.9541** | **0.9419** | **0.9748** |

---

## 5. 基线诊断结论与后续优化方向

1. **复现高度一致且解释了微小版本漂移**：
   `PaperRepro-RF` 在 `Test-151` 上精确复现了论文 `0.8609`（130/151）的 `subset_accuracy`；`PaperRepro-CART`、`PaperRepro-KNN`、`PaperRepro-MLP` 的 `Test-151` 与 `Gen-29` 指标亦与论文高度吻合（CART 和 KNN 在 `Gen-29` 四位小数完全一致）。RF/XGBoost 的细微差异源于 `scikit-learn 1.10.0` / `xgboost 3.4.1` 替代 `1.0.2` 以及固定了 Optuna `TPESampler(seed=42)`（`PaperRepro-RF` 选出 `n_estimators=55`，`Clean-RF-CVTuned` 选出 `n_estimators=128`，两者皆为无深度限制树）。
2. **揭示三大关键优化空间（供 Phase 1–3 重点突破）**：
   - **空间 1（概率排序极好但默认 0.5 阈值导致尾类 F1 塌陷）**：在 `Clean-RF-CVTuned` 上，`Test-151` 的 `macro_pr_auc_present` 高达 **`0.9708`**，但 `macro_f1_present` 仅为 **`0.8055`**！从 `outputs/baseline_per_class.csv` 可见：`LiAlSi3O8`（support=1）在 `Test-151` 上 `PR-AUC = 1.0000`，却因概率低于默认 `0.5` 而导致 `F1 = 0.0000`；`LiAlSi2O6`（support=1）`PR-AUC = 1.0000`，`F1 = 0.3333`；`Keatite`（support=3）`F1 = 0.5000`。这直接指向 **独立按标签建模（Binary Relevance / Classifier Chains）+ 概率校准 + OOF 按标签阈值优化**。
   - **空间 2（组分表征与跨机制泛化差距）**：RF 在 `Train-CV-5` 的 `micro_f1` 为 `0.9528`，在 `Test-151` 上降至 `0.9205`，在完全无配方重叠的 `Gen-29` 上降至 `0.8750–0.8923`。同时原特征未消除全零列、未对 `wt%` 做归一化（`Gen-29` 第 17 行总和 `110%`），且未表达决定晶相化学计量的 `mol%`、`NBO/T`、光学碱度及“非相图 HT=0”机制标志。
   - **空间 3（模型正则化与多标签相关性利用）**：原论文直接采用单棵无限深度的默认多输出 RF，既未能针对稀有晶相做独立分支与代价敏感正则化，也未利用晶相间的强共生/互斥关系（如 `Petalite–Li2Si2O5` 正相关、`β-spodumene–Li2SiO3` 负相关）。
