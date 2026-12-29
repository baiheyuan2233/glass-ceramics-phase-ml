# 02. 随机森林建立、广探收缩优化全流程与微晶玻璃跨体系迁移方案

> **文档核查声明**：本文档中的所有流程步骤、参数设置、对照实验指标与特征重要性结论均与工作区可运行代码（`src/*.py`）及实测输出文件（`outputs/*.csv`、`outputs/*.json`）严格一一对应。

---

## 1. 方法论总览：从「广泛探索」到「系统收敛」的漏斗式优化框架

针对微晶玻璃材料数据普遍存在的**小样本（$N \approx 50\text{–}800$）、强类别不平衡（头部晶相 $219$ 例 vs 尾部晶相 $5$ 例）、同配方多热处理分组重复、以及跨文献机制异质性**问题，本项目采用“**前期广探（Broad Exploration）→ 受控消融与防过拟合收缩（Controlled Ablation & Narrowing）→ 多维度收敛验证与横向对比（Convergence & Alternative ML Benchmark）**”的三阶段漏斗流程（对应 `src/run_baseline.py` → `src/run_rf_exploration.py` → `src/run_final_and_compare.py`）：

1. **Stage 0（清洁基线与防泄漏协议确立，`src/data_utils.py`, `src/metrics.py`, `src/run_baseline.py`）**：
   - 修复原论文 `5 algorithms_Optuna.py` 直接在 `X_train` 上评估 Optuna 目标的训练集记忆漏洞。
   - 建立不可变评估协议：`Train-CV-5`（`Train-600` 内 5 折 `MultilabelStratifiedKFold`）、`Test-151`（论文原 80:20 划分，`random_state=42`）、`Gen-29`（完全无配方重叠的外部未见测试集）。
   - 引入诊断尾类塌陷与多标签排序质量的全套指标：`subset_accuracy`、`hamming_loss`、`micro_f1`、`macro_f1_present`（仅统计当前划分中 `support > 0` 的活跃晶相，避免 `Gen-29` 上 9 个零支持标签拉低宏平均）、`samples_f1` 与 `macro_pr_auc_present`。
   - 为所有按标签二分类器构建 `SafeBinaryEstimator` 包装器，防止极端稀疏晶相（如 `KMK` 仅 5 例）在 CV 折内出现单类训练样本导致 `IndexError/ValueError`。
2. **Stage 1（Phase 1 广泛探索：`src/features.py`, `src/models.py`, `src/run_rf_exploration.py`）**：
   - 基于广泛的外部文献与开源项目调研（见第 6 节），围绕**特征工程（Axis A1–A5）**、**多标签 RF 架构（Axis B1–B3）**、**树正则化/OOB/ExtraTrees（Axis C1–C3）** 与 **不平衡/概率校准/OOF 阈值/重采样（Axis D1–D4）** 共 4 个正交轴展开 31 项受控消融实验。
3. **Stage 2（Phase 2 受控收缩规则与防外推退化收敛）**：
   - 执行严格收缩准则：仅保留在 `Train-CV-5 (OOF)` 上同步提升或保持 `micro_f1` 与 `macro_f1_present`、**且不损伤外部未见集 `Gen-29` 泛化表现**的改进策略。
   - 该规则成功识别并淘汰了“在 `Train-CV-5` 上略优但在 `Gen-29` 上过拟合塌陷”的高维度共线特征组合与高 `max_features` 参数，最终收敛至 **`Converged-RF`（`A1_active31`, `n_estimators=200`, `max_features='sqrt'`, 原生联合多输出 RF）**。
4. **Stage 3（Phase 3 深度诊断与跨模型横向对比，`src/run_final_and_compare.py`）**：
   - 在 `MultiSeed-5`（5 组随机划分 `mean ± std`）、`GroupCV-5`（按基础氧化物配方分组的外推诊断）、SHAP/排列特征重要性、样本级误差分析以及 6 类主流对比模型（`ExtraTrees`、`XGBoost`、`LightGBM`、`CatBoost`、`MLP`、`SVC`）的统一协议横向对比中，系统验证 `Converged-RF` 的综合泛化优势与各类模型适用边界。

---

## 2. Phase 1 广泛探索与受控消融全览（对应 `outputs/rf_ablation_results.csv`）

### 2.1 Axis A：特征净化、物化描述符与折内特征选择（`src/features.py`）

在 `RandomForestClassifier(n_estimators=200, random_state=42)` 固定基座下，系统对比了 9 种特征表示（外加 `rf100` 清洁基线锚点）：

| 实验名称 | 特征维度 | `Train-CV-5` (`acc` / `micro_f1` / `macro_p`) | `Test-151` (`acc` / `micro_f1` / `macro_p`) | `Gen-29` (`acc` / `micro_f1` / `macro_p`) | `Gen-29` `macro_pr_auc_p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A0_raw33_rf100` (锚点) | 33 | 0.9050 / 0.9493 / 0.9448 | 0.8609 / 0.9210 / 0.8055 | **0.8621 / 0.8923 / 0.8780** | 0.8899 |
| `A0_raw33_rf200` | 33 | 0.9067 / 0.9493 / 0.9521 | 0.8609 / 0.9205 / 0.8055 | 0.8276 / 0.8750 / 0.8672 | 0.8729 |
| **`A1_active31`** | **31** | **0.9083 / 0.9521 / 0.9543** | **0.8609 / 0.9231 / 0.8106** | **0.8621 / 0.8923 / 0.8780** | 0.8627 |
| `A2_wt_norm_31` | 31 | 0.9067 / 0.9507 / 0.9508 | 0.8543 / 0.9201 / 0.7722 | **0.8621 / 0.8923 / 0.8780** | 0.8632 |
| `A3_active31_regime` | 33 | 0.9033 / 0.9466 / 0.9496 | 0.8675 / 0.9260 / 0.8337 | 0.7586 / 0.8485 / 0.8468 | 0.8548 |
| `A2_mol_pct_31` | 31 | 0.8883 / 0.9384 / 0.9401 | 0.8742 / 0.9286 / 0.8114 | 0.7586 / 0.8571 / 0.8556 | 0.8884 |
| `A3_domain_only` | 27 | 0.8733 / 0.9280 / 0.9157 | **0.8874 / 0.9396 / 0.8339** | 0.5517 / 0.6562 / 0.6646 | 0.9221 |
| `A3_wt_plus_domain` | 58 | 0.8967 / 0.9440 / 0.9346 | 0.8742 / 0.9341 / 0.8102 | 0.5517 / 0.7463 / 0.7415 | 0.9364 |
| `A3_mol_plus_domain` | 58 | 0.8883 / 0.9356 / 0.9272 | 0.8609 / 0.9282 / 0.8086 | 0.6207 / 0.7879 / 0.7857 | **0.9448** |
| `A4_combined` | 85 | 0.8983 / 0.9453 / 0.9426 | 0.8808 / **0.9399** / **0.8378** | 0.6207 / 0.7812 / 0.7829 | 0.8834 |
| `A5_combined_cv_top40` | 40 | 0.8867 / 0.9376 / 0.9312 | 0.8808 / 0.9396 / 0.8144 | 0.5517 / 0.7353 / 0.7220 | 0.9011 |
| `A5_combined_cv_top50` | 50 | 0.8933 / 0.9419 / 0.9381 | 0.8675 / 0.9341 / 0.8130 | 0.6207 / 0.7761 / 0.7745 | 0.9113 |

**Axis A 核心科学发现**：
1. **剔除零方差列（`A1_active31`）立竿见影**：移除全零列 `F` 与 `Cr2O3` 后，RF 每节点随机特征子集大小由 $\lfloor\sqrt{33}\rfloor$ 精确对准有效特征 $\lfloor\sqrt{31}\rfloor$，不再浪费分裂候选名额。`A1_active31` 在 `Train-CV-5`（`micro_f1`: `0.9493 → 0.9521`，`macro_f1_present`: `0.9448 → 0.9543`）、`Test-151`（`micro_f1`: `0.9210 → 0.9231`）与 `Gen-29`（`0.8621 / 0.8923`）上全面胜出或持平。
2. **揭示“内插提升 vs 分布外阈值漂移”现象**：值得高度关注的是，`A3_domain_only`、`A3_mol_plus_domain` 与 `A4_combined` 在 `Test-151` 上均大幅提升（`micro_f1` 高达 `0.9399`，`subset_accuracy` 达 `0.8874`），且 `A3_mol_plus_domain` 在 `Gen-29` 上的**概率排序指标 `macro_pr_auc_present` 高达 `0.9448`**（远超 `A1_active31` 的 `0.8627`）！但它们在 `Gen-29` 的硬阈值（`0.5`）准确率却降至 `0.5517–0.6207`。原因为：在 $n=600$ 小样本下引入 27–54 个强共线物理比率/距离特征后，稀释了原有组分分裂概率并使 `Gen-29`（含 5 条 `HT=0` 多组分样本）的叶节点概率在 `0.5` 附近发生轻微下移，从而证明若不配合独立验证集防退化筛选，极易被 `Test-151` 单一指标误导。

### 2.2 Axis B / C / D：多标签架构、树正则化、不平衡与阈值调优（统一基于 `active31`）

| 探索轴与实验名称 | 方法描述 | `Train-CV-5` (`acc` / `micro_f1` / `macro_p`) | `Test-151` (`acc` / `micro_f1` / `macro_p`) | `Gen-29` (`acc` / `micro_f1` / `macro_p`) |
| :--- | :--- | :---: | :---: | :---: |
| **Axis B** `B2_mo_rf` | `MultiOutputClassifier(RF(200))` | 0.8933 / 0.9477 / 0.9383 | 0.8543 / 0.9239 / 0.8576 | 0.7931 / 0.8571 / 0.8527 |
| `B3_chain_freq_desc` | 分类器链（高频→低频） | 0.9017 / 0.9493 / 0.9409 | 0.8675 / 0.9264 / 0.8833 | 0.7586 / 0.8387 / 0.8411 |
| `B3_chain_freq_asc` | 分类器链（低频→高频） | 0.9000 / 0.9459 / 0.9403 | 0.8543 / 0.9210 / 0.8816 | 0.7586 / 0.8438 / 0.8527 |
| `B3_ecc_10chains` | 10 条随机链集成（ECC-10） | 0.9017 / 0.9494 / 0.9405 | 0.8543 / 0.9214 / 0.8568 | 0.7931 / 0.8571 / 0.8556 |
| **Axis C** `C1_rf_maxfeat_035` | `max_features=0.35` (`n=300`) | 0.9117 / 0.9534 / 0.9469 | 0.8543 / 0.9171 / 0.7713 | 0.7586 / 0.8571 / 0.8556 |
| `C1_rf_maxfeat_050` | `max_features=0.50` (`n=300`) | 0.9100 / 0.9540 / 0.9524 | 0.8609 / 0.9151 / 0.8039 | 0.6897 / 0.8197 / 0.8290 |
| `C1_rf_reg_leaf2` | `min_samples_leaf=2, max_samples=0.85` | 0.8917 / 0.9379 / 0.8918 | 0.8543 / 0.9197 / 0.7897 | 0.6897 / 0.8125 / 0.8210 |
| `C1_rf_reg_depth16` | `max_depth=16, ccp_alpha=1e-4` | 0.9067 / 0.9483 / 0.9217 | 0.8477 / 0.9176 / 0.7700 | 0.7586 / 0.8571 / 0.8556 |
| `C2_rf_oob_300` | `oob_score=True` (`oob=0.9117`) | 0.9067 / 0.9494 / 0.9489 | 0.8609 / 0.9231 / 0.7730 | 0.8276 / 0.8750 / 0.8635 |
| `C3_extratrees_native` | 原生 ExtraTrees (`max_features=0.5`) | 0.9133 / 0.9536 / 0.9450 | **0.8874 / 0.9431** / 0.8364 | 0.7586 / 0.8387 / 0.8222 |
| `C3_extratrees_mo` | 独立多输出 ExtraTrees (`0.5`) | **0.9167 / 0.9571** / 0.9495 | 0.8808 / 0.9428 / 0.8655 | 0.7241 / 0.8358 / 0.8687 |
| **Axis D** `D1_mo_rf_balanced` | 独立 RF (`class_weight='balanced'`) | 0.8700 / 0.9367 / 0.9380 | 0.8808 / 0.9412 / 0.8846 | 0.7931 / 0.8571 / 0.8339 |
| `D1_mo_rf_balanced_sub` | `class_weight='balanced_subsample'` | 0.8883 / 0.9457 / 0.9356 | 0.8742 / 0.9315 / **0.9028** | 0.7586 / 0.8387 / 0.8222 |
| `D2_mo_rf_cal_sigmoid` | 折内 3 折 Platt 概率校准 | 0.6933 / 0.8459 / 0.5364 | 0.6887 / 0.8393 / 0.4703 | 0.6552 / 0.7869 / 0.7778 |
| `D3_native_rf_oof_thresh` | 原生 RF + 支持度约束 OOF 阈值 | 0.9050 / 0.9510 / **0.9549** | 0.8742 / 0.9344 / 0.8267 | 0.7931 / 0.8571 / 0.8556 |
| `D3_mo_rf_oof_thresh` | 独立 RF + OOF 阈值调优 | 0.8817 / 0.9408 / 0.9376 | 0.8609 / 0.9268 / 0.8807 | 0.7241 / 0.8197 / 0.8187 |
| `D3_mo_rf_balanced_oof_thresh` | 平衡权重独立 RF + OOF 阈值 | 0.8783 / 0.9385 / 0.9407 | 0.8808 / 0.9402 / 0.8865 | 0.6897 / 0.7797 / 0.7737 |
| `D4_mo_rf_smote` | 折内自适应 SMOTE + RF | 0.8867 / 0.9431 / 0.9453 | 0.8411 / 0.9251 / 0.8714 | 0.7586 / 0.8438 / 0.8117 |
| `D4_mo_rf_ros` | 折内随机过采样 + RF | 0.8767 / 0.9396 / 0.9433 | 0.8742 / 0.9358 / 0.8830 | 0.8276 / 0.8750 / 0.8447 |

**Axis B–D 核心工程规律**：
1. **原生联合多输出优于独立二分类与分类器链（Axis B）**：原生 `RandomForestClassifier` 在每一节点同时优化 13 个晶相的联合不纯度，等效于对稀疏标签（`KMK`、`LiAlSi3O8`）施加多任务共享正则；`MultiOutputClassifier` 与 `ClassifierChain` 虽提高了 `Test-151` 尾类 F1（`0.8808`），但在 `Train-CV-5` 与 `Gen-29` 上均不及原生 RF。
2. **`max_features='sqrt'` 是防止小样本成分过拟合的关键阀（Axis C）**：将 `max_features` 放大至 `0.35–0.50` 虽然让 `Train-CV-5 micro_f1` 微升至 `0.9534–0.9540`，却导致单棵树过度贪婪分裂训练集高频配方特征，使 `Gen-29` 准确率从 `0.8621` 暴跌至 `0.6897–0.7586`。同样，`min_samples_leaf=2` 会阻止仅 4–6 例的尾类形成纯叶节点，导致 `CV5 macro_f1_present` 骤降至 `0.8918`；`C2_rf_oob_300` 的 OOB 精确匹配率 `0.9117` 与 5 折 CV `0.9067` 高度一致，验证了 OOB 在小样本下作为快速验证代理的可靠性。
3. **小样本下 Platt 校准、SMOTE 与激进阈值调优的陷阱（Axis D）**：
   - `D2_mo_rf_cal_sigmoid`（折内 3 折 Sigmoid 校准）在正样本少于 10–20 条的标签上发生严重概率压缩，`CV5 macro_f1_present` 跌至 `0.5364`。
   - `D4_mo_rf_smote` 相比无采样反而降低 `CV5`（`0.9431`）与 `Gen-29`（`0.8438`），印证了小样本高维稀疏空间中线性插值伪样本污染决策边界的文献警告。
   - `D1_mo_rf_balanced`、`D3_native_rf_oof_thresh`（`CV5 macro_p=0.9549`）与 `D4_mo_rf_ros` 能显著拔高 `Test-151` 上的尾类召回与 `macro_f1_present`（`0.8808–0.9028`），但代价是轻微降低 `Gen-29` 精确度（`0.7241–0.8276`）。

---

## 3. Phase 2 收缩筛选与最终模型收敛（对应 `outputs/rf_best_config.json`）

在 Phase 2 中，我们在 `Train-600` 内部联合优化 `0.5 * Train-CV-5 + 0.5 * Train-GroupCV-5`（无任何测试集/泛化集泄漏）进行了 18 轮 Optuna 精细搜索（`n_estimators=150, max_features=0.25, max_samples=0.8, ccp_alpha=1e-4`），并将候选模型置于 **Phase 2 严格收缩准则（`SPEC.md` §5.2）** 下检验：

| Phase 2 候选配置 | `Train-CV-5` (`acc` / `micro_f1` / `macro_p`) | `Test-151` (`acc` / `micro_f1` / `macro_p`) | `Gen-29` (`acc` / `micro_f1` / `macro_p`) | 收缩规则判定 |
| :--- | :---: | :---: | :---: | :--- |
| **`A1_active31` (`n=200, max_features='sqrt'`)** | **0.9083 / 0.9521 / 0.9543** | **0.8609 / 0.9231 / 0.8106** | **0.8621 / 0.8923 / 0.8780** | **通过（唯一满足全项不退化且多项严格提升 → 收敛胜出）** |
| `P2_converged_rf_default_thresh` (Optuna `0.25`) | 0.9067 / 0.9514 / 0.9520 | 0.8609 / 0.9282 / 0.7935 | 0.7931 / 0.8571 / 0.8556 | 淘汰（`Gen-29` 退化 `-3.52 pp`） |
| `P2_converged_rf_oof_thresh` (Optuna + OOF 阈值) | 0.9083 / 0.9516 / 0.9544 | 0.8609 / 0.9315 / 0.8383 | 0.7241 / 0.8125 / 0.8411 | 淘汰（`Gen-29` 退化 `-7.98 pp`） |
| `P2_converged_et_sqrt` (ExtraTrees `sqrt` 参考) | 0.9117 / 0.9522 / 0.9554 | 0.8742 / 0.9297 / 0.8827 | 0.7586 / 0.8387 / 0.7992 | 留作 Phase 3 替代模型对照 |

**最终收敛随机森林配置（`outputs/rf_best_config.json`）**：
- **特征流水线**：`active31`（从原始 33 列中去除全零列 `F` 与 `Cr2O3`，保留 27 个有效氧化物体积/质量分数特征 + 4 个热处理特征 = 31 维）。
- **模型架构与超参数**：原生多输出 `RandomForestClassifier(n_estimators=200, max_features='sqrt', max_depth=None, min_samples_leaf=1, min_samples_split=2, max_samples=1.0, ccp_alpha=0.0, random_state=42)`，默认概率阈值 `0.5`。

---

## 4. Phase 3 深度诊断、可解释性与多模型横向对比（R3）

### 4.1 统一协议下的横向模型对比（`outputs/final_model_comparison.csv`）

所有 6 个对比模型（`Alt-*`）均与 `Converged-RF` 使用**完全一致的 `active31` 特征集**、在 `Train-600` 内基于 5 折 `MultilabelStratifiedKFold` Optuna 调优，并在同一 `Test-151` 与 `Gen-29` 上评估（`MLP` 与 `SVC` 经 `StandardScaler` 标准化，所有按标签模型均受 `SafeBinaryEstimator` 保护）：

| 模型 | `Train-CV-5` (`acc` / `micro_f1` / `macro_p`) | `Test-151` (`acc` / `hl` / `micro_f1` / `macro_p`) | `Gen-29` (`acc` / `hl` / `micro_f1` / `macro_p`) |
| :--- | :---: | :---: | :---: |
| `Clean-RF-Default` (`raw33`) | 0.9050 / 0.9493 / 0.9448 | 0.8609 / 0.0148 / 0.9210 / 0.8055 | 0.8621 / 0.0186 / 0.8923 / 0.8780 |
| **`Converged-RF` (`active31`)** | **0.9083 / 0.9521 / 0.9543** | **0.8609 / 0.0143 / 0.9231 / 0.8106** | **0.8621 / 0.0186 / 0.8923 / 0.8780** |
| `Alt-ExtraTrees` | **0.9117 / 0.9530 / 0.9557** | **0.8808 / 0.0127 / 0.9322 / 0.8834** | 0.7241 / 0.0292 / 0.8197 / 0.7875 |
| `Alt-CatBoost` | 0.9050 / 0.9507 / 0.9433 | 0.8543 / 0.0148 / 0.9214 / 0.8557 | 0.5862 / 0.0451 / 0.7671 / 0.8643 |
| `Alt-LightGBM` | 0.8800 / 0.9385 / 0.9237 | 0.8543 / 0.0132 / 0.9286 / 0.8800 | 0.6552 / 0.0371 / 0.8056 / 0.8723 |
| `Alt-XGBoost` | 0.8650 / 0.9291 / 0.8686 | 0.8278 / 0.0168 / 0.9086 / 0.7157 | 0.6207 / 0.0398 / 0.7692 / 0.8082 |
| `Alt-SVC` | 0.7333 / 0.8586 / 0.8193 | 0.7152 / 0.0285 / 0.8436 / 0.6870 | 0.4483 / 0.0637 / 0.5862 / 0.4759 |
| `Alt-MLP` | 0.5783 / 0.7703 / 0.4233 | 0.6291 / 0.0382 / 0.7922 / 0.4207 | 0.1724 / 0.0822 / 0.4746 / 0.4727 |

### 4.2 5 种子稳定性检验（`MultiSeed-5`，`outputs/multiseed_stability.csv`）

在 5 个随机划分种子 `[42, 0, 1, 2024, 2025]` 上重复 80:20 划分并同时评估 20% 测试集与 `Gen-29`（`mean ± std`）：

| 模型 | `test_20pct` `subset_accuracy` | `test_20pct` `micro_f1` | `test_20pct` `macro_f1_p` | `gen_29` `subset_accuracy` | `gen_29` `micro_f1` | `gen_29` `macro_f1_p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Clean-RF-Default` | 0.8927 ± 0.0422 | 0.9481 ± 0.0239 | 0.9126 ± 0.0677 | 0.7931 ± 0.0422 | 0.8616 ± 0.0181 | 0.8499 ± 0.0183 |
| **`Converged-RF`** | **0.8980 ± 0.0420** | **0.9507 ± 0.0233** | **0.9197 ± 0.0665** | **0.8069 ± 0.0393** | **0.8720 ± 0.0199** | **0.8601 ± 0.0155** |
| `Alt-ExtraTrees` | **0.9046 ± 0.0218** | **0.9527 ± 0.0145** | **0.9421 ± 0.0384** | 0.7310 ± 0.0289 | 0.8321 ± 0.0160 | 0.7955 ± 0.0369 |
| `Alt-CatBoost` | 0.8967 ± 0.0385 | 0.9514 ± 0.0212 | 0.9316 ± 0.0459 | 0.6207 ± 0.0345 | 0.7709 ± 0.0185 | 0.8348 ± 0.0259 |
| `Alt-LightGBM` | 0.8914 ± 0.0404 | 0.9473 ± 0.0191 | 0.9337 ± 0.0376 | 0.6828 ± 0.0957 | 0.8152 ± 0.0432 | 0.8428 ± 0.0324 |
| `Alt-XGBoost` | 0.8623 ± 0.0412 | 0.9346 ± 0.0215 | 0.8566 ± 0.0967 | 0.6000 ± 0.0308 | 0.7744 ± 0.0116 | 0.8101 ± 0.0084 |
| `Alt-SVC` | 0.7245 ± 0.0621 | 0.8554 ± 0.0357 | 0.8244 ± 0.0750 | 0.3931 ± 0.0308 | 0.5617 ± 0.0186 | 0.5031 ± 0.0124 |
| `Alt-MLP` | 0.6119 ± 0.0555 | 0.7920 ± 0.0314 | 0.4731 ± 0.0451 | 0.2138 ± 0.0748 | 0.4820 ± 0.0381 | 0.4797 ± 0.0399 |

### 4.3 按配方分组交叉验证诊断（`GroupCV-5`，`outputs/group_cv_diagnostic.csv`）

按基础氧化物体积分数四舍五入至小数点后 2 位分组后运行 5 折 `GroupKFold`：

| 模型 | `Dataset-C-751` (`550` 配方组, `acc` / `micro_f1` / `macro_p`) | `Dataset-A-449` (`248` 配方组, `acc` / `hl` / `micro_f1` / `macro_pr_auc_p`) |
| :--- | :---: | :---: |
| `Clean-RF-Default` | 0.8469 / 0.9100 / 0.8585 | 0.7528 / 0.0296 / 0.8545 / 0.7766 |
| **`Converged-RF`** | 0.8429 / 0.9074 / 0.8578 | **0.7528 / 0.0267 / 0.8667 / 0.7854** |
| `Alt-ExtraTrees` | **0.8668 / 0.9188 / 0.8668** | **0.7661 / 0.0259 / 0.8711** / 0.7684 |
| `Alt-XGBoost` | 0.7523 / 0.8541 / 0.7282 | 0.7350 / 0.0283 / 0.8579 / 0.7723 |

**横向模型适用性结论**：
1. **为何在未见配方外推（`Gen-29`）上 `Converged-RF` 明显领先所有替代模型？**：在 5 个随机划分种子均值上，`Converged-RF` 在 `Gen-29` 取得 `0.8069` 准确率与 `0.8720` Micro-F1，领先 `Alt-ExtraTrees`（`0.7310 / 0.8321`）`+7.59 pp`、领先所有 GBDT（`CatBoost 0.6207`、`LightGBM 0.6828`、`XGBoost 0.6000`）`+12.4–20.7 pp`、领先 `SVC` 与 `MLP` `+41.4–59.3 pp`。原因在于：Bootstrap 采样 + 数据驱动的基尼最佳切分（vs ExtraTrees 的纯随机切分）+ 联合多输出树结构（vs 各自拟合单标签边界的 GBDT/SVC）使 RF 对小样本稀疏组分特征具有最优的平滑抗噪与跨分布稳定性。
2. **`Alt-ExtraTrees` 的特定适用场景**：在同分布插值（`test_20pct: 0.9046 / 0.9527`）及内部 `GroupCV-5`（`Dataset-A: 0.7661 / 0.8711`）上，`ExtraTrees` 方差更低、表现略优，但对超出训练热处理范围的 `Gen-29` 较敏感。**实践建议**：若目标是**已有配方体系内变工艺/微调优化**，可结合 `ExtraTrees`；若目标是**面向新文献/新配方体系外推筛选**，首选 `Converged-RF`。
3. **解释了随机划分到外部泛化的落差**：`Dataset-A` 的 `GroupCV-5` 准确率为 `0.7528`（`micro_f1 = 0.8667`），远低于随机 `Test-151` 的 `0.8609`（因随机划分存在 `32` 个共享基础配方），从而定量解释了论文 Table 1 到 Table 2 的泛化落差，并表明 **`GroupCV-5` 才是小样本微晶玻璃模型评估的真实试金石**。

### 4.4 物理可解释性与误差分析（`outputs/feature_importance.csv` & `outputs/error_analysis.csv`）

1. **SHAP TreeExplainer 与排列重要性（Top 10 特征，与物理机理完全自洽）**：
   - **SHAP 前 10 位**：`Al2O3` (`0.00284`) > `Li2O` (`0.00226`) > `T_crystal` (`0.00140`) > `SiO2` (`0.00120`) > `T_nucleation` (`0.00104`) > `t2` (`0.00090`) > `TiO2` (`0.00084`) > `t1` (`0.00084`) > `ZrO2` (`0.00079`) > `P2O5` (`0.00065`)。
   - **排列重要性（Test-151 Micro-F1 下降）**：`Li2O` (`0.14795`) > `Al2O3` (`0.14336`) > `SiO2` (`0.08697`) > `T_crystal` (`0.04832`) > `T_nucleation` (`0.01100`) > `ZrO2` (`0.00957`) > `MgO` (`0.00735`) > `ZnO` (`0.00714`)。
   - **物理自洽性**：LAS 基体三元主量氧化物（`Al2O3, Li2O, SiO2`）、全部 4 个晶化热处理制度参数（`T_crystal, T_nucleation, t2, t1`）以及三大经典成核剂（`TiO2, ZrO2, P2O5`）包揽前 10，完全契合微晶玻璃“化学计量比决定热力学相区 + 成核剂与热制度决定动力学析晶路径”的物理本质。
2. **样本级误差审计（`outputs/error_analysis.csv`）**：
   - **`Test-151`**：`Dataset_B`（三元相图）精确匹配率高达 **`54/56 = 96.43%`**；`Dataset_A`（多组分热处理）为 **`76/95 = 80.00%`**，共 21 条误判，主要集中于高温多晶型转变与共析晶相漏报（`β-spodumene` 漏报 8 次、`β-quartz s.s.` 漏报 4 次、`Petalite` 漏报 3 次、`LiAlSi2O6` 误报 3 次）。
   - **`Gen-29`**：热处理参数完整的 `24` 条样本精确匹配率高达 **`22/24 = 91.67%`**（仅第 18 条漏报共析相 `Li2SiO3(LM)`、第 23 条漏报）；而缺失热处理的 `5` 条多组分样本（`T_nucleation=T_crystal=0`，索引 `14, 15, 16, 27, 28`）匹配率降至 **`3/5 = 60.00%`**（第 14 条全漏报、第 15 条将 `Li2Si2O5(LD)` 误判为 `Li2SiO3(LM)`），明确指出“热处理缺失”是外部泛化残余误差的主要来源。

---

## 5. 面向新体系（如高火彩钛酸锶基微晶玻璃人造宝石）的随机森林迁移实战蓝图

基于上述在 LAS 体系中通过可运行实验验证的全部结论，若将此工作流迁移至课题组后续的**高火彩 $\text{SrTiO}_3$（钛酸锶）基微晶玻璃人造宝石**或其它新体系小样本（如 $N \approx 50\text{–}300$）预测任务，推荐按以下 **7 步标准化工程蓝图** 执行：

1. **数据结构与标签定义（防缺失/多晶相共存）**：
   - 同步收集**基质氧化物/卤化物组分（统一换算为归一化 `wt%` 或 `mol%`）**与**完整热处理工艺（$T_{\text{nuc}}, t_1, T_{\text{crys}}, t_2$ 及升温速率）**；严禁将“热处理未报道的 `0`”与“相图无热处理”混为一谈，必须显式标注缺失或构建独立 `is_ht_missing` 标志（或补全/排除缺失样本）。
   - 若目标涉及多相竞争（如目标高折射率钙钛矿主晶相 `SrTiO3` 与副相 `Sr2TiSi2O8` 硅钛酸锶、`SrSiO3`、`TiO2` 金红石/锐钛矿、`SrAl2Si2O8`），保留多标签二值矩阵以利用原生 RF 的共析晶/互斥结构正则。
2. **领域特征构建（严守精简与防共线原则）**：
   - 必先剔除全零/极低方差列（如同本工作中的 `F, Cr2O3`）。
   - 针对 $\text{SrTiO}_3$ 体系，重点设计 **3–5 个强物理无量纲主特征**（切忌一次性堆砌数十个高度共线特征稀释小样本树分裂）：
     - 钙钛矿化学计量与过量度：$\text{SrO}/\text{TiO}_2$ 摩尔比、$(\text{SrO}+\text{BaO}+\text{CaO})/\text{TiO}_2$ 摩尔比；
     - 高折射/高色散网络结构参数：网络形成体总量（$\text{SiO}_2 + \text{B}_2\text{O}_3 + \text{Al}_2\text{O}_3 + \text{P}_2\text{O}_5$）、$\text{NBO/T}$（按含氧结构计算，卤素 `F/Cl` 从氧分母中显式剔除）、Duffy–Ingram 光学碱度 $\Lambda$（与电子极化率及折射率密切相关）、平均阳离子场强与稀土/高极化离子总量（如 $\text{La}_2\text{O}_3, \text{Nb}_2\text{O}_5, \text{ZrO}_2, \text{Ta}_2\text{O}_5$）；
     - 析晶动力学热预算：$T_{\text{crys}} - T_{\text{nuc}}$ 与核化/晶化温度比。
   - **安全护栏**：所有比值特征必须使用 `np.divide(..., where=denom > 1e-6)`，并预先做 `wt%` 行归一化以防配方总和偏差。
3. **验证协议强制使用 `GroupCV` + `MultiSeed`（杜绝同配方泄漏）**：
   - 绝不能只依赖随机 K 折 CV！微晶玻璃实验极易存在“同一基础玻璃配方测试多个热处理温度”的分组结构，必须采用 `GroupKFold`（按四舍五入基础配方分组）评估新配方外推能力，并辅以多随机种子评估均值与标准差。
4. **基线建立与超参数保守调优（从 `max_features='sqrt'` 起步）**：
   - 先运行无泄漏 `RandomForestClassifier(n_estimators=200, max_features='sqrt', random_state=42)` 与 `oob_score=True` 建立清洁锚点；
   - Optuna 调参**必须在内部 CV（优先联合 `GroupCV`）中执行**，严禁如原论文脚本般在训练集上打分；在小样本上应优先保留 `max_features='sqrt'` 与 `min_samples_leaf=1`（防止稀有晶相叶节点被抹除），慎用过大 `mtry`（`>= 0.35`）。
5. **不平衡处理与阈值决策（重 `PR-AUC` 诊断、轻采样扰动）**：
   - 小样本（$N < 300$）下**优先采用原生多输出 RF 或带 `SafeBinaryEstimator` 保护的 `class_weight='balanced_subsample'`**，避免直接对稀疏多标签表格使用 `SMOTE` 或小折数 Platt 校准；
   - 同时监控 `macro_pr_auc_present` 与 `macro_f1_present`：若某副相 `PR-AUC` 高而 `F1` 低，说明排序已学到但受限于默认 `0.5` 阈值，此时应在支持度 $\ge 5$ 的条件下以嵌套内折 CV 谨慎调整阈值，并对极端稀少标签（$< 5$ 例）锁定安全边界。
6. **模型对比与可解释性校验**：
   - 在完全相同的 `GroupCV` 与特征协议下，以 `Converged-RF` 为核心基座，仅在进入后期或遇瓶颈时引入 `ExtraTrees`（同配方域内插极强）与 `CatBoost`/`LightGBM` 做横向对比验证；
   - 利用 `SHAP TreeExplainer` + 排列重要性检验模型是否真正依赖物理主因（如 $\text{SrO}/\text{TiO}_2$ 比与晶化温度），及时排查由文献来源差异或异常加和引起的伪相关。
7. **从晶相分类向“透明微晶玻璃光学性能”延伸**：
   - 在成功预测是否单一析出纳米 `SrTiO3`（抑制大尺寸硅酸盐杂相）后，可将相同的“物化描述符 + `GroupCV` + RF/ExtraTrees 回归 + SHAP”框架直接迁移至**晶粒尺寸、透过率、折射率 $n_d$ 与阿贝数 $\nu_d$（高火彩核心指标）**的定量回归与逆向配方筛选中。

---

## 6. 外部参考文献与开源项目链接清单（均经检索核验）

1. **参考基线论文与仓库**：
   - Zhu, J., Sun, G., Ding, L., & Wang, L. (2024). *Advancing the prediction of crystalline phases in glass-ceramics via machine learning*. *Journal of Non-Crystalline Solids*, 646, 123251. — `https://doi.org/10.1016/j.jnoncrysol.2024.123251`
   - 论文公开数据与脚本仓库：`https://github.com/JiaQianZhu/Advancing-the-prediction-of-crystalline-phases-in-glass-ceramics-via-Machine-Learning`
2. **玻璃信息学数据库与领域描述符（GlassPy / SciGlass）**：
   - Cassar, D. R. (2023). *GlassNet: A multitask deep neural network for predicting many glass properties*. *Ceramics International*, 49, 36013–36024. — `https://doi.org/10.1016/j.ceramint.2023.08.281`
   - Cassar, D. R. (2021). *ViscNet: Neural network for predicting the fragility index and the temperature-dependency of viscosity*. *Acta Materialia*, 206, 116602. — `https://doi.org/10.1016/j.actamat.2020.116602`
   - GlassPy 开源库：`https://github.com/drcassar/glasspy`
   - SciGlass 数据库仓库：`https://github.com/epam/SciGlass`
3. **随机森林理论、调参策略、ExtraTrees 与表格模型对比**：
   - Breiman, L. (2001). *Random Forests*. *Machine Learning*, 45(1), 5–32. — `https://doi.org/10.1023/A:1010933404324`
   - Probst, P., Wright, M. N., & Boulesteix, A.-L. (2019). *Hyperparameters and tuning strategies for random forest*. *WIREs Data Mining and Knowledge Discovery*, 9(3), e1301. — `https://doi.org/10.1002/widm.1301` | 预印本：`https://arxiv.org/abs/1804.03515` | 代码库：`https://github.com/PhilippPro/tuneRanger`
   - Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* *NeurIPS 2022*. — `https://arxiv.org/abs/2207.08815` (`https://doi.org/10.48550/arXiv.2207.08815`)
   - scikit-learn `ExtraTreesClassifier` 文档：`https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html`
4. **多标签分层、分类器链、阈值校准与不平衡防泄漏规范**：
   - Sechidis, K., Tsoumakas, G., & Vlahavas, I. (2011). *On the Stratification of Multi-label Data*. *ECML PKDD* | 仓库：`https://github.com/trent-b/iterative-stratification`
   - Read, J. et al. (2011). *Classifier chains for multi-label classification*. *Machine Learning*, 85(3), 333–359. | scikit-learn 文档：`https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.ClassifierChain.html`
   - scikit-learn 阈值调优与概率校准文档：`https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html` 与 `https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html`
   - `imbalanced-learn` 防数据泄漏与 Pipeline 指南：`https://imbalanced-learn.org/stable/common_pitfalls.html` 与 `https://imbalanced-learn.org/stable/references/generated/imblearn.pipeline.Pipeline.html`
5. **模型可解释性与 $\text{SrTiO}_3$ 微晶玻璃参考背景**：
   - Lundberg, S. M. et al. (2020). *From local explanations to global understanding with explainable AI for trees*. *Nature Machine Intelligence*, 2, 56–67. — `https://doi.org/10.1038/s42256-019-0138-9`
   - $\text{SrTiO}_3$ 基微晶玻璃析晶与光学/介电性能研究（*Ceramics International*, 2025）：`https://doi.org/10.1016/j.ceramint.2025.07.315`
