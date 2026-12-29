# glass-ceramics-phase-ml

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-16181D?style=flat-square&logo=python&logoColor=EAE5DC" alt="Python" />
  <img src="https://img.shields.io/badge/Task-Multi--Label%20Phase%20Prediction-16181D?style=flat-square" alt="Multi-Label Phase Prediction" />
  <img src="https://img.shields.io/badge/Dataset-Zhu%20et%20al.%202024-16181D?style=flat-square" alt="Zhu et al. 2024" />
</p>

基于东华大学微晶玻璃晶相预测论文公开数据集的系统性模型审计、泄漏修复与多范式机器学习优化工程（聚焦 **13 类微晶玻璃主晶相多标签预测**与跨配方外部泛化 `Gen-29`）。

---

## 参考与基线来源（Reference & Attribution）

- **参考论文**：Zhu, J., Sun, G., Ding, L., & Wang, L. (2024). *Advancing the prediction of crystalline phases in glass-ceramics via machine learning*. *Journal of Non-Crystalline Solids*, 646, 123251. DOI: `10.1016/j.jnoncrysol.2024.123251`
- **开源数据与基线仓库**：[`JiaQianZhu/Advancing-the-prediction-of-crystalline-phases-in-glass-ceramics-via-Machine-Learning`](https://github.com/JiaQianZhu/Advancing-the-prediction-of-crystalline-phases-in-glass-ceramics-via-Machine-Learning)
- 本仓库 `data/raw/` 仅包含上述论文公开的 `data_merged.csv`（751 条样本）与 `data_generalization_test.csv`（29 条外部泛化样本），未包含任何未公开课题组实验数据或论文原文 PDF。

---

## 本项目独立完成的工作

1. **基线代码审计与泄漏问题定位（`docs/01_data_and_baseline_summary.md`）**
   - 审计原论文 `5 algorithms_Optuna.py` 发现其 Optuna 目标函数直接在训练集上拟合与评估（导致过拟合与随机种子未固定）；
   - 梳理 Dataset A（多组分微晶玻璃，449 条）与 Dataset B（三元相图数字化点，302 条）的双机制隔离特性，以及 `Train-600 / Test-151` 之间存在的同配方重叠问题 vs `Gen-29` 零重叠纯外推特性。
2. **物理化学特征工程与双机制路由（`src/features*.py`, `src/direction_a*.py`）**
   - 引入 `wt%` 行归一化、`is_ternary_phase_diagram` 机制识别、热处理工艺交互与化学计量比/晶体化学特征；
   - 开展多轮特征消融、斜交/旋转随机森林、级联森林、叶节点近邻与稀有晶相专家模型实验。
3. **表格大模型与 GBDT 多范式基准 + Stacking 融合（`src/direction_b*.py`, `src/stacking_v3.py`, `src/calibration_v3.py`）**
   - 在严格 GroupCV 零泄漏协议下系统对比 **TabPFN、TabICL、RealMLP、TabM、ExtraTrees、CatBoost、LightGBM、XGBoost**；
   - 构建 `SimplexBlend` 与 `Regime-Aware Logit Stacking` 融合与阈值校准流程，所有实验指标与消融日志完整归档于 `outputs/` 与 `docs/`。

---

## 目录结构

```text
glass-ceramics-phase-ml/
├── data/raw/             # 论文公开数据集与 Schema 说明
├── docs/                 # 01–04 阶段基线审计、工作流、消融与总结文档
├── src/                  # 特征工程、Direction A (RF变体)、Direction B (表格SOTA)、Stacking 与校准代码
├── outputs/              # 消融对比 CSV/JSON/MD 报表与公开集 OOF 预测结果
├── tests/                # 零泄漏与工件完整性回归测试
├── requirements.txt
└── requirements_sota.txt
```

## 环境与测试

```bash
pip install -r requirements.txt
# 如需运行 TabPFN / TabICL / CatBoost 等 SOTA 模型：
pip install -r requirements_sota.txt

pytest tests/
```
