# Round 3 Optimization, Dialectical Error Audit & Unified Benchmark (`v3`)

This report documents **Round 3 (`v3`)** of the glass-ceramic crystalline phase prediction optimization (`Train-600`, `Test-151`, `Gen-29`; 13 phase targets) across **Direction A** (Random Forest-centric), **Direction B** (non-RF heterogeneous tabular & foundation-ICL paradigms), and **Cross-Family Stacking**, together with a **dialectical component audit**, **per-sample / per-class error audit**, and **transfer guidance for SrTiO3-based high-dispersion glass-ceramics**.

All metrics reported below are backed directly by `outputs/v3_final_comparison.csv`, `outputs/v3_ablation_audit_summary.csv`, `outputs/v3_critical_error_audit.csv`, `outputs/v3_critical_per_class_audit.csv`, and `outputs/v3_stacking_weights.csv` (`atol < 1.1e-4`).

---

## 1. Zero-Leakage, Immutability & Methodological Fixes Over Round 2

1. **Raw data & Round 1/2 immutability**:
   - `data/raw/data_merged.csv`: SHA256 `367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED` (unchanged).
   - `data/raw/data_generalization_test.csv`: SHA256 `7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013` (unchanged).
   - Canonical split (`random_state=42`, `Train-600` / `Test-151`) and external cohort (`Gen-29`) remain identical to Round 1 and Round 2; no Round 1 or Round 2 code, documentation, or test files were modified.
2. **Strict `Train-600` internal selection**:
   - Forward feature screening (`screen_v3_features_joint_cv`), hyperparameter sweeps, component accept/reject gates, and Level-2 meta-learners are evaluated and selected exclusively on `Train-600` internal 3-way CV (`0.40 * CV5 + 0.40 * GroupCV5 + 0.20 * HTM_A354`, where each split's composite is `0.5 * micro_f1 + 0.5 * macro_f1_present`; see `src/validation.py`).
   - `Test-151` and `Gen-29` are evaluated strictly after model freeze.
3. **Round 3 methodological fixes over Round 2**:
   - **No MultiSeed screening shortcut**: Unlike Round 2 `src/run_direction_a.py`, all Round 3 scripts (`src/run_direction_a_v3.py`, `src/run_direction_b_v3.py`, `src/run_stacking_v3.py`) freeze every configuration from `Train-600` internal 3-way CV alone and treat `MultiSeed-5` (`seeds=[42, 0, 1, 2024, 2025]`) strictly as a post-hoc stability audit. In Direction A, we also retain `A_combined_converged_r2` (`R3_RECHECK_ANCHOR`) alongside the archived Round 2 `A_combined_converged` anchor (`MultiSeed-5 test_20pct = 0.9073 ± 0.0338`, `gen_29 = 0.6483 ± 0.0378`).
   - **Nested inner-CV calibration**: `RegimeAwareCalibrator` (`src/calibration_v3.py`) fits regime-specific regularized thresholds and logit-bias shrinkage strictly inside nested inner CV within each outer fold (`min_support=8`), preventing threshold overfitting on pooled OOF probabilities. Under this honest protocol, calibration degraded `GroupCV-5` / `HTM-A354` across all three tracks and was cleanly rejected.

---

## 2. Unified Round 2 vs Round 3 Benchmark (`outputs/v3_final_comparison.csv`)

### 2.1 Core Internal, Test-151, and Gen-29 Benchmark

| Round | Track | Model | Status | Internal Score | CV5 Comp | GroupCV5 Comp | HTM_A354 Comp | Test-151 Acc | Test-151 Micro-F1 | Test-151 Macro-F1 | Gen-29 Acc | Gen-29 Micro-F1 | Gen-29 Macro-F1p | Gen-29 PR-AUCp |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R2 | Direction_A | `A0_converged_rf` | R2_ANCHOR | 0.7787 | 0.9512 | 0.8887 | 0.2139 | 0.8609 | 0.9231 | 0.8106 | 0.8621 | 0.8923 | 0.8780 | 0.8627 |
| R2 | Direction_A | `A_combined_converged` | R2_ANCHOR | 0.8984 | 0.9528 | 0.8950 | 0.7966 | 0.8808 | 0.9322 | 0.8600 | 0.6207 | 0.7826 | 0.7449 | 0.9285 |
| R2 | Direction_B | `B2_TabICL_v2_LP23` | R2_ANCHOR | 0.9087 | 0.9530 | 0.8962 | 0.8452 | 0.8675 | 0.9297 | 0.8595 | 0.6552 | 0.8235 | 0.8196 | 0.8828 |
| R2 | Cross_Family_Stacking | `Stacker_Best` | R2_ANCHOR | 0.9055 | 0.9493 | 0.8990 | 0.8307 | 0.8742 | 0.9373 | 0.8639 | 0.5862 | 0.7826 | 0.7775 | 0.8617 |
| R2 | Cross_Family_Stacking | `Meta2_LogitStack_ConcatHTM__core_paradigm` | R2_ANCHOR | 0.9027 | 0.9483 | 0.8951 | 0.8269 | 0.9007 | 0.9516 | 0.8903 | 0.5517 | 0.7714 | 0.7741 | 0.8845 |
| R3 | Direction_A_v3 | `A_combined_converged_r2` | R3_RECHECK_ANCHOR | 0.8984 | 0.9528 | 0.8950 | 0.7966 | 0.8808 | 0.9322 | 0.8600 | 0.6207 | 0.7826 | 0.7449 | 0.9285 |
| R3 | Direction_A_v3 | `A_v3_1_phys` | KEPT | 0.9043 | 0.9534 | 0.8969 | 0.8208 | 0.8675 | 0.9239 | 0.8576 | 0.6552 | 0.8235 | 0.8088 | 0.9155 |
| R3 | Direction_A_v3 | `A_v3_2_ht_comp_blend` | KEPT | 0.9088 | 0.9539 | 0.8973 | 0.8416 | 0.8675 | 0.9235 | 0.8063 | 0.6207 | 0.8060 | 0.7972 | 0.9297 |
| R3 | Direction_A_v3 | `A_v3_best` (`A_v3_3_prox_lp_tuned`) | WINNER_ALIAS | 0.9095 | 0.9556 | 0.9012 | 0.8342 | 0.8609 | 0.9231 | 0.7687 | 0.6552 | 0.8358 | 0.8172 | 0.9079 |
| R3 | Direction_A_v3 | `A_v3_4_rare_expert` | REJECTED_NO_GAIN | 0.9093 | 0.9556 | 0.9005 | 0.8342 | 0.8609 | 0.9231 | 0.7687 | 0.6552 | 0.8358 | 0.8172 | 0.9079 |
| R3 | Direction_A_v3 | `A_v3_5_calibrated` | REJECTED_NO_GAIN | 0.9066 | 0.9592 | 0.8938 | 0.8270 | 0.8874 | 0.9373 | 0.8326 | 0.6207 | 0.8056 | 0.8138 | 0.9079 |
| R3 | Direction_B_v3 | `B2_TabICL_v3_LP23` | KEPT_WINNER | 0.9168 | 0.9571 | 0.9111 | 0.8479 | 0.8609 | 0.9239 | 0.8226 | 0.4828 | 0.7838 | 0.7557 | 0.8700 |
| R3 | Direction_B_v3 | `B2_TabICL_v3_MO` | KEPT | 0.9069 | 0.9523 | 0.8905 | 0.8491 | 0.8675 | 0.9239 | 0.8226 | 0.4828 | 0.7838 | 0.7557 | 0.8820 |
| R3 | Direction_B_v3 | `B1_TabPFN_v3` | KEPT | 0.9003 | 0.9452 | 0.8847 | 0.8417 | 0.8808 | 0.9355 | 0.8574 | 0.4828 | 0.7297 | 0.7443 | 0.8598 |
| R3 | Direction_B_v3 | `B5_ExtraTrees_v3` | KEPT | 0.8989 | 0.9475 | 0.8856 | 0.8280 | 0.8477 | 0.9155 | 0.8538 | 0.6552 | 0.8000 | 0.7220 | 0.8970 |
| R3 | Direction_B_v3 | `B6_CatBoost_v3` | KEPT | 0.8956 | 0.9393 | 0.8848 | 0.8296 | 0.8477 | 0.9160 | 0.8551 | 0.4828 | 0.7209 | 0.8033 | 0.8808 |
| R3 | Direction_B_v3 | `B8_XGBoost_v3` | KEPT_NEW | 0.8688 | 0.9201 | 0.8508 | 0.8022 | 0.8477 | 0.9201 | 0.8424 | 0.5862 | 0.7838 | 0.8548 | 0.8923 |
| R3 | Direction_B_v3 | `B7_LightGBM_v3` | KEPT | 0.8659 | 0.9229 | 0.8390 | 0.8059 | 0.8543 | 0.9235 | 0.8491 | 0.5172 | 0.7273 | 0.8179 | 0.9073 |
| R3 | Direction_B_v3 | `B3_RealMLP_TD_v3` | RETIRED | 0.7935 | 0.8706 | 0.7479 | 0.7302 | 0.7351 | 0.8610 | 0.6567 | 0.4483 | 0.6286 | 0.6530 | 0.8301 |
| R3 | Direction_B_v3 | `B4_TabM_D_v3` | RETIRED | 0.7637 | 0.8206 | 0.7842 | 0.6088 | 0.7748 | 0.8858 | 0.7239 | 0.4138 | 0.6377 | 0.6542 | 0.8397 |
| R3 | Cross_Family_Stacking_v3 | `Stacker_Best_v3` | KEPT_WINNER | 0.9111 | 0.9585 | 0.8951 | 0.8482 | 0.8742 | 0.9322 | 0.8259 | 0.5862 | 0.8000 | 0.7902 | 0.8944 |
| R3 | Cross_Family_Stacking_v3 | `MetaV3_SimplexTuned_Reg050__v3_elite_4` | CANDIDATE | 0.9111 | 0.9601 | 0.8967 | 0.8418 | 0.8742 | 0.9322 | 0.8259 | 0.5862 | 0.7941 | 0.7750 | 0.8944 |
| R3 | Cross_Family_Stacking_v3 | `MetaV3_LogitStack_C0p5_ConcatHTM__v3_elite_4` | CANDIDATE | 0.8986 | 0.9518 | 0.8805 | 0.8285 | 0.8808 | 0.9348 | 0.8630 | 0.5862 | 0.7941 | 0.7750 | 0.9104 |
| R3 | Cross_Family_Stacking_v3 | `MetaV3_Calibrated_RegThresh_L1_RF35__v3_elite_4` | REJECTED_NO_GAIN | 0.9057 | 0.9546 | 0.8842 | 0.8507 | 0.8808 | 0.9358 | 0.8706 | 0.5517 | 0.7778 | 0.7720 | 0.8944 |

### 2.2 Post-Hoc MultiSeed-5 (`seeds=[42, 0, 1, 2024, 2025]`) Stability Audit

| Round | Model | Test-20% Acc (mean) | Test-20% Acc (std) | Test-20% Micro-F1 (mean) | Test-20% PR-AUCp (mean) | Gen-29 Acc (mean) | Gen-29 Acc (std) | Gen-29 Micro-F1 (mean) | Gen-29 Macro-F1p (mean) | Gen-29 PR-AUCp (mean) | Gen-29 PR-AUCp (std) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R2 | `A_combined_converged` | 0.9086 | 0.0339 | 0.9544 | 0.9889 | 0.6207 | 0.0244 | 0.7930 | 0.7622 | 0.8996 | 0.0277 |
| R2 | `B2_TabICL_v2_LP23` | 0.9166 | 0.0453 | 0.9596 | 0.9889 | 0.5793 | 0.1550 | 0.7852 | 0.7840 | 0.8553 | 0.0502 |
| R2 | `Stacker_Best` | 0.9139 | 0.0372 | 0.9599 | 0.9897 | 0.6552 | 0.0645 | 0.8237 | 0.8221 | 0.8979 | 0.0244 |
| R2 | `Meta2_LogitStack_ConcatHTM__core_paradigm` | 0.9245 | 0.0298 | 0.9643 | 0.9863 | 0.5586 | 0.0617 | 0.7677 | 0.7934 | 0.8905 | 0.0344 |
| R3 | `A_combined_converged_r2` | 0.9073 | 0.0338 | 0.9539 | 0.9889 | 0.6483 | 0.0378 | 0.8012 | 0.7725 | 0.9137 | 0.0151 |
| R3 | `A_v3_1_phys` | 0.8940 | 0.0331 | 0.9447 | 0.9809 | 0.6069 | 0.0577 | 0.8007 | 0.8076 | 0.9311 | 0.0212 |
| R3 | `A_v3_2_ht_comp_blend` | 0.8954 | 0.0349 | 0.9447 | 0.9864 | 0.6483 | 0.0289 | 0.8138 | 0.8083 | 0.9373 | 0.0136 |
| R3 | `A_v3_best` | 0.8967 | 0.0349 | 0.9468 | 0.9895 | 0.6276 | 0.0663 | 0.8088 | 0.8152 | 0.9363 | 0.0212 |
| R3 | `B5_ExtraTrees_v3` | 0.8967 | 0.0323 | 0.9471 | 0.9816 | 0.5931 | 0.0859 | 0.7503 | 0.7102 | 0.9152 | 0.0381 |
| R3 | `B6_CatBoost_v3` | 0.8993 | 0.0407 | 0.9510 | 0.9797 | 0.5379 | 0.0523 | 0.7517 | 0.8403 | 0.9201 | 0.0297 |
| R3 | `B8_XGBoost_v3` | 0.8861 | 0.0455 | 0.9447 | 0.9809 | 0.5862 | 0.1219 | 0.7845 | 0.8384 | 0.8792 | 0.0164 |
| R3 | `B7_LightGBM_v3` | 0.8887 | 0.0490 | 0.9471 | 0.9750 | 0.5034 | 0.0715 | 0.7320 | 0.7898 | 0.8967 | 0.0194 |
| R3 | `B1_TabPFN_v3` | 0.9007 | 0.0273 | 0.9527 | 0.9843 | 0.4828 | 0.0422 | 0.7316 | 0.7364 | 0.8596 | 0.0191 |
| R3 | `B2_TabICL_v3_MO` | 0.9113 | 0.0382 | 0.9572 | 0.9885 | 0.4897 | 0.0567 | 0.7478 | 0.7407 | 0.8483 | 0.0442 |
| R3 | `B2_TabICL_v3_LP23` | 0.9152 | 0.0440 | 0.9577 | 0.9894 | 0.4897 | 0.0663 | 0.7570 | 0.7351 | 0.8379 | 0.0376 |
| R3 | `Stacker_Best_v3` | 0.9113 | 0.0333 | 0.9577 | 0.9905 | 0.5724 | 0.0523 | 0.7720 | 0.7735 | 0.8877 | 0.0082 |
| R3 | `MetaV3_SimplexTuned_Reg050__v3_elite_4` | 0.9139 | 0.0347 | 0.9582 | 0.9903 | 0.5724 | 0.0393 | 0.7862 | 0.7752 | 0.8939 | 0.0069 |
| R3 | `MetaV3_LogitStack_C0p5_ConcatHTM__v3_elite_4` | 0.9205 | 0.0314 | 0.9599 | 0.9908 | 0.5034 | 0.1258 | 0.7423 | 0.7667 | 0.8924 | 0.0179 |

---

## 3. Dialectical Component Audit (`outputs/v3_ablation_audit_summary.csv`)

Every candidate V3 feature, estimator, refiner, calibrator, and meta-learner was audited strictly on `Train-600` internal CV (27 entries total):

| Track | Component | Baseline Internal | Candidate Internal | Delta | Dialectical Status | Key Evidence |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Features_v3 | `v3phys_vs_minphys` (`ratio_alkali_Al2O3_mol + ratio_Li2O_alkali_mol`) | 0.9061 | 0.9135 | +0.0073 | KEPT | Forward joint GroupCV+CV screening selected both molar alkali ratios (+0.0044, +0.0029). |
| Features_v3 | `v3phys_candidate_pruned` (`zro2_nucleator_share`) | 0.9135 | 0.9124 | -0.0010 | REJECTED_NO_GAIN | Negative Train-600 joint CV delta after step 2. |
| Features_v3 | `v3phys_candidate_pruned` (`zro2_tio2_log_ratio`) | 0.9135 | 0.9117 | -0.0018 | REJECTED_NO_GAIN | Negative Train-600 joint CV delta; nucleator ratios pruned. |
| Direction_A_v3 | `v3phys_in_DirA` (`A_v3_1_phys`) | 0.8984 | 0.9043 | +0.0058 | KEPT | Lifted `htm_comp` (`0.7966 -> 0.8208`) over R2 `A_combined_converged_r2`. |
| Direction_A_v3 | `CompOnlyHTBlendForest` (`A_v3_2_ht_comp_blend`) | 0.8980 | 0.9088 | +0.0108 | OPTIMIZED | At `p_drop=0.25, copy_w=0.25`, `w_comp=0.40` jumped `htm_comp` `0.7877 -> 0.8416` (`+0.0539`). |
| Direction_A_v3 | `RFProximityRefinerV3` (`A_v3_3_prox_lp_tuned`) | 0.9088 | 0.9095 | +0.0007 | OPTIMIZED | `n_estimators=300, max_features=0.2, beta=0.15, top_k=15` hit best Dir-A V3 (`0.9095`). |
| Direction_A_v3 | `LabelPowersetHybridClassifier_DirA` (`lam=0.85`) | 0.9095 | 0.9093 | -0.0003 | REJECTED_NO_GAIN | Degraded internal CV vs proximity-only (`0.9093` vs `0.9095`); kept only in `TabICL_LP23`. |
| Direction_A_v3 | `RareExpertBlendForest` (`eta=0.1`) | 0.9095 | 0.9093 | -0.0003 | REJECTED_NO_GAIN | Lowered `gcv5_comp` (`0.9012 -> 0.9005`); pruned from Dir-A V3. |
| Direction_A_v3 | `RegimeAwareCalibrator_DirA` | 0.9095 | 0.9066 | -0.0029 | REJECTED_NO_GAIN | Nested CV calibration hurt `gcv5_comp` (`0.9012 -> 0.8938`) and `htm_comp` (`0.8342 -> 0.8270`). |
| Direction_B_v3 | `B3_RealMLP_TD_v3 (stabilized)` | 0.8443 | 0.7935 | -0.0508 | REPLACED/PRUNED | Remained far below `0.8850` threshold after GroupCV early stopping + v3phys -> RETIRED. |
| Direction_B_v3 | `B4_TabM_D_v3 (stabilized)` | 0.7735 | 0.7637 | -0.0099 | REPLACED/PRUNED | Scored `0.7637` (`< 0.8850`) with weak `htm_comp=0.6088` -> RETIRED. |
| Direction_B_v3 | `RegimeRoutedDirectionBEstimator_ExtraTrees` (`B5_ExtraTrees_v3`) | 0.8809 | 0.8989 | +0.0179 | OPTIMIZED | Largest Dir-B V3 jump: `htm_comp` jumped `+0.1089` (`0.7191 -> 0.8280`). |
| Direction_B_v3 | `RegimeRoutedDirectionBEstimator_CatBoost` (`B6_CatBoost_v3`) | 0.8862 | 0.8956 | +0.0094 | OPTIMIZED | Improved `htm_comp` (`0.7920 -> 0.8296`, `+0.0375`) with `p_drop=0.15, w_comp=0.70`. |
| Direction_B_v3 | `RegimeRoutedDirectionBEstimator_LightGBM` (`B7_LightGBM_v3`) | 0.8670 | 0.8659 | -0.0011 | KEPT | `htm_comp` improved (`0.7847 -> 0.8059`, `+0.0211`); kept for GBDT pool diversity. |
| Direction_B_v3 | `RegimeRoutedDirectionBEstimator_XGBoost` (`B8_XGBoost_v3`) | 0.8585 | 0.8688 | +0.0102 | KEPT | New V3 GBDT with `min_child_weight=0.01` rare-class Hessian fix + `w_comp=0.70` (`htm_comp +0.0512`). |
| Direction_B_v3 | `RegimeRoutedDirectionBEstimator_TabPFN` (`B1_TabPFN_v3`) | 0.8922 | 0.9003 | +0.0081 | OPTIMIZED | `wt_norm_31_minphys_r2 + ht_dropout=0.20 + w_comp=0.55` beat R2 `TabPFN_v2`. |
| Direction_B_v3 | `RegimeRoutedDirectionBEstimator_TabICL_MO` (`B2_TabICL_v3_MO`) | 0.9035 | 0.9069 | +0.0034 | OPTIMIZED | `wt_norm_31_minphys_r2 + ht_dropout=0.20 + w_comp=0.0` raised `htm_comp` to `0.8491`. |
| Direction_B_v3 | `RegimeRoutedDirectionBEstimator_TabICL_LP23` (`B2_TabICL_v3_LP23`) | 0.9087 | 0.9168 | +0.0081 | OPTIMIZED | Best single model internally (`0.9168`: `CV5=0.9571, GCV5=0.9111, HTM=0.8479`) with `w_comp=0.0`. |
| Direction_B_v3 | `v3phys_in_TabPFN_v3` | 0.9021 | 0.8975 | -0.0046 | REJECTED_NO_GAIN | In Train-600 screening for `TabPFN_v3`, `minphys_r2` beat `v3phys`; selected `minphys_r2`. |
| Direction_B_v3 | `v3phys_in_TabICL_v3_MO` | 0.9069 | 0.9007 | -0.0062 | REJECTED_NO_GAIN | In Train-600 screening for `TabICL_v3_MO`, `minphys_r2` beat `v3phys`; selected `minphys_r2`. |
| Direction_B_v3 | `v3phys_in_TabICL_v3_LP23` | 0.9168 | 0.9143 | -0.0026 | REJECTED_NO_GAIN | In Train-600 screening for `TabICL_v3_LP23`, `minphys_r2` beat `v3phys`; selected `minphys_r2`. |
| Direction_B_v3 | `RegimeAwareCalibrator_B5_ExtraTrees_v3` | 0.8989 | 0.8944 | -0.0044 | REJECTED_NO_GAIN | Nested CV calibration dropped `gcv5_comp` (`0.8856 -> 0.8755`); rejected. |
| Direction_B_v3 | `RegimeAwareCalibrator_B6_CatBoost_v3` | 0.8956 | 0.8955 | -0.0001 | REJECTED_NO_GAIN | Slight net loss (`-0.0001`) under nested CV; rejected. |
| Cross_Family_Stacking_v3 | `MetaV3_RegimeSimplex` (`Stacker_Best_v3`) | 0.9055 | 0.9111 | +0.0056 | OPTIMIZED | Beat R2 `Stacker_Best` (`+0.0056`) and recovered `+10.34 pp` `Gen-29` Acc vs `TabICL_v3_LP23`. |
| Cross_Family_Stacking_v3 | `MetaV3_SimplexTuned` (`MetaV3_SimplexTuned_Reg050__v3_elite_4`) | 0.9055 | 0.9111 | +0.0056 | KEPT | Runner-up per-target L2 simplex (`+0.0056` vs R2 `Stacker_Best`, `-0.0000` vs `RegimeSimplex`). |
| Cross_Family_Stacking_v3 | `MetaV3_LogitStack` (`MetaV3_LogitStack_C0p5_ConcatHTM__v3_elite_4`) | 0.9027 | 0.8986 | -0.0041 | REPLACED/PRUNED | Trailed R2 `LogitStack` (`-0.0041`) and collapsed on `Gen-29 seed=2025` (`0.3103`). |
| Cross_Family_Stacking_v3 | `RegimeAwareCalibrator_Stacking` (`MetaV3_Calibrated_RegThresh_L1_RF35__v3_elite_4`) | 0.9111 | 0.9057 | -0.0054 | REJECTED_NO_GAIN | Nested CV calibration dropped `gcv5_comp` (`0.8951 -> 0.8842`); rejected. |

### 3.1 Key Dialectical Takeaways Across Tracks

1. **Direction A V3**: `A_combined_converged (0.8984)` progressed cleanly to `A_v3_best (0.9095, +0.0111)`, driven by `v3phys` (`+0.0058`), `CompOnlyHTBlendForest` (`htm_comp 0.7877 -> 0.8416` at fixed `(0.25,0.25)`), and `RFProximityRefinerV3` (`n_estimators=300, max_features=0.2, beta=0.15`). **Honest trade-offs**: `A_v3_best` dipped on `Test-151 macro_f1` (`0.8600 -> 0.7687`) because `Keatite` (`0/3`) and the single `LiAlSi3O8` test sample (`0/1`) were missed, and `MultiSeed-5 test_20pct` accuracy dipped (`0.9086 -> 0.8967`). However, on `Gen-29`, `A_v3_best` improved `micro_f1` (`0.7826 -> 0.8358`), `macro_f1_present` (`0.7449 -> 0.8172`), and `MultiSeed-5 PR-AUCp` (`0.8996 -> 0.9363 ± 0.0212`), while `A_v3_2_ht_comp_blend` achieved the best `Gen-29 MultiSeed-5` accuracy (`0.6483 ± 0.0289`) and `PR-AUCp` (`0.9373 ± 0.0136`).
2. **Direction B V3**:
   - **Deep tabular failure confirmed**: `B3_RealMLP_TD_v3` (`0.7935`) and `B4_TabM_D_v3` (`0.7637`) degraded rather than improved under stricter GroupCV stopping and were retired. Smooth deep MLP embeddings on `N = 600` multi-label tabular glass compositions underperform discrete tree partitions and in-context foundation priors, especially on rare phases and `HT=0` masking.
   - **Tree & GBDT gains**: `B5_ExtraTrees_v3` (`0.8989`, `+10.89 pp` HTM jump) became a core Level-1 member alongside `A_v3_best`. `B8_XGBoost_v3` (`0.8688`) successfully resolved multi-label rare-class Hessian shrinkage via `min_child_weight=0.01`, achieving strong `Gen-29` `macro_f1_p` (`0.8548`; `MultiSeed-5 0.8384`).
   - **Foundation-ICL trade-off**: `B2_TabICL_v3_LP23` (`w_comp=0.0`, `ht_dropout_p=0.20`, `lam=0.65`) reached the highest internal score of any single model (`0.9168`, `GroupCV-5 = 0.9111`) and cut `Gen-29 MultiSeed-5` accuracy variance more than 2.3x (`std 0.1550 -> 0.0663`). Yet on `Gen-29` it dropped from `0.6552` (R2) to `0.4828` (`MultiSeed-5 0.4897 ± 0.0663`), because stronger `HT=0` dropout (`0.20`) pushed several borderline `Gen-29` probabilities (`Li2Si2O5(LD)` on `[16, 27, 28]` = `0.5563–0.5999`, `Li2SiO3(LM)` on `[21, 22, 25]` = `0.5198–0.5598`, `β-spodumene` on `[11]` = `0.5517`) just across the `0.50` threshold.
3. **Cross-Family Stacking V3**:
   - `Stacker_Best_v3` (`MetaV3_RegimeSimplex_R005_A02__v3_elite_4`, `internal=0.9111`) combined the 4-model elite pool (`B2_TabICL_v3_LP23`, `A_v3_best`, `B1_TabPFN_v3`, `B5_ExtraTrees_v3`) via regime-dependent simplex weights (`outputs/v3_stacking_weights.csv`):
     - `HT-present multicomponent`: `TabICL_v3_LP23 = 0.3925`, `ExtraTrees_v3 = 0.2234`, `TabPFN_v3 = 0.1922`, `A_v3_best = 0.1920` (`Regime_A1` / `regime_simplex_a1`, 41.5% combined tree weight).
     - `HT=0 multicomponent`: `TabICL_v3_LP23 = 0.3703`, `TabPFN_v3 = 0.2208`, `A_v3_best = 0.2050`, `ExtraTrees_v3 = 0.2039` (`Regime_A0` / `regime_simplex_a0`, 40.9% combined tree weight).
     - `Ternary phase diagram`: `TabICL_v3_LP23 = 0.4368`, `TabPFN_v3 = 0.3324`, `A_v3_best = 0.1154`, `ExtraTrees_v3 = 0.1154` (`Regime_B` / `regime_simplex_b`, 76.9% Foundation-ICL weight).
   - **Honest stacking gap**: Internally, `stacking_gain_over_best_single = -0.0057` (`0.9111` vs `B2_TabICL_v3_LP23` `0.9168`). However, on out-of-distribution `Gen-29`, `Stacker_Best_v3` recovered **+10.34 pp** accuracy (`0.5862` vs `0.4828`) and **+8.28 pp** `MultiSeed-5` mean accuracy (`0.5724 ± 0.0523` vs `0.4897 ± 0.0663`), with tight `Gen-29 PR-AUCp` variance (`0.8877 ± 0.0082`, and `0.8939 ± 0.0069` for runner-up `MetaV3_SimplexTuned_Reg050__v3_elite_4`). Meanwhile, unbounded `MetaV3_LogitStack_C0p5_ConcatHTM__v3_elite_4` scored strongly on `Test-151 MultiSeed-5` (`0.9205 ± 0.0314`) but suffered a `Gen-29 seed=2025` collapse (`0.3103`, `std=0.1258`), validating the simplex regularization design.

---

## 4. Per-Sample & Per-Class Dialectical Error Audit

### 4.1 Per-Sample Diagnostic (`outputs/v3_critical_error_audit.csv`)

1. **`Gen-29` `HT=0` multicomponent samples (`[14, 15, 16, 27, 28]`)**:
   - **False-positive `Li2Si2O5(LD)` on `[16, 27, 28]` (true=`Li2SiO3(LM)`)**: In Round 2, `B2_TabICL_v2_LP23` barely kept `prob(LD) < 0.50` on `[16]` (`0.4565`) and `[27]` (`0.4470`). In Round 3, stronger `HT=0` masking (`ht_dropout=0.20`) inside `B2_TabICL_v3_LP23` elevated `prob(LD)` to `0.5600` (`[16]`), `0.5563` (`[27]`), and `0.5999` (`[28]`), causing `LD` false positives on all three (`Stacker_Best_v3` also inherited `0.6011`, `0.5470`, `0.5925`).
   - **`[14]` (`β-quartz s.s.|β-spodumene`)**: R2 `A_combined_converged` predicted `LD` (`prob=0.5224`); R3 `A_v3_best` (`0.4829`) and `B5_ExtraTrees_v3` (`0.3604`) eliminated the `LD` FP (`NONE`), while `B2_TabICL_v3_LP23` (`0.1795`) and `Stacker_Best_v3` (`0.1769`) cleanly recovered `β-spodumene` (`0 FP`).
   - **`[15]` (`Li2Si2O5(LD)`)**: Every R2/R3 model except `A0` still co-predicts `Li2SiO3(LM)` due to composition-only `LD/LM` overlap when `HT=0`.
2. **Polymorph & stoichiometric boundary fixes (`Gen-29[4]` `wt100.11`, `Gen-29[7]`, `Gen-29[11, 21, 22]`)**:
   - **`Gen-29[4]` (`wt100.11`, true=`β-spodumene`) & `Gen-29[7]` (`β-quartz s.s.`)**: All R2 models (`A_combined_converged`, `B2_TabICL_v2_LP23`, `Stacker_Best`) failed both rows. In R3, **`A_v3_best` and `B5_ExtraTrees_v3` both solved `[4]` and `[7]`** using `v3phys` (`ratio_alkali_Al2O3_mol`, `ratio_Li2O_alkali_mol`), whereas `B2_TabICL_v3_LP23` (which reverted to `minphys_r2`) still failed both.
   - **Cross-family rescue mechanism (`Gen-29[11, 21, 22]`)**: Why did `Stacker_Best_v3` beat `B2_TabICL_v3_LP23` by `+3` exact matches (`+10.34 pp`) on `Gen-29`? On `[11]` (`β-quartz s.s.`), `B2_TabICL_v3_LP23` crossed `0.50` on `β-spodumene` (`0.5517`), whereas `A_v3_best` (`0.2271`) and `B5_ExtraTrees_v3` (`0.4100`) pulled `Stacker_Best_v3` down to `0.4574` -> exact match. On `[21, 22]` (`Li2Si2O5(LD)`), `B2_TabICL_v3_LP23` crossed `0.50` on `Li2SiO3(LM)` (`0.5198, 0.5425`), whereas `A_v3_best` (`0.2385, 0.2328`) and `B5_ExtraTrees_v3` (`0.2641, 0.2477`) pulled `Stacker_Best_v3` down to `0.4592, 0.4762` -> exact matches.
3. **`Gen-29[17]` (`wt110` anomaly) & `Gen-29[23]` (`unseen_lp_combo`)**:
   - `[17]` (`Li2Si2O5(LD)`): `exact_match = 1` across **all 10 audited R2/R3 models**, confirming `wt_norm` completely neutralizes non-normalized oxide sums (`110%`).
   - `[23]` (`β-quartz s.s.|Li2Si2O5(LD)`): All 10 models miss `β-quartz s.s.` (`prob = 0.083-0.184`), confirming an irreducible training-support gap for that specific `Li2O-P2O5` combination.
4. **`Test-151` cross-split label conflicts (`orig_idx=[31, 33, 39]`, `sample_pos=[126, 42, 16]`)**:
   - All 10 models predict `β-spodumene` while the `Test-151` label is `β-quartz s.s.|β-spodumene`, reconfirming the `~2.0%` (`3/151`) irreducible ceiling from duplicate `(composition, HT)` recipes labeled inconsistently across splits.

### 4.2 Per-Class Audit Across 13 Targets (`outputs/v3_critical_per_class_audit.csv`)

| Phase | Regime / Tag | Metric Split | `A_combined_converged` (R2) | `B2_TabICL_v2_LP23` (R2) | `Stacker_Best` (R2) | `A_v3_best` (R3) | `B5_ExtraTrees_v3` (R3) | `B2_TabICL_v3_LP23` (R3) | `Stacker_Best_v3` (R3) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Keatite` | Rare tail (24 / 3) | `GroupCV-5` / `Test-151` F1 | 0.2500 / 0.5000 | 0.1875 / 0.5000 | 0.2857 / 0.5000 | 0.2500 / 0.0000 | 0.2143 / 0.5000 | 0.2424 / 0.0000 | 0.3158 / 0.0000 |
| `LiAlSi3O8` | Rare tail (6 / 1) | `GroupCV-5` / `Test-151` F1 | 0.9091 / 0.6667 | 0.9091 / 0.6667 | 0.9091 / 0.6667 | 0.9091 / 0.0000 | 0.9091 / 0.6667 | 0.9091 / 0.6667 | 0.9091 / 0.6667 |
| `LiAlSi2O6` | Rare tail (6 / 1) | `GroupCV-5` / `Test-151` F1 | 0.7273 / 0.3333 | 0.7273 / 0.3333 | 0.7273 / 0.3333 | 0.7273 / 0.3333 | 0.7273 / 0.3333 | 0.7273 / 0.3333 | 0.7273 / 0.3333 |
| `KMK` | Rare tail (4 / 1) | `HTM_A354` / `Test-151` F1 | 0.4000 / 1.0000 | 0.8571 / 1.0000 | 0.6667 / 1.0000 | 0.8571 / 1.0000 | 0.8571 / 1.0000 | 0.8571 / 1.0000 | 0.8571 / 1.0000 |
| `β-quartz s.s.` | Polymorph (145 / 46 / 14) | `GroupCV-5` / `Test-151` / `Gen-29` F1 | 0.9559 / 0.9438 / 0.8000 | 0.9527 / 0.9333 / 0.7692 | 0.9595 / 0.9438 / 0.8000 | 0.9691 / 0.9438 / 0.8333 | 0.9562 / 0.9213 / 0.8333 | 0.9559 / 0.9130 / 0.8000 | 0.9592 / 0.9231 / 0.8000 |
| `β-spodumene` | Polymorph (165 / 54 / 5) | `GroupCV-5` / `Test-151` / `Gen-29` F1 | 0.9506 / 0.9333 / 0.6667 | 0.9538 / 0.9346 / 0.8000 | 0.9630 / 0.9333 / 0.8000 | 0.9477 / 0.9126 / 0.8889 | 0.9259 / 0.9038 / 0.8889 | 0.9600 / 0.9231 / 0.7273 | 0.9600 / 0.9333 / 0.8000 |
| `Li2Si2O5(LD)` | Silicate (113 / 23 / 11) | `GroupCV-5` / `Test-151` / `Gen-29` F1 | 0.9295 / 1.0000 / 0.8462 | 0.9378 / 0.9778 / 0.9091 | 0.9333 / 1.0000 / 0.7826 | 0.9295 / 1.0000 / 0.8800 | 0.9250 / 1.0000 / 0.8800 | 0.9378 / 0.9778 / 0.8800 | 0.9333 / 1.0000 / 0.8333 |
| `Li2SiO3(LM)` | Silicate (109 / 19 / 5) | `GroupCV-5` / `Test-151` / `Gen-29` F1 | 0.7539 / 0.9231 / 0.6667 | 0.7684 / 0.9474 / 0.8000 | 0.7872 / 0.9730 / 0.7273 | 0.7766 / 0.9231 / 0.6667 | 0.7742 / 0.8947 / 0.2857 | 0.8959 / 1.0000 / 0.6154 | 0.7872 / 1.0000 / 0.7273 |

Key per-class insights:
- **`KMK` (`HTM_A354`)**: All 4 Round 3 core models lifted `KMK` under masked heat-treatment from `0.4000` (`A_combined_converged`) and `0.6667` (`Stacker_Best`) to **`0.8571`**.
- **`Keatite`**: Remains the primary composition-extrapolation bottleneck (`GroupCV-5` best = `0.3158` on `Stacker_Best_v3`; `Test-151` 3 samples dropped to `0.0000` on `A_v3_best`, `B2_TabICL_v3_LP23`, `Stacker_Best_v3`, driving the `Test-151 macro_f1` dip).
- **`Li2SiO3(LM)`**: `B2_TabICL_v3_LP23` jumped to **`0.8959`** on `GroupCV-5` (`+12.75 pp` vs R2 `0.7684`), and both `B2_TabICL_v3_LP23` and `Stacker_Best_v3` achieved **`1.0000`** on `Test-151`.
- **`β-quartz s.s.` vs `β-spodumene`**: `A_v3_best` and `B5_ExtraTrees_v3` reached **`0.8333 / 0.8889`** on `Gen-29`, confirming that `v3phys` sharpens polymorph composition boundaries on external recipes.

---

## 5. Model Selection Guide & SrTiO3 Glass-Ceramic Transfer Implications

### 5.1 Production Model Selection Guide

| Use Case / Regime | Recommended Model | Why | Caveat |
| :--- | :--- | :--- | :--- |
| **Default Production & Balanced Out-of-Distribution** | **`Stacker_Best_v3`** (`MetaV3_RegimeSimplex_R005_A02__v3_elite_4`) | Strongest overall robustness (`internal=0.9111`, `CV5=0.9585`), `Test-151=0.8742`, `+10.34 pp` `Gen-29` Acc recovery vs `TabICL_v3_LP23`, tight `Gen-29` stability (`Acc std=0.0523`, `PR-AUCp=0.8877 ± 0.0082`). | Misses `Test-151 Keatite` (`0/3`) at fixed `0.50` threshold; inherits `LD` FPs on `Gen-29 HT=0` `[16, 27, 28]`. |
| **Best Single Model & `GroupCV` / `HT-Masked` Specialist** | **`B2_TabICL_v3_LP23`** | Peak `internal_score` (`0.9168`), `GroupCV-5` (`0.9111`, `Li2SiO3(LM)=0.8959`), `HT-Masked-A354` (`0.8479`, `Keatite=0.8000`), 2.3x tighter `Gen-29` variance than R2 (`std=0.0663`). | `ht_dropout=0.20` pushes borderline `Gen-29` probabilities above `0.50` (`Acc=0.4828`). |
| **Best Interpretable RF & External Composition Ranking (`PR-AUC`)** | **`A_v3_best`** (or **`A_v3_2_ht_comp_blend`**) | Highest RF internal score (`0.9095`), best `Gen-29` `micro_f1` (`0.8358`) and `β-quartz`/`β-spodumene` F1 (`0.8333/0.8889`); `A_v3_2_ht_comp_blend` hits `Gen-29 MultiSeed-5 Acc=0.6483 ± 0.0289`, `PR-AUCp=0.9373 ± 0.0136`. | Lower `Test-151 macro_f1` (`0.7687`) due to rare `Keatite`/`LiAlSi3O8` misses. |
| **Fast High-HTM Non-RF Tree Baseline** | **`B5_ExtraTrees_v3`** | `+10.89 pp` `HTM` gain (`0.8280`), solves `Gen-29[4, 7]`, retains `Test-151 Keatite=0.5000`. | Weak `Gen-29 Li2SiO3(LM)` F1 (`0.2857`). |

### 5.2 Actionable Transfer Guidelines for SrTiO3 Glass-Ceramics

1. **Stoichiometric molar descriptors first, screened strictly under GroupCV**: Convert oxide recipes to normalized `wt%` and molar ratios (`mol%` TiO2/SrO excess, network modifier-to-Al2O3 / SiO2 ratios, and nucleator ratios) and validate via forward `GroupCV` screening—never keep domain features that fail `Train-600`-style GroupCV gates (just as `ZrO2` nucleator ratios were pruned here).
2. **Explicit missing-HT / incomplete-schedule dual routing**: SrTiO3 glass-ceramic datasets frequently combine literature points lacking multi-stage nucleation/crystallization schedules (`HT=0`) with full thermal recipes. Maintain `CompOnlyHTBlendForest` / `RegimeRoutedDirectionBEstimator` (`p_drop ~ 0.15-0.25` + dedicated composition-only blend) so `HT=0` inference degrades gracefully.
3. **Favor RF/ExtraTrees + Foundation-ICL (`TabPFN`/`TabICL`) simplex ensembles over deep tabular MLPs**: On small-to-medium multi-label materials datasets (`N ~ 10^2-10^3`), `RealMLP`/`TabM` consistently underperform and fail GroupCV stability gates, whereas simplex-blended `Tree + TabICL + TabPFN` preserves physical interpretability, suppresses single-family variance spikes (`LogitStack` collapse), and stays calibrated without brittle post-hoc thresholding.
4. **Separate probability ranking from hard-threshold decisions under domain shift**: When deploying a `ht_dropout`-trained ICL model to novel SrTiO3 compositions, monitor `PR-AUC` alongside `F1@0.50`; if `HT=0` false positives rise near `0.50-0.60`, lean on the tree-balanced `RegimeSimplex` ensemble (`~41-42%` tree weight in Regime A) rather than unbounded post-hoc threshold tuning.
