# Raw Data Provenance & Audit (`data/raw/`)

## 1. Provenance
- **Reference Paper**: Zhu, J., Sun, G., Ding, L., & Wang, L. (2024). *Advancing the prediction of crystalline phases in glass-ceramics via machine learning*. *Journal of Non-Crystalline Solids*, 646, 123251. DOI: `https://doi.org/10.1016/j.jnoncrysol.2024.123251`
- **Source Repository**: `https://github.com/JiaQianZhu/Advancing-the-prediction-of-crystalline-phases-in-glass-ceramics-via-Machine-Learning`
- **Files Acquired**:
  - `data_merged.csv` (from `(c) Data Processing/data_merged.csv`, identical to `(b) Data Merging/data_merged.csv`)
    - **SHA256**: `367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED`
    - **Shape**: `751` rows × `46` columns (`0` NaNs, `0` exact row duplicates)
  - `data_generalization_test.csv` (from `(a) Data Collection/data_generalization_test.csv`)
    - **SHA256**: `7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013`
    - **Shape**: `29` rows × `47` columns (`0` NaNs)

## 2. Schema & Dimensions
- **Input Features (`iloc[:, :33]`, 33 columns)**:
  - **29 Compositional Columns (`0..28`, wt%)**: `Al2O3`, `SiO2`, `Li2O`, `ZrO2`, `P2O5`, `Na2O`, `TiO2`, `K2O`, `MgO`, `ZnO`, `BaO`, `CaO`, `SnO2`, `Fe2O3`, `As2O3`, `Sb2O3`, `B2O3`, `SrO`, `Ta2O5`, `Nd2O3`, `V2O5`, `CeO2`, `CoO`, `Cl`, `MnO2`, `MoO3`, `F`, `La2O3`, `Cr2O3`.
  - **4 Heat-Treatment Columns (`29..32`)**: `T_nucleation` (°C, 0–950), `t1` (h, 0–24), `T_crystal` (°C, 0–1160), `t2` (h, 0–6).
- **Target Variables (`iloc[:, 33:46]`, 13 binary multi-label columns)**:
  `β-quartz s.s.` (191), `β-spodumene` (219), `Li2Si2O5(LD)` (136), `Petalite` (66), `Li2SiO3(LM)` (128), `Keatite` (27), `LiAlSi3O8` (7), `LiAlSi2O6` (7), `KMK` (5), `Cristobalite` (20), `Li4SiO4` (19), `Mullite` (46), `Tridymite` (39).
  - Label cardinality in `data_merged.csv` (n=751): `0 labels`: 11; `1 label`: 601; `2 labels`: 118; `3 labels`: 11; `4 labels`: 10.
- **Extra Column in `data_generalization_test.csv` (column `46`)**: `reference` (literature/patent citation string).

## 3. Dataset A vs. Dataset B Breakdown (`data_merged.csv` = Dataset C)
- **Dataset A (`iloc[0:449]`, 449 samples)**: Literature & patent multi-component LAS glass-ceramics. All 449 rows have non-zero heat-treatment schedules (`T_crystal > 0`). Active phases (9): `β-quartz s.s.` (191), `β-spodumene` (126), `Li2Si2O5(LD)` (122), `Petalite` (66), `Li2SiO3(LM)` (57), `Keatite` (27), `LiAlSi3O8` (7), `LiAlSi2O6` (7), `KMK` (5).
- **Dataset B (`iloc[449:751]`, 302 samples)**: Digitized ternary `Li2O–Al2O3–SiO2` phase diagram. Only `Al2O3`, `SiO2`, `Li2O` are non-zero (`non_LAS_sum == 0.0`), and all 4 heat-treatment features equal `0.0`. Active phases (7): `β-spodumene` (93), `Li2SiO3(LM)` (71), `Mullite` (46), `Tridymite` (39), `Cristobalite` (20), `Li4SiO4` (19), `Li2Si2O5(LD)` (14).
- **Regime Split**: `Mullite`, `Tridymite`, `Cristobalite`, `Li4SiO4` appear **only** in Dataset B; `β-quartz s.s.`, `Petalite`, `Keatite`, `LiAlSi3O8`, `LiAlSi2O6`, `KMK` appear **only** in Dataset A.

## 4. Verified Data Nuances
1. **Zero-Variance & Sparse Features**: Although the paper describes "27 chemical compositions + 4 heat-treatment = 31 features", `data_merged.csv` has **29** composition columns because `F` (0 non-zero rows) and `Cr2O3` (0 non-zero rows) are all-zero in both Dataset C and `Gen-29`. Minor additives are severely sparse: `La2O3` (2), `MoO3` (6), `MnO2` (7), `Cl` (11), `CoO` (12), `CeO2` (15), `Nd2O3` (25), `V2O5` (28), `SrO` (37).
2. **Gen-29 Encoding Nuance**: `data_generalization_test.csv` has UTF-8 headers (`β-quartz s.s.`, `β-spodumene`) matching `data_merged.csv`, while a `reference` string contains GBK bytes (`0xa8 0xb9` for `ü` in `Maier V, Müller G.`). Always load with `pd.read_csv(..., encoding="utf-8", encoding_errors="replace")`.
3. **Gen-29 Heat-Treatment = 0 Rows**: 5 rows in `Gen-29` (0-based indices `14, 15, 16, 27, 28`) have `T_nucleation = t1 = T_crystal = t2 = 0` alongside non-zero non-LAS oxides (`13.0–24.0 wt%`). These represent multi-component glasses with missing/unreported heat-treatment schedules rather than Dataset B ternary phase-diagram points (`non_LAS_sum == 0`).
4. **Gen-29 Composition Sum Nuance**: Composition sums (`0..28`) in Dataset C span `99.9333–100.0000 wt%`, whereas `Gen-29` spans `99.99–110.00 wt%` (row `4` sums to `100.11 wt%`; row `17` sums to `110.00 wt%`). Raw `X_raw` is kept untouched for faithful baseline reproduction; `src/features.py` applies row-normalization (`wt% -> 100%`) before computing engineered physicochemical descriptors.
5. **Gen-29 Target Activity**: Only 4 of 13 phases are active in `Gen-29`: `β-quartz s.s.` (14), `Li2Si2O5(LD)` (11), `β-spodumene` (5), `Li2SiO3(LM)` (5); cardinality `{1: 23, 2: 6}`; zero base-composition overlap with Dataset C.
