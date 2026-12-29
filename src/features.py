"""Leak-free glass-ceramic domain feature engineering (Axes A1-A4)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    CATION_VALENCE_AND_RADIUS,
    COMPOSITION_COLS,
    HEAT_TREATMENT_COLS,
    LAS_IDEAL_STOICHIOMETRY,
    MOLAR_MASS,
    OPTICAL_BASICITY,
    OXIDE_CATION_COUNT,
    OXIDE_COLS,
    OXIDE_OXYGEN_COUNT,
    OXYGEN_IONIC_RADIUS,
    RAW_FEATURE_COLS,
    ZERO_VARIANCE_COLS,
)

FeatureSetMode = Literal[
    "raw33",
    "active31",
    "wt_norm_31",
    "active31_regime",
    "mol_pct_31",
    "domain_only",
    "wt_plus_domain",
    "mol_plus_domain",
    "combined",
]

ACTIVE_COMP_COLS: list[str] = [c for c in COMPOSITION_COLS if c not in ZERO_VARIANCE_COLS]


def _safe_div(num: np.ndarray, denom: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Divide arrays safely without divide-by-zero or invalid-value warnings."""
    num_arr = np.asarray(num, dtype=float)
    den_arr = np.asarray(denom, dtype=float)
    out = np.full(np.broadcast_shapes(num_arr.shape, den_arr.shape), fill, dtype=float)
    return np.divide(num_arr, den_arr, out=out, where=den_arr > 1e-6)


def compute_wt_normalized(X: pd.DataFrame) -> pd.DataFrame:
    """Row-normalize the 29 compositional wt% columns to sum to 100.0%."""
    comp = np.clip(X[COMPOSITION_COLS].to_numpy(dtype=float), 0.0, None)
    row_sum = comp.sum(axis=1, keepdims=True)
    comp_norm = _safe_div(comp * 100.0, row_sum, fill=0.0)
    return pd.DataFrame(comp_norm, columns=COMPOSITION_COLS, index=X.index)


def compute_mol_pct(X: pd.DataFrame) -> pd.DataFrame:
    """Convert row-normalized wt% (including halides Cl, F) to mol% summing to 100.0%."""
    wt_df = compute_wt_normalized(X)
    molar_masses = np.array([MOLAR_MASS[c] for c in COMPOSITION_COLS], dtype=float)
    moles = wt_df.to_numpy(dtype=float) / molar_masses[None, :]
    mol_sum = moles.sum(axis=1, keepdims=True)
    mol_pct = _safe_div(moles * 100.0, mol_sum, fill=0.0)
    return pd.DataFrame(mol_pct, columns=COMPOSITION_COLS, index=X.index)


def compute_domain_descriptors(X: pd.DataFrame) -> pd.DataFrame:
    """Compute Axes A3 (physicochemical/structural) & A4 (thermal/regime) descriptors."""
    wt_df = compute_wt_normalized(X)
    mol_df = compute_mol_pct(X)
    ht_df = X[HEAT_TREATMENT_COLS].astype(float)

    out = pd.DataFrame(index=X.index)

    # --- A3: Group sums (mol%) ---
    formers = ["SiO2", "Al2O3", "P2O5", "B2O3"]
    modifiers = ["Li2O", "Na2O", "K2O", "MgO", "CaO", "SrO", "BaO", "ZnO"]
    nucleators = ["TiO2", "ZrO2", "P2O5", "SnO2"]
    halides = ["Cl", "F"]
    non_las_cols = [c for c in COMPOSITION_COLS if c not in ("Al2O3", "SiO2", "Li2O")]

    out["network_formers_mol"] = mol_df[formers].sum(axis=1)
    out["network_modifiers_mol"] = mol_df[modifiers].sum(axis=1)
    out["nucleating_agents_mol"] = mol_df[nucleators].sum(axis=1)
    out["halide_mol_pct"] = mol_df[halides].sum(axis=1)
    non_las_wt = wt_df[non_las_cols].sum(axis=1)
    out["non_las_oxides_mol"] = mol_df[non_las_cols].sum(axis=1)

    # --- A3: Key LAS molar ratios (safe denominator guards) ---
    sio2_m = mol_df["SiO2"].to_numpy(dtype=float)
    al2o3_m = mol_df["Al2O3"].to_numpy(dtype=float)
    li2o_m = mol_df["Li2O"].to_numpy(dtype=float)
    alkali_m = (mol_df["Li2O"] + mol_df["Na2O"] + mol_df["K2O"]).to_numpy(dtype=float)
    mod_m = out["network_modifiers_mol"].to_numpy(dtype=float)

    out["ratio_SiO2_Al2O3_mol"] = _safe_div(sio2_m, al2o3_m)
    out["ratio_Li2O_Al2O3_mol"] = _safe_div(li2o_m, al2o3_m)
    out["ratio_alkali_Al2O3_mol"] = _safe_div(alkali_m, al2o3_m)
    out["ratio_AlSi_Li2O_mol"] = _safe_div(al2o3_m + sio2_m, li2o_m)
    out["ratio_modifiers_Al2O3_mol"] = _safe_div(mod_m, al2o3_m)

    # --- A3: Stoichiometric proximity in normalized Li2O-Al2O3-SiO2 ternary mol% ---
    las_sum = li2o_m + al2o3_m + sio2_m
    t_li = _safe_div(li2o_m, las_sum)
    t_al = _safe_div(al2o3_m, las_sum)
    t_si = _safe_div(sio2_m, las_sum)
    out["las_ternary_mol_frac"] = las_sum / 100.0

    for phase_key, (p_li, p_al, p_si) in LAS_IDEAL_STOICHIOMETRY.items():
        dist = np.sqrt((t_li - p_li) ** 2 + (t_al - p_al) ** 2 + (t_si - p_si) ** 2)
        out[f"stoich_dist_{phase_key}"] = np.where(las_sum > 1e-6, dist, 1.0)

    # --- A3: Glass network & electronic descriptors (halide-excluded for O-based metrics) ---
    oxide_mol = mol_df[OXIDE_COLS].to_numpy(dtype=float)
    oxide_sum = oxide_mol.sum(axis=1, keepdims=True)
    u_oxide = _safe_div(oxide_mol, oxide_sum, fill=0.0)

    n_ox_vec = np.array([OXIDE_OXYGEN_COUNT[c] for c in OXIDE_COLS], dtype=float)
    n_cat_vec = np.array([OXIDE_CATION_COUNT[c] for c in OXIDE_COLS], dtype=float)
    lambda_vec = np.array([OPTICAL_BASICITY[c] for c in OXIDE_COLS], dtype=float)
    cfs_vec = np.array(
        [
            CATION_VALENCE_AND_RADIUS[c][0]
            / ((CATION_VALENCE_AND_RADIUS[c][1] + OXYGEN_IONIC_RADIUS) ** 2)
            for c in OXIDE_COLS
        ],
        dtype=float,
    )

    idx_si = OXIDE_COLS.index("SiO2")
    idx_al = OXIDE_COLS.index("Al2O3")
    idx_b = OXIDE_COLS.index("B2O3")
    idx_p = OXIDE_COLS.index("P2O5")

    o_total = (u_oxide * n_ox_vec[None, :]).sum(axis=1)
    t_total = (
        u_oxide[:, idx_si]
        + 2.0 * u_oxide[:, idx_al]
        + 2.0 * u_oxide[:, idx_b]
        + 2.0 * u_oxide[:, idx_p]
    )
    out["nbo_t"] = np.maximum(0.0, _safe_div(2.0 * (o_total - 2.0 * t_total), t_total))

    ox_eq_denom = (u_oxide * n_ox_vec[None, :]).sum(axis=1)
    ox_eq_num = (u_oxide * n_ox_vec[None, :] * lambda_vec[None, :]).sum(axis=1)
    out["optical_basicity"] = _safe_div(ox_eq_num, ox_eq_denom)

    cat_denom = (u_oxide * n_cat_vec[None, :]).sum(axis=1)
    cat_num = (u_oxide * n_cat_vec[None, :] * cfs_vec[None, :]).sum(axis=1)
    out["mean_cation_field_strength"] = _safe_div(cat_num, cat_denom)

    frac_all = mol_df.to_numpy(dtype=float) / 100.0
    pos_mask = frac_all > 1e-12
    safe_vals = np.where(pos_mask, frac_all, 1.0)
    safe_log = np.where(pos_mask, frac_all * np.log(safe_vals), 0.0)
    out["shannon_entropy"] = -safe_log.sum(axis=1)

    # --- A4: Heat-treatment & regime features ---
    t_nuc = ht_df["T_nucleation"].to_numpy(dtype=float)
    t1 = np.clip(ht_df["t1"].to_numpy(dtype=float), 0.0, None)
    t_crys = ht_df["T_crystal"].to_numpy(dtype=float)
    t2 = np.clip(ht_df["t2"].to_numpy(dtype=float), 0.0, None)

    ht_missing = (t_nuc == 0.0) & (t_crys == 0.0)
    out["is_ht_missing"] = ht_missing.astype(float)
    out["is_ternary_phase_diagram"] = (
        ht_missing & (non_las_wt.to_numpy(dtype=float) <= 1e-6)
    ).astype(float)
    out["delta_T"] = t_crys - t_nuc
    out["T_crystal_ratio"] = _safe_div(t_crys, t_nuc)
    out["thermal_budget_nuc"] = t_nuc * np.log1p(t1)
    out["thermal_budget_crys"] = t_crys * np.log1p(t2)
    out["total_time"] = t1 + t2

    return out


class GlassCeramicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, leak-free sklearn transformer supporting Axes A1-A4 feature sets."""

    def __init__(self, feature_set: FeatureSetMode = "combined") -> None:
        self.feature_set = feature_set

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame | np.ndarray | None = None,
    ) -> "GlassCeramicFeatureEngineer":
        self.feature_names_out_: list[str] = list(self.transform(X.iloc[:1]).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X_df = pd.DataFrame(X, columns=RAW_FEATURE_COLS)
        else:
            X_df = X[RAW_FEATURE_COLS].copy()

        mode = self.feature_set
        if mode == "raw33":
            return X_df.astype(float)

        if mode == "active31":
            return X_df[ACTIVE_COMP_COLS + HEAT_TREATMENT_COLS].astype(float)

        wt_df = compute_wt_normalized(X_df)
        ht_df = X_df[HEAT_TREATMENT_COLS].astype(float)

        if mode == "wt_norm_31":
            return pd.concat([wt_df[ACTIVE_COMP_COLS], ht_df], axis=1)

        mol_df = compute_mol_pct(X_df)

        if mode == "mol_pct_31":
            mol_active = mol_df[ACTIVE_COMP_COLS].add_prefix("mol_")
            return pd.concat([mol_active, ht_df], axis=1)

        domain_df = compute_domain_descriptors(X_df)

        if mode == "active31_regime":
            regime_cols = ["is_ht_missing", "is_ternary_phase_diagram"]
            return pd.concat([wt_df[ACTIVE_COMP_COLS], ht_df, domain_df[regime_cols]], axis=1)

        if mode == "domain_only":
            return domain_df

        if mode == "wt_plus_domain":
            return pd.concat([wt_df[ACTIVE_COMP_COLS], ht_df, domain_df], axis=1)

        if mode == "mol_plus_domain":
            mol_active = mol_df[ACTIVE_COMP_COLS].add_prefix("mol_")
            return pd.concat([mol_active, ht_df, domain_df], axis=1)

        if mode == "combined":
            wt_active = wt_df[ACTIVE_COMP_COLS].add_prefix("wt_")
            mol_active = mol_df[ACTIVE_COMP_COLS].add_prefix("mol_")
            return pd.concat([wt_active, mol_active, ht_df, domain_df], axis=1)

        raise ValueError(f"Unknown feature_set mode: {mode}")

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_, dtype=object)
        raise AttributeError("Call fit() before get_feature_names_out().")
