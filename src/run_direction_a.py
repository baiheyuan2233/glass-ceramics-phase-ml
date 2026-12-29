"""Direction A Experiment Runner: Zero-Leakage 3-Way Internal CV, Ablations & MultiSeed-5."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier

from src.config import MULTI_SEEDS, OUTPUTS_DIR, RANDOM_SEED, TARGET_COLS
from src.data_utils import (
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.direction_a_models import (
    CascadeForestClassifier,
    CompWeightedEstimator,
    HTDropoutWrapper,
    LabelPowersetHybridClassifier,
    ObliqueRandomForestClassifier,
    PolymorphRefiner,
    RFProximityRefiner,
    RegimeRoutedForest,
    RotationForestClassifier,
)
from src.features import GlassCeramicFeatureEngineer
from src.features_v2 import GlassCeramicFeatureEngineerV2
from src.metrics import (
    evaluate_multilabel,
    extract_positive_probs,
    metrics_to_summary_row,
    save_json,
)
from src.validation import (
    compute_internal_score_breakdown,
    get_multicomponent_mask,
    get_train_cv5_splits,
    get_train_groupcv5_splits,
    mask_multicomponent_ht,
)


class _IdentityDFTransformer(BaseEstimator, TransformerMixin):
    """Passthrough transformer for estimators that consume raw 33-col DataFrames."""

    def fit(self, X: Any, y: Any = None) -> "_IdentityDFTransformer":
        return self

    def transform(self, X: Any) -> Any:
        return X


class _FeatureWrappedEstimator(BaseEstimator, ClassifierMixin):
    """Wrap feature_engineer + estimator so all Direction A models share raw-X interface."""

    def __init__(
        self,
        estimator: Any,
        feature_engineer: Any,
    ) -> None:
        self.estimator = estimator
        self.feature_engineer = feature_engineer

    def fit(self, X: pd.DataFrame, y: pd.DataFrame, **fit_params: Any) -> "_FeatureWrappedEstimator":
        fe = clone(self.feature_engineer)
        X_fe = fe.fit_transform(X, y)
        est = clone(self.estimator)
        est.fit(X_fe, y, **fit_params)
        self.feature_engineer_ = fe
        self.estimator_ = est
        self.classes_ = getattr(est, "classes_", None)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_fe = self.feature_engineer_.transform(X)
        return np.clip(extract_positive_probs(self.estimator_, X_fe), 0.0, 1.0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_fe = self.feature_engineer_.transform(X)
        return np.asarray(self.estimator_.predict(X_fe), dtype=int)


def evaluate_raw_estimator_3way(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run leak-free 3-way internal CV (Train-CV-5, Train-GroupCV-5, HT-Masked-CV)."""
    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=5, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(X_train, Y_train, n_splits=5, decimals=2)

    n_samples, n_targets = Y_train.shape
    oof_prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_cv5 = np.zeros((n_samples, n_targets), dtype=int)
    oof_prob_htm = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_htm = np.zeros((n_samples, n_targets), dtype=int)
    oof_prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_gcv5 = np.zeros((n_samples, n_targets), dtype=int)

    for tr_idx, va_idx in cv5_splits:
        X_tr = X_train.iloc[tr_idx]
        Y_tr = Y_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]
        X_va_masked = mask_multicomponent_ht(X_va)

        est = clone(estimator_template)
        est.fit(X_tr, Y_tr)

        oof_prob_cv5[va_idx] = extract_positive_probs(est, X_va)
        oof_pred_cv5[va_idx] = np.asarray(est.predict(X_va), dtype=int)
        oof_prob_htm[va_idx] = extract_positive_probs(est, X_va_masked)
        oof_pred_htm[va_idx] = np.asarray(est.predict(X_va_masked), dtype=int)

    for tr_idx, va_idx in gcv5_splits:
        X_tr = X_train.iloc[tr_idx]
        Y_tr = Y_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]

        est = clone(estimator_template)
        est.fit(X_tr, Y_tr)

        oof_prob_gcv5[va_idx] = extract_positive_probs(est, X_va)
        oof_pred_gcv5[va_idx] = np.asarray(est.predict(X_va), dtype=int)

    cv5_metrics = evaluate_multilabel(Y_train, oof_pred_cv5, Y_prob=oof_prob_cv5)
    gcv5_metrics = evaluate_multilabel(Y_train, oof_pred_gcv5, Y_prob=oof_prob_gcv5)

    a_mask = get_multicomponent_mask(X_train)
    htm_a354_metrics = evaluate_multilabel(
        Y_train.iloc[a_mask], oof_pred_htm[a_mask], Y_prob=oof_prob_htm[a_mask]
    )
    htm_600_metrics = evaluate_multilabel(Y_train, oof_pred_htm, Y_prob=oof_prob_htm)
    breakdown = compute_internal_score_breakdown(cv5_metrics, gcv5_metrics, htm_a354_metrics)

    return {
        "train_cv5": cv5_metrics,
        "train_group_cv5": gcv5_metrics,
        "ht_masked_a354": htm_a354_metrics,
        "ht_masked_600": htm_600_metrics,
        "internal_score": breakdown["internal_score"],
        "score_breakdown": breakdown,
        "oof": {
            "oof_prob_cv5": oof_prob_cv5,
            "oof_pred_cv5": oof_pred_cv5,
            "oof_prob_group_cv5": oof_prob_gcv5,
            "oof_pred_group_cv5": oof_pred_gcv5,
            "oof_prob_ht_masked": oof_prob_htm,
            "oof_pred_ht_masked": oof_pred_htm,
        },
    }


def evaluate_blind_splits(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
) -> dict[str, Any]:
    """Fit once on Train-600 and evaluate strictly on blind Test-151 and Gen-29."""
    est = clone(estimator_template)
    est.fit(X_train, Y_train)
    test_prob = extract_positive_probs(est, X_test)
    test_pred = np.asarray(est.predict(X_test), dtype=int)
    gen_prob = extract_positive_probs(est, X_gen)
    gen_pred = np.asarray(est.predict(X_gen), dtype=int)

    return {
        "test_151": evaluate_multilabel(Y_test, test_pred, Y_prob=test_prob),
        "gen_29": evaluate_multilabel(Y_gen, gen_pred, Y_prob=gen_prob),
        "preds": {
            "test_prob": test_prob,
            "test_pred": test_pred,
            "gen_prob": gen_prob,
            "gen_pred": gen_pred,
        },
    }


def save_oof_npz(
    name: str,
    internal_res: dict[str, Any],
    blind_res: dict[str, Any],
) -> None:
    """Save OOF (CV5, GroupCV5, HT-Masked), Test-151, and Gen-29 probabilities."""
    out_path = OUTPUTS_DIR / f"direction_a_oof_{name}.npz"
    oof = internal_res["oof"]
    preds = blind_res["preds"]
    np.savez_compressed(
        out_path,
        oof_prob_cv5=oof["oof_prob_cv5"],
        oof_pred_cv5=oof["oof_pred_cv5"],
        oof_prob_group_cv5=oof["oof_prob_group_cv5"],
        oof_pred_group_cv5=oof["oof_pred_group_cv5"],
        oof_prob_ht_masked=oof["oof_prob_ht_masked"],
        oof_pred_ht_masked=oof["oof_pred_ht_masked"],
        test_prob=preds["test_prob"],
        test_pred=preds["test_pred"],
        gen_prob=preds["gen_prob"],
        gen_pred=preds["gen_pred"],
        target_cols=np.asarray(TARGET_COLS),
    )


def run_multiseed_raw(
    models_map: dict[str, Any],
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
) -> pd.DataFrame:
    """Run MultiSeed-5 ([42, 0, 1, 2024, 2025]) refitting inside each 80% split."""
    rows: list[dict[str, Any]] = []
    for seed in MULTI_SEEDS:
        X_tr, X_te, Y_tr, Y_te = get_canonical_split(X_raw, Y, random_state=int(seed))
        for model_name, tmpl in models_map.items():
            est = clone(tmpl)
            est.fit(X_tr, Y_tr)

            te_prob = extract_positive_probs(est, X_te)
            te_pred = np.asarray(est.predict(X_te), dtype=int)
            ge_prob = extract_positive_probs(est, X_gen)
            ge_pred = np.asarray(est.predict(X_gen), dtype=int)

            for split_tag, yt, yp, ypr in [
                ("test_20pct", Y_te, te_pred, te_prob),
                ("gen_29", Y_gen, ge_pred, ge_prob),
            ]:
                m = evaluate_multilabel(yt, yp, Y_prob=ypr)
                rows.append(
                    metrics_to_summary_row(model_name, split_tag, m, extra={"seed": str(seed)})
                )

    df_seeds = pd.DataFrame(rows)
    metric_cols = [
        "subset_accuracy",
        "hamming_loss",
        "micro_f1",
        "macro_f1",
        "macro_f1_present",
        "samples_f1",
        "weighted_f1",
        "micro_pr_auc",
        "macro_pr_auc",
        "macro_pr_auc_present",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (model_name, split_tag), grp in df_seeds.groupby(["model", "split"], sort=False):
        for agg_name, fn in [("mean", np.mean), ("std", np.std)]:
            row: dict[str, Any] = {
                "model": model_name,
                "split": split_tag,
                "n_samples": int(grp["n_samples"].iloc[0]),
                "seed": agg_name,
            }
            for col in metric_cols:
                vals = grp[col].to_numpy(dtype=float)
                row[col] = float(fn(vals, ddof=1) if agg_name == "std" else fn(vals))
            summary_rows.append(row)

    return pd.concat([df_seeds, pd.DataFrame(summary_rows)], ignore_index=True)


def _make_fe(
    feature_set: str,
    selected_phys: list[str] | None = None,
    screen_with_groupcv: bool = False,
) -> GlassCeramicFeatureEngineerV2:
    if feature_set == "wt_norm_31_minphys":
        return GlassCeramicFeatureEngineerV2(
            feature_set="wt_norm_31_minphys",
            screen_with_groupcv=screen_with_groupcv,
            selected_phys_features=selected_phys,
            screening_n_estimators=100,
        )
    return GlassCeramicFeatureEngineerV2(feature_set=feature_set)  # type: ignore[arg-type]


def _wrap_with_a1_a2(
    core_estimator: Any,
    use_two_regime: bool,
    fe_mode: str,
    selected_phys: list[str] | None,
    p_drop: float,
    comp_weight_alpha: float = 0.0,
) -> Any:
    """Wrap any core estimator (working on engineered features) in the selected A1+A2 pipeline."""
    fe_a = _make_fe(fe_mode, selected_phys=selected_phys, screen_with_groupcv=False)
    fe_b = _make_fe(fe_mode, selected_phys=selected_phys, screen_with_groupcv=False)
    if use_two_regime:
        return RegimeRoutedForest(
            estimator_a=clone(core_estimator),
            estimator_b=RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            feature_engineer_a=fe_a,
            feature_engineer_b=fe_b,
            p_drop=p_drop,
            copy_weight=0.5,
            comp_weight_alpha=comp_weight_alpha,
            random_state=RANDOM_SEED,
        )
    return HTDropoutWrapper(
        base_estimator=clone(core_estimator),
        feature_engineer=fe_a,
        p_drop=p_drop,
        copy_weight=0.5,
        comp_weight_alpha=comp_weight_alpha,
        random_state=RANDOM_SEED,
    )


def _format_log_line(name: str, res: dict[str, Any], dt: float) -> str:
    cv = res["train_cv5"]
    gc = res["train_group_cv5"]
    hm = res["ht_masked_a354"]
    return (
        f"[Internal3Way] {name:<26s} | score={res['internal_score']:.4f} "
        f"| CV5={cv['micro_f1']:.4f}/{cv['macro_f1_present']:.4f} "
        f"| GCV5={gc['micro_f1']:.4f}/{gc['macro_f1_present']:.4f} "
        f"| HTM_A354={hm['micro_f1']:.4f}/{hm['macro_f1_present']:.4f} ({dt:.1f}s)"
    )


def main() -> None:
    warnings.filterwarnings("ignore")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, Y = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)

    selection_log: dict[str, Any] = {
        "protocol": "Strict zero-leakage internal 3-way blind CV inside Train-600",
        "a1_tuning": [],
        "a2_minphys_screening": [],
        "a3_comp_weight_tuning": [],
        "a6_lp_tuning": [],
        "a7_proximity_tuning": [],
        "a8_polymorph_tuning": [],
        "additive_integration": [],
    }

    ablation_models: list[tuple[str, str, str, Any, dict[str, Any]]] = []

    # ------------------------------------------------------------------
    # A0: Converged-RF Anchor (active31, RF(200, sqrt))
    # ------------------------------------------------------------------
    t0 = time.time()
    a0_est = _FeatureWrappedEstimator(
        RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1),
        GlassCeramicFeatureEngineer("active31"),
    )
    a0_int = evaluate_raw_estimator_3way(a0_est, X_train, Y_train)
    print(_format_log_line("A0_converged_rf", a0_int, time.time() - t0), flush=True)
    ablation_models.append(
        ("A0_converged_rf", "Anchor", "Converged-RF (active31, RF(200, sqrt))", a0_est, a0_int)
    )

    # ------------------------------------------------------------------
    # A1: HT-Dropout & Two-Regime Routing (tune p_drop strictly on internal CV)
    # ------------------------------------------------------------------
    best_ht_p = 0.20
    best_ht_int: dict[str, Any] | None = None
    best_ht_est: Any = None
    for p_drop in (0.15, 0.20, 0.25):
        t0 = time.time()
        est = HTDropoutWrapper(
            base_estimator=RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            feature_engineer=GlassCeramicFeatureEngineerV2("wt_norm_31_regime"),
            p_drop=p_drop,
            copy_weight=0.5,
            random_state=RANDOM_SEED,
        )
        res = evaluate_raw_estimator_3way(est, X_train, Y_train)
        selection_log["a1_tuning"].append(
            {
                "variant": "HTDropoutWrapper",
                "p_drop": p_drop,
                "internal_score": res["internal_score"],
                "breakdown": res["score_breakdown"],
            }
        )
        print(_format_log_line(f"A1_ht_drop(p={p_drop})", res, time.time() - t0), flush=True)
        if best_ht_int is None or res["internal_score"] > best_ht_int["internal_score"]:
            best_ht_int = res
            best_ht_p = p_drop
            best_ht_est = est

    ablation_models.append(
        (
            "A1_wt_norm_ht_dropout",
            "A1-HTDropout",
            f"wt_norm_31_regime + HT-Dropout(p={best_ht_p}, copy_weight=0.5)",
            best_ht_est,
            best_ht_int,
        )
    )

    best_rr_p = 0.20
    best_rr_int: dict[str, Any] | None = None
    best_rr_est: Any = None
    for p_drop in (0.15, 0.20, 0.25):
        t0 = time.time()
        est = RegimeRoutedForest(
            p_drop=p_drop,
            copy_weight=0.5,
            feature_engineer_a=GlassCeramicFeatureEngineerV2("wt_norm_31_regime"),
            feature_engineer_b=GlassCeramicFeatureEngineerV2("wt_norm_31_regime"),
            random_state=RANDOM_SEED,
        )
        res = evaluate_raw_estimator_3way(est, X_train, Y_train)
        selection_log["a1_tuning"].append(
            {
                "variant": "RegimeRoutedForest",
                "p_drop": p_drop,
                "internal_score": res["internal_score"],
                "breakdown": res["score_breakdown"],
            }
        )
        print(_format_log_line(f"A1_routed(p={p_drop})", res, time.time() - t0), flush=True)
        if best_rr_int is None or res["internal_score"] > best_rr_int["internal_score"]:
            best_rr_int = res
            best_rr_p = p_drop
            best_rr_est = est

    ablation_models.append(
        (
            "A1_two_regime_routed",
            "A1-RegimeRouted",
            f"RegimeRoutedForest(wt_norm_31_regime, p_drop={best_rr_p})",
            best_rr_est,
            best_rr_int,
        )
    )

    use_two_regime = bool(best_rr_int["internal_score"] >= best_ht_int["internal_score"])
    best_p_drop = best_rr_p if use_two_regime else best_ht_p
    a1_base_int = best_rr_int if use_two_regime else best_ht_int

    # ------------------------------------------------------------------
    # A2: GroupCV-5 Minimal Orthogonal Physical Features (wt_norm_31_minphys)
    # ------------------------------------------------------------------
    # 1) Test M1 auto-screened wt_norm_31_minphys inside winning A1 base (inside Train-600)
    fe_auto = GlassCeramicFeatureEngineerV2("wt_norm_31_minphys", screen_with_groupcv=True, screening_n_estimators=100)
    fe_auto.fit(X_train, Y_train)
    auto_phys = list(fe_auto.selected_phys_features_)

    a2_candidates: list[tuple[str, str, list[str] | None]] = [
        ("auto_m1_screened", "wt_norm_31_minphys", auto_phys),
        ("ob_plus_sio2al", "wt_norm_31_minphys", ["optical_basicity", "ratio_SiO2_Al2O3_mol"]),
        ("ob_plus_nonlas", "wt_norm_31_minphys", ["optical_basicity", "non_las_oxides_mol"]),
        ("ob_plus_nbot", "wt_norm_31_minphys", ["optical_basicity", "nbo_t"]),
        ("ob_plus_deltaT", "wt_norm_31_minphys", ["optical_basicity", "delta_T"]),
        (
            "curated_5_minphys",
            "wt_norm_31_minphys",
            ["optical_basicity", "ratio_SiO2_Al2O3_mol", "non_las_oxides_mol", "nbo_t", "delta_T"],
        ),
    ]

    best_a2_tag = "wt_norm_31_regime"
    best_a2_mode = "wt_norm_31_regime"
    best_a2_phys: list[str] | None = None
    best_a2_int: dict[str, Any] = a1_base_int
    best_a2_est: Any = best_rr_est if use_two_regime else best_ht_est
    best_minphys_only_int: dict[str, Any] | None = None
    best_minphys_only_est: Any = None
    best_minphys_only_phys: list[str] | None = None

    for tag, mode, phys_cols in a2_candidates:
        t0 = time.time()
        est = _wrap_with_a1_a2(
            RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            use_two_regime=use_two_regime,
            fe_mode=mode,
            selected_phys=phys_cols,
            p_drop=best_p_drop,
        )
        res = evaluate_raw_estimator_3way(est, X_train, Y_train)
        selection_log["a2_minphys_screening"].append(
            {
                "tag": tag,
                "phys_cols": phys_cols,
                "internal_score": res["internal_score"],
                "breakdown": res["score_breakdown"],
                "gcv5_micro": res["train_group_cv5"]["micro_f1"],
                "gcv5_macro_p": res["train_group_cv5"]["macro_f1_present"],
                "htm_a354_micro": res["ht_masked_a354"]["micro_f1"],
            }
        )
        print(_format_log_line(f"A2_{tag}", res, time.time() - t0), flush=True)
        if best_minphys_only_int is None or res["internal_score"] > best_minphys_only_int["internal_score"]:
            best_minphys_only_int = res
            best_minphys_only_est = est
            best_minphys_only_phys = phys_cols

        # Accept into base pipeline only if it improves internal_score without hurting HT-Masked-A354
        if (
            res["internal_score"] > best_a2_int["internal_score"] + 1e-5
            and res["ht_masked_a354"]["micro_f1"] >= a1_base_int["ht_masked_a354"]["micro_f1"] - 0.01
        ):
            best_a2_tag = tag
            best_a2_mode = mode
            best_a2_phys = phys_cols
            best_a2_int = res
            best_a2_est = est

    ablation_models.append(
        (
            "A2_minphys_groupcv",
            "A2-MinPhys",
            f"Best minphys subset ({best_minphys_only_phys}) + A1 base",
            best_minphys_only_est,
            best_minphys_only_int,
        )
    )

    # ------------------------------------------------------------------
    # A3: Inverse-Composition Sample/Group Weighting
    # ------------------------------------------------------------------
    best_alpha = 0.5
    best_a3_int: dict[str, Any] | None = None
    best_a3_est: Any = None
    for alpha in (0.5, 1.0):
        t0 = time.time()
        est = _wrap_with_a1_a2(
            RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            use_two_regime=use_two_regime,
            fe_mode=best_a2_mode,
            selected_phys=best_a2_phys,
            p_drop=best_p_drop,
            comp_weight_alpha=alpha,
        )
        res = evaluate_raw_estimator_3way(est, X_train, Y_train)
        selection_log["a3_comp_weight_tuning"].append(
            {
                "alpha": alpha,
                "internal_score": res["internal_score"],
                "breakdown": res["score_breakdown"],
            }
        )
        print(_format_log_line(f"A3_comp_w(a={alpha})", res, time.time() - t0), flush=True)
        if best_a3_int is None or res["internal_score"] > best_a3_int["internal_score"]:
            best_a3_int = res
            best_alpha = alpha
            best_a3_est = est

    ablation_models.append(
        (
            "A3_inv_comp_weight",
            "A3-InvCompWeight",
            f"Inverse-composition weighting (alpha={best_alpha}) + A1/A2 base",
            best_a3_est,
            best_a3_int,
        )
    )

    # ------------------------------------------------------------------
    # A4: Rotation RF & Oblique RF
    # ------------------------------------------------------------------
    t0 = time.time()
    rot_core = RotationForestClassifier(
        n_estimators=120, n_subsets=6, bootstrap_frac=0.75, random_state=RANDOM_SEED, n_jobs=1
    )
    a4_rot_est = _wrap_with_a1_a2(
        rot_core,
        use_two_regime=use_two_regime,
        fe_mode=best_a2_mode,
        selected_phys=best_a2_phys,
        p_drop=best_p_drop,
    )
    a4_rot_int = evaluate_raw_estimator_3way(a4_rot_est, X_train, Y_train)
    print(_format_log_line("A4_rotation_rf", a4_rot_int, time.time() - t0), flush=True)
    ablation_models.append(
        (
            "A4_rotation_rf",
            "A4-RotationRF",
            "RotationForest(120 trees, 6 PCA subsets) + A1/A2 base",
            a4_rot_est,
            a4_rot_int,
        )
    )

    t0 = time.time()
    obl_core = ObliqueRandomForestClassifier(
        n_estimators=120,
        n_projections=16,
        k_proj=3,
        include_axis=True,
        use_ridge_proj=True,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    a4_obl_est = _wrap_with_a1_a2(
        obl_core,
        use_two_regime=use_two_regime,
        fe_mode=best_a2_mode,
        selected_phys=best_a2_phys,
        p_drop=best_p_drop,
    )
    a4_obl_int = evaluate_raw_estimator_3way(a4_obl_est, X_train, Y_train)
    print(_format_log_line("A4_oblique_rf", a4_obl_int, time.time() - t0), flush=True)
    ablation_models.append(
        (
            "A4_oblique_rf",
            "A4-ObliqueRF",
            "ObliqueRandomForest(120 trees, sparse+Ridge node splits) + A1/A2 base",
            a4_obl_est,
            a4_obl_int,
        )
    )

    # ------------------------------------------------------------------
    # A5: Deep Forest / gcForest (CascadeForestClassifier)
    # ------------------------------------------------------------------
    t0 = time.time()
    cas_core = CascadeForestClassifier(
        n_layers_max=5,
        patience=1,
        n_estimators_per_forest=100,
        n_cv_folds=5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    a5_est = _wrap_with_a1_a2(
        cas_core,
        use_two_regime=use_two_regime,
        fe_mode=best_a2_mode,
        selected_phys=best_a2_phys,
        p_drop=best_p_drop,
    )
    a5_int = evaluate_raw_estimator_3way(a5_est, X_train, Y_train)
    print(_format_log_line("A5_cascade_forest", a5_int, time.time() - t0), flush=True)
    ablation_models.append(
        (
            "A5_cascade_forest",
            "A5-CascadeForest",
            "gcForest CascadeForest(max_layers=5, 4 forests/layer, OOB rare guard) + A1/A2 base",
            a5_est,
            a5_int,
        )
    )

    # ------------------------------------------------------------------
    # A6: 23-Class Label Powerset Hybrid Non-Empty Decoding
    # ------------------------------------------------------------------
    best_lp_params = (0.65, 0.5, "top1_marginal")
    best_a6_int: dict[str, Any] | None = None
    best_a6_est: Any = None
    for lam in (0.50, 0.65, 0.80):
        for empty_t in (0.40, 0.50):
            t0 = time.time()
            lp_core = LabelPowersetHybridClassifier(
                lp_estimator=RandomForestClassifier(
                    n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
                ),
                marg_estimator=RandomForestClassifier(
                    n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
                ),
                lam=lam,
                empty_conf_thresh=empty_t,
                rescue_mode="top1_marginal",
                random_state=RANDOM_SEED,
            )
            est = _wrap_with_a1_a2(
                lp_core,
                use_two_regime=use_two_regime,
                fe_mode=best_a2_mode,
                selected_phys=best_a2_phys,
                p_drop=best_p_drop,
            )
            res = evaluate_raw_estimator_3way(est, X_train, Y_train)
            selection_log["a6_lp_tuning"].append(
                {
                    "lam": lam,
                    "empty_conf_thresh": empty_t,
                    "rescue_mode": "top1_marginal",
                    "internal_score": res["internal_score"],
                    "breakdown": res["score_breakdown"],
                }
            )
            if best_a6_int is None or res["internal_score"] > best_a6_int["internal_score"]:
                best_a6_int = res
                best_lp_params = (lam, empty_t, "top1_marginal")
                best_a6_est = est

    print(
        _format_log_line(
            f"A6_lp23(lam={best_lp_params[0]},et={best_lp_params[1]})",
            best_a6_int,
            0.0,
        ),
        flush=True,
    )
    ablation_models.append(
        (
            "A6_lp23_hybrid_decode",
            "A6-LP23Hybrid",
            f"LP23 hybrid (lam={best_lp_params[0]}, empty_thresh={best_lp_params[1]}) + A1/A2 base",
            best_a6_est,
            best_a6_int,
        )
    )

    # ------------------------------------------------------------------
    # A7: RF Leaf Proximity Refinement
    # ------------------------------------------------------------------
    best_beta = 0.15
    best_a7_int: dict[str, Any] | None = None
    best_a7_est: Any = None
    for beta in (0.15, 0.25, 0.35):
        t0 = time.time()
        prox_core = RFProximityRefiner(
            base_estimator=RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            beta=beta,
            top_k=15,
            power=2.0,
            random_state=RANDOM_SEED,
        )
        est = _wrap_with_a1_a2(
            prox_core,
            use_two_regime=use_two_regime,
            fe_mode=best_a2_mode,
            selected_phys=best_a2_phys,
            p_drop=best_p_drop,
        )
        res = evaluate_raw_estimator_3way(est, X_train, Y_train)
        selection_log["a7_proximity_tuning"].append(
            {
                "beta": beta,
                "internal_score": res["internal_score"],
                "breakdown": res["score_breakdown"],
            }
        )
        print(_format_log_line(f"A7_prox(beta={beta})", res, time.time() - t0), flush=True)
        if best_a7_int is None or res["internal_score"] > best_a7_int["internal_score"]:
            best_a7_int = res
            best_beta = beta
            best_a7_est = est

    ablation_models.append(
        (
            "A7_rf_leaf_proximity",
            "A7-LeafProximity",
            f"RF leaf proximity refiner (beta={best_beta}, top_k=15, power=2.0) + A1/A2 base",
            best_a7_est,
            best_a7_int,
        )
    )

    # ------------------------------------------------------------------
    # A8: Secondary Polymorph Refinement (beta-quartz s.s. vs beta-spodumene)
    # ------------------------------------------------------------------
    best_gamma = 0.35
    best_a8_int: dict[str, Any] | None = None
    best_a8_est: Any = None
    for gamma in (0.20, 0.35, 0.50):
        t0 = time.time()
        fe_s1 = _make_fe(best_a2_mode, selected_phys=best_a2_phys)
        est = PolymorphRefiner(
            stage1_estimator=RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            feature_engineer=fe_s1,
            gamma=gamma,
            p_drop=best_p_drop,
            copy_weight=0.5,
            random_state=RANDOM_SEED,
        )
        res = evaluate_raw_estimator_3way(est, X_train, Y_train)
        selection_log["a8_polymorph_tuning"].append(
            {
                "gamma": gamma,
                "internal_score": res["internal_score"],
                "breakdown": res["score_breakdown"],
            }
        )
        print(_format_log_line(f"A8_poly(gamma={gamma})", res, time.time() - t0), flush=True)
        if best_a8_int is None or res["internal_score"] > best_a8_int["internal_score"]:
            best_a8_int = res
            best_gamma = gamma
            best_a8_est = est

    ablation_models.append(
        (
            "A8_polymorph_refiner",
            "A8-PolymorphRefiner",
            f"Two-stage beta-quartz/spodumene PolymorphRefiner (gamma={best_gamma}, p_drop={best_p_drop})",
            best_a8_est,
            best_a8_int,
        )
    )

    # ------------------------------------------------------------------
    # Additive Integration -> A_combined_converged (strictly on internal_score)
    # ------------------------------------------------------------------
    current_score = float(best_a2_int["internal_score"])
    current_htm = float(best_a2_int["ht_masked_a354"]["micro_f1"])
    current_gcv = float(best_a2_int["train_group_cv5"]["micro_f1"])

    state: dict[str, Any] = {
        "use_two_regime": use_two_regime,
        "fe_mode": best_a2_mode,
        "selected_phys": best_a2_phys,
        "p_drop": best_p_drop,
        "comp_weight_alpha": 0.0,
        "core_arch": "rf",  # 'rf', 'rotation', 'oblique', 'cascade'
        "use_lp_hybrid": False,
        "lam": best_lp_params[0],
        "empty_conf_thresh": best_lp_params[1],
        "use_proximity": False,
        "beta": best_beta,
        "use_polymorph": False,
        "gamma": best_gamma,
    }

    current_est = best_a2_est
    current_res = best_a2_int

    # Candidate additive steps ordered by standalone mechanism gain over A1/A2 base
    candidate_steps: list[tuple[str, dict[str, Any]]] = []
    # Check A3
    candidate_steps.append(("A3_inv_comp_weight", {"comp_weight_alpha": best_alpha}))
    # Check best of A4/A5 core architectures
    arch_scores = [
        ("A4_rotation_rf", "rotation", a4_rot_int["internal_score"]),
        ("A4_oblique_rf", "oblique", a4_obl_int["internal_score"]),
        ("A5_cascade_forest", "cascade", a5_int["internal_score"]),
    ]
    arch_scores.sort(key=lambda x: x[2], reverse=True)
    for step_name, arch_key, _ in arch_scores:
        candidate_steps.append((step_name, {"core_arch": arch_key}))
    candidate_steps.append(("A6_lp23_hybrid_decode", {"use_lp_hybrid": True}))
    candidate_steps.append(("A7_rf_leaf_proximity", {"use_proximity": True}))
    candidate_steps.append(("A8_polymorph_refiner", {"use_polymorph": True}))

    def _build_from_state_safe(st: dict[str, Any]) -> Any:
        arch = st["core_arch"]
        if arch == "rotation":
            base_core: Any = RotationForestClassifier(
                n_estimators=120, n_subsets=6, bootstrap_frac=0.75, random_state=RANDOM_SEED, n_jobs=1
            )
        elif arch == "oblique":
            base_core = ObliqueRandomForestClassifier(
                n_estimators=120, n_projections=16, k_proj=3, random_state=RANDOM_SEED, n_jobs=-1
            )
        elif arch == "cascade":
            base_core = CascadeForestClassifier(
                n_layers_max=5, patience=1, n_estimators_per_forest=100, random_state=RANDOM_SEED, n_jobs=-1
            )
        else:
            base_core = RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            )

        if st["use_proximity"] and arch == "rf":
            marg_core: Any = RFProximityRefiner(
                base_estimator=base_core,
                beta=st["beta"],
                top_k=15,
                power=2.0,
                random_state=RANDOM_SEED,
            )
        else:
            marg_core = base_core

        if st["use_lp_hybrid"]:
            lp_est = (
                clone(base_core)
                if arch in ("rf", "rotation")
                else RandomForestClassifier(
                    n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
                )
            )
            final_core: Any = LabelPowersetHybridClassifier(
                lp_estimator=lp_est,
                marg_estimator=marg_core,
                lam=st["lam"],
                empty_conf_thresh=st["empty_conf_thresh"],
                rescue_mode="top1_marginal",
                random_state=RANDOM_SEED,
            )
        else:
            final_core = marg_core

        if st["use_polymorph"]:
            fe_s1 = _make_fe(st["fe_mode"], selected_phys=st["selected_phys"])
            if st["use_two_regime"]:
                poly_a = PolymorphRefiner(
                    stage1_estimator=clone(final_core),
                    feature_engineer=fe_s1,
                    gamma=st["gamma"],
                    p_drop=st["p_drop"],
                    copy_weight=0.5,
                    comp_weight_alpha=st["comp_weight_alpha"],
                    random_state=RANDOM_SEED,
                )
                return RegimeRoutedForest(
                    estimator_a=poly_a,
                    estimator_b=RandomForestClassifier(
                        n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
                    ),
                    feature_engineer_a=_IdentityDFTransformer(),
                    feature_engineer_b=_make_fe(st["fe_mode"], selected_phys=st["selected_phys"]),
                    p_drop=0.0,
                    comp_weight_alpha=st["comp_weight_alpha"],
                    random_state=RANDOM_SEED,
                )
            return PolymorphRefiner(
                stage1_estimator=clone(final_core),
                feature_engineer=fe_s1,
                gamma=st["gamma"],
                p_drop=st["p_drop"],
                copy_weight=0.5,
                comp_weight_alpha=st["comp_weight_alpha"],
                random_state=RANDOM_SEED,
            )

        return _wrap_with_a1_a2(
            final_core,
            use_two_regime=st["use_two_regime"],
            fe_mode=st["fe_mode"],
            selected_phys=st["selected_phys"],
            p_drop=st["p_drop"],
            comp_weight_alpha=st["comp_weight_alpha"],
        )

    for step_name, patch in candidate_steps:
        if step_name == "A7_rf_leaf_proximity" and state["core_arch"] != "rf":
            selection_log["additive_integration"].append(
                {
                    "step": step_name,
                    "accepted": False,
                    "reason": f"Skipped RFProximityRefiner because core_arch={state['core_arch']} has no .apply()",
                    "internal_score": current_score,
                }
            )
            continue

        cand_state = dict(state)
        cand_state.update(patch)
        cand_est = _build_from_state_safe(cand_state)
        t0 = time.time()
        cand_res = evaluate_raw_estimator_3way(cand_est, X_train, Y_train)
        cand_score = float(cand_res["internal_score"])
        cand_htm = float(cand_res["ht_masked_a354"]["micro_f1"])
        cand_gcv = float(cand_res["train_group_cv5"]["micro_f1"])

        accepted = (
            cand_score > current_score + 1e-5
            and cand_htm >= current_htm - 0.015
            and cand_gcv >= current_gcv - 0.010
        )
        selection_log["additive_integration"].append(
            {
                "step": step_name,
                "patch": patch,
                "prev_score": current_score,
                "cand_score": cand_score,
                "delta": cand_score - current_score,
                "cand_htm_a354_micro": cand_htm,
                "cand_gcv5_micro": cand_gcv,
                "accepted": bool(accepted),
            }
        )
        tag = "ACCEPT" if accepted else "REJECT"
        print(
            f"[Additive-{tag}] {step_name}: {current_score:.4f} -> {cand_score:.4f} "
            f"(delta={cand_score - current_score:+.4f}, HTM={cand_htm:.4f}, GCV5={cand_gcv:.4f}) ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if accepted:
            state = cand_state
            current_score = cand_score
            current_htm = cand_htm
            current_gcv = cand_gcv
            current_est = cand_est
            current_res = cand_res

    ablation_models.append(
        (
            "A_combined_converged",
            "A-Combined",
            f"Additive converged Direction A ({state})",
            current_est,
            current_res,
        )
    )

    # ------------------------------------------------------------------
    # Save Selection Log & Best Config BEFORE Blind Evaluation
    # ------------------------------------------------------------------
    best_config = {
        "winning_model": "A_combined_converged",
        "anchor_internal_score": float(a0_int["internal_score"]),
        "winning_internal_score": float(current_res["internal_score"]),
        "internal_score_gain": float(current_res["internal_score"] - a0_int["internal_score"]),
        "state": state,
        "a1_base": {
            "use_two_regime": use_two_regime,
            "p_drop": best_p_drop,
        },
        "a2_base": {
            "fe_mode": best_a2_mode,
            "selected_phys": best_a2_phys,
            "auto_m1_screened_phys": auto_phys,
        },
        "internal_metrics": {
            "train_cv5": current_res["train_cv5"],
            "train_group_cv5": current_res["train_group_cv5"],
            "ht_masked_a354": current_res["ht_masked_a354"],
            "ht_masked_600": current_res["ht_masked_600"],
        },
    }
    save_json(selection_log, OUTPUTS_DIR / "direction_a_selection_log.json")
    save_json(best_config, OUTPUTS_DIR / "direction_a_best_config.json")

    # ------------------------------------------------------------------
    # Final Blind Evaluation on Test-151 & Gen-29 + Save OOF .npz Artifacts
    # ------------------------------------------------------------------
    npz_save_set = {
        "A0_converged_rf",
        "A1_wt_norm_ht_dropout",
        "A1_two_regime_routed",
        "A2_minphys_groupcv",
        "A3_inv_comp_weight",
        "A4_rotation_rf",
        "A4_oblique_rf",
        "A5_cascade_forest",
        "A6_lp23_hybrid_decode",
        "A7_rf_leaf_proximity",
        "A8_polymorph_refiner",
        "A_combined_converged",
    }

    summary_rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []

    print("\n--- Final Blind Evaluation (Test-151 & Gen-29) ---", flush=True)
    for name, axis, desc, est_tmpl, int_res in ablation_models:
        blind_res = evaluate_blind_splits(
            est_tmpl, X_train, Y_train, X_test, Y_test, X_gen, Y_gen
        )
        if name in npz_save_set:
            save_oof_npz(name, int_res, blind_res)

        all_splits = {
            "train_cv5": int_res["train_cv5"],
            "train_group_cv5": int_res["train_group_cv5"],
            "ht_masked_a354": int_res["ht_masked_a354"],
            "ht_masked_600": int_res["ht_masked_600"],
            "test_151": blind_res["test_151"],
            "gen_29": blind_res["gen_29"],
        }
        for split_name, metrics in all_splits.items():
            summary_rows.append(
                metrics_to_summary_row(
                    name,
                    split_name,
                    metrics,
                    extra={
                        "axis": axis,
                        "internal_score": int_res["internal_score"],
                        "cv5_comp": int_res["score_breakdown"]["cv5_comp"],
                        "gcv5_comp": int_res["score_breakdown"]["gcv5_comp"],
                        "htm_comp": int_res["score_breakdown"]["htm_comp"],
                    },
                )
            )
        json_records.append(
            {
                "model": name,
                "axis": axis,
                "description": desc,
                "internal_score": int_res["internal_score"],
                "score_breakdown": int_res["score_breakdown"],
                "splits": all_splits,
            }
        )
        te = blind_res["test_151"]
        ge = blind_res["gen_29"]
        print(
            f"[Blind] {name:<24s} | Test151(acc={te['subset_accuracy']:.4f}, micro={te['micro_f1']:.4f}, macro_p={te['macro_f1_present']:.4f}) "
            f"| Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f}, macro_p={ge['macro_f1_present']:.4f})",
            flush=True,
        )

    ablation_df = pd.DataFrame(summary_rows)
    ablation_df.to_csv(OUTPUTS_DIR / "direction_a_ablations.csv", index=False, encoding="utf-8")
    save_json(
        {"best_config": best_config, "ablations": json_records},
        OUTPUTS_DIR / "direction_a_ablations.json",
    )

    # ------------------------------------------------------------------
    # MultiSeed-5 Evaluation for Converged-RF & Top Direction A Variants
    # ------------------------------------------------------------------
    # Pick top 2 distinct Direction A variants besides A1_two_regime_routed & A_combined_converged
    ranked_single = sorted(
        [
            (n, e, ir["internal_score"])
            for (n, _, _, e, ir) in ablation_models
            if n not in ("A0_converged_rf", "A1_two_regime_routed", "A_combined_converged")
        ],
        key=lambda x: x[2],
        reverse=True,
    )
    multiseed_map: dict[str, Any] = {
        "A0_converged_rf": a0_est,
        "A1_two_regime_routed": best_rr_est,
    }
    for top_name, top_est, _ in ranked_single[:2]:
        multiseed_map[top_name] = top_est
    multiseed_map["A_combined_converged"] = current_est

    print("\n--- Running MultiSeed-5 Evaluation ---", flush=True)
    ms_df = run_multiseed_raw(multiseed_map, X_raw, Y, X_gen, Y_gen)
    ms_df.to_csv(OUTPUTS_DIR / "direction_a_multiseed.csv", index=False, encoding="utf-8")

    ms_summary = ms_df[ms_df["seed"].isin(["mean", "std"])]
    for model_name in multiseed_map:
        for split_tag in ("test_20pct", "gen_29"):
            sub = ms_summary[(ms_summary["model"] == model_name) & (ms_summary["split"] == split_tag)]
            mean_r = sub[sub["seed"] == "mean"].iloc[0]
            std_r = sub[sub["seed"] == "std"].iloc[0]
            print(
                f"[MultiSeed-5] {model_name:<24s} | {split_tag:<10s} | "
                f"acc={mean_r['subset_accuracy']:.4f}±{std_r['subset_accuracy']:.4f}, "
                f"micro={mean_r['micro_f1']:.4f}±{std_r['micro_f1']:.4f}, "
                f"macro_p={mean_r['macro_f1_present']:.4f}±{std_r['macro_f1_present']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
