"""Milestone 2 (Phase 3): Converged RF Diagnostics, Interpretability & Alt-Model Comparison."""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import optuna
import pandas as pd
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import (
    COMPOSITION_COLS,
    DATASET_A_COUNT,
    MULTI_SEEDS,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.data_utils import (
    SafeBinaryEstimator,
    get_canonical_split,
    get_composition_groups,
    get_dataset_ab_indicator,
    get_group_cv,
    get_multilabel_cv,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.features import GlassCeramicFeatureEngineer
from src.metrics import (
    evaluate_multilabel,
    extract_positive_probs,
    metrics_to_summary_row,
    save_json,
)
from src.models import (
    EnsembleClassifierChains,
    WithinCVImportanceSelector,
    apply_thresholds,
    compute_oof_predictions,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _build_converged_rf_from_config(cfg: dict[str, Any]) -> tuple[Any, GlassCeramicFeatureEngineer, Any | None]:
    fe = GlassCeramicFeatureEngineer(cfg["feature_mode"])
    top_k = cfg.get("feature_selector_top_k")
    selector = WithinCVImportanceSelector(top_k=int(top_k), random_state=RANDOM_SEED) if top_k else None

    p = cfg["rf_params"]
    arch = cfg["architecture"]
    max_samples = None if p.get("max_samples", 1.0) == 1.0 else p["max_samples"]
    base_rf = RandomForestClassifier(
        n_estimators=int(p["n_estimators"]),
        max_features=p["max_features"],
        max_depth=p["max_depth"],
        min_samples_leaf=int(p["min_samples_leaf"]),
        min_samples_split=int(p["min_samples_split"]),
        max_samples=max_samples,
        ccp_alpha=float(p.get("ccp_alpha", 0.0)),
        class_weight=p.get("class_weight", None),
        random_state=RANDOM_SEED,
        n_jobs=1 if arch in ("multioutput", "ecc_10") else -1,
    )
    if arch == "multioutput":
        est = MultiOutputClassifier(SafeBinaryEstimator(base_rf), n_jobs=-1)
    elif arch == "ecc_10":
        est = EnsembleClassifierChains(SafeBinaryEstimator(base_rf), n_chains=10, random_state=RANDOM_SEED)
    else:
        est = base_rf
    return est, fe, selector


def _evaluate_model_full(
    model_name: str,
    protocol_desc: str,
    estimator_template: Any,
    feature_engineer: GlassCeramicFeatureEngineer,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    feature_selector: Any | None = None,
    use_threshold_tuning: bool = False,
    best_params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Evaluate any model cleanly on Train-CV-5, Test-151, and Gen-29."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        oof_def, oof_tuned, oof_prob, full_thresholds = compute_oof_predictions(
            estimator_template=estimator_template,
            feature_engineer=feature_engineer,
            X_train=X_train,
            Y_train=Y_train,
            n_outer_splits=5,
            n_inner_splits=3,
            random_state=RANDOM_SEED,
            feature_selector=feature_selector,
            use_nested_thresholds=use_threshold_tuning,
        )

    fe_full = clone(feature_engineer)
    X_tr_fe = fe_full.fit_transform(X_train, Y_train)
    X_te_fe = fe_full.transform(X_test)
    X_ge_fe = fe_full.transform(X_gen)

    if feature_selector is not None:
        sel_full = clone(feature_selector)
        X_tr_use = sel_full.fit_transform(X_tr_fe, Y_train)
        X_te_use = sel_full.transform(X_te_fe)
        X_ge_use = sel_full.transform(X_ge_fe)
    else:
        X_tr_use, X_te_use, X_ge_use = X_tr_fe, X_te_fe, X_ge_fe

    fitted = clone(estimator_template)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        fitted.fit(X_tr_use, Y_train)

    test_prob = extract_positive_probs(fitted, X_te_use)
    gen_prob = extract_positive_probs(fitted, X_ge_use)

    if use_threshold_tuning:
        oof_pred = oof_tuned
        test_pred = apply_thresholds(test_prob, full_thresholds)
        gen_pred = apply_thresholds(gen_prob, full_thresholds)
    else:
        oof_pred = oof_def
        test_pred = (test_prob >= 0.5).astype(int)
        gen_pred = (gen_prob >= 0.5).astype(int)

    record = {
        "model": model_name,
        "protocol": protocol_desc,
        "feature_mode": feature_engineer.feature_set,
        "n_features_used": int(X_tr_use.shape[1]),
        "best_params": best_params or {},
        "splits": {
            "train_cv5_oof": evaluate_multilabel(Y_train, oof_pred, oof_prob),
            "test_151": evaluate_multilabel(Y_test, test_pred, test_prob),
            "gen_29": evaluate_multilabel(Y_gen, gen_pred, gen_prob),
        },
    }
    cv = record["splits"]["train_cv5_oof"]
    te = record["splits"]["test_151"]
    ge = record["splits"]["gen_29"]
    print(
        f"[Eval] {model_name}: CV5(acc={cv['subset_accuracy']:.4f}, micro={cv['micro_f1']:.4f}, macro_p={cv['macro_f1_present']:.4f}) | Test(acc={te['subset_accuracy']:.4f}, micro={te['micro_f1']:.4f}) | Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f})",
        flush=True,
    )
    return record, fitted, X_tr_use, X_te_use, X_ge_use, test_pred, gen_pred


def _tune_alternative_model(
    model_key: str,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    feature_engineer: GlassCeramicFeatureEngineer,
    feature_selector: Any | None = None,
    n_trials: int = 12,
) -> tuple[Any, dict[str, Any]]:
    """Tune alternative ML models strictly on Train-600 5-fold MultilabelStratifiedKFold."""
    cv = get_multilabel_cv(n_splits=5, random_state=RANDOM_SEED)
    folds_cache: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for tr_idx, va_idx in cv.split(X_train, Y_train):
        fe = clone(feature_engineer)
        X_tr_f = fe.fit_transform(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
        X_va_f = fe.transform(X_train.iloc[va_idx])
        Y_tr_f = Y_train.iloc[tr_idx]
        if feature_selector is not None:
            sel = clone(feature_selector)
            X_tr_f = sel.fit_transform(X_tr_f, Y_tr_f)
            X_va_f = sel.transform(X_va_f)
        folds_cache.append((va_idx, X_tr_f, Y_tr_f, X_va_f))

    y_true_arr = Y_train.to_numpy(dtype=int)
    present_mask = y_true_arr.sum(axis=0) > 0

    def _build(params: dict[str, Any]) -> Any:
        if model_key == "Alt-ExtraTrees":
            return ExtraTreesClassifier(
                n_estimators=int(params["n_estimators"]),
                max_features=params["max_features"],
                max_depth=params["max_depth"],
                min_samples_leaf=int(params["min_samples_leaf"]),
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
        if model_key == "Alt-XGBoost":
            return MultiOutputClassifier(
                SafeBinaryEstimator(
                    XGBClassifier(
                        n_estimators=int(params["n_estimators"]),
                        max_depth=int(params["max_depth"]),
                        learning_rate=float(params["learning_rate"]),
                        subsample=float(params["subsample"]),
                        colsample_bytree=float(params["colsample_bytree"]),
                        eval_metric="logloss",
                        random_state=RANDOM_SEED,
                        n_jobs=4,
                    )
                ),
                n_jobs=1,
            )
        if model_key == "Alt-LightGBM":
            return MultiOutputClassifier(
                SafeBinaryEstimator(
                    LGBMClassifier(
                        n_estimators=int(params["n_estimators"]),
                        num_leaves=int(params["num_leaves"]),
                        learning_rate=float(params["learning_rate"]),
                        subsample=float(params["subsample"]),
                        colsample_bytree=float(params["colsample_bytree"]),
                        min_child_samples=int(params["min_child_samples"]),
                        random_state=RANDOM_SEED,
                        verbose=-1,
                        n_jobs=4,
                    )
                ),
                n_jobs=1,
            )
        if model_key == "Alt-CatBoost":
            return MultiOutputClassifier(
                SafeBinaryEstimator(
                    CatBoostClassifier(
                        iterations=int(params["iterations"]),
                        depth=int(params["depth"]),
                        learning_rate=float(params["learning_rate"]),
                        l2_leaf_reg=float(params["l2_leaf_reg"]),
                        random_seed=RANDOM_SEED,
                        verbose=0,
                        thread_count=4,
                    )
                ),
                n_jobs=1,
            )
        if model_key == "Alt-MLP":
            arch_map = {"64": (64,), "128": (128,), "128_64": (128, 64)}
            return MultiOutputClassifier(
                SafeBinaryEstimator(
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "mlp",
                                MLPClassifier(
                                    hidden_layer_sizes=arch_map[params["arch"]],
                                    alpha=float(params["alpha"]),
                                    learning_rate_init=float(params["lr"]),
                                    max_iter=500,
                                    early_stopping=True,
                                    random_state=RANDOM_SEED,
                                ),
                            ),
                        ]
                    )
                ),
                n_jobs=-1,
            )
        if model_key == "Alt-SVC":
            return MultiOutputClassifier(
                SafeBinaryEstimator(
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "svc",
                                SVC(
                                    C=float(params["C"]),
                                    gamma=params["gamma"],
                                    class_weight=params["class_weight"],
                                    probability=True,
                                    random_state=RANDOM_SEED,
                                ),
                            ),
                        ]
                    )
                ),
                n_jobs=-1,
            )
        raise ValueError(f"Unknown alt model: {model_key}")

    def objective(trial: optuna.Trial) -> float:
        if model_key == "Alt-ExtraTrees":
            p = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.35, 0.5]),
                "max_depth": trial.suggest_categorical("max_depth", [None, 16, 24]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 2),
            }
        elif model_key == "Alt-XGBoost":
            p = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            }
        elif model_key == "Alt-LightGBM":
            p = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
                "num_leaves": trial.suggest_int("num_leaves", 15, 45),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 20),
            }
        elif model_key == "Alt-CatBoost":
            p = {
                "iterations": trial.suggest_int("iterations", 150, 400, step=50),
                "depth": trial.suggest_int("depth", 4, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }
        elif model_key == "Alt-MLP":
            p = {
                "arch": trial.suggest_categorical("arch", ["64", "128", "128_64"]),
                "alpha": trial.suggest_float("alpha", 1e-4, 1e-1, log=True),
                "lr": trial.suggest_float("lr", 5e-4, 5e-3, log=True),
            }
        else:  # Alt-SVC
            p = {
                "C": trial.suggest_float("C", 0.5, 50.0, log=True),
                "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }

        est_tmpl = _build(p)
        oof_pred = np.zeros_like(y_true_arr)
        for va_idx, X_tr_f, Y_tr_f, X_va_f in folds_cache:
            est = clone(est_tmpl)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                est.fit(X_tr_f, Y_tr_f)
            oof_pred[va_idx] = np.asarray(est.predict(X_va_f), dtype=int)

        micro = float(f1_score(y_true_arr, oof_pred, average="micro", zero_division=0))
        per_cls = f1_score(y_true_arr, oof_pred, average=None, zero_division=0)
        macro_p = float(np.mean(per_cls[present_mask]))
        return 0.5 * micro + 0.5 * macro_p

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )
    study.optimize(objective, n_trials=n_trials)
    best_p = dict(study.best_params)
    return _build(best_p), best_p


def run_multiseed_stability(
    models_map: dict[str, tuple[Any, GlassCeramicFeatureEngineer, Any | None]],
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
) -> pd.DataFrame:
    """Repeat 80:20 random splits across MULTI_SEEDS=[42, 0, 1, 2024, 2025]."""
    rows: list[dict[str, Any]] = []
    for seed in MULTI_SEEDS:
        X_tr, X_te, Y_tr, Y_te = get_canonical_split(X_raw, Y, random_state=seed)
        for name, (tmpl, fe_tmpl, sel_tmpl) in models_map.items():
            fe = clone(fe_tmpl)
            X_tr_fe = fe.fit_transform(X_tr, Y_tr)
            X_te_fe = fe.transform(X_te)
            X_ge_fe = fe.transform(X_gen)
            if sel_tmpl is not None:
                sel = clone(sel_tmpl)
                X_tr_use = sel.fit_transform(X_tr_fe, Y_tr)
                X_te_use = sel.transform(X_te_fe)
                X_ge_use = sel.transform(X_ge_fe)
            else:
                X_tr_use, X_te_use, X_ge_use = X_tr_fe, X_te_fe, X_ge_fe

            est = clone(tmpl)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                est.fit(X_tr_use, Y_tr)

            te_prob = extract_positive_probs(est, X_te_use)
            te_pred = np.asarray(est.predict(X_te_use), dtype=int)
            ge_prob = extract_positive_probs(est, X_ge_use)
            ge_pred = np.asarray(est.predict(X_ge_use), dtype=int)

            for split_tag, yt, yp, ypr in [
                ("test_20pct", Y_te, te_pred, te_prob),
                ("gen_29", Y_gen, ge_pred, ge_prob),
            ]:
                m = evaluate_multilabel(yt, yp, ypr)
                rows.append(
                    metrics_to_summary_row(
                        name, split_tag, m, extra={"seed": str(seed)}
                    )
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
    for (name, split_tag), grp in df_seeds.groupby(["model", "split"], sort=False):
        for agg_name, fn in [("mean", np.mean), ("std", np.std)]:
            row = {
                "model": name,
                "split": split_tag,
                "n_samples": int(grp["n_samples"].iloc[0]),
                "seed": agg_name,
            }
            for col in metric_cols:
                vals = grp[col].to_numpy(dtype=float)
                row[col] = float(fn(vals, ddof=1) if agg_name == "std" else fn(vals))
            summary_rows.append(row)

    return pd.concat([df_seeds, pd.DataFrame(summary_rows)], ignore_index=True)


def run_group_cv_diagnostic(
    models_map: dict[str, tuple[Any, GlassCeramicFeatureEngineer, Any | None]],
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
) -> pd.DataFrame:
    """Measure unseen-composition extrapolation via GroupKFold(5) on Dataset C & Dataset A."""
    rows: list[dict[str, Any]] = []
    subsets = [
        ("Dataset-C-751", X_raw, Y),
        ("Dataset-A-449", X_raw.iloc[:DATASET_A_COUNT].copy(), Y.iloc[:DATASET_A_COUNT].copy()),
    ]
    grp_cv = get_group_cv(n_splits=5)

    for scope_name, X_sub, Y_sub in subsets:
        groups = get_composition_groups(X_sub, decimals=2)
        for name, (tmpl, fe_tmpl, sel_tmpl) in models_map.items():
            oof_prob = np.zeros(Y_sub.shape, dtype=float)
            oof_pred = np.zeros(Y_sub.shape, dtype=int)
            for tr_idx, va_idx in grp_cv.split(X_sub, Y_sub, groups=groups):
                fe = clone(fe_tmpl)
                X_tr_fe = fe.fit_transform(X_sub.iloc[tr_idx], Y_sub.iloc[tr_idx])
                X_va_fe = fe.transform(X_sub.iloc[va_idx])
                if sel_tmpl is not None:
                    sel = clone(sel_tmpl)
                    X_tr_use = sel.fit_transform(X_tr_fe, Y_sub.iloc[tr_idx])
                    X_va_use = sel.transform(X_va_fe)
                else:
                    X_tr_use, X_va_use = X_tr_fe, X_va_fe

                est = clone(tmpl)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    est.fit(X_tr_use, Y_sub.iloc[tr_idx])
                oof_prob[va_idx] = extract_positive_probs(est, X_va_use)
                oof_pred[va_idx] = np.asarray(est.predict(X_va_use), dtype=int)

            m = evaluate_multilabel(Y_sub, oof_pred, oof_prob)
            rows.append(
                metrics_to_summary_row(
                    name,
                    scope_name,
                    m,
                    extra={"n_unique_groups": int(len(np.unique(groups)))},
                )
            )
    return pd.DataFrame(rows)


def compute_interpretability(
    fitted_rf: Any,
    X_test_use: pd.DataFrame,
    Y_test: pd.DataFrame,
) -> pd.DataFrame:
    """Compute Gini, Permutation (micro_f1), and SHAP TreeExplainer importance."""
    feature_names = list(X_test_use.columns)

    # 1. Gini impurity importance
    if hasattr(fitted_rf, "feature_importances_"):
        gini_imp = np.asarray(fitted_rf.feature_importances_, dtype=float)
    elif hasattr(fitted_rf, "estimators_"):
        imps = []
        for est in fitted_rf.estimators_:
            inner = getattr(est, "fitted_estimator_", est)
            if inner is not None and hasattr(inner, "feature_importances_"):
                imps.append(inner.feature_importances_)
        gini_imp = np.mean(imps, axis=0) if imps else np.zeros(len(feature_names))
    else:
        gini_imp = np.zeros(len(feature_names))

    # 2. Permutation importance on Test-151 (micro_f1)
    micro_scorer = make_scorer(f1_score, average="micro", zero_division=0)
    perm = permutation_importance(
        fitted_rf,
        X_test_use,
        Y_test,
        scoring=micro_scorer,
        n_repeats=15,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    # 3. SHAP TreeExplainer
    def _extract_mean_abs_shap(tree_est: Any, X_eval: pd.DataFrame) -> np.ndarray:
        explainer = shap.TreeExplainer(tree_est)
        sv = explainer.shap_values(X_eval, check_additivity=False)
        if isinstance(sv, list):
            # list over classes/outputs -> take positive class or average
            arrs = [np.abs(np.asarray(a, dtype=float)) for a in sv]
            # each arr shape could be (n_samples, n_features) or (n_samples, n_features, 2)
            per_out = []
            for a in arrs:
                if a.ndim == 3:
                    per_out.append(a[:, :, 1].mean(axis=0))
                else:
                    per_out.append(a.mean(axis=0))
            return np.mean(per_out, axis=0)
        sv_arr = np.asarray(sv, dtype=float)
        if sv_arr.ndim == 4:
            # (n_samples, n_features, n_classes, n_outputs) or (n_samples, n_features, n_outputs, 2)
            return np.abs(sv_arr[:, :, :, 1]).mean(axis=(0, 2))
        if sv_arr.ndim == 3:
            # (n_samples, n_features, n_outputs) or (n_samples, n_features, 2)
            return np.abs(sv_arr).mean(axis=(0, 2))
        return np.abs(sv_arr).mean(axis=0)

    if hasattr(fitted_rf, "estimators_") and not hasattr(fitted_rf, "feature_importances_"):
        shaps = []
        for est in fitted_rf.estimators_:
            inner = getattr(est, "fitted_estimator_", est)
            if inner is not None:
                shaps.append(_extract_mean_abs_shap(inner, X_test_use))
        mean_abs_shap = np.mean(shaps, axis=0) if shaps else np.zeros(len(feature_names))
    else:
        mean_abs_shap = _extract_mean_abs_shap(fitted_rf, X_test_use)

    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
            "permutation_importance_mean": perm.importances_mean,
            "permutation_importance_std": perm.importances_std,
            "gini_importance": gini_imp,
        }
    ).sort_values("mean_abs_shap", ascending=False, kind="mergesort")
    return imp_df.reset_index(drop=True)


def build_error_analysis(
    X_raw: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    clean_test_pred: np.ndarray,
    conv_test_pred: np.ndarray,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    clean_gen_pred: np.ndarray,
    conv_gen_pred: np.ndarray,
) -> pd.DataFrame:
    """Create sample-level error analysis table across Test-151 and Gen-29."""
    ab_all = get_dataset_ab_indicator(len(X_raw))

    def _phases_str(row_vec: np.ndarray) -> str:
        active = [TARGET_COLS[j] for j, v in enumerate(row_vec) if int(v) == 1]
        return "; ".join(active) if active else "None"

    rows: list[dict[str, Any]] = []
    # Test-151
    for pos_i, orig_idx in enumerate(X_test.index):
        yt = Y_test.iloc[pos_i].to_numpy(dtype=int)
        yc = np.asarray(clean_test_pred[pos_i], dtype=int)
        yv = np.asarray(conv_test_pred[pos_i], dtype=int)
        fp = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if yv[j] == 1 and yt[j] == 0]
        fn = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if yv[j] == 0 and yt[j] == 1]
        comp_sum = float(X_test.iloc[pos_i][COMPOSITION_COLS].sum())
        non_las = float(
            X_test.iloc[pos_i][[c for c in COMPOSITION_COLS if c not in ("Al2O3", "SiO2", "Li2O")]].sum()
        )
        rows.append(
            {
                "split": "test_151",
                "sample_idx": int(orig_idx),
                "regime": f"Dataset_{ab_all[int(orig_idx)]}",
                "true_phases": _phases_str(yt),
                "clean_rf_pred": _phases_str(yc),
                "converged_rf_pred": _phases_str(yv),
                "clean_rf_exact_match": bool(np.array_equal(yt, yc)),
                "converged_rf_exact_match": bool(np.array_equal(yt, yv)),
                "converged_false_positives": "; ".join(fp),
                "converged_false_negatives": "; ".join(fn),
                "comp_sum_wt": comp_sum,
                "non_las_wt": non_las,
                "T_nucleation": float(X_test.iloc[pos_i]["T_nucleation"]),
                "T_crystal": float(X_test.iloc[pos_i]["T_crystal"]),
            }
        )

    # Gen-29
    for pos_i, orig_idx in enumerate(X_gen.index):
        yt = Y_gen.iloc[pos_i].to_numpy(dtype=int)
        yc = np.asarray(clean_gen_pred[pos_i], dtype=int)
        yv = np.asarray(conv_gen_pred[pos_i], dtype=int)
        fp = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if yv[j] == 1 and yt[j] == 0]
        fn = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if yv[j] == 0 and yt[j] == 1]
        t_nuc = float(X_gen.iloc[pos_i]["T_nucleation"])
        t_crys = float(X_gen.iloc[pos_i]["T_crystal"])
        regime = "Gen_HT_missing" if (t_nuc == 0.0 and t_crys == 0.0) else "Gen_HT_present"
        comp_sum = float(X_gen.iloc[pos_i][COMPOSITION_COLS].sum())
        non_las = float(
            X_gen.iloc[pos_i][[c for c in COMPOSITION_COLS if c not in ("Al2O3", "SiO2", "Li2O")]].sum()
        )
        rows.append(
            {
                "split": "gen_29",
                "sample_idx": int(orig_idx),
                "regime": regime,
                "true_phases": _phases_str(yt),
                "clean_rf_pred": _phases_str(yc),
                "converged_rf_pred": _phases_str(yv),
                "clean_rf_exact_match": bool(np.array_equal(yt, yc)),
                "converged_rf_exact_match": bool(np.array_equal(yt, yv)),
                "converged_false_positives": "; ".join(fp),
                "converged_false_negatives": "; ".join(fn),
                "comp_sum_wt": comp_sum,
                "non_las_wt": non_las,
                "T_nucleation": t_nuc,
                "T_crystal": t_crys,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "rf_best_config.json", encoding="utf-8") as f:
        best_cfg = json.load(f)

    _, X_raw, Y = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)

    # 1. Clean-RF-Default anchor (raw33)
    clean_tmpl = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
    clean_fe = GlassCeramicFeatureEngineer("raw33")
    clean_rec, _, _, _, _, clean_te_pred, clean_ge_pred = _evaluate_model_full(
        "Clean-RF-Default",
        "Baseline-Clean default RF(100) on raw33",
        clean_tmpl,
        clean_fe,
        X_train,
        Y_train,
        X_test,
        Y_test,
        X_gen,
        Y_gen,
        best_params={"n_estimators": 100, "max_features": "sqrt"},
    )

    # 2. Converged-RF (from Phase 2 rf_best_config.json)
    conv_tmpl, conv_fe, conv_sel = _build_converged_rf_from_config(best_cfg)
    conv_rec, conv_fitted, _, conv_te_use, _, conv_te_pred, conv_ge_pred = _evaluate_model_full(
        "Converged-RF",
        f"Converged RF ({best_cfg['winner_experiment']}, {best_cfg['feature_mode']})",
        conv_tmpl,
        conv_fe,
        X_train,
        Y_train,
        X_test,
        Y_test,
        X_gen,
        Y_gen,
        feature_selector=conv_sel,
        use_threshold_tuning=bool(best_cfg["use_threshold_tuning"]),
        best_params=best_cfg["rf_params"],
    )

    # 3. Late-stage Alternative ML Models (R3) on the exact same converged feature set
    alt_keys = [
        ("Alt-ExtraTrees", 12),
        ("Alt-XGBoost", 10),
        ("Alt-LightGBM", 10),
        ("Alt-CatBoost", 8),
        ("Alt-MLP", 10),
        ("Alt-SVC", 10),
    ]
    all_records: list[dict[str, Any]] = [clean_rec, conv_rec]
    stability_models: dict[str, tuple[Any, GlassCeramicFeatureEngineer, Any | None]] = {
        "Clean-RF-Default": (clean_tmpl, clean_fe, None),
        "Converged-RF": (conv_tmpl, conv_fe, conv_sel),
    }
    group_cv_models: dict[str, tuple[Any, GlassCeramicFeatureEngineer, Any | None]] = {
        "Clean-RF-Default": (clean_tmpl, clean_fe, None),
        "Converged-RF": (conv_tmpl, conv_fe, conv_sel),
    }

    for alt_name, n_trials in alt_keys:
        alt_tmpl, alt_params = _tune_alternative_model(
            alt_name, X_train, Y_train, conv_fe, feature_selector=conv_sel, n_trials=n_trials
        )
        alt_rec, _, _, _, _, _, _ = _evaluate_model_full(
            alt_name,
            f"5-fold CV Optuna tuned on {best_cfg['feature_mode']}",
            alt_tmpl,
            conv_fe,
            X_train,
            Y_train,
            X_test,
            Y_test,
            X_gen,
            Y_gen,
            feature_selector=conv_sel,
            use_threshold_tuning=False,
            best_params=alt_params,
        )
        all_records.append(alt_rec)
        stability_models[alt_name] = (alt_tmpl, conv_fe, conv_sel)
        if alt_name in ("Alt-ExtraTrees", "Alt-XGBoost"):
            group_cv_models[alt_name] = (alt_tmpl, conv_fe, conv_sel)

    # Save final_model_comparison.csv & .json
    comp_rows = []
    for rec in all_records:
        for split_name, metrics in rec["splits"].items():
            comp_rows.append(
                metrics_to_summary_row(
                    rec["model"],
                    split_name,
                    metrics,
                    extra={
                        "feature_mode": rec["feature_mode"],
                        "n_features_used": rec["n_features_used"],
                    },
                )
            )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUTPUTS_DIR / "final_model_comparison.csv", index=False, encoding="utf-8")
    save_json(
        {"converged_rf_config": best_cfg, "models": all_records},
        OUTPUTS_DIR / "final_model_comparison.json",
    )

    # 4. MultiSeed-5 stability
    ms_df = run_multiseed_stability(stability_models, X_raw, Y, X_gen, Y_gen)
    ms_df.to_csv(OUTPUTS_DIR / "multiseed_stability.csv", index=False, encoding="utf-8")

    # 5. GroupCV-5 diagnostic
    gcv_df = run_group_cv_diagnostic(group_cv_models, X_raw, Y)
    gcv_df.to_csv(OUTPUTS_DIR / "group_cv_diagnostic.csv", index=False, encoding="utf-8")

    # 6. Feature Importance & SHAP
    imp_df = compute_interpretability(conv_fitted, conv_te_use, Y_test)
    imp_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False, encoding="utf-8")

    # 7. Error Analysis
    err_df = build_error_analysis(
        X_raw,
        X_test,
        Y_test,
        clean_te_pred,
        conv_te_pred,
        X_gen,
        Y_gen,
        clean_ge_pred,
        conv_ge_pred,
    )
    err_df.to_csv(OUTPUTS_DIR / "error_analysis.csv", index=False, encoding="utf-8")

    print("\n--- Final Model Comparison Summary ---")
    print(
        comp_df[
            [
                "model",
                "split",
                "subset_accuracy",
                "hamming_loss",
                "micro_f1",
                "macro_f1_present",
                "macro_pr_auc_present",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )


if __name__ == "__main__":
    main()
