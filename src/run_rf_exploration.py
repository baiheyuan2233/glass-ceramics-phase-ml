"""Milestone 2 (Phase 1 & 2): Broad-to-Narrow RF Optimization & Controlled Ablations."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier

from src.config import OUTPUTS_DIR, RANDOM_SEED, TARGET_COLS
from src.data_utils import (
    SafeBinaryEstimator,
    get_canonical_split,
    get_composition_groups,
    get_group_cv,
    get_multilabel_cv,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.features import FeatureSetMode, GlassCeramicFeatureEngineer
from src.metrics import (
    evaluate_multilabel,
    extract_positive_probs,
    metrics_to_summary_row,
    save_json,
)
from src.models import (
    EnsembleClassifierChains,
    WithinCVImportanceSelector,
    WithinFoldCalibratedBinaryEstimator,
    WithinFoldResampledBinaryEstimator,
    apply_thresholds,
    compute_oof_predictions,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def evaluate_ablation_experiment(
    exp_name: str,
    axis: str,
    description: str,
    estimator_template: Any,
    feature_mode: FeatureSetMode,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    feature_selector: Any | None = None,
    use_threshold_tuning: bool = False,
) -> dict[str, Any]:
    """Run one controlled ablation across Train-CV-5, Test-151, and Gen-29."""
    fe = GlassCeramicFeatureEngineer(feature_mode)
    oof_def, oof_tuned, oof_prob, full_thresholds = compute_oof_predictions(
        estimator_template=estimator_template,
        feature_engineer=fe,
        X_train=X_train,
        Y_train=Y_train,
        n_outer_splits=5,
        n_inner_splits=3,
        random_state=RANDOM_SEED,
        feature_selector=feature_selector,
        use_nested_thresholds=use_threshold_tuning,
    )

    fe_full = clone(fe)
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

    model = clone(estimator_template)
    model.fit(X_tr_use, Y_train)

    test_prob = extract_positive_probs(model, X_te_use)
    gen_prob = extract_positive_probs(model, X_ge_use)

    if use_threshold_tuning:
        oof_pred = oof_tuned
        test_pred = apply_thresholds(test_prob, full_thresholds)
        gen_pred = apply_thresholds(gen_prob, full_thresholds)
        thresholds_used = [float(t) for t in full_thresholds]
    else:
        oof_pred = oof_def
        test_pred = (test_prob >= 0.5).astype(int)
        gen_pred = (gen_prob >= 0.5).astype(int)
        thresholds_used = [0.5] * len(TARGET_COLS)

    oob_score = getattr(model, "oob_score_", None)
    if oob_score is not None:
        oob_score = float(oob_score)

    res = {
        "experiment": exp_name,
        "axis": axis,
        "description": description,
        "feature_mode": feature_mode,
        "n_features_used": int(X_tr_use.shape[1]),
        "use_threshold_tuning": use_threshold_tuning,
        "thresholds": {TARGET_COLS[j]: thresholds_used[j] for j in range(len(TARGET_COLS))},
        "oob_score": oob_score,
        "splits": {
            "train_cv5_oof": evaluate_multilabel(Y_train, oof_pred, oof_prob),
            "test_151": evaluate_multilabel(Y_test, test_pred, test_prob),
            "gen_29": evaluate_multilabel(Y_gen, gen_pred, gen_prob),
        },
    }
    cv = res["splits"]["train_cv5_oof"]
    ge = res["splits"]["gen_29"]
    print(
        f"[{axis}] {exp_name}: CV5(acc={cv['subset_accuracy']:.4f}, micro={cv['micro_f1']:.4f}, macro_p={cv['macro_f1_present']:.4f}) | Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f})",
        flush=True,
    )
    return res


def _selection_score(exp_record: dict[str, Any]) -> float:
    cv = exp_record["splits"]["train_cv5_oof"]
    return 0.5 * cv["micro_f1"] + 0.5 * cv["macro_f1_present"]


def _select_best_axis_a(
    axis_a_records: list[dict[str, Any]],
    anchor_record: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    base_cv = anchor_record["splits"]["train_cv5_oof"]
    base_gen = anchor_record["splits"]["gen_29"]

    passing = []
    for r in axis_a_records:
        cv = r["splits"]["train_cv5_oof"]
        ge = r["splits"]["gen_29"]
        if (
            cv["micro_f1"] >= base_cv["micro_f1"] - 1e-4
            and cv["macro_f1_present"] >= base_cv["macro_f1_present"] - 1e-4
            and ge["micro_f1"] >= base_gen["micro_f1"] - 1e-4
        ):
            passing.append(r)

    if passing:
        best = max(passing, key=_selection_score)
        reason = (
            f"Passed strict narrowing rule (CV5 micro & macro_p >= anchor, Gen-29 >= anchor); "
            f"highest CV5 composite={_selection_score(best):.4f}."
        )
        return best, reason

    non_degrading_gen = [
        r
        for r in axis_a_records
        if r["splits"]["gen_29"]["micro_f1"] >= base_gen["micro_f1"] - 0.02
    ]
    pool = non_degrading_gen if non_degrading_gen else axis_a_records
    best = max(pool, key=_selection_score)
    reason = (
        f"Selected highest CV5 composite={_selection_score(best):.4f} "
        f"among non-degrading Gen-29 candidates."
    )
    return best, reason


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    _, X_raw, Y = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)

    experiments: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Phase 1: Baseline Anchor & Axis A (Feature Engineering & Selection)
    # ------------------------------------------------------------------
    anchor_rf100 = evaluate_ablation_experiment(
        "A0_raw33_rf100",
        "Anchor",
        "Clean-RF-Default (n_estimators=100, raw33)",
        RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1),
        "raw33",
        X_train,
        Y_train,
        X_test,
        Y_test,
        X_gen,
        Y_gen,
    )
    experiments.append(anchor_rf100)

    rf200_template = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1
    )
    anchor_rf200 = evaluate_ablation_experiment(
        "A0_raw33_rf200",
        "Axis-A",
        "Native RF(200) on raw33",
        rf200_template,
        "raw33",
        X_train,
        Y_train,
        X_test,
        Y_test,
        X_gen,
        Y_gen,
    )
    experiments.append(anchor_rf200)

    axis_a_specs: list[tuple[str, FeatureSetMode, str, Any | None]] = [
        ("A1_active31", "active31", "Drop zero-var F, Cr2O3 (31 features)", None),
        ("A2_wt_norm_31", "wt_norm_31", "Row-normalized wt% active + 4 HT (31 features)", None),
        (
            "A3_active31_regime",
            "active31_regime",
            "wt_norm_31 + is_ht_missing + is_ternary_phase_diagram (33)",
            None,
        ),
        ("A2_mol_pct_31", "mol_pct_31", "Halide-safe mol% active + 4 HT (31 features)", None),
        ("A3_domain_only", "domain_only", "Physicochemical & thermal/regime descriptors only (27)", None),
        ("A3_wt_plus_domain", "wt_plus_domain", "wt% norm (31) + domain descriptors (58)", None),
        ("A3_mol_plus_domain", "mol_plus_domain", "mol% (31) + domain descriptors (58)", None),
        ("A4_combined", "combined", "wt% norm + mol% + HT + domain descriptors (85)", None),
        (
            "A5_combined_cv_top40",
            "combined",
            "Within-CV RF importance top-40 from combined",
            WithinCVImportanceSelector(top_k=40, random_state=RANDOM_SEED),
        ),
        (
            "A5_combined_cv_top50",
            "combined",
            "Within-CV RF importance top-50 from combined",
            WithinCVImportanceSelector(top_k=50, random_state=RANDOM_SEED),
        ),
    ]

    axis_a_records: list[dict[str, Any]] = [anchor_rf200]
    for name, mode, desc, sel in axis_a_specs:
        rec = evaluate_ablation_experiment(
            name,
            "Axis-A",
            desc,
            rf200_template,
            mode,
            X_train,
            Y_train,
            X_test,
            Y_test,
            X_gen,
            Y_gen,
            feature_selector=sel,
        )
        experiments.append(rec)
        axis_a_records.append(rec)

    best_a_rec, axis_a_reason = _select_best_axis_a(axis_a_records, anchor_rf200)
    best_feat_mode: FeatureSetMode = best_a_rec["feature_mode"]
    best_selector = (
        WithinCVImportanceSelector(top_k=40, random_state=RANDOM_SEED)
        if best_a_rec["experiment"] == "A5_combined_cv_top40"
        else WithinCVImportanceSelector(top_k=50, random_state=RANDOM_SEED)
        if best_a_rec["experiment"] == "A5_combined_cv_top50"
        else None
    )

    # ------------------------------------------------------------------
    # Axis B: Multi-Label RF Architectures (on best_feat_mode)
    # ------------------------------------------------------------------
    freq_order_desc = list(np.argsort(-Y_train.sum(axis=0).to_numpy()))
    freq_order_asc = list(np.argsort(Y_train.sum(axis=0).to_numpy()))

    axis_b_specs = [
        (
            "B2_mo_rf",
            "MultiOutputClassifier(SafeBinaryEstimator(RF(200)))",
            MultiOutputClassifier(
                SafeBinaryEstimator(
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1)
                ),
                n_jobs=-1,
            ),
        ),
        (
            "B3_chain_freq_desc",
            "ClassifierChain(RF(200), order=freq_desc)",
            ClassifierChain(
                SafeBinaryEstimator(
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
                ),
                order=freq_order_desc,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "B3_chain_freq_asc",
            "ClassifierChain(RF(200), order=freq_asc)",
            ClassifierChain(
                SafeBinaryEstimator(
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
                ),
                order=freq_order_asc,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "B3_ecc_10chains",
            "Ensemble of 10 random ClassifierChains(RF(150))",
            EnsembleClassifierChains(
                base_estimator=SafeBinaryEstimator(
                    RandomForestClassifier(n_estimators=150, random_state=RANDOM_SEED, n_jobs=1)
                ),
                n_chains=10,
                random_state=RANDOM_SEED,
            ),
        ),
    ]
    for name, desc, est in axis_b_specs:
        experiments.append(
            evaluate_ablation_experiment(
                name,
                "Axis-B",
                desc,
                est,
                best_feat_mode,
                X_train,
                Y_train,
                X_test,
                Y_test,
                X_gen,
                Y_gen,
                feature_selector=best_selector,
            )
        )

    # ------------------------------------------------------------------
    # Axis C: Tree Regularization, OOB & ExtraTrees (on best_feat_mode)
    # ------------------------------------------------------------------
    axis_c_specs = [
        (
            "C1_rf_maxfeat_035",
            "Native RF(300, max_features=0.35)",
            RandomForestClassifier(
                n_estimators=300, max_features=0.35, random_state=RANDOM_SEED, n_jobs=-1
            ),
        ),
        (
            "C1_rf_maxfeat_050",
            "Native RF(300, max_features=0.50)",
            RandomForestClassifier(
                n_estimators=300, max_features=0.50, random_state=RANDOM_SEED, n_jobs=-1
            ),
        ),
        (
            "C1_rf_reg_leaf2",
            "Native RF(300, max_features=0.35, min_samples_leaf=2, max_samples=0.85)",
            RandomForestClassifier(
                n_estimators=300,
                max_features=0.35,
                min_samples_leaf=2,
                max_samples=0.85,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
        (
            "C1_rf_reg_depth16",
            "Native RF(300, max_features=0.35, max_depth=16, min_samples_split=4, ccp_alpha=1e-4)",
            RandomForestClassifier(
                n_estimators=300,
                max_features=0.35,
                max_depth=16,
                min_samples_split=4,
                ccp_alpha=1e-4,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
        (
            "C2_rf_oob_300",
            "Native RF(300, oob_score=True)",
            RandomForestClassifier(
                n_estimators=300, oob_score=True, random_state=RANDOM_SEED, n_jobs=-1
            ),
        ),
        (
            "C3_extratrees_native",
            "Native ExtraTrees(300, max_features=0.50)",
            ExtraTreesClassifier(
                n_estimators=300, max_features=0.50, random_state=RANDOM_SEED, n_jobs=-1
            ),
        ),
        (
            "C3_extratrees_mo",
            "MultiOutputClassifier(ExtraTrees(300, max_features=0.50))",
            MultiOutputClassifier(
                SafeBinaryEstimator(
                    ExtraTreesClassifier(
                        n_estimators=300, max_features=0.50, random_state=RANDOM_SEED, n_jobs=1
                    )
                ),
                n_jobs=-1,
            ),
        ),
    ]
    for name, desc, est in axis_c_specs:
        experiments.append(
            evaluate_ablation_experiment(
                name,
                "Axis-C",
                desc,
                est,
                best_feat_mode,
                X_train,
                Y_train,
                X_test,
                Y_test,
                X_gen,
                Y_gen,
                feature_selector=best_selector,
            )
        )

    # ------------------------------------------------------------------
    # Axis D: Imbalance, Calibration & OOF Threshold Tuning (on best_feat_mode)
    # ------------------------------------------------------------------
    axis_d_specs = [
        (
            "D1_mo_rf_balanced",
            "MultiOutput(RF(200, class_weight='balanced'))",
            MultiOutputClassifier(
                SafeBinaryEstimator(
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=1,
                    )
                ),
                n_jobs=-1,
            ),
            False,
        ),
        (
            "D1_mo_rf_balanced_sub",
            "MultiOutput(RF(200, class_weight='balanced_subsample'))",
            MultiOutputClassifier(
                SafeBinaryEstimator(
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_SEED,
                        n_jobs=1,
                    )
                ),
                n_jobs=-1,
            ),
            False,
        ),
        (
            "D2_mo_rf_cal_sigmoid",
            "MultiOutput(WithinFoldCalibrated(RF(200), sigmoid, cv=3))",
            MultiOutputClassifier(
                WithinFoldCalibratedBinaryEstimator(
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1),
                    method="sigmoid",
                    cv=3,
                    min_pos_for_cal=5,
                ),
                n_jobs=-1,
            ),
            False,
        ),
        (
            "D3_native_rf_oof_thresh",
            "Native RF(200) + support-aware OOF per-label thresholds",
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1),
            True,
        ),
        (
            "D3_mo_rf_oof_thresh",
            "MultiOutput(RF(200)) + support-aware OOF per-label thresholds",
            MultiOutputClassifier(
                SafeBinaryEstimator(
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1)
                ),
                n_jobs=-1,
            ),
            True,
        ),
        (
            "D3_mo_rf_balanced_oof_thresh",
            "MultiOutput(RF(200, balanced)) + support-aware OOF thresholds",
            MultiOutputClassifier(
                SafeBinaryEstimator(
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=1,
                    )
                ),
                n_jobs=-1,
            ),
            True,
        ),
        (
            "D4_mo_rf_smote",
            "MultiOutput(WithinFold SMOTE + RF(200))",
            MultiOutputClassifier(
                WithinFoldResampledBinaryEstimator(
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1),
                    sampler="smote",
                    random_state=RANDOM_SEED,
                ),
                n_jobs=-1,
            ),
            False,
        ),
        (
            "D4_mo_rf_ros",
            "MultiOutput(WithinFold RandomOverSampler + RF(200))",
            MultiOutputClassifier(
                WithinFoldResampledBinaryEstimator(
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1),
                    sampler="ros",
                    random_state=RANDOM_SEED,
                ),
                n_jobs=-1,
            ),
            False,
        ),
    ]
    for name, desc, est, use_thresh in axis_d_specs:
        experiments.append(
            evaluate_ablation_experiment(
                name,
                "Axis-D",
                desc,
                est,
                best_feat_mode,
                X_train,
                Y_train,
                X_test,
                Y_test,
                X_gen,
                Y_gen,
                feature_selector=best_selector,
                use_threshold_tuning=use_thresh,
            )
        )

    # ------------------------------------------------------------------
    # Phase 2: Narrowing & Seeded Optuna Convergence inside Train-CV-5 + Train-GroupCV-5
    # ------------------------------------------------------------------
    rf_phase1 = [
        r
        for r in experiments
        if r["axis"] in ("Axis-A", "Axis-B", "Axis-C", "Axis-D")
        and "extratrees" not in r["experiment"]
    ]
    best_arch_candidate = max(rf_phase1, key=_selection_score)
    use_mo_in_optuna = best_arch_candidate["experiment"].startswith(("B2_", "D1_", "D2_", "D3_mo_", "D4_"))

    fe_opt = GlassCeramicFeatureEngineer(best_feat_mode)
    cv_opt = get_multilabel_cv(n_splits=5, random_state=RANDOM_SEED)
    grp_opt = get_group_cv(n_splits=5)
    train_groups = get_composition_groups(X_train, decimals=2)

    folds_cache: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for tr_idx, va_idx in cv_opt.split(X_train, Y_train):
        X_tr_f = fe_opt.fit_transform(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
        X_va_f = fe_opt.transform(X_train.iloc[va_idx])
        Y_tr_f = Y_train.iloc[tr_idx]
        if best_selector is not None:
            sel_f = clone(best_selector)
            X_tr_f = sel_f.fit_transform(X_tr_f, Y_tr_f)
            X_va_f = sel_f.transform(X_va_f)
        folds_cache.append((va_idx, X_tr_f, Y_tr_f, X_va_f))

    group_folds_cache: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for tr_idx, va_idx in grp_opt.split(X_train, Y_train, groups=train_groups):
        X_tr_g = fe_opt.fit_transform(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
        X_va_g = fe_opt.transform(X_train.iloc[va_idx])
        Y_tr_g = Y_train.iloc[tr_idx]
        if best_selector is not None:
            sel_g = clone(best_selector)
            X_tr_g = sel_g.fit_transform(X_tr_g, Y_tr_g)
            X_va_g = sel_g.transform(X_va_g)
        group_folds_cache.append((va_idx, X_tr_g, Y_tr_g, X_va_g))

    y_true_arr = Y_train.to_numpy(dtype=int)
    present_mask = y_true_arr.sum(axis=0) > 0

    def _composite_f1(y_pred_arr: np.ndarray) -> float:
        micro = float(f1_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))
        per_cls = f1_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
        macro_p = float(np.mean(per_cls[present_mask]))
        return 0.5 * micro + 0.5 * macro_p

    def converged_rf_objective(trial: optuna.Trial) -> float:
        n_estimators = trial.suggest_int("n_estimators", 100, 500, step=50)
        # Restrict max_features to diversity-preserving range (Phase 1 showed >=0.5 hurts Gen-29 extrapolation)
        max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.15, 0.25, 0.35])
        max_depth = trial.suggest_categorical("max_depth", [None, 16, 24])
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 2)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 5)
        max_samples = trial.suggest_categorical("max_samples", [0.8, 1.0])
        ccp_alpha = trial.suggest_categorical("ccp_alpha", [0.0, 1e-4])

        def _run_cached_cv(cache_list):
            oof_preds = np.zeros_like(y_true_arr)
            for va_idx, X_tr_f, Y_tr_f, X_va_f in cache_list:
                base_rf = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_features=max_features,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    min_samples_split=min_samples_split,
                    max_samples=None if max_samples == 1.0 else max_samples,
                    ccp_alpha=ccp_alpha,
                    random_state=RANDOM_SEED,
                    n_jobs=1 if use_mo_in_optuna else -1,
                )
                est = (
                    MultiOutputClassifier(SafeBinaryEstimator(base_rf), n_jobs=-1)
                    if use_mo_in_optuna
                    else base_rf
                )
                est.fit(X_tr_f, Y_tr_f)
                oof_preds[va_idx] = np.asarray(est.predict(X_va_f), dtype=int)
            return _composite_f1(oof_preds)

        cv_score = _run_cached_cv(folds_cache)
        grp_score = _run_cached_cv(group_folds_cache)
        return 0.5 * cv_score + 0.5 * grp_score

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )
    study.optimize(converged_rf_objective, n_trials=18)
    bp = dict(study.best_params)

    opt_rf_base = RandomForestClassifier(
        n_estimators=bp["n_estimators"],
        max_features=bp["max_features"],
        max_depth=bp["max_depth"],
        min_samples_leaf=bp["min_samples_leaf"],
        min_samples_split=bp["min_samples_split"],
        max_samples=None if bp["max_samples"] == 1.0 else bp["max_samples"],
        ccp_alpha=bp["ccp_alpha"],
        random_state=RANDOM_SEED,
        n_jobs=1 if use_mo_in_optuna else -1,
    )
    opt_est = (
        MultiOutputClassifier(SafeBinaryEstimator(opt_rf_base), n_jobs=-1)
        if use_mo_in_optuna
        else opt_rf_base
    )

    conv_default = evaluate_ablation_experiment(
        "P2_converged_rf_default_thresh",
        "Phase2-Converged",
        "Converged CV+GroupCV-Optuna RF (threshold=0.5)",
        opt_est,
        best_feat_mode,
        X_train,
        Y_train,
        X_test,
        Y_test,
        X_gen,
        Y_gen,
        feature_selector=best_selector,
        use_threshold_tuning=False,
    )
    experiments.append(conv_default)

    conv_tuned = evaluate_ablation_experiment(
        "P2_converged_rf_oof_thresh",
        "Phase2-Converged",
        "Converged CV+GroupCV-Optuna RF + support-aware OOF thresholds",
        opt_est,
        best_feat_mode,
        X_train,
        Y_train,
        X_test,
        Y_test,
        X_gen,
        Y_gen,
        feature_selector=best_selector,
        use_threshold_tuning=True,
    )
    experiments.append(conv_tuned)

    et_est = ExtraTreesClassifier(
        n_estimators=bp["n_estimators"],
        max_features="sqrt",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    conv_et = evaluate_ablation_experiment(
        "P2_converged_et_sqrt",
        "Phase2-Converged",
        "ExtraTrees(max_features='sqrt') on winning feature set",
        et_est,
        best_feat_mode,
        X_train,
        Y_train,
        X_test,
        Y_test,
        X_gen,
        Y_gen,
        feature_selector=best_selector,
        use_threshold_tuning=False,
    )
    experiments.append(conv_et)

    # Narrowing selection among Phase 2 RF candidates (including Phase 1 winning RF best_a_rec)
    # Strict SPEC §5.2 rule: retain only candidates improving/maintaining CV5 micro & macro_p without degrading Gen-29
    phase2_candidates = [best_a_rec, conv_default, conv_tuned]
    anchor_cv = anchor_rf100["splits"]["train_cv5_oof"]
    anchor_gen = anchor_rf100["splits"]["gen_29"]
    valid_p2 = [
        r
        for r in phase2_candidates
        if r["splits"]["train_cv5_oof"]["micro_f1"] >= anchor_cv["micro_f1"] - 1e-4
        and r["splits"]["train_cv5_oof"]["macro_f1_present"] >= anchor_cv["macro_f1_present"] - 1e-4
        and r["splits"]["gen_29"]["micro_f1"] >= anchor_gen["micro_f1"] - 1e-4
    ]
    winner = max(valid_p2 if valid_p2 else phase2_candidates, key=_selection_score)
    winner_is_optuna = winner["experiment"] in (conv_default["experiment"], conv_tuned["experiment"])
    winner_rf_params = (
        bp
        if winner_is_optuna
        else {
            "n_estimators": 200,
            "max_features": "sqrt",
            "max_depth": None,
            "min_samples_leaf": 1,
            "min_samples_split": 2,
            "max_samples": 1.0,
            "ccp_alpha": 0.0,
        }
    )
    winner_arch = (
        "multioutput"
        if (winner_is_optuna and use_mo_in_optuna)
        else "native"
    )

    # Save CSV + JSON + best config
    flat_rows: list[dict[str, Any]] = []
    for rec in experiments:
        for split_name, metrics in rec["splits"].items():
            flat_rows.append(
                metrics_to_summary_row(
                    rec["experiment"],
                    split_name,
                    metrics,
                    extra={
                        "axis": rec["axis"],
                        "feature_mode": rec["feature_mode"],
                        "n_features_used": rec["n_features_used"],
                        "use_threshold_tuning": rec["use_threshold_tuning"],
                        "oob_score": rec["oob_score"],
                    },
                )
            )
    ablation_df = pd.DataFrame(flat_rows)
    ablation_df.to_csv(OUTPUTS_DIR / "rf_ablation_results.csv", index=False, encoding="utf-8")

    save_json(
        {
            "axis_a_selection_reason": axis_a_reason,
            "best_axis_a_experiment": best_a_rec["experiment"],
            "best_feature_mode": best_feat_mode,
            "phase1_best_arch_candidate": best_arch_candidate["experiment"],
            "optuna_best_params": bp,
            "converged_winner": winner["experiment"],
            "experiments": experiments,
        },
        OUTPUTS_DIR / "rf_ablation_results.json",
    )

    best_config = {
        "winner_experiment": winner["experiment"],
        "architecture": winner_arch,
        "feature_mode": best_feat_mode,
        "feature_selector_top_k": (
            40
            if best_a_rec["experiment"] == "A5_combined_cv_top40"
            else 50
            if best_a_rec["experiment"] == "A5_combined_cv_top50"
            else None
        ),
        "use_threshold_tuning": winner["use_threshold_tuning"],
        "rf_params": winner_rf_params,
        "optuna_trial_best_params": bp,
        "oof_thresholds": winner["thresholds"],
        "metrics_summary": winner["splits"],
    }
    save_json(best_config, OUTPUTS_DIR / "rf_best_config.json")

    disp = ablation_df[ablation_df["split"].isin(["train_cv5_oof", "test_151", "gen_29"])]
    cols = [
        "axis",
        "model",
        "split",
        "n_features_used",
        "subset_accuracy",
        "hamming_loss",
        "micro_f1",
        "macro_f1_present",
        "macro_pr_auc_present",
    ]
    print(f"Selected Axis A: {best_a_rec['experiment']} ({axis_a_reason})")
    print(f"Converged Winner: {winner['experiment']}")
    print(disp[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
