"""Milestone 1: Paper Baseline Reproduction & Clean CV-Honest Baseline."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    OUTPUTS_DIR,
    PAPER_TABLE_1,
    PAPER_TABLE_2,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.data_utils import (
    SafeBinaryEstimator,
    get_canonical_split,
    get_multilabel_cv,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.metrics import (
    evaluate_multilabel,
    extract_positive_probs,
    metrics_to_summary_row,
    save_json,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _compute_oof_predictions(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free OOF predictions and probabilities inside Train-600."""
    cv = get_multilabel_cv(n_splits=n_splits, random_state=random_state)
    n_samples, n_targets = Y_train.shape
    oof_pred = np.zeros((n_samples, n_targets), dtype=int)
    oof_prob = np.zeros((n_samples, n_targets), dtype=float)

    for tr_idx, va_idx in cv.split(X_train, Y_train):
        est = clone(estimator_template)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            est.fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
        oof_pred[va_idx] = np.asarray(est.predict(X_train.iloc[va_idx]), dtype=int)
        oof_prob[va_idx] = extract_positive_probs(est, X_train.iloc[va_idx])

    return oof_pred, oof_prob


def run_paper_repro(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    n_trials: int = 50,
) -> dict[str, Any]:
    """Faithfully reproduce 5 algorithms_Optuna.py with minimal API patches and seed=42."""
    results: dict[str, Any] = {}

    # 1. Random Forest (paper Optuna objective evaluates on X_train)
    def rf_obj(trial: optuna.Trial) -> float:
        clf = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 50, 150),
            max_depth=trial.suggest_categorical("max_depth", [None, 10, 20, 30]),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 4),
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        clf.fit(X_train, Y_train)
        return float(f1_score(Y_train, clf.predict(X_train), average="micro"))

    # 2. CART
    def cart_obj(trial: optuna.Trial) -> float:
        clf = DecisionTreeClassifier(
            max_depth=trial.suggest_int("max_depth", 1, 30),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            random_state=RANDOM_SEED,
        )
        clf.fit(X_train, Y_train)
        return float(f1_score(Y_train, clf.predict(X_train), average="micro"))

    # 3. KNN
    def knn_obj(trial: optuna.Trial) -> float:
        clf = KNeighborsClassifier(n_neighbors=trial.suggest_int("n_neighbors", 3, 20))
        clf.fit(X_train, Y_train)
        return float(f1_score(Y_train, clf.predict(X_train), average="micro"))

    # 4. MLP
    mlp_arch_map = {"50": (50,), "100": (100,), "50_50": (50, 50)}

    def mlp_obj(trial: optuna.Trial) -> float:
        arch_key = trial.suggest_categorical("hidden_layer_sizes_key", ["50", "100", "50_50"])
        alpha = trial.suggest_float("alpha", 1e-5, 1e-2, log=True)
        clf = MLPClassifier(
            hidden_layer_sizes=mlp_arch_map[arch_key],
            alpha=alpha,
            max_iter=500,
            random_state=RANDOM_SEED,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            clf.fit(X_train, Y_train)
        return float(f1_score(Y_train, clf.predict(X_train), average="micro"))

    # 5. XGBoost (XGBoost 3.4.1 minimal compatibility patch: eval_metric='logloss', no use_label_encoder)
    def xgb_obj(trial: optuna.Trial) -> float:
        base_xgb = SafeBinaryEstimator(
            XGBClassifier(
                n_estimators=trial.suggest_int("n_estimators", 50, 150),
                learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True),
                eval_metric="logloss",
                random_state=RANDOM_SEED,
                n_jobs=4,
            )
        )
        clf = MultiOutputClassifier(base_xgb, n_jobs=1)
        clf.fit(X_train, Y_train)
        return float(f1_score(Y_train, clf.predict(X_train), average="micro"))

    study_specs = [
        ("PaperRepro-RF", rf_obj),
        ("PaperRepro-CART", cart_obj),
        ("PaperRepro-KNN", knn_obj),
        ("PaperRepro-MLP", mlp_obj),
        ("PaperRepro-XGBoost", xgb_obj),
    ]

    for model_name, obj_fn in study_specs:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )
        study.optimize(obj_fn, n_trials=n_trials)
        best_params = dict(study.best_params)

        if model_name == "PaperRepro-RF":
            model = RandomForestClassifier(**best_params, random_state=RANDOM_SEED, n_jobs=-1)
        elif model_name == "PaperRepro-CART":
            model = DecisionTreeClassifier(**best_params, random_state=RANDOM_SEED)
        elif model_name == "PaperRepro-KNN":
            model = KNeighborsClassifier(**best_params)
        elif model_name == "PaperRepro-MLP":
            arch_key = best_params.pop("hidden_layer_sizes_key")
            best_params["hidden_layer_sizes"] = list(mlp_arch_map[arch_key])
            model = MLPClassifier(
                hidden_layer_sizes=mlp_arch_map[arch_key],
                alpha=best_params["alpha"],
                max_iter=500,
                random_state=RANDOM_SEED,
            )
        else:
            model = MultiOutputClassifier(
                SafeBinaryEstimator(
                    XGBClassifier(
                        **best_params,
                        eval_metric="logloss",
                        random_state=RANDOM_SEED,
                        n_jobs=4,
                    )
                ),
                n_jobs=1,
            )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model.fit(X_train, Y_train)

        # Evaluate in-sample train, Test-151, Gen-29 (plus honest OOF for transparency)
        train_pred = model.predict(X_train)
        train_prob = extract_positive_probs(model, X_train)
        oof_pred, oof_prob = _compute_oof_predictions(model, X_train, Y_train)
        test_pred = model.predict(X_test)
        test_prob = extract_positive_probs(model, X_test)
        gen_pred = model.predict(X_gen)
        gen_prob = extract_positive_probs(model, X_gen)

        results[model_name] = {
            "protocol": "Paper-Repro (Optuna on X_train, seeded TPESampler=42)",
            "best_params": best_params,
            "splits": {
                "train_in_sample": evaluate_multilabel(Y_train, train_pred, train_prob),
                "train_cv5_oof": evaluate_multilabel(Y_train, oof_pred, oof_prob),
                "test_151": evaluate_multilabel(Y_test, test_pred, test_prob),
                "gen_29": evaluate_multilabel(Y_gen, gen_pred, gen_prob),
            },
        }
    return results


def run_clean_baselines(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    n_trials: int = 50,
) -> dict[str, Any]:
    """Run leak-free Baseline-Clean models using 5-fold MultilabelStratifiedKFold."""
    results: dict[str, Any] = {}

    # 1. Default RF (n_estimators=100, random_state=42) on raw 33 features
    default_rf = RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1
    )
    oof_pred_def, oof_prob_def = _compute_oof_predictions(default_rf, X_train, Y_train)
    default_rf.fit(X_train, Y_train)
    results["Clean-RF-Default"] = {
        "protocol": "Baseline-Clean (default RF, 5-fold MultilabelStratifiedKFold inside Train-600)",
        "best_params": {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
        },
        "splits": {
            "train_in_sample": evaluate_multilabel(
                Y_train,
                default_rf.predict(X_train),
                extract_positive_probs(default_rf, X_train),
            ),
            "train_cv5_oof": evaluate_multilabel(Y_train, oof_pred_def, oof_prob_def),
            "test_151": evaluate_multilabel(
                Y_test,
                default_rf.predict(X_test),
                extract_positive_probs(default_rf, X_test),
            ),
            "gen_29": evaluate_multilabel(
                Y_gen,
                default_rf.predict(X_gen),
                extract_positive_probs(default_rf, X_gen),
            ),
        },
    }

    # 2. CV-Tuned RF (same hyperparameter space as PaperRepro-RF, tuned strictly on Train-CV-5 OOF micro_f1)
    def cv_rf_obj(trial: optuna.Trial) -> float:
        candidate = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 50, 150),
            max_depth=trial.suggest_categorical("max_depth", [None, 10, 20, 30]),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 4),
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        oof_pred, _ = _compute_oof_predictions(candidate, X_train, Y_train)
        return float(f1_score(Y_train, oof_pred, average="micro", zero_division=0))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
    )
    study.optimize(cv_rf_obj, n_trials=n_trials)
    best_params = dict(study.best_params)
    tuned_rf = RandomForestClassifier(**best_params, random_state=RANDOM_SEED, n_jobs=-1)
    oof_pred_tun, oof_prob_tun = _compute_oof_predictions(tuned_rf, X_train, Y_train)
    tuned_rf.fit(X_train, Y_train)

    results["Clean-RF-CVTuned"] = {
        "protocol": "Baseline-Clean (5-fold MultilabelStratifiedKFold Optuna inside Train-600)",
        "best_params": best_params,
        "splits": {
            "train_in_sample": evaluate_multilabel(
                Y_train,
                tuned_rf.predict(X_train),
                extract_positive_probs(tuned_rf, X_train),
            ),
            "train_cv5_oof": evaluate_multilabel(Y_train, oof_pred_tun, oof_prob_tun),
            "test_151": evaluate_multilabel(
                Y_test,
                tuned_rf.predict(X_test),
                extract_positive_probs(tuned_rf, X_test),
            ),
            "gen_29": evaluate_multilabel(
                Y_gen,
                tuned_rf.predict(X_gen),
                extract_positive_probs(tuned_rf, X_gen),
            ),
        },
    }
    return results


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df_c, X_raw, Y = load_merged_dataset()
    df_gen, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)

    repro_results = run_paper_repro(X_train, Y_train, X_test, Y_test, X_gen, Y_gen)
    clean_results = run_clean_baselines(X_train, Y_train, X_test, Y_test, X_gen, Y_gen)

    all_models = {**repro_results, **clean_results}

    payload = {
        "dataset_summary": {
            "merged_rows": int(len(df_c)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "gen_rows": int(len(X_gen)),
            "n_raw_features": int(X_raw.shape[1]),
            "n_targets": int(Y.shape[1]),
        },
        "paper_reported": {
            "table_1_test_151": PAPER_TABLE_1,
            "table_2_gen_29": PAPER_TABLE_2,
        },
        "models": all_models,
    }
    save_json(payload, OUTPUTS_DIR / "baseline_metrics.json")

    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    for model_name, model_data in all_models.items():
        for split_name, metrics in model_data["splits"].items():
            summary_rows.append(metrics_to_summary_row(model_name, split_name, metrics))
            for phase in TARGET_COLS:
                per_class_rows.append(
                    {
                        "model": model_name,
                        "split": split_name,
                        "phase": phase,
                        "support": metrics["per_class_support"][phase],
                        "f1": metrics["per_class_f1"][phase],
                        "pr_auc": metrics["per_class_pr_auc"][phase]
                        if metrics["per_class_pr_auc"] is not None
                        else None,
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUTS_DIR / "baseline_comparison.csv", index=False, encoding="utf-8")

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(OUTPUTS_DIR / "baseline_per_class.csv", index=False, encoding="utf-8")

    # Concise summary stdout
    disp_cols = [
        "model",
        "split",
        "subset_accuracy",
        "hamming_loss",
        "micro_f1",
        "macro_f1_present",
        "macro_pr_auc_present",
    ]
    focus = summary_df[summary_df["split"].isin(["train_cv5_oof", "test_151", "gen_29"])]
    print(focus[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
