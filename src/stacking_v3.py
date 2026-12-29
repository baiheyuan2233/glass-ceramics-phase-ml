"""Cross-Family Stacking Fusion V3: strict V3 pools, regime-aware meta-learners, and MultiSeed-5."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.calibration_v3 import (
    RegimeAwareCalibrator,
    get_inner_groupcv_splits,
    get_regime_masks,
)
from src.config import MULTI_SEEDS, N_CV_FOLDS, OUTPUTS_DIR, RANDOM_SEED, TARGET_COLS
from src.data_utils import get_canonical_split
from src.direction_a_v3 import build_direction_a_v3_templates
from src.direction_b_models import clear_cuda_cache
from src.direction_b_v3 import (
    RETIRED_DIRECTION_B_MODELS_DEFAULT,
    build_direction_b_v3_templates,
)
from src.features_v3 import screen_v3_features_joint_cv
from src.metrics import evaluate_multilabel, extract_positive_probs, metrics_to_summary_row
from src.run_stacking import (
    ContextMode,
    PerLabelLogitStacker,
    SimplexBlendStacker,
    _stack_probs,
)
from src.validation import (
    _ensure_raw_df,
    _ensure_target_df,
    compute_internal_score_breakdown,
    get_multicomponent_mask,
    get_train_cv5_splits,
    get_train_groupcv5_splits,
    mask_multicomponent_ht,
)

V3_FAMILY_MAP: dict[str, str] = {
    "A_v3_best": "DirA-PureRF-Winner",
    "A_v3_1_phys": "DirA-PureRF-Phys",
    "A_v3_2_ht_comp_blend": "DirA-PureRF-CompBlend",
    "A_v3_3_prox_lp_tuned": "DirA-PureRF-ProxLP",
    "A_v3_4_rare_expert": "DirA-PureRF-RareExpert",
    "A_v3_5_calibrated": "DirA-PureRF-Calibrated",
    "B1_TabPFN_v3": "Foundation-TabPFN",
    "B2_TabICL_v3_MO": "Foundation-TabICL-MO",
    "B2_TabICL_v3_LP23": "Foundation-TabICL-LP",
    "B3_RealMLP_TD_v3": "Deep-RealMLP",
    "B4_TabM_D_v3": "Deep-TabM",
    "B5_ExtraTrees_v3": "Tree-ExtraTrees",
    "B6_CatBoost_v3": "GBDT-CatBoost",
    "B7_LightGBM_v3": "GBDT-LightGBM",
    "B8_XGBoost_v3": "GBDT-XGBoost",
}

V3_ELIGIBLE_HTM_MIN: float = 0.75
V3_ELIGIBLE_INTERNAL_MIN: float = 0.85


# ---------------------------------------------------------------------------
# Level-2 Meta-Learner: Regime-Separated Simplex Blend (MetaV3_RegimeSimplex)
# ---------------------------------------------------------------------------


class RegimeSimplexBlendStacker(ClassifierMixin, BaseEstimator):
    """Per-regime, per-label convex simplex blend optimizing regularized log-loss.

    Fits separate convex simplex weights for:
      - ``Regime_A1`` (``weights_a1_``): multi-component with HT present, shrunk toward uniform.
      - ``Regime_B``  (``weights_b_``): ternary phase diagrams, shrunk toward uniform.
      - ``Regime_A0`` (``weights_a0_``): multi-component with HT=0 (fitted on natural A0 rows
        plus ``P_htm`` multi-component OOF rows when provided), shrunk toward ``weights_a1_``
        when ``n_A0`` is small or falling back cleanly to ``weights_a1_`` in ``GroupCV-5``.
    """

    def __init__(
        self,
        l2_reg: float = 0.01,
        l2_reg_a0: float = 0.05,
        min_a0_support: int = 15,
        small_a0_scale: float = 50.0,
    ) -> None:
        self.l2_reg = l2_reg
        self.l2_reg_a0 = l2_reg_a0
        self.min_a0_support = min_a0_support
        self.small_a0_scale = small_a0_scale

    @staticmethod
    def _solve_simplex_column(
        Pj: np.ndarray,
        yj: np.ndarray,
        prior_w: np.ndarray,
        l2_reg: float,
    ) -> np.ndarray:
        n_models = Pj.shape[1]
        n_pos = int((yj > 0.5).sum())
        n_neg = int((yj <= 0.5).sum())
        if len(yj) == 0 or n_pos == 0 or n_neg == 0:
            return prior_w.copy()

        bounds = [(0.0, 1.0)] * n_models
        constraints = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}

        def _obj(w: np.ndarray) -> float:
            blend = np.clip(Pj @ w, 1e-6, 1.0 - 1e-6)
            nll = -float(np.mean(yj * np.log(blend) + (1.0 - yj) * np.log(1.0 - blend)))
            reg = float(l2_reg) * float(np.sum((w - prior_w) ** 2))
            return nll + reg

        res = minimize(
            _obj,
            prior_w.copy(),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 200, "ftol": 1e-9},
        )
        if res.success and np.all(np.isfinite(res.x)):
            w_opt = np.clip(res.x, 0.0, 1.0)
            s = float(np.sum(w_opt))
            if s > 0.0:
                return w_opt / s
        return prior_w.copy()

    def fit(
        self,
        P_stack: np.ndarray,
        Y: np.ndarray,
        X_raw: pd.DataFrame | np.ndarray | None = None,
        P_htm: np.ndarray | None = None,
        X_htm: pd.DataFrame | np.ndarray | None = None,
    ) -> "RegimeSimplexBlendStacker":
        p_arr = np.clip(np.asarray(P_stack, dtype=float), 1e-6, 1.0 - 1e-6)
        y_arr = np.asarray(Y, dtype=float)
        _, n_models, n_targets = p_arr.shape
        self.n_models_ = n_models
        self.n_targets_ = n_targets

        w0 = np.full(n_models, 1.0 / n_models, dtype=float)
        self.weights_a1_ = np.tile(w0[:, None], (1, n_targets))
        self.weights_a0_ = np.tile(w0[:, None], (1, n_targets))
        self.weights_b_ = np.tile(w0[:, None], (1, n_targets))

        if X_raw is None:
            for j in range(n_targets):
                self.weights_a1_[:, j] = self._solve_simplex_column(
                    p_arr[:, :, j], y_arr[:, j], w0, float(self.l2_reg)
                )
            self.weights_a0_ = self.weights_a1_.copy()
            self.weights_b_ = self.weights_a1_.copy()
            self.a0_source_ = "global_no_xraw"
            return self

        masks = get_regime_masks(X_raw)
        idx_a1 = masks["A1"] if np.any(masks["A1"]) else (masks["A"] if np.any(masks["A"]) else np.ones(len(y_arr), dtype=bool))
        for j in range(n_targets):
            self.weights_a1_[:, j] = self._solve_simplex_column(
                p_arr[idx_a1, :, j], y_arr[idx_a1, j], w0, float(self.l2_reg)
            )

        if np.any(masks["B"]):
            for j in range(n_targets):
                self.weights_b_[:, j] = self._solve_simplex_column(
                    p_arr[masks["B"], :, j], y_arr[masks["B"], j], w0, float(self.l2_reg)
                )
        else:
            self.weights_b_ = self.weights_a1_.copy()

        # Construct Regime_A0 training set (natural A0 + HT-Masked Regime A OOF when provided)
        p_a0_parts: list[np.ndarray] = []
        y_a0_parts: list[np.ndarray] = []
        if np.any(masks["A0"]):
            p_a0_parts.append(p_arr[masks["A0"]])
            y_a0_parts.append(y_arr[masks["A0"]])
        if P_htm is not None and np.any(masks["A"]):
            p_htm_arr = np.clip(np.asarray(P_htm, dtype=float), 1e-6, 1.0 - 1e-6)
            if p_htm_arr.shape != p_arr.shape:
                raise ValueError(f"P_htm shape {p_htm_arr.shape} != P_stack shape {p_arr.shape}")
            if X_htm is not None:
                masks_htm = get_regime_masks(X_htm)
                use_htm = masks_htm["A0"] & masks["A"]
                if not np.any(use_htm):
                    use_htm = masks["A"]
            else:
                use_htm = masks["A"]
            p_a0_parts.append(p_htm_arr[use_htm])
            y_a0_parts.append(y_arr[use_htm])

        if p_a0_parts:
            P_a0 = np.concatenate(p_a0_parts, axis=0)
            Y_a0 = np.concatenate(y_a0_parts, axis=0)
        else:
            P_a0 = np.empty((0, n_models, n_targets), dtype=float)
            Y_a0 = np.empty((0, n_targets), dtype=float)

        n_a0 = len(Y_a0)
        if n_a0 >= int(self.min_a0_support):
            eff_reg_a0 = float(self.l2_reg_a0) * max(
                1.0, float(self.small_a0_scale) / float(n_a0)
            )
            for j in range(n_targets):
                w_anchor = self.weights_a1_[:, j]
                self.weights_a0_[:, j] = self._solve_simplex_column(
                    P_a0[:, :, j], Y_a0[:, j], w_anchor, eff_reg_a0
                )
            self.a0_source_ = "ht_masked_and_natural_a0" if P_htm is not None else "natural_a0"
        else:
            self.weights_a0_ = self.weights_a1_.copy()
            self.a0_source_ = "fallback_shrink_to_a1"

        return self

    def predict_proba(
        self, P_stack: np.ndarray, X_raw: pd.DataFrame | np.ndarray | None = None
    ) -> np.ndarray:
        p_arr = np.clip(np.asarray(P_stack, dtype=float), 0.0, 1.0)
        n_samples = p_arr.shape[0]
        out = np.zeros((n_samples, self.n_targets_), dtype=float)
        if n_samples == 0:
            return out

        if X_raw is None:
            for j in range(self.n_targets_):
                out[:, j] = p_arr[:, :, j] @ self.weights_a1_[:, j]
            return np.clip(out, 0.0, 1.0)

        masks = get_regime_masks(X_raw)
        for reg_key, w_mat in (
            ("A1", self.weights_a1_),
            ("A0", self.weights_a0_),
            ("B", self.weights_b_),
        ):
            m = masks[reg_key]
            if np.any(m):
                for j in range(self.n_targets_):
                    out[m, j] = p_arr[m, :, j] @ w_mat[:, j]
        return np.clip(out, 0.0, 1.0)

    def predict(
        self, P_stack: np.ndarray, X_raw: pd.DataFrame | np.ndarray | None = None
    ) -> np.ndarray:
        return (self.predict_proba(P_stack, X_raw=X_raw) >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Strict V3 Archive Loading & Zero-Retired/Weak Pool Construction
# ---------------------------------------------------------------------------


def _load_retired_v3_models(outputs_dir: Path = OUTPUTS_DIR) -> set[str]:
    retired = set(RETIRED_DIRECTION_B_MODELS_DEFAULT)
    b_cfg_path = outputs_dir / "v3_direction_b_best_config.json"
    if b_cfg_path.exists():
        try:
            b_cfg = json.loads(b_cfg_path.read_text(encoding="utf-8"))
            retired.update(str(m) for m in b_cfg.get("retired_models", []))
        except Exception:
            pass
    return retired


def load_v3_level1_archives(
    outputs_dir: Path = OUTPUTS_DIR,
    include_retired: bool = False,
    include_r2_anchors: bool = False,
    deduplicate_a_best: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Load V3 Level-1 OOF .npz archives, excluding retired/weak R2 anchors by default."""
    retired = _load_retired_v3_models(outputs_dir)
    raw_archives: dict[str, dict[str, np.ndarray]] = {}
    for prefix, glob_pat in [
        ("v3_direction_a_oof_", "v3_direction_a_oof_*.npz"),
        ("v3_direction_b_oof_", "v3_direction_b_oof_*.npz"),
    ]:
        for path in sorted(outputs_dir.glob(glob_pat)):
            name = path.stem.replace(prefix, "", 1)
            if not include_r2_anchors and name.endswith("_r2"):
                continue
            if not include_retired and name in retired:
                continue
            with np.load(path, allow_pickle=False) as z:
                raw_archives[name] = {k: z[k] for k in z.files}

    if deduplicate_a_best and "A_v3_best" in raw_archives:
        a_best_cv5 = raw_archives["A_v3_best"]["oof_prob_cv5"]
        a_best_cfg_path = outputs_dir / "v3_direction_a_best_config.json"
        a_win_name: str | None = None
        if a_best_cfg_path.exists():
            try:
                a_win_name = str(
                    json.loads(a_best_cfg_path.read_text(encoding="utf-8")).get("winning_model", "")
                )
            except Exception:
                a_win_name = None

        deduped: dict[str, dict[str, np.ndarray]] = {}
        for name, data in raw_archives.items():
            if name != "A_v3_best" and name.startswith("A_v3_"):
                if name == a_win_name or np.allclose(data["oof_prob_cv5"], a_best_cv5, atol=1e-12):
                    continue
            deduped[name] = data
        return deduped

    return raw_archives


def score_v3_level1_archives_internal(
    archives: dict[str, dict[str, np.ndarray]],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    outputs_dir: Path = OUTPUTS_DIR,
    htm_min: float = V3_ELIGIBLE_HTM_MIN,
    internal_min: float = V3_ELIGIBLE_INTERNAL_MIN,
) -> list[dict[str, Any]]:
    """Rank V3 Level-1 archives strictly on internal 3-way CV (zero blind leakage)."""
    retired = _load_retired_v3_models(outputs_dir)
    a_mask = get_multicomponent_mask(X_train)
    rows: list[dict[str, Any]] = []

    for name, data in archives.items():
        p_cv5 = data["oof_prob_cv5"]
        p_gcv5 = data["oof_prob_group_cv5"]
        p_htm = data["oof_prob_ht_masked"]
        pred_cv5 = data.get("oof_pred_cv5", (p_cv5 >= 0.5).astype(int))
        pred_gcv5 = data.get("oof_pred_group_cv5", (p_gcv5 >= 0.5).astype(int))
        pred_htm = data.get("oof_pred_ht_masked", (p_htm >= 0.5).astype(int))

        m_cv5 = evaluate_multilabel(Y_train, pred_cv5, Y_prob=p_cv5)
        m_gcv5 = evaluate_multilabel(Y_train, pred_gcv5, Y_prob=p_gcv5)
        m_htm_a = evaluate_multilabel(
            Y_train.iloc[a_mask], pred_htm[a_mask], Y_prob=p_htm[a_mask]
        )
        bd = compute_internal_score_breakdown(m_cv5, m_gcv5, m_htm_a)

        is_retired = name in retired
        is_r2 = name.endswith("_r2") or name == "A0_converged_rf"
        eligible = bool(
            (not is_retired)
            and (not is_r2)
            and bd["htm_comp"] >= float(htm_min)
            and bd["internal_score"] >= float(internal_min)
        )
        rows.append(
            {
                "model": name,
                "route": "Direction_A" if name.startswith("A") else "Direction_B",
                "family": V3_FAMILY_MAP.get(name, "Other"),
                "status": "retired" if is_retired else ("r2_anchor" if is_r2 else "active"),
                "eligible": eligible,
                "internal_score": float(bd["internal_score"]),
                "cv5_comp": float(bd["cv5_comp"]),
                "gcv5_comp": float(bd["gcv5_comp"]),
                "htm_comp": float(bd["htm_comp"]),
            }
        )

    rows.sort(key=lambda r: r["internal_score"], reverse=True)
    return rows


def select_v3_level1_pools(
    ranking: list[dict[str, Any]],
    htm_min: float = V3_ELIGIBLE_HTM_MIN,
    internal_min: float = V3_ELIGIBLE_INTERNAL_MIN,
) -> dict[str, list[str]]:
    """Construct strict internal-only V3 Level-1 pools (zero retired or weak dilution)."""
    eligible_lookup: dict[str, dict[str, Any]] = {
        r["model"]: r
        for r in ranking
        if r.get("status") == "active"
        and float(r["htm_comp"]) >= float(htm_min)
        and float(r["internal_score"]) >= float(internal_min)
    }

    # 1. v3_top_diverse: top per heterogeneous family/model slot
    diverse_order = [
        "B2_TabICL_v3_LP23",
        "A_v3_best",
        "A_v3_2_ht_comp_blend",
        "B2_TabICL_v3_MO",
        "B1_TabPFN_v3",
        "B5_ExtraTrees_v3",
        "B6_CatBoost_v3",
        "B8_XGBoost_v3",
    ]
    v3_top_diverse = [m for m in diverse_order if m in eligible_lookup]

    # 2. v3_elite_4: top 4 heterogeneous families (TabICL-LP, DirA-RF, TabPFN, ExtraTrees)
    elite_candidates = [
        "B2_TabICL_v3_LP23",
        "A_v3_best",
        "B1_TabPFN_v3",
        "B5_ExtraTrees_v3",
    ]
    if all(m in eligible_lookup for m in elite_candidates):
        v3_elite_4 = list(elite_candidates)
    else:
        # Fallback: pick top 1 per broad family sorted by internal_score
        broad_map = {
            "A_v3_best": "DirA",
            "A_v3_2_ht_comp_blend": "DirA",
            "A_v3_1_phys": "DirA",
            "A_v3_4_rare_expert": "DirA",
            "B2_TabICL_v3_LP23": "TabICL",
            "B2_TabICL_v3_MO": "TabICL",
            "B1_TabPFN_v3": "TabPFN",
            "B5_ExtraTrees_v3": "ExtraTrees",
            "B6_CatBoost_v3": "GBDT",
            "B8_XGBoost_v3": "GBDT",
            "B7_LightGBM_v3": "GBDT",
        }
        seen_fams: set[str] = set()
        v3_elite_4 = []
        for r in ranking:
            m = r["model"]
            if m not in eligible_lookup:
                continue
            fam = broad_map.get(m, m)
            if fam not in seen_fams:
                seen_fams.add(fam)
                v3_elite_4.append(m)
            if len(v3_elite_4) >= 4:
                break

    # 3. v3_fast_trees_plus_icl: fast variance-reducing pool
    fast_order = [
        "B2_TabICL_v3_LP23",
        "A_v3_best",
        "B5_ExtraTrees_v3",
        "B6_CatBoost_v3",
    ]
    v3_fast_trees_plus_icl = [m for m in fast_order if m in eligible_lookup]

    return {
        "v3_top_diverse": v3_top_diverse,
        "v3_elite_4": v3_elite_4,
        "v3_fast_trees_plus_icl": v3_fast_trees_plus_icl,
    }


# ---------------------------------------------------------------------------
# Strictly Nested 3-Way OOF Meta-Learner & Calibrator Evaluation
# ---------------------------------------------------------------------------


def _fit_meta_fold(
    meta_template: Any,
    P_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_tr: pd.DataFrame,
    P_tr_htm: np.ndarray | None = None,
    X_tr_htm: pd.DataFrame | None = None,
    a_tr_mask: np.ndarray | None = None,
    force_ternary_in_gcv: bool = False,
) -> Any:
    m = clone(meta_template)
    if isinstance(m, RegimeSimplexBlendStacker):
        m.fit(
            P_tr,
            Y_tr,
            X_raw=X_tr,
            P_htm=None if force_ternary_in_gcv else P_tr_htm,
            X_htm=None if force_ternary_in_gcv else X_tr_htm,
        )
        return m

    ctx_mode: ContextMode = getattr(m, "context_mode", "none")
    if force_ternary_in_gcv and ctx_mode == "concat_htm_both":
        m.set_params(context_mode="ternary_only")
        m.fit(P_tr, Y_tr, X_raw=X_tr)
        return m

    if (
        ctx_mode == "concat_htm_both"
        and P_tr_htm is not None
        and X_tr_htm is not None
        and a_tr_mask is not None
        and np.any(a_tr_mask)
    ):
        P_fit = np.concatenate([P_tr, P_tr_htm[a_tr_mask]], axis=0)
        Y_fit = np.concatenate([Y_tr, Y_tr[a_tr_mask]], axis=0)
        X_fit = pd.concat([X_tr, X_tr_htm.iloc[a_tr_mask]], axis=0, ignore_index=True)
        m.fit(P_fit, Y_fit, X_raw=X_fit)
        return m

    m.fit(P_tr, Y_tr, X_raw=X_tr)
    return m


def evaluate_stacker_v3_nested_3way(
    meta_template: Any,
    archives: dict[str, dict[str, np.ndarray]],
    pool: list[str],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    calibrator_template: RegimeAwareCalibrator | None = None,
    n_outer_splits: int = N_CV_FOLDS,
    n_inner_splits: int = 3,
    seed: int = RANDOM_SEED,
    decimals: int = 2,
) -> dict[str, Any]:
    """Evaluate a Level-2 meta-learner (+ optional nested RegimeAwareCalibrator) with zero leakage.

    - Outer ``Train-CV-5`` + ``HT-Masked`` fits ``meta_template`` strictly on ``tr_idx``
      (passing ``P_htm[tr_idx]`` for ``RegimeSimplexBlendStacker`` or ``concat_htm_both``).
      When ``calibrator_template`` is provided, fits ``RegimeAwareCalibrator`` on 3-fold
      nested inner ``MultilabelStratifiedKFold`` Level-2 OOFs ``(in_oof, in_htm)`` inside ``tr_idx``.
    - Outer ``Train-GroupCV-5`` fits ``meta_template`` strictly on ``P_gcv5[tr_idx]``
      (no ``CV-5`` or ``P_htm`` leakage). When ``calibrator_template`` is provided, fits
      ``RegimeAwareCalibrator`` on 3-fold nested inner ``GroupKFold`` OOFs inside ``tr_idx``.
    """
    X_df = _ensure_raw_df(X_train)
    Y_df = _ensure_target_df(Y_train)
    Y_arr = Y_df.to_numpy(dtype=int)

    P_cv5 = _stack_probs(archives, pool, "oof_prob_cv5")
    P_gcv5 = _stack_probs(archives, pool, "oof_prob_group_cv5")
    P_htm = _stack_probs(archives, pool, "oof_prob_ht_masked")

    cv5_splits = get_train_cv5_splits(X_df, Y_df, n_splits=n_outer_splits, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(
        X_df, Y_df, n_splits=n_outer_splits, decimals=decimals
    )

    a_mask = get_multicomponent_mask(X_df)
    X_masked = mask_multicomponent_ht(X_df)

    n_samples, n_targets = Y_arr.shape
    oof_prob_cv5_raw = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_htm_raw = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_gcv5_raw = np.zeros((n_samples, n_targets), dtype=float)

    oof_prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_htm = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)

    oof_pred_cv5 = np.zeros((n_samples, n_targets), dtype=int)
    oof_pred_htm = np.zeros((n_samples, n_targets), dtype=int)
    oof_pred_gcv5 = np.zeros((n_samples, n_targets), dtype=int)

    # 1. Outer Train-CV-5 & HT-Masked
    for fold_idx, (tr_idx, va_idx) in enumerate(cv5_splits):
        X_tr_df = X_df.iloc[tr_idx]
        Y_tr_df = Y_df.iloc[tr_idx]
        Y_tr_arr = Y_arr[tr_idx]
        X_tr_m = X_masked.iloc[tr_idx]
        a_tr = a_mask[tr_idx]
        X_va_df = X_df.iloc[va_idx]
        X_va_m = X_masked.iloc[va_idx]

        meta_fold = _fit_meta_fold(
            meta_template,
            P_cv5[tr_idx],
            Y_tr_arr,
            X_tr_df,
            P_tr_htm=P_htm[tr_idx],
            X_tr_htm=X_tr_m,
            a_tr_mask=a_tr,
            force_ternary_in_gcv=False,
        )
        p_va = np.clip(meta_fold.predict_proba(P_cv5[va_idx], X_raw=X_va_df), 0.0, 1.0)
        p_va_m = np.clip(meta_fold.predict_proba(P_htm[va_idx], X_raw=X_va_m), 0.0, 1.0)
        oof_prob_cv5_raw[va_idx] = p_va
        oof_prob_htm_raw[va_idx] = p_va_m

        if calibrator_template is not None:
            in_splits = get_train_cv5_splits(
                X_tr_df,
                Y_tr_df,
                n_splits=min(int(n_inner_splits), len(X_tr_df)),
                seed=seed + 1000 + fold_idx,
            )
            in_oof = np.zeros((len(X_tr_df), n_targets), dtype=float)
            in_htm = np.zeros((len(X_tr_df), n_targets), dtype=float)
            for itr, iva in in_splits:
                m_in = _fit_meta_fold(
                    meta_template,
                    P_cv5[tr_idx][itr],
                    Y_tr_arr[itr],
                    X_tr_df.iloc[itr],
                    P_tr_htm=P_htm[tr_idx][itr],
                    X_tr_htm=X_tr_m.iloc[itr],
                    a_tr_mask=a_tr[itr],
                    force_ternary_in_gcv=False,
                )
                in_oof[iva] = m_in.predict_proba(P_cv5[tr_idx][iva], X_raw=X_tr_df.iloc[iva])
                in_htm[iva] = m_in.predict_proba(P_htm[tr_idx][iva], X_raw=X_tr_m.iloc[iva])

            cal = clone(calibrator_template)
            cal.fit(in_oof, X_tr_df, Y_tr_df, P_htm=in_htm)
            oof_prob_cv5[va_idx] = cal.calibrate_proba(p_va, X_va_df)
            oof_pred_cv5[va_idx] = cal.predict(p_va, X_va_df)
            oof_prob_htm[va_idx] = cal.calibrate_proba(p_va_m, X_va_m)
            oof_pred_htm[va_idx] = cal.predict(p_va_m, X_va_m)
        else:
            oof_prob_cv5[va_idx] = p_va
            oof_pred_cv5[va_idx] = (p_va >= 0.5).astype(int)
            oof_prob_htm[va_idx] = p_va_m
            oof_pred_htm[va_idx] = (p_va_m >= 0.5).astype(int)

    # 2. Outer Train-GroupCV-5 (strictly isolated to GroupCV-5 OOF + nested GroupKFold cal)
    for fold_idx, (tr_idx, va_idx) in enumerate(gcv5_splits):
        X_tr_df = X_df.iloc[tr_idx]
        Y_tr_df = Y_df.iloc[tr_idx]
        Y_tr_arr = Y_arr[tr_idx]
        X_va_df = X_df.iloc[va_idx]

        meta_fold_g = _fit_meta_fold(
            meta_template,
            P_gcv5[tr_idx],
            Y_tr_arr,
            X_tr_df,
            P_tr_htm=None,
            X_tr_htm=None,
            a_tr_mask=None,
            force_ternary_in_gcv=True,
        )
        p_va_g = np.clip(meta_fold_g.predict_proba(P_gcv5[va_idx], X_raw=X_va_df), 0.0, 1.0)
        oof_prob_gcv5_raw[va_idx] = p_va_g

        if calibrator_template is not None:
            in_g_splits = get_inner_groupcv_splits(
                X_tr_df, Y_tr_df, n_splits=n_inner_splits, decimals=decimals
            )
            cal_g = clone(calibrator_template)
            if len(in_g_splits) >= 2:
                in_g_oof = np.zeros((len(X_tr_df), n_targets), dtype=float)
                for itr, iva in in_g_splits:
                    m_in_g = _fit_meta_fold(
                        meta_template,
                        P_gcv5[tr_idx][itr],
                        Y_tr_arr[itr],
                        X_tr_df.iloc[itr],
                        P_tr_htm=None,
                        X_tr_htm=None,
                        a_tr_mask=None,
                        force_ternary_in_gcv=True,
                    )
                    in_g_oof[iva] = m_in_g.predict_proba(
                        P_gcv5[tr_idx][iva], X_raw=X_tr_df.iloc[iva]
                    )
                cal_g.fit(in_g_oof, X_tr_df, Y_tr_df, P_htm=None)
            else:
                cal_g.fit(
                    np.full((len(X_tr_df), n_targets), 0.5),
                    X_tr_df,
                    Y_tr_df,
                    P_htm=None,
                )
            oof_prob_gcv5[va_idx] = cal_g.calibrate_proba(p_va_g, X_va_df)
            oof_pred_gcv5[va_idx] = cal_g.predict(p_va_g, X_va_df)
        else:
            oof_prob_gcv5[va_idx] = p_va_g
            oof_pred_gcv5[va_idx] = (p_va_g >= 0.5).astype(int)

    full_calibrator: RegimeAwareCalibrator | None = None
    if calibrator_template is not None:
        full_calibrator = clone(calibrator_template)
        full_calibrator.fit(oof_prob_cv5_raw, X_df, Y_df, P_htm=oof_prob_htm_raw)

    cv5_metrics = evaluate_multilabel(Y_df, oof_pred_cv5, Y_prob=oof_prob_cv5)
    gcv5_metrics = evaluate_multilabel(Y_df, oof_pred_gcv5, Y_prob=oof_prob_gcv5)
    if int(np.sum(a_mask)) > 0:
        htm_a354_metrics = evaluate_multilabel(
            Y_df.iloc[a_mask], oof_pred_htm[a_mask], Y_prob=oof_prob_htm[a_mask]
        )
    else:
        htm_a354_metrics = evaluate_multilabel(Y_df, oof_pred_htm, Y_prob=oof_prob_htm)
    htm_600_metrics = evaluate_multilabel(Y_df, oof_pred_htm, Y_prob=oof_prob_htm)
    bd = compute_internal_score_breakdown(cv5_metrics, gcv5_metrics, htm_a354_metrics)

    return {
        "train_cv5": cv5_metrics,
        "train_group_cv5": gcv5_metrics,
        "ht_masked_a354": htm_a354_metrics,
        "ht_masked_600": htm_600_metrics,
        "internal_score": float(bd["internal_score"]),
        "score_breakdown": bd,
        "full_calibrator": full_calibrator,
        "oof": {
            "oof_prob_cv5": oof_prob_cv5,
            "oof_pred_cv5": oof_pred_cv5,
            "oof_prob_group_cv5": oof_prob_gcv5,
            "oof_pred_group_cv5": oof_pred_gcv5,
            "oof_prob_ht_masked": oof_prob_htm,
            "oof_pred_ht_masked": oof_pred_htm,
            "oof_prob_cv5_raw": oof_prob_cv5_raw,
            "oof_prob_group_cv5_raw": oof_prob_gcv5_raw,
            "oof_prob_ht_masked_raw": oof_prob_htm_raw,
        },
    }


def fit_full_stacker_v3_and_predict_blind(
    meta_template: Any,
    archives: dict[str, dict[str, np.ndarray]],
    pool: list[str],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    fitted_calibrator: RegimeAwareCalibrator | None = None,
) -> dict[str, Any]:
    """Fit Level-2 on full Train-600 OOF and predict once on blind Test-151 & Gen-29."""
    X_tr_df = _ensure_raw_df(X_train)
    Y_tr_df = _ensure_target_df(Y_train)
    X_te_df = _ensure_raw_df(X_test)
    Y_te_df = _ensure_target_df(Y_test)
    X_ge_df = _ensure_raw_df(X_gen)
    Y_ge_df = _ensure_target_df(Y_gen)

    P_cv5 = _stack_probs(archives, pool, "oof_prob_cv5")
    P_htm = _stack_probs(archives, pool, "oof_prob_ht_masked")
    P_test = _stack_probs(archives, pool, "test_prob")
    P_gen = _stack_probs(archives, pool, "gen_prob")
    Y_arr = Y_tr_df.to_numpy(dtype=int)

    a_mask = get_multicomponent_mask(X_tr_df)
    X_tr_m = mask_multicomponent_ht(X_tr_df)

    fitted_meta = _fit_meta_fold(
        meta_template,
        P_cv5,
        Y_arr,
        X_tr_df,
        P_tr_htm=P_htm,
        X_tr_htm=X_tr_m,
        a_tr_mask=a_mask,
        force_ternary_in_gcv=False,
    )

    test_prob_raw = np.clip(fitted_meta.predict_proba(P_test, X_raw=X_te_df), 0.0, 1.0)
    gen_prob_raw = np.clip(fitted_meta.predict_proba(P_gen, X_raw=X_ge_df), 0.0, 1.0)

    if fitted_calibrator is not None:
        test_prob = np.clip(fitted_calibrator.calibrate_proba(test_prob_raw, X_te_df), 0.0, 1.0)
        gen_prob = np.clip(fitted_calibrator.calibrate_proba(gen_prob_raw, X_ge_df), 0.0, 1.0)
        test_pred = np.asarray(fitted_calibrator.predict(test_prob_raw, X_te_df), dtype=int)
        gen_pred = np.asarray(fitted_calibrator.predict(gen_prob_raw, X_ge_df), dtype=int)
    else:
        test_prob = test_prob_raw
        gen_prob = gen_prob_raw
        test_pred = (test_prob >= 0.5).astype(int)
        gen_pred = (gen_prob >= 0.5).astype(int)

    return {
        "fitted_meta": fitted_meta,
        "test_151": evaluate_multilabel(Y_te_df, test_pred, Y_prob=test_prob),
        "gen_29": evaluate_multilabel(Y_ge_df, gen_pred, Y_prob=gen_prob),
        "preds": {
            "test_prob": test_prob,
            "test_pred": test_pred,
            "gen_prob": gen_prob,
            "gen_pred": gen_pred,
        },
    }


def save_stacking_v3_oof_npz(
    name: str,
    internal_res: dict[str, Any],
    blind_res: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    out_path = outputs_dir / f"v3_stacking_oof_{name}.npz"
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
    return out_path


# ---------------------------------------------------------------------------
# Config-Driven MultiSeed-5 (Using M2 & M3 Factories Directly, Zero Duplication)
# ---------------------------------------------------------------------------


def build_v3_level1_templates_for_multiseed(
    pool: Sequence[str],
    selected_phys: Sequence[str],
    dir_a_cfg: dict[str, Any] | None = None,
    dir_b_cfg: dict[str, Any] | None = None,
    device: str = "cuda",
    random_state: int = RANDOM_SEED,
    n_jobs: int = 1,
) -> dict[str, BaseEstimator]:
    """Build config-driven V3 Level-1 templates via M2/M3 factories (zero manual duplication)."""
    if dir_a_cfg is None:
        a_path = OUTPUTS_DIR / "v3_direction_a_best_config.json"
        dir_a_cfg = json.loads(a_path.read_text(encoding="utf-8")) if a_path.exists() else {}
    if dir_b_cfg is None:
        b_path = OUTPUTS_DIR / "v3_direction_b_best_config.json"
        dir_b_cfg = json.loads(b_path.read_text(encoding="utf-8")) if b_path.exists() else {}

    a_templates = build_direction_a_v3_templates(
        best_cfg=dir_a_cfg,
        selected_phys=selected_phys,
        random_state=int(random_state),
        n_jobs=int(n_jobs),
    )
    b_templates = build_direction_b_v3_templates(
        best_cfg=dir_b_cfg,
        selected_phys=selected_phys,
        device=device,
        random_state=int(random_state),
        include_retired=False,
    )

    all_templates: dict[str, BaseEstimator] = {**a_templates, **b_templates}
    missing = [m for m in pool if m not in all_templates]
    if missing:
        raise ValueError(f"Unknown or retired V3 Level-1 models in MultiSeed pool: {missing}")
    return {m: all_templates[m] for m in pool}


def generate_seed_level1_oofs_and_blind(
    l1_templates: dict[str, BaseEstimator],
    X_tr: pd.DataFrame,
    Y_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    X_gen: pd.DataFrame,
    n_splits: int = N_CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Generate BOTH unmasked and HT-Masked 5-fold inner OOFs + full-train blind probs inside X_tr.

    Fits each inner-fold model ONCE and predicts both unmasked and ``mask_multicomponent_ht(...)``
    on the already-fitted estimator, running sequentially and clearing CUDA cache after each fit.
    """
    X_tr_df = _ensure_raw_df(X_tr)
    Y_tr_df = _ensure_target_df(Y_tr)
    X_te_df = _ensure_raw_df(X_te)
    X_ge_df = _ensure_raw_df(X_gen)

    n_tr, n_targets = Y_tr_df.shape
    cv_splits = get_train_cv5_splits(X_tr_df, Y_tr_df, n_splits=n_splits, seed=int(seed))
    seed_archives: dict[str, dict[str, np.ndarray]] = {}

    for m_name, tmpl in l1_templates.items():
        t_m = time.time()
        oof_p = np.zeros((n_tr, n_targets), dtype=float)
        oof_pm = np.zeros((n_tr, n_targets), dtype=float)

        for tr_i, va_i in cv_splits:
            X_in_tr = X_tr_df.iloc[tr_i]
            Y_in_tr = Y_tr_df.iloc[tr_i]
            X_in_va = X_tr_df.iloc[va_i]
            X_in_va_m = mask_multicomponent_ht(X_in_va)

            est = clone(tmpl)
            est.fit(X_in_tr, Y_in_tr)
            oof_p[va_i] = np.clip(extract_positive_probs(est, X_in_va), 0.0, 1.0)
            oof_pm[va_i] = np.clip(extract_positive_probs(est, X_in_va_m), 0.0, 1.0)
            del est
            clear_cuda_cache()

        est_full = clone(tmpl)
        est_full.fit(X_tr_df, Y_tr_df)
        te_p = np.clip(extract_positive_probs(est_full, X_te_df), 0.0, 1.0)
        ge_p = np.clip(extract_positive_probs(est_full, X_ge_df), 0.0, 1.0)
        del est_full
        clear_cuda_cache()

        seed_archives[m_name] = {
            "oof_prob_cv5": oof_p,
            "oof_prob_ht_masked": oof_pm,
            "test_prob": te_p,
            "gen_prob": ge_p,
        }
        print(
            f"    seed={seed} L1 {m_name:<22s} done [{time.time() - t_m:.1f}s]",
            flush=True,
        )

    return seed_archives


def run_multiseed_stacking_v3(
    stackers_spec: list[dict[str, Any]],
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    archives_seed42: dict[str, dict[str, np.ndarray]] | None = None,
    dir_a_cfg: dict[str, Any] | None = None,
    dir_b_cfg: dict[str, Any] | None = None,
    device: str = "cuda",
    seeds: Sequence[int] = MULTI_SEEDS,
) -> pd.DataFrame:
    """Run leak-free MultiSeed-5 ([42, 0, 1, 2024, 2025]) for V3 stacking specs."""
    union_pool: list[str] = []
    for sp in stackers_spec:
        for m in sp["pool"]:
            if m not in union_pool:
                union_pool.append(m)

    if dir_a_cfg is None:
        a_path = OUTPUTS_DIR / "v3_direction_a_best_config.json"
        dir_a_cfg = json.loads(a_path.read_text(encoding="utf-8")) if a_path.exists() else {}
    if dir_b_cfg is None:
        b_path = OUTPUTS_DIR / "v3_direction_b_best_config.json"
        dir_b_cfg = json.loads(b_path.read_text(encoding="utf-8")) if b_path.exists() else {}

    rows: list[dict[str, Any]] = []

    for seed in seeds:
        seed_int = int(seed)
        X_tr, X_te, Y_tr, Y_te = get_canonical_split(X_raw, Y, random_state=seed_int)
        n_tr, n_targets = Y_tr.shape

        if (
            seed_int == RANDOM_SEED
            and archives_seed42 is not None
            and all(m in archives_seed42 for m in union_pool)
        ):
            seed_archives = archives_seed42
            seed_phys = list(dir_b_cfg.get("selected_phys", []))
            print(f"  [MultiSeed seed={seed_int}] reusing seed=42 V3 Level-1 OOFs | v3phys={seed_phys}", flush=True)
        else:
            screen_res = screen_v3_features_joint_cv(
                X_tr,
                Y_tr,
                random_state=seed_int,
                n_estimators=100,
                n_jobs=1,
            )
            seed_phys = list(screen_res["selected_features"])
            l1_templates = build_v3_level1_templates_for_multiseed(
                union_pool,
                selected_phys=seed_phys,
                dir_a_cfg=dir_a_cfg,
                dir_b_cfg=dir_b_cfg,
                device=device,
                random_state=seed_int,
                n_jobs=1,
            )
            print(
                f"  [MultiSeed seed={seed_int}] v3phys={seed_phys} | "
                f"Generating 5-fold unmasked + HT-Masked OOFs for {len(union_pool)} Level-1 models...",
                flush=True,
            )
            seed_archives = generate_seed_level1_oofs_and_blind(
                l1_templates,
                X_tr,
                Y_tr,
                X_te,
                X_gen,
                n_splits=N_CV_FOLDS,
                seed=seed_int,
            )

        a_tr_mask = get_multicomponent_mask(X_tr)
        X_tr_m = mask_multicomponent_ht(X_tr)
        Y_tr_arr = Y_tr.to_numpy(dtype=int)

        for sp in stackers_spec:
            s_name = sp["name"]
            pool = sp["pool"]
            meta_tmpl = sp["meta"]
            cal_tmpl: RegimeAwareCalibrator | None = sp.get("calibrator_template")

            P_oof = _stack_probs(seed_archives, pool, "oof_prob_cv5")
            P_oof_m = _stack_probs(seed_archives, pool, "oof_prob_ht_masked")
            P_te = _stack_probs(seed_archives, pool, "test_prob")
            P_ge = _stack_probs(seed_archives, pool, "gen_prob")

            cal_fitted: RegimeAwareCalibrator | None = None
            if cal_tmpl is not None:
                in_splits = get_train_cv5_splits(
                    X_tr, Y_tr, n_splits=3, seed=seed_int + 17
                )
                meta_oof = np.zeros((n_tr, n_targets), dtype=float)
                meta_oof_htm = np.zeros((n_tr, n_targets), dtype=float)
                for itr, iva in in_splits:
                    m_in = _fit_meta_fold(
                        meta_tmpl,
                        P_oof[itr],
                        Y_tr_arr[itr],
                        X_tr.iloc[itr],
                        P_tr_htm=P_oof_m[itr],
                        X_tr_htm=X_tr_m.iloc[itr],
                        a_tr_mask=a_tr_mask[itr],
                        force_ternary_in_gcv=False,
                    )
                    meta_oof[iva] = m_in.predict_proba(P_oof[iva], X_raw=X_tr.iloc[iva])
                    meta_oof_htm[iva] = m_in.predict_proba(P_oof_m[iva], X_raw=X_tr_m.iloc[iva])

                cal_fitted = clone(cal_tmpl)
                cal_fitted.fit(meta_oof, X_tr, Y_tr, P_htm=meta_oof_htm)

            m_final = _fit_meta_fold(
                meta_tmpl,
                P_oof,
                Y_tr_arr,
                X_tr,
                P_tr_htm=P_oof_m,
                X_tr_htm=X_tr_m,
                a_tr_mask=a_tr_mask,
                force_ternary_in_gcv=False,
            )

            te_prob_raw = np.clip(m_final.predict_proba(P_te, X_raw=X_te), 0.0, 1.0)
            ge_prob_raw = np.clip(m_final.predict_proba(P_ge, X_raw=X_gen), 0.0, 1.0)
            if cal_fitted is not None:
                te_prob = np.clip(cal_fitted.calibrate_proba(te_prob_raw, X_te), 0.0, 1.0)
                ge_prob = np.clip(cal_fitted.calibrate_proba(ge_prob_raw, X_gen), 0.0, 1.0)
                te_pred = np.asarray(cal_fitted.predict(te_prob_raw, X_te), dtype=int)
                ge_pred = np.asarray(cal_fitted.predict(ge_prob_raw, X_gen), dtype=int)
            else:
                te_prob = te_prob_raw
                ge_prob = ge_prob_raw
                te_pred = (te_prob >= 0.5).astype(int)
                ge_pred = (ge_prob >= 0.5).astype(int)

            for split_tag, yt, yp, ypr in [
                ("test_20pct", Y_te, te_pred, te_prob),
                ("gen_29", Y_gen, ge_pred, ge_prob),
            ]:
                m = evaluate_multilabel(yt, yp, Y_prob=ypr)
                rows.append(
                    metrics_to_summary_row(s_name, split_tag, m, extra={"seed": str(seed_int)})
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
                row[col] = float(fn(vals, ddof=1) if agg_name == "std" and len(vals) > 1 else fn(vals))
            summary_rows.append(row)

    return pd.concat([df_seeds, pd.DataFrame(summary_rows)], ignore_index=True)
