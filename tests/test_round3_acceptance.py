"""Black-box end-to-end acceptance tests for Round 3 optimization deliverables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_GEN_PATH, DATA_MERGED_PATH, OUTPUTS_DIR, TARGET_COLS

EXPECTED_SHA256 = {
    DATA_MERGED_PATH: "367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED",
    DATA_GEN_PATH: "7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013",
}

SELECTION_AND_CONFIG_FILES = [
    OUTPUTS_DIR / "v3_direction_a_selection_log.json",
    OUTPUTS_DIR / "v3_direction_a_best_config.json",
    OUTPUTS_DIR / "v3_direction_b_selection_log.json",
    OUTPUTS_DIR / "v3_direction_b_best_config.json",
    OUTPUTS_DIR / "v3_stacking_selection_log.json",
    OUTPUTS_DIR / "v3_stacking_best_config.json",
]

FULL_SPLITS_WITH_MULTISEED = {
    "train_cv5",
    "train_group_cv5",
    "ht_masked_a354",
    "ht_masked_600",
    "test_151",
    "gen_29",
    "multiseed5_test_20pct_mean",
    "multiseed5_test_20pct_std",
    "multiseed5_gen_29_mean",
    "multiseed5_gen_29_std",
}


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _find_blind_keys(obj: Any, path: str = "root") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).lower()
            if "test_151" in k_low or "gen_29" in k_low:
                hits.append(f"{path}.{k}")
            hits.extend(_find_blind_keys(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_blind_keys(item, f"{path}[{idx}]"))
    return hits


def test_acceptance_raw_data_sha256() -> None:
    for path, expected in EXPECTED_SHA256.items():
        assert path.is_file(), f"Missing raw dataset: {path}"
        assert _sha256_upper(path) == expected


@pytest.mark.parametrize("json_path", SELECTION_AND_CONFIG_FILES, ids=lambda p: p.name)
def test_acceptance_zero_blind_keys_in_selection_and_configs(json_path: Path) -> None:
    assert json_path.is_file(), f"Missing config/selection artifact: {json_path}"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert _find_blind_keys(payload) == []


def test_acceptance_v3_final_comparison_completeness_and_anchors() -> None:
    df = pd.read_csv(OUTPUTS_DIR / "v3_final_comparison.csv", encoding="utf-8")

    r2_anchors = {
        "A_combined_converged": 0.8984305750592367,
        "B2_TabICL_v2_LP23": 0.9087082213933220,
        "Stacker_Best": 0.9054614213510846,
    }
    for model, expected_int in r2_anchors.items():
        sub = df[(df["round"] == "R2") & (df["model"] == model)]
        assert FULL_SPLITS_WITH_MULTISEED.issubset(set(sub["split"])), f"Incomplete splits for R2 {model}"
        assert np.isclose(float(sub["internal_score"].iloc[0]), expected_int, atol=1e-6)

    r3_multiseed_models = [
        ("Direction_A_v3", "A_v3_1_phys"),
        ("Direction_A_v3", "A_v3_2_ht_comp_blend"),
        ("Direction_A_v3", "A_v3_best"),
        ("Direction_B_v3", "B2_TabICL_v3_LP23"),
        ("Direction_B_v3", "B2_TabICL_v3_MO"),
        ("Direction_B_v3", "B1_TabPFN_v3"),
        ("Direction_B_v3", "B5_ExtraTrees_v3"),
        ("Direction_B_v3", "B6_CatBoost_v3"),
        ("Direction_B_v3", "B7_LightGBM_v3"),
        ("Direction_B_v3", "B8_XGBoost_v3"),
        ("Cross_Family_Stacking_v3", "Stacker_Best_v3"),
        ("Cross_Family_Stacking_v3", "MetaV3_SimplexTuned_Reg050__v3_elite_4"),
        ("Cross_Family_Stacking_v3", "MetaV3_LogitStack_C0p5_ConcatHTM__v3_elite_4"),
    ]
    for track, model in r3_multiseed_models:
        sub = df[(df["round"] == "R3") & (df["track"] == track) & (df["model"] == model)]
        assert FULL_SPLITS_WITH_MULTISEED.issubset(set(sub["split"])), f"Missing multiseed/eval splits for R3 {track}:{model}"

    # Verify each R3 track winner improved internal_score over its R2 anchor
    dir_a_win = float(df[(df["round"] == "R3") & (df["model"] == "A_v3_best")]["internal_score"].iloc[0])
    dir_b_win = float(df[(df["round"] == "R3") & (df["model"] == "B2_TabICL_v3_LP23")]["internal_score"].iloc[0])
    stk_win = float(df[(df["round"] == "R3") & (df["model"] == "Stacker_Best_v3")]["internal_score"].iloc[0])
    assert dir_a_win > r2_anchors["A_combined_converged"]
    assert dir_b_win > r2_anchors["B2_TabICL_v2_LP23"]
    assert stk_win > r2_anchors["Stacker_Best"]


def test_acceptance_ablation_and_error_audits_complete() -> None:
    ab = pd.read_csv(OUTPUTS_DIR / "v3_ablation_audit_summary.csv", encoding="utf-8")
    assert {"KEPT", "OPTIMIZED", "REJECTED_NO_GAIN", "REPLACED/PRUNED"}.issubset(set(ab["dialectical_status"]))
    assert not ab[["baseline_internal_score", "candidate_internal_score", "delta_internal_score", "evidence"]].isna().any().any()

    err = pd.read_csv(OUTPUTS_DIR / "v3_critical_error_audit.csv", encoding="utf-8")
    pc = pd.read_csv(OUTPUTS_DIR / "v3_critical_per_class_audit.csv", encoding="utf-8")
    for expected_model in ("A_combined_converged", "B2_TabICL_v2_LP23", "Stacker_Best", "A_v3_best", "B2_TabICL_v3_LP23", "Stacker_Best_v3"):
        assert expected_model in set(err["model"])
        assert expected_model in set(pc["model"])

    assert set(pc["target"]) == set(TARGET_COLS)
    assert {"Keatite", "LiAlSi3O8", "LiAlSi2O6", "KMK", "β-quartz s.s.", "β-spodumene", "Li2Si2O5(LD)", "Li2SiO3(LM)"}.issubset(
        set(pc["target"])
    )
    assert not err[err["split"] == "gen_29"].empty
    assert not err[err["split"] == "test_151"].empty
