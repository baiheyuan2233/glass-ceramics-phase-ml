"""Canonical paths, schemas, chemical constants, and experiment seeds."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_MERGED_PATH: Path = DATA_RAW_DIR / "data_merged.csv"
DATA_GEN_PATH: Path = DATA_RAW_DIR / "data_generalization_test.csv"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

RANDOM_SEED: int = 42
MULTI_SEEDS: list[int] = [42, 0, 1, 2024, 2025]
TEST_SIZE: float = 0.2
N_CV_FOLDS: int = 5
DATASET_A_COUNT: int = 449
DATASET_B_COUNT: int = 302

COMPOSITION_COLS: list[str] = [
    "Al2O3",
    "SiO2",
    "Li2O",
    "ZrO2",
    "P2O5",
    "Na2O",
    "TiO2",
    "K2O",
    "MgO",
    "ZnO",
    "BaO",
    "CaO",
    "SnO2",
    "Fe2O3",
    "As2O3",
    "Sb2O3",
    "B2O3",
    "SrO",
    "Ta2O5",
    "Nd2O3",
    "V2O5",
    "CeO2",
    "CoO",
    "Cl",
    "MnO2",
    "MoO3",
    "F",
    "La2O3",
    "Cr2O3",
]

ZERO_VARIANCE_COLS: list[str] = ["F", "Cr2O3"]
HALIDE_COLS: list[str] = ["Cl", "F"]
OXIDE_COLS: list[str] = [c for c in COMPOSITION_COLS if c not in HALIDE_COLS]

HEAT_TREATMENT_COLS: list[str] = [
    "T_nucleation",
    "t1",
    "T_crystal",
    "t2",
]

RAW_FEATURE_COLS: list[str] = COMPOSITION_COLS + HEAT_TREATMENT_COLS

TARGET_COLS: list[str] = [
    "β-quartz s.s.",
    "β-spodumene",
    "Li2Si2O5(LD)",
    "Petalite",
    "Li2SiO3(LM)",
    "Keatite",
    "LiAlSi3O8",
    "LiAlSi2O6",
    "KMK",
    "Cristobalite",
    "Li4SiO4",
    "Mullite",
    "Tridymite",
]

# IUPAC standard molar masses (g/mol) for oxides and elemental halides
MOLAR_MASS: dict[str, float] = {
    "Al2O3": 101.961,
    "SiO2": 60.084,
    "Li2O": 29.881,
    "ZrO2": 123.222,
    "P2O5": 141.945,
    "Na2O": 61.979,
    "TiO2": 79.866,
    "K2O": 94.196,
    "MgO": 40.304,
    "ZnO": 81.379,
    "BaO": 153.326,
    "CaO": 56.077,
    "SnO2": 150.708,
    "Fe2O3": 159.687,
    "As2O3": 197.841,
    "Sb2O3": 291.517,
    "B2O3": 69.620,
    "SrO": 103.619,
    "Ta2O5": 441.893,
    "Nd2O3": 336.481,
    "V2O5": 181.880,
    "CeO2": 172.114,
    "CoO": 74.932,
    "Cl": 35.453,
    "MnO2": 86.936,
    "MoO3": 143.947,
    "F": 18.998,
    "La2O3": 325.809,
    "Cr2O3": 151.990,
}

# Number of oxygen atoms and cations per oxide formula unit (oxides only)
OXIDE_OXYGEN_COUNT: dict[str, int] = {
    "Al2O3": 3,
    "SiO2": 2,
    "Li2O": 1,
    "ZrO2": 2,
    "P2O5": 5,
    "Na2O": 1,
    "TiO2": 2,
    "K2O": 1,
    "MgO": 1,
    "ZnO": 1,
    "BaO": 1,
    "CaO": 1,
    "SnO2": 2,
    "Fe2O3": 3,
    "As2O3": 3,
    "Sb2O3": 3,
    "B2O3": 3,
    "SrO": 1,
    "Ta2O5": 5,
    "Nd2O3": 3,
    "V2O5": 5,
    "CeO2": 2,
    "CoO": 1,
    "MnO2": 2,
    "MoO3": 3,
    "La2O3": 3,
    "Cr2O3": 3,
}

OXIDE_CATION_COUNT: dict[str, int] = {
    "Al2O3": 2,
    "SiO2": 1,
    "Li2O": 2,
    "ZrO2": 1,
    "P2O5": 2,
    "Na2O": 2,
    "TiO2": 1,
    "K2O": 2,
    "MgO": 1,
    "ZnO": 1,
    "BaO": 1,
    "CaO": 1,
    "SnO2": 1,
    "Fe2O3": 2,
    "As2O3": 2,
    "Sb2O3": 2,
    "B2O3": 2,
    "SrO": 1,
    "Ta2O5": 2,
    "Nd2O3": 2,
    "V2O5": 2,
    "CeO2": 1,
    "CoO": 1,
    "MnO2": 1,
    "MoO3": 1,
    "La2O3": 2,
    "Cr2O3": 2,
}

# Duffy-Ingram theoretical/recommended oxide optical basicity values (Lambda)
OPTICAL_BASICITY: dict[str, float] = {
    "Al2O3": 0.60,
    "SiO2": 0.48,
    "Li2O": 1.00,
    "ZrO2": 0.69,
    "P2O5": 0.40,
    "Na2O": 1.15,
    "TiO2": 0.61,
    "K2O": 1.40,
    "MgO": 0.78,
    "ZnO": 0.82,
    "BaO": 1.15,
    "CaO": 1.00,
    "SnO2": 0.55,
    "Fe2O3": 0.75,
    "As2O3": 0.55,
    "Sb2O3": 0.60,
    "B2O3": 0.42,
    "SrO": 1.10,
    "Ta2O5": 0.57,
    "Nd2O3": 0.96,
    "V2O5": 0.56,
    "CeO2": 0.75,
    "CoO": 0.89,
    "MnO2": 0.63,
    "MoO3": 0.52,
    "La2O3": 1.07,
    "Cr2O3": 0.70,
}

# Cation valence Z and Shannon effective ionic radius r (Angstrom) for Dietzel field strength Z / (r + 1.40)^2
CATION_VALENCE_AND_RADIUS: dict[str, tuple[int, float]] = {
    "Al2O3": (3, 0.39),
    "SiO2": (4, 0.26),
    "Li2O": (1, 0.59),
    "ZrO2": (4, 0.72),
    "P2O5": (5, 0.17),
    "Na2O": (1, 1.02),
    "TiO2": (4, 0.605),
    "K2O": (1, 1.38),
    "MgO": (2, 0.57),
    "ZnO": (2, 0.60),
    "BaO": (2, 1.35),
    "CaO": (2, 1.00),
    "SnO2": (4, 0.69),
    "Fe2O3": (3, 0.645),
    "As2O3": (3, 0.58),
    "Sb2O3": (3, 0.76),
    "B2O3": (3, 0.11),
    "SrO": (2, 1.18),
    "Ta2O5": (5, 0.64),
    "Nd2O3": (3, 0.983),
    "V2O5": (5, 0.54),
    "CeO2": (4, 0.87),
    "CoO": (2, 0.65),
    "MnO2": (4, 0.53),
    "MoO3": (6, 0.59),
    "La2O3": (3, 1.032),
    "Cr2O3": (3, 0.615),
}

OXYGEN_IONIC_RADIUS: float = 1.40

# Idealized Li2O-Al2O3-SiO2 ternary molar ratios (Li2O, Al2O3, SiO2) normalized to sum=1
LAS_IDEAL_STOICHIOMETRY: dict[str, tuple[float, float, float]] = {
    "beta_spodumene": (1.0 / 6.0, 1.0 / 6.0, 4.0 / 6.0),   # Li2O·Al2O3·4SiO2
    "petalite": (1.0 / 10.0, 1.0 / 10.0, 8.0 / 10.0),       # Li2O·Al2O3·8SiO2
    "eucryptite": (1.0 / 4.0, 1.0 / 4.0, 2.0 / 4.0),        # Li2O·Al2O3·2SiO2
    "li2si2o5": (1.0 / 3.0, 0.0, 2.0 / 3.0),                # Li2O·2SiO2
    "li2sio3": (1.0 / 2.0, 0.0, 1.0 / 2.0),                 # Li2O·SiO2
}

# Paper reported metrics from Table 1 (Dataset C Test-151) & Table 2 (Gen-29)
PAPER_TABLE_1: dict[str, dict[str, float]] = {
    "RF": {"subset_accuracy": 0.8609, "hamming_loss": 0.0142, "micro_f1": 0.9234},
    "XGBoost": {"subset_accuracy": 0.8411, "hamming_loss": 0.0153, "micro_f1": 0.9171},
    "CART": {"subset_accuracy": 0.8411, "hamming_loss": 0.0183, "micro_f1": 0.9022},
    "KNN": {"subset_accuracy": 0.7947, "hamming_loss": 0.0259, "micro_f1": 0.8603},
    "MLP": {"subset_accuracy": 0.7351, "hamming_loss": 0.0265, "micro_f1": 0.8531},
}

PAPER_TABLE_2: dict[str, dict[str, float]] = {
    "RF": {"subset_accuracy": 0.7586, "hamming_loss": 0.0265, "micro_f1": 0.8387},
    "XGBoost": {"subset_accuracy": 0.6207, "hamming_loss": 0.0424, "micro_f1": 0.7778},
    "MLP": {"subset_accuracy": 0.5172, "hamming_loss": 0.0557, "micro_f1": 0.7273},
    "KNN": {"subset_accuracy": 0.5172, "hamming_loss": 0.0610, "micro_f1": 0.6462},
    "CART": {"subset_accuracy": 0.3793, "hamming_loss": 0.0981, "micro_f1": 0.5747},
}
