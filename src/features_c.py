"""
features_c.py  —  input preparation and range checking for Model C
====================================================================

Model C is based on Zhai et al. 2026 (Advanced Intelligent Discovery),
"A Machine Learning Model for Interpretable PECVD Deposition Rate Prediction".
GitHub: https://github.com/zhaiyuxuan/IML-PECVD

Unlike Model A/B (Domínguez Bucio recipe, NH3-free), Model C is a DIFFERENT
PECVD recipe/reactor from a DIFFERENT paper. It is a standard PECVD chemistry
(uses NH3 and H2 in addition to SiH4 and N2), with 8 process inputs.

There is NO physics equation published for this recipe (the paper used an
internal simulator to generate the training data, but did not release that
simulator's code) — only the resulting dataset (simulation_data.xlsx). So
Model C is PURE ML, same approach as Model B's pure-ML mode, but with no
reference equation to validate predictions against.

Public pieces:
    RAW_INPUTS        the 8 values the caller sends (matches dataset columns)
    MODEL_FEATURES     same as RAW_INPUTS here (no time-only-for-thickness split,
                        because Depo_time IS one of the model's own features
                        in this paper — unlike Model A/B where time is excluded)
    VALID_RANGES       min/max of the dataset's sampled window, per input
    build_feature_row()   dict of raw inputs -> ordered feature vector
    check_ranges()        dict of raw inputs -> (in_range: bool, warnings: list)
"""

import numpy as np

# ----------------------------------------------------------------------------
#  What the caller sends — matches the 8 columns in simulation_data.xlsx
#  exactly (same names/order as Zhai et al.'s model_final_2.24.py uses).
# ----------------------------------------------------------------------------
RAW_INPUTS = [
    "Pressure",     # mTorr
    "Power",        # W (RF power)
    "Spacing",      # mil (electrode spacing)
    "Depo_time",    # s
    "SiH4",         # sccm
    "NH3",          # sccm
    "N2",           # sccm
    "H2",           # sccm
]

# ----------------------------------------------------------------------------
#  Model C's feature columns, in the exact order the trained model expects.
#  NOTE: unlike Model A/B, Depo_time IS a model feature here (the paper
#  trained directly on it, not just for a thickness identity afterwards).
#  This order MUST match what train_c.py uses to build its feature matrix.
# ----------------------------------------------------------------------------
MODEL_FEATURES = [
    "Pressure",
    "Power",
    "Spacing",
    "Depo_time",
    "SiH4",
    "NH3",
    "N2",
    "H2",
]

# Validated operating window — taken directly from Table 1 of Zhai et al. 2026
# and cross-checked against the min/max actually present in simulation_data.xlsx.
VALID_RANGES = {
    "Pressure":  (1000.0, 1705.0),
    "Power":     (1100.0, 1650.0),
    "Spacing":   (700.0,  1060.0),
    "Depo_time": (120.0,  220.0),
    "SiH4":      (225.0,  600.0),
    "NH3":       (240.0,  600.0),
    "N2":        (3500.0, 5919.0),
    "H2":        (3000.0, 4000.0),
}


def build_feature_row(raw):
    """
    Convert a dict of raw inputs into the ordered feature vector the model
    expects (shape (1, 8)).

    `raw` must contain all keys in MODEL_FEATURES.
    Returns X_row: np.ndarray shape (1, 8).
    """
    missing = [k for k in MODEL_FEATURES if k not in raw]
    if missing:
        raise ValueError(f"Missing required inputs: {missing}")
    X = np.array([[float(raw[f]) for f in MODEL_FEATURES]], dtype=float)
    return X


def check_ranges(raw):
    """
    Check each provided input against its validated range.

    Returns (in_range: bool, warnings: list[str]).
    in_range is True only if every checked input is inside its range.
    """
    warnings = []
    for key, (lo, hi) in VALID_RANGES.items():
        if key not in raw:
            continue
        v = float(raw[key])
        if v < lo or v > hi:
            warnings.append(
                f"{key}={v:g} is outside the validated range [{lo:g}, {hi:g}] "
                f"- prediction is an extrapolation"
            )
    return (len(warnings) == 0), warnings


# ----------------------------------------------------------------------------
#  Self-test
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    good = {
        "Pressure": 1352, "Power": 1361, "Spacing": 880, "Depo_time": 220,
        "SiH4": 318, "NH3": 438, "N2": 5919, "H2": 3333,
    }
    X = build_feature_row(good)
    in_range, warns = check_ranges(good)
    print("features_c.py - self-test")
    print(f"  model features : {MODEL_FEATURES}")
    print(f"  feature row    : {X.tolist()[0]}")
    print(f"  in_range       : {in_range}  warnings: {warns}")

    bad = dict(good, Power=2000, SiH4=50)   # two out-of-range
    in_range, warns = check_ranges(bad)
    print(f"\n  out-of-range test -> in_range={in_range}")
    for w in warns:
        print("   -", w)

    # Cross-check the feature order against the dataset, if present.
    import os
    xlsx = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "data", "simulation_data.xlsx")
    if os.path.exists(xlsx):
        import pandas as pd
        df = pd.read_excel(xlsx)
        ok = all(f in df.columns for f in MODEL_FEATURES) and "rate" in df.columns
        print(f"\n  dataset found; all model features + target present: {ok}")
        print(f"  dataset shape: {df.shape}")
    print("OK - features_c.py works.")
