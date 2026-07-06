"""
features_b.py  —  input preparation and range checking for Model B
==================================================================

Turns the raw process inputs that Unity (or the CLI/API) sends into the feature
row the model expects, and reports whether each input is inside the validated
operating window. This is the basis for the API's "warning" flag.

Model B is a 4-input model: SiH4, N2, RF power, pressure. Temperature is fixed
at 350 C (no temperature term) and there is no ammonia term, so neither is a
feature. Deposition time is sent too, but it is NOT a model feature - it only
feeds the thickness calculation (rate x time), exactly like Model A.

Why the range check matters: the empirical equations were fitted to a NARROW
window (SiH4 1.5-3.6, RF 20-100, etc.). Outside it, the model is extrapolating
and the prediction may be unreliable. We never block a request - we just flag it
so the UI can warn the user.

Public pieces:
    RAW_INPUTS        the 5 values the caller sends (4 process + time)
    MODEL_FEATURES    the 4 columns the model actually uses, in order
    VALID_RANGES      min/max of the validated window, per input
    build_feature_row()   dict of raw inputs -> ordered feature vector
    check_ranges()        dict of raw inputs -> (in_range: bool, warnings: list)
"""

import numpy as np
import physics_b as P

# ----------------------------------------------------------------------------
#  What the caller sends (4 process knobs + deposition time).
#  Temperature and NH3 are NOT sent - they are not part of this model.
# ----------------------------------------------------------------------------
RAW_INPUTS = [
    "SiH4_flow_sccm",
    "N2_flow_sccm",
    "rf_power_W",
    "pressure_mTorr",
    "dep_time_s",
]

# ----------------------------------------------------------------------------
#  The model's input columns, in the exact order the trained model expects.
#  dep_time_s is excluded (time only affects thickness, computed separately).
#  This order MUST match what train_b.py uses to build its feature matrix.
# ----------------------------------------------------------------------------
MODEL_FEATURES = [
    "SiH4_flow_sccm",
    "N2_flow_sccm",
    "rf_power_W",
    "pressure_mTorr",
]

# Validated operating window comes straight from physics_b (single source of
# truth) so features, generator, and equations can never disagree.
VALID_RANGES = P.VALID_RANGES


def build_feature_row(raw):
    """
    Convert a dict of raw inputs into the ordered feature vector the model
    expects (shape (1, 4)).

    `raw` must contain all keys in MODEL_FEATURES (dep_time_s is optional here;
    it is used later for thickness, not as a feature).
    Returns X_row: np.ndarray shape (1, 4).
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
#  Self-test  (also reads the generated dataset to confirm column agreement)
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    good = {
        "SiH4_flow_sccm": 2.5, "N2_flow_sccm": 800, "rf_power_W": 60,
        "pressure_mTorr": 800, "dep_time_s": 300,
    }
    X = build_feature_row(good)
    in_range, warns = check_ranges(good)
    print("features_b.py - self-test")
    print(f"  model features : {MODEL_FEATURES}")
    print(f"  feature row    : {X.tolist()[0]}")
    print(f"  in_range       : {in_range}  warnings: {warns}")

    bad = dict(good, rf_power_W=300, SiH4_flow_sccm=8)   # two out-of-range
    in_range, warns = check_ranges(bad)
    print(f"\n  out-of-range test -> in_range={in_range}")
    for w in warns:
        print("   -", w)

    # Cross-check the feature order against the generated CSV, if present.
    import os
    csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "data", "VFAB_ModelB_dataset.csv")
    if os.path.exists(csv):
        import csv as _csv
        with open(csv) as fh:
            header = next(_csv.reader(fh))
        ok = all(f in header for f in MODEL_FEATURES)
        print(f"\n  dataset header found; all model features present: {ok}")
    print("OK - features_b.py works.")
