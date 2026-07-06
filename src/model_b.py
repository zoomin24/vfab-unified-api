"""
model_b.py  —  load the saved Model B and make predictions
===========================================================

Loads models/vfab_b_model.joblib (produced by train_b.py) and exposes a single
clean predict() that the CLI and API call. Pure ML: the model predicts
directly from the features. physics_b is used only for the exact thickness
identity (rate x time). Runs the range check, so the API/CLI layers stay thin.

UPDATED: predict() now also returns three derived surface-roughness estimates
(Ra, Rq, Rz) calculated from non_uniformity_pct. These are NOT independently
modelled — they are physically motivated estimates that let Saisri's Unity AFM
surface and wafer-heatmap visuals work without retraining.

Public:
    VFABModelB()            load once, reuse for every request
        .predict(raw)       one recipe dict -> result dict (6 outputs + meta)
        .predict_batch(rows)  list of recipe dicts -> list of result dicts
        .info()             metadata about the loaded model
"""

import os, sys
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import physics_b as P
import features_b as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_PATH = os.path.join(ROOT, "models", "vfab_b_model.joblib")


# ----------------------------------------------------------------------------
#  Roughness helper  (same mapping as model.py — single consistent formula)
# ----------------------------------------------------------------------------
def _roughness_from_nu(non_uniformity_pct):
    """
    Derives AFM surface-roughness estimates from non_uniformity_pct.

    Physical basis: in PECVD SiNx, films with worse thickness uniformity also
    tend to have rougher surfaces. This is a first-order correlation, not an
    independently modelled quantity.

    Mapping used (typical PECVD SiNx range):
        Ra  = 0.05 + (NU / 20) * 4.95   nm   (linear, 0.05 nm at NU=0%, 5 nm at NU=20%)
        Rq  = Ra * 1.25                  nm   (Gaussian surface approximation)
        Rz  = Ra * 6.0                   nm   (peak-to-valley estimate)

    Returns: (Ra, Rq, Rz) all in nm, rounded to 4 decimal places.
    """
    nu = float(non_uniformity_pct)
    Ra = 0.05 + (nu / 20.0) * 4.95
    Rq = Ra * 1.25
    Rz = Ra * 6.0
    return round(Ra, 4), round(Rq, 4), round(Rz, 4)


class VFABModelB:
    """Loaded V-FAB Model B surrogate. Construct once, call predict() many times."""

    def __init__(self, model_path=MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at {model_path}. "
                f"Run `python train_b.py` first to create it."
            )
        bundle = joblib.load(model_path)
        self.estimators = bundle["estimators"]      # {target: fitted estimator}
        self.modes = bundle["modes"]                # {target: 'pure'} for this build
        self.model_names = bundle["model_names"]    # {target: algorithm name}
        self.feature_order = bundle["feature_order"]
        self.version = bundle.get("model_version", "vfab-b-1.0")

    @staticmethod
    def _thickness(rate_nm_per_min, dep_time_s):
        """Exact thickness identity (not a model): rate x time / 60."""
        return float(P.film_thickness(rate_nm_per_min, dep_time_s))

    def _predict_target(self, target, X_row):
        """Pure ML: the model predicts the target directly from the features."""
        est = self.estimators[target]
        return float(est.predict(X_row)[0])

    def predict(self, raw):
        """
        raw : dict with the 5 raw inputs (see features_b.RAW_INPUTS).
        returns: dict with 6 outputs (3 primary + 3 roughness), units,
                 range flag, roughness note, and model meta.
        """
        X_row = F.build_feature_row(raw)
        in_range, warnings = F.check_ranges(raw)

        rate = self._predict_target("dep_rate_nm_per_min", X_row)
        nu = self._predict_target("non_uniformity_pct", X_row)
        rate = max(rate, 0.0)
        nu = float(np.clip(nu, 0.0, 100.0))

        # thickness computed exactly from the predicted rate (not a separate model)
        thickness = float(P.film_thickness(rate, raw["dep_time_s"]))

        # roughness estimates derived from non-uniformity
        Ra, Rq, Rz = _roughness_from_nu(nu)

        return {
            "dep_rate_nm_per_min":     round(rate, 4),
            "film_thickness_nm":       round(thickness, 4),
            "non_uniformity_pct":      round(nu, 4),
            "surface_roughness_Ra_nm": Ra,
            "surface_roughness_Rq_nm": Rq,
            "surface_roughness_Rz_nm": Rz,
            "roughness_note": (
                "Ra/Rq/Rz estimated from non_uniformity_pct "
                "(physically motivated, not independently modelled)"
            ),
            "units": {
                "dep_rate_nm_per_min":     "nm/min",
                "film_thickness_nm":       "nm",
                "non_uniformity_pct":      "%",
                "surface_roughness_Ra_nm": "nm",
                "surface_roughness_Rq_nm": "nm",
                "surface_roughness_Rz_nm": "nm",
            },
            "in_range": in_range,
            "warnings": warnings,
            "model_version": self.version,
        }

    def predict_batch(self, rows):
        return [self.predict(r) for r in rows]

    def info(self):
        return {
            "model_version": self.version,
            "feature_order": self.feature_order,
            "targets": {
                t: {"algorithm": self.model_names[t], "mode": self.modes[t]}
                for t in self.estimators
            },
            "thickness": "computed as dep_rate * dep_time / 60 (exact, not modelled)",
            "roughness": "Ra/Rq/Rz estimated from non_uniformity_pct (see roughness_note in predict())",
            "valid_ranges": F.VALID_RANGES,
            "note": "Model B: NH3-free empirical equations; temperature fixed 350C; no NH3 term.",
        }


if __name__ == "__main__":
    m = VFABModelB()
    print("model_b.py — self-test")
    print("  loaded:", m.info()["targets"])
    demo = {
        "SiH4_flow_sccm": 2.5, "N2_flow_sccm": 800, "rf_power_W": 60,
        "pressure_mTorr": 800, "dep_time_s": 300,
    }
    out = m.predict(demo)
    print("  predict(nominal):")
    for k in ("dep_rate_nm_per_min", "film_thickness_nm", "non_uniformity_pct",
              "surface_roughness_Ra_nm", "surface_roughness_Rq_nm", "surface_roughness_Rz_nm"):
        unit = out["units"].get(k, "")
        print(f"    {k:30s} = {out[k]} {unit}")
    print(f"    roughness_note = {out['roughness_note']}")
    print(f"    in_range       = {out['in_range']}")
    bad = dict(demo, rf_power_W=300)
    o2 = m.predict(bad)
    print(f"  predict(RF=300): in_range={o2['in_range']}, warnings={o2['warnings']}")
    print("OK — model_b.py works.")
