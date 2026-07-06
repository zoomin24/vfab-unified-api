"""
model_c.py  —  load the saved Model C and make predictions
==============================================================

Loads models/vfab_c_model.joblib (produced by train_c.py) and exposes a
single clean predict() that the CLI and API call. Pure ML, same as Model B's
pure-ML mode: the model predicts the deposition rate directly from the 8
features. There is no physics equation for this recipe (see features_c.py).

IMPORTANT DIFFERENCE FROM MODEL A/B:
  Their paper's model predicts ONLY deposition rate (no non-uniformity
  output). So unlike Model B, where Ra/Rq/Rz are derived from a predicted
  non_uniformity_pct, Model C has no non-uniformity signal to derive
  roughness from. Instead, roughness here is estimated from the predicted
  deposition rate itself, using a documented PECVD heuristic: faster growth
  generally produces a less-ordered, rougher film (more columnar/porous
  microstructure, consistent with the Zone I growth behaviour described in
  Dominguez Bucio et al. and Kaiser 2002). This is a WEAKER estimate than
  Model B's (which correlates roughness with measured non-uniformity); the
  `roughness_note` field reflects that explicitly so nobody mistakes it for
  a validated quantity.

UNITS NOTE:
  The source paper's model outputs `rate` in Angstrom/s (Å/s). The public
  predict() converts this to nm/min (1 Å/s = 0.1 nm/s = 6 nm/min) so Unity
  sees the same units across all three recipes (A, B, C).

Public:
    VFABModelC()            load once, reuse for every request
        .predict(raw)       one recipe dict -> result dict (5 outputs + meta)
        .predict_batch(rows)  list of recipe dicts -> list of result dicts
        .info()              metadata about the loaded model
"""

import os, sys
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_c as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_PATH = os.path.join(ROOT, "models", "vfab_c_model.joblib")

ANGSTROM_S_TO_NM_MIN = 6.0   # 1 Angstrom/s = 0.1 nm/s = 6 nm/min

# Observed range of dep_rate_nm_per_min in the training data (32.55-59.52
# Angstrom/s * 6 = ~195-357 nm/min). Used only to scale the roughness
# heuristic below; has no effect on the rate/thickness predictions.
_RATE_NM_MIN_LO = 32.55 * ANGSTROM_S_TO_NM_MIN
_RATE_NM_MIN_HI = 59.52 * ANGSTROM_S_TO_NM_MIN


def _roughness_from_rate(rate_nm_per_min):
    """
    Derives AFM surface-roughness estimates from the PREDICTED DEPOSITION
    RATE (not from non-uniformity, which this model does not predict).

    Physical basis (heuristic, weaker than Model B's NU-based estimate):
    faster PECVD growth tends to produce more columnar / less-ordered
    microstructure with higher surface roughness, consistent with the
    Zone I growth behaviour discussed in Kaiser (2002) and Dominguez Bucio
    et al. (2017).

    Mapping used: rate is linearly rescaled across the training data's
    observed range to the same 0.05-5 nm Ra band used for Model A/B, so all
    three recipes' roughness outputs stay on a comparable visual scale in
    Unity.

    Returns: (Ra, Rq, Rz) all in nm, rounded to 4 decimal places.
    """
    rate = float(rate_nm_per_min)
    span = max(_RATE_NM_MIN_HI - _RATE_NM_MIN_LO, 1e-9)
    frac = np.clip((rate - _RATE_NM_MIN_LO) / span, 0.0, 1.0)
    Ra = 0.05 + frac * 4.95
    Rq = Ra * 1.25
    Rz = Ra * 6.0
    return round(float(Ra), 4), round(float(Rq), 4), round(float(Rz), 4)


class VFABModelC:
    """Loaded V-FAB Model C surrogate (Zhai et al. 2026 recipe)."""

    def __init__(self, model_path=MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at {model_path}. "
                f"Run `python train_c.py` first to create it."
            )
        bundle = joblib.load(model_path)
        self.estimator = bundle["estimator"]
        self.mode = bundle["mode"]                 # 'pure'
        self.model_name = bundle["model_name"]      # winning algorithm
        self.feature_order = bundle["feature_order"]
        self.target = bundle.get("target", "rate")
        self.version = bundle.get("model_version", "vfab-c-1.0")

    def predict(self, raw):
        """
        raw : dict with the 8 raw inputs (see features_c.RAW_INPUTS).
        returns: dict with 5 outputs (rate, thickness, Ra, Rq, Rz), units,
                 range flag, roughness note, and model meta.
        """
        X_row = F.build_feature_row(raw)
        in_range, warnings = F.check_ranges(raw)

        rate_A_s = float(self.estimator.predict(X_row)[0])     # raw model unit: Angstrom/s
        rate_A_s = max(rate_A_s, 0.0)
        rate_nm_min = rate_A_s * ANGSTROM_S_TO_NM_MIN

        # thickness identity: nm = rate(nm/min) * time(min)
        thickness = rate_nm_min * (float(raw["Depo_time"]) / 60.0)

        Ra, Rq, Rz = _roughness_from_rate(rate_nm_min)

        return {
            "dep_rate_nm_per_min":     round(rate_nm_min, 4),
            "film_thickness_nm":       round(thickness, 4),
            "surface_roughness_Ra_nm": Ra,
            "surface_roughness_Rq_nm": Rq,
            "surface_roughness_Rz_nm": Rz,
            "roughness_note": (
                "Ra/Rq/Rz estimated from predicted deposition rate "
                "(this recipe has no non-uniformity output to derive roughness "
                "from, unlike Model B; treat as a weaker, indicative estimate only)"
            ),
            "units": {
                "dep_rate_nm_per_min":     "nm/min",
                "film_thickness_nm":       "nm",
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
            "algorithm": self.model_name,
            "mode": self.mode,
            "thickness": "computed as dep_rate_nm_per_min * Depo_time / 60 (exact, not modelled)",
            "roughness": "Ra/Rq/Rz estimated from predicted deposition rate (see roughness_note in predict())",
            "valid_ranges": F.VALID_RANGES,
            "note": (
                "Model C: based on Zhai et al. 2026 (Adv. Intell. Discov.), a "
                "DIFFERENT PECVD recipe/reactor from Model A/B's source paper. "
                "Pure ML; no physics equation published for this recipe; "
                "single output (deposition rate) only."
            ),
        }


if __name__ == "__main__":
    m = VFABModelC()
    print("model_c.py - self-test")
    print("  loaded:", m.info()["algorithm"], f"(mode={m.info()['mode']})")
    demo = {
        "Pressure": 1352, "Power": 1361, "Spacing": 880, "Depo_time": 220,
        "SiH4": 318, "NH3": 438, "N2": 5919, "H2": 3333,
    }
    out = m.predict(demo)
    print("  predict(nominal):")
    for k in ("dep_rate_nm_per_min", "film_thickness_nm",
              "surface_roughness_Ra_nm", "surface_roughness_Rq_nm", "surface_roughness_Rz_nm"):
        unit = out["units"].get(k, "")
        print(f"    {k:30s} = {out[k]} {unit}")
    print(f"    roughness_note = {out['roughness_note']}")
    print(f"    in_range       = {out['in_range']}")

    bad = dict(demo, Power=2000)
    o2 = m.predict(bad)
    print(f"  predict(Power=2000): in_range={o2['in_range']}, warnings={o2['warnings']}")
    print("OK - model_c.py works.")
