"""
physics_b.py  —  V-FAB Model B governing equations (empirical curve-fit set)
=============================================================================

These are the empirical equations derived by digitizing the NH3-free PECVD SiNx
reference paper (Dominguez Bucio et al.) and fitting each single-parameter sweep
with SciPy curve_fit. They are the single source of truth for Model B, exactly
as physics.py is for Model A. The dataset generator, the trainer, and the live
model all import from here, so nothing can ever disagree.

THE THREE EQUATIONS (transcribed verbatim from the validated equation sheet)
----------------------------------------------------------------------------
  Deposition rate (nm/s):
      DR = 0.0742 * SiH4^0.438 * N2^(-0.0542) * RF^0.6120 * P/(1545.14 + P)

  Film thickness (nm):
      Thickness = DR * t          (t in seconds, DR in nm/s)

  Non-uniformity (%):
      NU = 10.46 * exp(0.025715*RF - 0.005146*P)

VALID OPERATING WINDOW (the only region these equations are calibrated for)
----------------------------------------------------------------------------
      SiH4 :  1.5 - 3.6  sccm
      N2   :  650 - 980  sccm
      RF   :  20  - 100  W
      P    :  650 - 1000 mTorr
      T    :  fixed 350 C    (NOT a variable - no temperature term)
      NH3  :  none           (NH3-free chemistry - no ammonia term)

UNITS NOTE
----------------------------------------------------------------------------
Her DR formula returns nm/s. To stay consistent with Unity and Model A, the
public deposition_rate() multiplies by 60 and returns nm/min. Her math is left
completely untouched - only the final unit is converted. deposition_rate_nm_s()
is also provided if the raw nm/s value is ever needed.

Reference check (RF=60, P=650, SiH4=1.5, N2=980):
    DR ~ 0.2212 nm/s ~ 13.27 nm/min ;  NU ~ 1.725 %
These match her stated calibration reference points.
"""

import numpy as np

# ----------------------------------------------------------------------------
#  CONSTANTS  (exactly as fitted in the empirical validation - do not change)
# ----------------------------------------------------------------------------
# Deposition-rate equation (her combined, calibrated form)
DR_K        = 0.0742       # overall scaling / calibration constant K
DR_SIH4_EXP = 0.438        # silane power-law exponent (sublinear, saturating)
DR_N2_EXP   = -0.0542      # nitrogen exponent (weak negative - dilution)
DR_RF_EXP   = 0.6120       # RF power-law exponent (sublinear plasma activation)
DR_P_HALF   = 1545.14      # pressure saturation half-constant in P/(K+P)

SEC_PER_MIN = 60.0         # unit conversion: nm/s -> nm/min

# Non-uniformity equation (her combined, calibrated form)
NU_K        = 10.46        # calibration constant K_NU
NU_RF_COEF  = 0.025715     # RF coefficient (NU rises with RF)
NU_P_COEF   = -0.005146    # pressure coefficient (NU falls with pressure)

# Physical clip range for non-uniformity (keeps outputs sane at the edges)
NU_MIN, NU_MAX = 0.1, 50.0

# Her validated operating window (used by features_b.py and the generator)
VALID_RANGES = {
    "SiH4_flow_sccm": (1.5,  3.6),
    "N2_flow_sccm":   (650.0, 980.0),
    "rf_power_W":     (20.0,  100.0),
    "pressure_mTorr": (650.0, 1000.0),
    "dep_time_s":     (30.0,  1800.0),
}
TEMP_FIXED_C = 350.0       # temperature is held fixed; not a model input


# ----------------------------------------------------------------------------
#  DEPOSITION RATE
# ----------------------------------------------------------------------------
def deposition_rate_nm_s(SiH4, N2, rf_power_W, pressure_mTorr):
    """
    Her raw deposition-rate equation, returning nm/s exactly as fitted.

    DR = 0.0742 * SiH4^0.438 * N2^(-0.0542) * RF^0.6120 * P/(1545.14 + P)

    All arguments may be scalars or NumPy arrays of equal shape.
    """
    SiH4 = np.asarray(SiH4, dtype=float)
    N2   = np.asarray(N2, dtype=float)
    rf   = np.asarray(rf_power_W, dtype=float)
    P    = np.asarray(pressure_mTorr, dtype=float)

    dr = (DR_K
          * np.power(SiH4, DR_SIH4_EXP)
          * np.power(N2,   DR_N2_EXP)
          * np.power(rf,   DR_RF_EXP)
          * (P / (DR_P_HALF + P)))
    return np.maximum(dr, 0.0)


def deposition_rate(SiH4, N2, rf_power_W, pressure_mTorr):
    """
    Deposition rate in nm/min (her nm/s formula * 60).

    This is the public function the rest of Model B uses, so the whole pipeline
    speaks nm/min like Model A and Unity. Her math is unchanged; only the unit
    is converted.
    """
    return deposition_rate_nm_s(SiH4, N2, rf_power_W, pressure_mTorr) * SEC_PER_MIN


# ----------------------------------------------------------------------------
#  FILM THICKNESS  (exact identity)
# ----------------------------------------------------------------------------
def film_thickness(rate_nm_per_min, dep_time_s):
    """
    Exact identity: thickness (nm) = rate (nm/min) * time (min).

    Her sheet writes Thickness = DR * t with DR in nm/s and t in seconds, which
    is the same physical quantity. Because the public rate is nm/min here, we
    use time in minutes (dep_time_s / 60) so the result is identical.
    """
    rate = np.asarray(rate_nm_per_min, dtype=float)
    t_s  = np.asarray(dep_time_s, dtype=float)
    return rate * (t_s / SEC_PER_MIN)


# ----------------------------------------------------------------------------
#  NON-UNIFORMITY
# ----------------------------------------------------------------------------
def non_uniformity(rf_power_W, pressure_mTorr):
    """
    Her non-uniformity equation in percent.

    NU = 10.46 * exp(0.025715*RF - 0.005146*P)

    Depends only on RF power and pressure (her two validated NU drivers).
    All arguments may be scalars or NumPy arrays of equal shape.
    """
    rf = np.asarray(rf_power_W, dtype=float)
    P  = np.asarray(pressure_mTorr, dtype=float)
    nu = NU_K * np.exp(NU_RF_COEF * rf + NU_P_COEF * P)
    return np.clip(nu, NU_MIN, NU_MAX)


# ----------------------------------------------------------------------------
#  Self-test  (run `python physics_b.py` to verify against her reference points)
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # Her calibration reference: RF=60, P=650 gives DR=0.221215 nm/s, NU=1.72549 %
    # (with the DR reference recipe SiH4=1.5, N2=980)
    dr_s  = deposition_rate_nm_s(SiH4=1.5, N2=980, rf_power_W=60, pressure_mTorr=650)
    dr_m  = deposition_rate(SiH4=1.5, N2=980, rf_power_W=60, pressure_mTorr=650)
    nu    = non_uniformity(rf_power_W=60, pressure_mTorr=650)
    thk   = film_thickness(dr_m, 300)   # 5 minutes

    print("V-FAB Model B physics (empirical) - self-test")
    print(f"  reference recipe: SiH4=1.5, N2=980, RF=60, P=650")
    print(f"  deposition_rate = {float(dr_s):.6f} nm/s   (her reference ~0.221215)")
    print(f"  deposition_rate = {float(dr_m):.4f} nm/min (= nm/s x 60)")
    print(f"  non_uniformity  = {float(nu):.5f} %        (her reference ~1.72549)")
    print(f"  film_thickness  = {float(thk):.2f} nm       (rate x 5 min)")

    # vectorised check across her RF window
    rf = np.array([20, 60, 100])
    drv = deposition_rate(1.5, 980, rf, 650)
    nuv = non_uniformity(rf, 650)
    print(f"\n  vectorised over RF={rf.tolist()} (nm/min): {np.round(drv,3).tolist()}")
    print(f"  vectorised over RF={rf.tolist()} (NU %)   : {np.round(nuv,3).tolist()}")
    print("OK - physics_b.py works on scalars and arrays.")
