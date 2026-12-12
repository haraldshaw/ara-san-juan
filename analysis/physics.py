"""Physical discrimination between hydrostatic implosion (H1) and underwater explosion (H2).

Includes:
1. Free 3-parameter nonlinear least-squares + F-test + BIC + jackknife stability on
   Vergoz et al. (2021) azimuthal cepstral delays vs isotropic explosion model.
2. Willis-Cole bubble-pulse validation on Dec 1 Mk 54 depth charge & torpedo predictions.
3. Hydrostatic collapse potential energy E_pot = P * V_air, acoustic radiation efficiency
   reconciliation (Heyburn et al. 2020), and mathematical falsification of Bruce Rule's
   5,700 kg @ 388 m volume requirement.
4. Debris-field gravitational settling & Malvinas Current dispersion vs breakup depth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import f as f_dist

from .constants import (
    ATM_PRESSURE_PA,
    DEC01_BUBBLE_PULSES_MS,
    DEC01_CHARGE_MASS_VARIANTS_KG,
    GRAVITY_M_S2,
    SEAWATER_DENSITY_KG_M3,
    SOFAR_SPEED_M_S,
    TNT_ENERGY_J_PER_KG,
    TR1700_COMPRESSIBLE_AIR_RANGE_M3,
    TR1700_SUBMERGED_DISPLACEMENT_M3,
    VERGOZ_CEPSTRUM_TABLE,
    WILLIS_K_SI,
)


def doublet_delay_ms(
    theta_deg: np.ndarray | float,
    dt_ms: float,
    sep_m: float,
    bow_heading_deg: float,
    c_m_s: float = SOFAR_SPEED_M_S,
) -> np.ndarray:
    """Apparent cepstral delay tau(theta) for two sequential implosions along a submarine hull.

    Geometry sign convention (derived from first principles):
    - Source 1 (forward/bow compartment) implodes at t=0 at position r_1.
    - Source 2 (aft/stern compartment) implodes at t=dt_ms at position r_2 = r_1 - R * u_bow,
      where u_bow points along `bow_heading_deg`.
    - For a distant receiver in emission azimuth theta:
      T_2 - T_1 = dt_ms - ((r_2 - r_1) . u(theta)) / c
                = dt_ms + (R / c) * cos(theta - bow_heading_deg).
    - Because c is in m/s and R in m, R / (c / 1000) gives ms directly.
    """
    if c_m_s <= 0.0:
        raise ValueError("Sound speed c_m_s must be positive")
    c_m_ms = c_m_s / 1000.0
    return dt_ms + (sep_m / c_m_ms) * np.cos(np.deg2rad(theta_deg - bow_heading_deg))


def fit_cepstral_anisotropy(c_m_s: float = SOFAR_SPEED_M_S) -> dict:
    """Compare isotropic explosion model (M0) vs free 2-compartment implosion model (M1)."""
    thetas = np.array([row[3] for row in VERGOZ_CEPSTRUM_TABLE], dtype=float)
    taus = np.array([row[4] for row in VERGOZ_CEPSTRUM_TABLE], dtype=float)
    dec01 = np.array(
        [row[5] for row in VERGOZ_CEPSTRUM_TABLE if row[5] is not None], dtype=float
    )
    n = len(taus)

    # Model 0: isotropic point source (1 free parameter)
    tau0 = float(np.mean(taus))
    rss0 = float(np.sum((taus - tau0) ** 2))
    rmse0 = float(np.sqrt(rss0 / n))
    aic0 = float(n * np.log(rss0 / n) + 2 * 1)
    bic0 = float(n * np.log(rss0 / n) + 1 * np.log(n))

    # Model 1: free 3-parameter sequential doublet (dt_ms, sep_m, bow_heading_deg)
    def _model(th, dt_ms, sep_m, bow_deg):
        return doublet_delay_ms(th, dt_ms, sep_m, bow_deg, c_m_s=c_m_s)

    popt, pcov = curve_fit(
        _model,
        thetas,
        taus,
        p0=[332.0, 35.0, 0.0],
        bounds=([200.0, 0.0, -180.0], [500.0, 120.0, 180.0]),
    )
    perr = np.sqrt(np.diag(pcov))
    pred = _model(thetas, *popt)
    residuals = taus - pred
    rss1 = float(np.sum(residuals**2))
    rmse1 = float(np.sqrt(rss1 / n))
    r2 = float(1.0 - rss1 / rss0)
    aic1 = float(n * np.log(rss1 / n) + 2 * 3)
    bic1 = float(n * np.log(rss1 / n) + 3 * np.log(n))

    df1, df2 = 2, n - 3
    f_stat = float(((rss0 - rss1) / df1) / (rss1 / df2))
    p_value = float(f_dist.sf(f_stat, df1, df2))

    # Leave-one-out jackknife stability check
    jk_sep, jk_dt, jk_hdg = [], [], []
    for i in range(n):
        mask = np.arange(n) != i
        p_i, _ = curve_fit(
            _model,
            thetas[mask],
            taus[mask],
            p0=popt,
            bounds=([200.0, 0.0, -180.0], [500.0, 120.0, 180.0]),
        )
        jk_dt.append(float(p_i[0]))
        jk_sep.append(float(p_i[1]))
        jk_hdg.append(float(p_i[2]))

    table_rows = []
    for (arr_id, sta, path, th, t_nov, t_dec), t_hat, res in zip(
        VERGOZ_CEPSTRUM_TABLE, pred, residuals
    ):
        table_rows.append(
            {
                "arrival_id": arr_id,
                "station": sta,
                "path": path,
                "emission_angle_deg": th,
                "nov15_obs_ms": t_nov,
                "nov15_doublet_pred_ms": float(t_hat),
                "nov15_doublet_resid_ms": float(res),
                "nov15_iso_resid_ms": float(t_nov - tau0),
                "dec01_obs_ms": t_dec if t_dec is not None else np.nan,
            }
        )

    return {
        "n_points": n,
        "isotropic_tau_ms": tau0,
        "isotropic_rmse_ms": rmse0,
        "isotropic_rss": rss0,
        "isotropic_aic": aic0,
        "isotropic_bic": bic0,
        "doublet_dt_ms": float(popt[0]),
        "doublet_dt_se_ms": float(perr[0]),
        "doublet_sep_m": float(popt[1]),
        "doublet_sep_se_m": float(perr[1]),
        "doublet_bow_heading_deg": float(popt[2] % 360.0),
        "doublet_bow_heading_signed_deg": float(popt[2]),
        "doublet_bow_heading_se_deg": float(perr[2]),
        "doublet_rmse_ms": rmse1,
        "doublet_rss": rss1,
        "doublet_r2": r2,
        "doublet_aic": aic1,
        "doublet_bic": bic1,
        "delta_aic": float(aic0 - aic1),
        "delta_bic": float(bic0 - bic1),
        "f_stat": f_stat,
        "p_value": p_value,
        "jackknife_sep_range_m": (float(min(jk_sep)), float(max(jk_sep))),
        "jackknife_dt_range_ms": (float(min(jk_dt)), float(max(jk_dt))),
        "dec01_n_points": len(dec01),
        "dec01_mean_ms": float(np.mean(dec01)),
        "dec01_std_ms": float(np.std(dec01)),
        "dec01_bubble_harmonics_ms": list(DEC01_BUBBLE_PULSES_MS),
        "table": pd.DataFrame(table_rows),
    }


def willis_bubble_period_s(
    charge_tnt_kg: float, depth_m: float, k_willis: float = WILLIS_K_SI
) -> float:
    """Willis-Cole underwater explosion first bubble-pulse period T_b (seconds)."""
    if charge_tnt_kg <= 0.0 or depth_m < 0.0:
        raise ValueError("charge_tnt_kg must be positive and depth_m non-negative")
    return float(k_willis * (charge_tnt_kg ** (1.0 / 3.0)) / ((depth_m + 10.1) ** (5.0 / 6.0)))


def solve_willis_depth_m(
    charge_tnt_kg: float, period_s: float, k_willis: float = WILLIS_K_SI
) -> float:
    """Invert Willis-Cole equation for detonation depth d (m) given W (kg TNT) and T_b (s)."""
    if charge_tnt_kg <= 0.0 or period_s <= 0.0:
        raise ValueError("charge_tnt_kg and period_s must be positive")
    depth = float(((k_willis * (charge_tnt_kg ** (1.0 / 3.0))) / period_s) ** (6.0 / 5.0) - 10.1)
    if depth < 0.0:
        raise ValueError(
            f"Observed period {period_s:.3f} s exceeds maximum surface bubble period for {charge_tnt_kg:.1f} kg TNT"
        )
    return depth


def willis_validation_and_torpedo_scenarios() -> dict:
    """Validate Willis-Cole on Dec 1 Mk 54 and predict heavyweight torpedo bubble periods."""
    dec01_val = []
    tb_dec01_s = DEC01_BUBBLE_PULSES_MS[0] / 1000.0
    for label, mass_kg in DEC01_CHARGE_MASS_VARIANTS_KG.items():
        d_m = solve_willis_depth_m(mass_kg, tb_dec01_s)
        dec01_val.append(
            {
                "variant": label,
                "mass_kg_tnt_eq": mass_kg,
                "observed_tb_ms": DEC01_BUBBLE_PULSES_MS[0],
                "inferred_depth_m": d_m,
            }
        )

    # Heavyweight torpedo / mine reference warheads (e.g., Spearfish ~300 kg PBX ≈ 450 kg TNT eq.)
    torp_rows = []
    for warhead, mass_kg in [
        ("Carga Mk 54 calibración (108 kg TNT eq.)", 108.0),
        ("Torpedo ligero / mina chica (200 kg TNT eq.)", 200.0),
        ("Torpedo pesado Spearfish (300 kg PBX ≈ 450 kg TNT eq.)", 450.0),
        ("Torpedo pesado Mk 48 (~500 kg TNT eq.)", 500.0),
    ]:
        for d in (20.0, 40.0, 100.0, 200.0, 300.0, 500.0):
            tb_s = willis_bubble_period_s(mass_kg, d)
            torp_rows.append(
                {
                    "warhead": warhead,
                    "mass_kg_tnt_eq": mass_kg,
                    "depth_m": d,
                    "tb_ms": tb_s * 1000.0,
                    "fb_hz": 1.0 / tb_s,
                }
            )
    return {
        "dec01_validation": pd.DataFrame(dec01_val),
        "torpedo_scenarios": pd.DataFrame(torp_rows),
    }


def hydrostatic_pressure_pa(depth_m: float) -> float:
    if depth_m < 0.0:
        raise ValueError("depth_m must be non-negative")
    return ATM_PRESSURE_PA + SEAWATER_DENSITY_KG_M3 * GRAVITY_M_S2 * depth_m


def collapse_energy_analysis(heyburn_yield_kg: float = 428.0) -> dict:
    """Evaluate hydrostatic collapse potential energy P*V_air vs Heyburn (428 kg) & Bruce Rule."""
    # Bruce Rule mathematical volume check: 5,700 kg TNT @ 388 m
    rule_depth_m = 388.0
    rule_yield_kg = 5700.0
    p_rule = hydrostatic_pressure_pa(rule_depth_m)
    rule_required_v_m3 = (rule_yield_kg * TNT_ENERGY_J_PER_KG) / p_rule
    rule_displacement_ratio = rule_required_v_m3 / TR1700_SUBMERGED_DISPLACEMENT_M3

    v_lo, v_hi = TR1700_COMPRESSIBLE_AIR_RANGE_M3
    rows = []
    for d in (300.0, 388.0, 500.0, 550.0, 600.0, 650.0, 700.0, 750.0, 850.0, 907.0, 940.0):
        p_pa = hydrostatic_pressure_pa(d)
        e_lo_kg = (p_pa * v_lo) / TNT_ENERGY_J_PER_KG
        e_hi_kg = (p_pa * v_hi) / TNT_ENERGY_J_PER_KG
        rows.append(
            {
                "depth_m": d,
                "pressure_mpa": p_pa / 1e6,
                "e_pot_low_kg_tnt": e_lo_kg,
                "e_pot_high_kg_tnt": e_hi_kg,
                "heyburn_eta_ac_low_pct": 100.0 * heyburn_yield_kg / e_hi_kg,
                "heyburn_eta_ac_high_pct": 100.0 * heyburn_yield_kg / e_lo_kg,
            }
        )
    return {
        "rule_depth_m": rule_depth_m,
        "rule_yield_kg": rule_yield_kg,
        "rule_pressure_mpa": p_rule / 1e6,
        "rule_required_air_volume_m3": rule_required_v_m3,
        "rule_vs_total_displacement_ratio": rule_displacement_ratio,
        "heyburn_acoustic_yield_kg": heyburn_yield_kg,
        "depth_curve": pd.DataFrame(rows),
    }


def debris_settling_dispersion(
    seabed_depth_m: float = 935.0,
    current_m_s: float = 0.35,
    v_heavy_m_s: float = 6.0,
    v_light_m_s: float = 1.5,
) -> pd.DataFrame:
    """Estimate differential horizontal drift between heavy hull & detached light fragments."""
    if v_heavy_m_s <= 0.0 or v_light_m_s <= 0.0 or seabed_depth_m <= 0.0 or current_m_s < 0.0:
        raise ValueError("Velocities and seabed_depth_m must be positive; current_m_s non-negative")
    rows = []
    for breakup_depth in (40.0, 100.0, 200.0, 388.0, 550.0, 650.0, 750.0, 850.0):
        fall_h = max(0.0, seabed_depth_m - breakup_depth)
        t_heavy = fall_h / v_heavy_m_s
        t_light = fall_h / v_light_m_s
        drift_heavy = current_m_s * t_heavy
        drift_light = current_m_s * t_light
        spread_m = abs(drift_light - drift_heavy)
        rows.append(
            {
                "breakup_depth_m": breakup_depth,
                "fall_height_m": fall_h,
                "t_heavy_s": t_heavy,
                "t_light_s": t_light,
                "differential_spread_m": spread_m,
            }
        )
    return pd.DataFrame(rows)
