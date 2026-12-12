"""Dual-reanalysis marine meteorology & storm verification (14–16 Nov 2017).

Cross-validates independent hourly fields from:
1. ECMWF ERA5 + ERA5-Ocean (Open-Meteo Archive & Marine `models=era5_ocean`).
2. CSIRO CAWCR WaveWatch III global hindcast (NCEP CFSR-forced 0.4° NetCDF).

Computes Rayleigh ocean-wave extreme statistics (H_1/10, 20-min snorkel H_max,
3-hr storm H_max) and aligns them with the ARA San Juan snorkel/fire timeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

# Standard Rayleigh narrow-band wave-height multipliers relative to H_s = H_{1/3}:
# H_{1/10} = 1.27 * H_s; H_max(N waves) = H_s * sqrt(0.5 * ln(N)).
# For T_m ~ 8.7 s: 20 min => N ~ 138 => sqrt(0.5*ln(138)) = 1.57; 3 hr => N ~ 1240 => 1.89
RAYLEIGH_H10_FACTOR = 1.27
RAYLEIGH_SNORKEL_20MIN_FACTOR = 1.58
RAYLEIGH_STORM_3HR_FACTOR = 1.86
KNOTS_PER_MS = 1.9438444924406


def rayleigh_extremes(hs_m: np.ndarray | float) -> dict[str, np.ndarray | float]:
    """Compute Rayleigh extreme wave heights from significant wave height H_s."""
    return {
        "h_1_10_m": RAYLEIGH_H10_FACTOR * hs_m,
        "h_max_20min_m": RAYLEIGH_SNORKEL_20MIN_FACTOR * hs_m,
        "h_max_3hr_m": RAYLEIGH_STORM_3HR_FACTOR * hs_m,
    }


def load_era5_series(era5_json: Path, marine_json: Path) -> pd.DataFrame:
    """Load and merge hourly ERA5 atmospheric + ERA5-Ocean marine JSON files."""
    atm = json.loads(era5_json.read_text())["hourly"]
    mar = json.loads(marine_json.read_text())["hourly"]

    df_atm = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(atm["time"], utc=True),
            "era5_wind_kt": np.array(atm["wind_speed_10m"], dtype=float) / 1.852
            if "km/h" in json.loads(era5_json.read_text()).get("hourly_units", {}).get("wind_speed_10m", "km/h")
            else np.array(atm["wind_speed_10m"], dtype=float),
            "era5_gust_kt": np.array(atm["wind_gusts_10m"], dtype=float) / 1.852
            if "km/h" in json.loads(era5_json.read_text()).get("hourly_units", {}).get("wind_gusts_10m", "km/h")
            else np.array(atm["wind_gusts_10m"], dtype=float),
            "era5_mslp_hpa": np.array(atm["pressure_msl"], dtype=float),
        }
    )
    # Handle if API already returned knots
    atm_units = json.loads(era5_json.read_text()).get("hourly_units", {})
    if atm_units.get("wind_speed_10m") == "kn":
        df_atm["era5_wind_kt"] = np.array(atm["wind_speed_10m"], dtype=float)
    elif atm_units.get("wind_speed_10m") == "m/s":
        df_atm["era5_wind_kt"] = np.array(atm["wind_speed_10m"], dtype=float) * KNOTS_PER_MS
    if atm_units.get("wind_gusts_10m") == "kn":
        df_atm["era5_gust_kt"] = np.array(atm["wind_gusts_10m"], dtype=float)
    elif atm_units.get("wind_gusts_10m") == "m/s":
        df_atm["era5_gust_kt"] = np.array(atm["wind_gusts_10m"], dtype=float) * KNOTS_PER_MS

    df_mar = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(mar["time"], utc=True),
            "era5_hs_m": np.array(mar["wave_height"], dtype=float),
            "era5_tm_s": np.array(mar["wave_period"], dtype=float),
        }
    )
    return pd.merge(df_atm, df_mar, on="time_utc", how="inner")


def load_cawcr_series(nc_path: Path, target_lat: float = -46.4, target_lon: float = -60.0) -> pd.DataFrame:
    """Load CSIRO CAWCR WaveWatch III NetCDF nearest to (target_lat, target_lon)."""
    with nc.Dataset(nc_path) as ds:
        lats = np.array(ds.variables["latitude"][:], dtype=float)
        lons = np.array(ds.variables["longitude"][:], dtype=float)
        # Normalize longitude convention (0..360 vs -180..180)
        tlon = target_lon % 360.0 if np.nanmax(lons) > 180.0 else target_lon
        ilat = int(np.argmin(np.abs(lats - target_lat)))
        ilon = int(np.argmin(np.abs(lons - tlon)))

        tvar = ds.variables["time"]
        times = nc.num2date(tvar[:], tvar.units, getattr(tvar, "calendar", "standard"))
        # NetCDF float-days can round to HH:59:59.999987; round cleanly to nearest hour
        time_idx = pd.to_datetime(
            [t.strftime("%Y-%m-%d %H:%M:%S") for t in times], utc=True
        ).round("h")

        hs = np.ma.filled(ds.variables["hs"][:, ilat, ilon], np.nan).astype(float)
        fp = np.ma.filled(ds.variables["fp"][:, ilat, ilon], np.nan).astype(float)
        phs0 = np.ma.filled(ds.variables["phs0"][:, ilat, ilon], np.nan).astype(float)
        phs1 = np.ma.filled(ds.variables["phs1"][:, ilat, ilon], np.nan).astype(float)
        uwnd = np.ma.filled(ds.variables["uwnd"][:, ilat, ilon], np.nan).astype(float)
        vwnd = np.ma.filled(ds.variables["vwnd"][:, ilat, ilon], np.nan).astype(float)
        wind_kt = np.hypot(uwnd, vwnd) * KNOTS_PER_MS
        tp_s = np.where(fp > 0, 1.0 / fp, np.nan)

    return pd.DataFrame(
        {
            "time_utc": time_idx,
            "cawcr_hs_m": hs,
            "cawcr_tp_s": tp_s,
            "cawcr_wind_sea_m": phs0,
            "cawcr_swell_m": phs1,
            "cawcr_wind_kt": wind_kt,
        }
    )


def analyze_storm(cache_dir: Path) -> dict:
    """Run full dual-reanalysis storm verification and cross-validation."""
    era5_mid = load_era5_series(
        cache_dir / "openmeteo_era5_mid.json",
        cache_dir / "openmeteo_marine_era5ocean_mid.json",
    )
    era5_last = load_era5_series(
        cache_dir / "openmeteo_era5_lastpos.json",
        cache_dir / "openmeteo_marine_era5ocean_lastpos.json",
    )
    cawcr = load_cawcr_series(cache_dir / "csiro_cawcr_ww3_20171114_16.nc")

    df = pd.merge(era5_mid, cawcr, on="time_utc", how="left")
    df = pd.merge(
        df,
        era5_last[["time_utc", "era5_wind_kt", "era5_gust_kt", "era5_mslp_hpa"]].rename(
            columns={
                "era5_wind_kt": "era5_last_wind_kt",
                "era5_gust_kt": "era5_last_gust_kt",
                "era5_mslp_hpa": "era5_last_mslp_hpa",
            }
        ),
        on="time_utc",
        how="left",
    )

    ext_era5 = rayleigh_extremes(df["era5_hs_m"].values)
    ext_cawcr = rayleigh_extremes(df["cawcr_hs_m"].values)
    df["era5_h10_m"] = ext_era5["h_1_10_m"]
    df["era5_hmax20_m"] = ext_era5["h_max_20min_m"]
    df["cawcr_h10_m"] = ext_cawcr["h_1_10_m"]
    df["cawcr_hmax20_m"] = ext_cawcr["h_max_20min_m"]

    valid_hs = np.isfinite(df["era5_hs_m"]) & np.isfinite(df["cawcr_hs_m"])
    valid_w = np.isfinite(df["era5_wind_kt"]) & np.isfinite(df["cawcr_wind_kt"])

    hs_r = float(np.corrcoef(df.loc[valid_hs, "era5_hs_m"], df.loc[valid_hs, "cawcr_hs_m"])[0, 1])
    hs_rmse = float(
        np.sqrt(np.mean((df.loc[valid_hs, "era5_hs_m"] - df.loc[valid_hs, "cawcr_hs_m"]) ** 2))
    )
    wind_r = float(
        np.corrcoef(df.loc[valid_w, "era5_wind_kt"], df.loc[valid_w, "cawcr_wind_kt"])[0, 1]
    )
    wind_rmse = float(
        np.sqrt(np.mean((df.loc[valid_w, "era5_wind_kt"] - df.loc[valid_w, "cawcr_wind_kt"]) ** 2))
    )

    i_hs_era5 = int(df["era5_hs_m"].idxmax())
    i_hs_cawcr = int(df["cawcr_hs_m"].idxmax())
    i_gust_last = int(df["era5_last_gust_kt"].idxmax())
    i_mslp = int(df["era5_last_mslp_hpa"].idxmin())

    # Extract storm state at implosion hour (2017-11-15 14:00Z) and fire report (03:00Z)
    at_fire = df.loc[df["time_utc"] == pd.Timestamp("2017-11-15T03:00:00Z")].iloc[0]
    at_implosion = df.loc[df["time_utc"] == pd.Timestamp("2017-11-15T14:00:00Z")].iloc[0]

    return {
        "hourly": df,
        "hs_pearson_r": hs_r,
        "hs_rmse_m": hs_rmse,
        "wind_pearson_r": wind_r,
        "wind_rmse_kt": wind_rmse,
        "peak_era5_hs_m": float(df.loc[i_hs_era5, "era5_hs_m"]),
        "peak_era5_hs_utc": df.loc[i_hs_era5, "time_utc"].isoformat(),
        "peak_cawcr_hs_m": float(df.loc[i_hs_cawcr, "cawcr_hs_m"]),
        "peak_cawcr_hs_utc": df.loc[i_hs_cawcr, "time_utc"].isoformat(),
        "peak_cawcr_wind_sea_m": float(df["cawcr_wind_sea_m"].max()),
        "peak_cawcr_wind_kt": float(df["cawcr_wind_kt"].max()),
        "peak_era5_mid_gust_kt": float(df["era5_gust_kt"].max()),
        "peak_era5_last_gust_kt": float(df.loc[i_gust_last, "era5_last_gust_kt"]),
        "peak_era5_last_gust_utc": df.loc[i_gust_last, "time_utc"].isoformat(),
        "min_mslp_hpa": float(df.loc[i_mslp, "era5_last_mslp_hpa"]),
        "min_mslp_utc": df.loc[i_mslp, "time_utc"].isoformat(),
        "peak_h10_range_m": (
            float(df["era5_h10_m"].max()),
            float(df["cawcr_h10_m"].max()),
        ),
        "peak_hmax20_range_m": (
            float(df["era5_hmax20_m"].max()),
            float(df["cawcr_hmax20_m"].max()),
        ),
        "at_fire_03z": {
            "era5_hs_m": float(at_fire["era5_hs_m"]),
            "cawcr_hs_m": float(at_fire["cawcr_hs_m"]),
            "era5_gust_kt": float(at_fire["era5_gust_kt"]),
        },
        "at_implosion_14z": {
            "era5_hs_m": float(at_implosion["era5_hs_m"]),
            "cawcr_hs_m": float(at_implosion["cawcr_hs_m"]),
            "era5_wind_kt": float(at_implosion["era5_wind_kt"]),
        },
    }
