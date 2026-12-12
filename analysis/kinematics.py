"""WGS84 geodesic kinematics, position reconciliation, and acoustic error comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Geod

from .constants import (
    COMODORO_LAT,
    COMODORO_LON,
    MAR_DEL_PLATA_LAT,
    MAR_DEL_PLATA_LON,
    NAUTICAL_MILE_M,
    PORT_STANLEY_LAT,
    PORT_STANLEY_LON,
    POSITION_RECORDS,
    WRECK_LAT,
    WRECK_LON,
)

GEOD = Geod(ellps="WGS84")


def geodesic_to_wreck(lat: float, lon: float) -> tuple[float, float, float]:
    """Return (distance_km, forward_azimuth_deg, back_azimuth_deg) from (lat, lon) to wreck."""
    az_fwd, az_back, dist_m = GEOD.inv(lon, lat, WRECK_LON, WRECK_LAT)
    return dist_m / 1000.0, az_fwd % 360.0, az_back % 360.0


def build_positions_table() -> pd.DataFrame:
    """Reconcile all primary reported fixes and acoustic localizations against the wreck."""
    rows = []
    for rec in POSITION_RECORDS:
        dist_km, brg_to_wreck, brg_from_wreck = geodesic_to_wreck(rec.lat, rec.lon)
        dist_nm = (dist_km * 1000.0) / NAUTICAL_MILE_M
        req_soa_kn = (
            dist_nm / rec.hours_before_implosion
            if rec.hours_before_implosion and rec.hours_before_implosion > 0
            else np.nan
        )
        rows.append(
            {
                "key": rec.key,
                "category": rec.category,
                "label": rec.label,
                "lat": rec.lat,
                "lon": rec.lon,
                "time_utc": rec.time_utc,
                "dist_to_wreck_km": dist_km,
                "dist_to_wreck_nm": dist_nm,
                "bearing_to_wreck_deg": brg_to_wreck,
                "bearing_from_wreck_deg": brg_from_wreck,
                "hours_to_1351z": rec.hours_before_implosion,
                "required_soa_kn": req_soa_kn,
                "uncertainty_note": rec.uncertainty_note,
                "source": rec.source,
            }
        )
    return pd.DataFrame(rows)


def propagate_two_leg_dr(
    start_lat: float,
    start_lon: float,
    total_hours: float = 10.3847,
    leg1_course_deg: float = 80.0,
    leg1_speed_kn: float = 5.0,
    turn_after_hours: float = 0.75,
    leg2_course_deg: float = 15.0,
    leg2_speed_kn: float = 5.0,
    current_kn: float = 0.5,
    current_dir_deg: float = 18.0,
    n_steps: int = 120,
) -> dict:
    """Propagate the verbatim 2-leg course (080° -> 015° @ 5 kn) + slope current on WGS84."""
    if not (0.0 <= turn_after_hours <= total_hours):
        raise ValueError("turn_after_hours must lie within [0, total_hours]")
    if n_steps <= 0 or total_hours < 0.0:
        raise ValueError("n_steps must be positive and total_hours non-negative")

    dt_h = total_hours / n_steps
    lats = [start_lat]
    lons = [start_lon]
    times = [0.0]

    lat, lon = start_lat, start_lon
    for i in range(1, n_steps + 1):
        t_mid = (i - 0.5) * dt_h
        course = leg1_course_deg if t_mid < turn_after_hours else leg2_course_deg
        speed = leg1_speed_kn if t_mid < turn_after_hours else leg2_speed_kn

        # Combine propulsion vector and Malvinas slope current vector over short step dt_h
        vx = speed * np.sin(np.deg2rad(course)) + current_kn * np.sin(
            np.deg2rad(current_dir_deg)
        )
        vy = speed * np.cos(np.deg2rad(course)) + current_kn * np.cos(
            np.deg2rad(current_dir_deg)
        )
        sog_kn = float(np.hypot(vx, vy))
        cog_deg = float(np.rad2deg(np.arctan2(vx, vy)) % 360.0)
        lon, lat, _ = GEOD.fwd(lon, lat, cog_deg, sog_kn * dt_h * NAUTICAL_MILE_M)
        lats.append(float(lat))
        lons.append(float(lon))
        times.append(i * dt_h)

    miss_km, brg_err, _ = geodesic_to_wreck(lats[-1], lons[-1])
    return {
        "lats": np.array(lats),
        "lons": np.array(lons),
        "times_h": np.array(times),
        "end_lat": lats[-1],
        "end_lon": lons[-1],
        "miss_km": miss_km,
        "bearing_to_wreck_deg": brg_err,
        "turn_after_hours": turn_after_hours,
        "current_kn": current_kn,
    }


def dead_reckoning_sensitivity() -> pd.DataFrame:
    """Grid sweep over submerging turn time (00:58-01:28 ART) and Malvinas Current (0-0.8 kn)."""
    gps_lat = -(46.0 + 47.75 / 60.0)
    gps_lon = -(60.0 + 8.88 / 60.0)
    rows = []
    for turn_min in (30, 45, 60):
        for curr_kn in (0.0, 0.25, 0.5, 0.75):
            res = propagate_two_leg_dr(
                gps_lat,
                gps_lon,
                turn_after_hours=turn_min / 60.0,
                current_kn=curr_kn,
            )
            rows.append(
                {
                    "turn_min_after_0028": turn_min,
                    "malvinas_current_kn": curr_kn,
                    "end_lat": res["end_lat"],
                    "end_lon": res["end_lon"],
                    "miss_km": res["miss_km"],
                }
            )
    return pd.DataFrame(rows)


def regional_reference_distances() -> dict[str, dict[str, float]]:
    """Compute exact WGS84 distances from the wreck to Mar del Plata, Comodoro, and Malvinas."""
    refs = {
        "mar_del_plata": (MAR_DEL_PLATA_LAT, MAR_DEL_PLATA_LON),
        "comodoro_rivadavia": (COMODORO_LAT, COMODORO_LON),
        "port_stanley_malvinas": (PORT_STANLEY_LAT, PORT_STANLEY_LON),
    }
    out = {}
    for name, (lat, lon) in refs.items():
        az, baz, dist_m = GEOD.inv(WRECK_LON, WRECK_LAT, lon, lat)
        out[name] = {
            "distance_km": dist_m / 1000.0,
            "distance_nm": dist_m / NAUTICAL_MILE_M,
            "bearing_from_wreck_deg": az % 360.0,
            "bearing_to_wreck_deg": baz % 360.0,
        }
    return out
