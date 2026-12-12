"""Bathymetry registration audit, canyon morphology, 3D sonar-shadow & SOFAR blockage.

Works directly on public NOAA NCEI Float32 raw multibeam mosaics (R/V Atlantis
AT39-02A/B/C Kongsberg EM122), GMRT v4.5.1 grids + topo-mask, NCEI trackline
geometries, and GMRT basin-scale WGS84 geodesic bathymetry profiles.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Geod, Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import median_filter

from .constants import TR1700_BEAM_M, TR1700_LENGTH_M, WRECK_LAT, WRECK_LON

GEOD = Geod(ellps="WGS84")
AEQD_FWD = Transformer.from_crs(
    "EPSG:4326",
    f"+proj=aeqd +lat_0={WRECK_LAT} +lon_0={WRECK_LON} +datum=WGS84 +units=m",
    always_xy=True,
)


def load_gmrt_grid(nc_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a GMRT NetCDF grid into (lons_asc, lats_asc, z[nlat, nlon])."""
    with nc.Dataset(nc_path) as ds:
        xr = np.array(ds.variables["x_range"][:], dtype=float)
        yr = np.array(ds.variables["y_range"][:], dtype=float)
        dim = np.array(ds.variables["dimension"][:], dtype=int)
        nx, ny = int(dim[0]), int(dim[1])
        z_raw = np.array(ds.variables["z"][:], dtype=float).reshape((ny, nx))
    # GMRT row 0 is North (yr[1]), flip vertically so lats are ascending
    z = np.flipud(z_raw)
    lons = np.linspace(xr[0], xr[1], nx)
    lats = np.linspace(yr[0], yr[1], ny)
    return lons, lats, z


def load_ncei_geotiff(
    tif_path: Path,
    west: float = -60.05,
    east: float = -59.50,
    south: float = -46.20,
    north: float = -45.75,
    blunder_thresh_m: float = 35.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load Float32 NOAA NCEI multibeam GeoTIFF, masking NoData and isolated outer-beam blunders."""
    arr = np.array(Image.open(tif_path), dtype=np.float32).astype(float)
    arr[arr < -20000.0] = np.nan
    arr[arr > 100.0] = np.nan
    # Flip vertically so row 0 is South (ascending latitude)
    z = np.flipud(arr)
    ny, nx = z.shape
    dx = (east - west) / nx
    dy = (north - south) / ny
    lons = west + (np.arange(nx) + 0.5) * dx
    lats = south + (np.arange(ny) + 0.5) * dy

    # Clean isolated single-pixel outer-beam sonar blunders (>35 m from 3x3 local median)
    valid = np.isfinite(z)
    filled = np.where(valid, z, np.nanmedian(z))
    med = median_filter(filled, size=3)
    blunders = valid & (np.abs(z - med) > blunder_thresh_m)
    n_blunders = int(np.sum(blunders))
    z_clean = np.where(blunders, np.nan, z)
    return lons, lats, z_clean, n_blunders


def fit_plane(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Fit z = a*x + b*y + c by ordinary least squares."""
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    n_valid = int(np.sum(mask))
    if n_valid < 3:
        raise ValueError(f"fit_plane requires at least 3 finite points, got {n_valid}")
    A = np.column_stack([x[mask], y[mask], np.ones(n_valid)])
    coef, _, _, _ = np.linalg.lstsq(A, z[mask], rcond=None)
    return coef


def multibeam_footprint_m(
    depth_m: float,
    off_nadir_deg: float,
    beam_along_deg: float = 1.0,
    beam_across_deg: float = 1.0,
) -> tuple[float, float, float]:
    """Compute (along_track_m, across_track_m, area_m2) footprint of a hull-mounted MBES beam."""
    if not (math.isfinite(depth_m) and depth_m > 0.0):
        raise ValueError("depth_m must be finite and positive")
    if not (math.isfinite(off_nadir_deg) and 0.0 <= off_nadir_deg < 89.0):
        raise ValueError("off_nadir_deg must be finite and in [0, 89)")
    if not (math.isfinite(beam_along_deg) and math.isfinite(beam_across_deg) and beam_along_deg > 0.0 and beam_across_deg > 0.0):
        raise ValueError("beam widths must be finite and positive")
    th = math.radians(off_nadir_deg)
    ba = math.radians(beam_along_deg)
    bc = math.radians(beam_across_deg)
    slant = depth_m / math.cos(th)
    along = 2.0 * slant * math.tan(ba / 2.0)
    across = 2.0 * slant * math.tan(bc / 2.0) / math.cos(th)
    return along, across, along * across


def compute_atlantis_passes(geom_json_path: Path, wreck_depth_m: float = 907.0) -> pd.DataFrame:
    """Compute closest approach, grazing angle, and EM122 beam footprint for R/V Atlantis legs."""
    feats = json.loads(geom_json_path.read_text()).get("features", [])
    by_survey: dict[str, list] = {}
    for feat in feats:
        attrs = feat.get("attributes", {})
        sid = attrs.get("SURVEY_ID") or attrs.get("survey_id") or "UNKNOWN"
        paths = feat.get("geometry", {}).get("paths", [])
        by_survey.setdefault(sid, []).extend(paths)

    rows = []
    for sid in sorted(by_survey):
        min_d = float("inf")
        best_hdg = np.nan
        seg_lt1 = 0
        seg_lt2 = 0
        for path in by_survey[sid]:
            if len(path) < 2:
                continue
            pts_xy = [AEQD_FWD.transform(lon, lat) for lon, lat in path]
            seg_min = float("inf")
            for (x0, y0), (x1, y1) in zip(pts_xy[:-1], pts_xy[1:]):
                dx, dy = x1 - x0, y1 - y0
                seg_l2 = dx * dx + dy * dy
                t = 0.0 if seg_l2 == 0.0 else float(np.clip(-(x0 * dx + y0 * dy) / seg_l2, 0.0, 1.0))
                cx, cy = x0 + t * dx, y0 + t * dy
                d = math.hypot(cx, cy)
                if d < seg_min:
                    seg_min = d
                if d < min_d:
                    min_d = d
                    best_hdg = math.degrees(math.atan2(dx, dy)) % 180.0
            if seg_min < 1000.0:
                seg_lt1 += 1
            if seg_min < 2000.0:
                seg_lt2 += 1

        off_nadir = math.degrees(math.atan2(min_d, wreck_depth_m))
        grazing = 90.0 - off_nadir
        along, across, area = multibeam_footprint_m(wreck_depth_m, off_nadir)
        # Intact-equivalent hull volume inside single beam cell (upper bound; imploded hull smaller)
        hull_vol_in_beam = min(along, TR1700_LENGTH_M) * min(across, TR1700_BEAM_M) * 5.5
        avg_bump = hull_vol_in_beam / area
        rows.append(
            {
                "survey_id": sid,
                "closest_approach_m": min_d,
                "track_heading_deg": best_hdg,
                "off_nadir_deg": off_nadir,
                "grazing_deg": grazing,
                "footprint_along_m": along,
                "footprint_across_m": across,
                "footprint_area_m2": area,
                "beam_averaged_hull_bump_m": avg_bump,
                "segments_within_1km": seg_lt1,
                "segments_within_2km": seg_lt2,
            }
        )
    return pd.DataFrame(rows)


def raycast_shadow_fraction(
    z_grid: np.ndarray,
    dx_m: float,
    grazing_deg: float,
    sensor_mode: str,
    across_unit: tuple[float, float],
    rim_elevation_m: float = -845.0,
    altitude_m: float = 50.0,
    floor_threshold_m: float = -895.0,
    target_mask: np.ndarray | None = None,
) -> float:
    """Exact 2D-projected 3D straight-ray shadow fraction across canyon floor cells.

    Marches each ray in fixed metric steps (<= 0.5 * dx_m) along the exact straight
    line of sight from target cell (x_t, y_t, z_t) toward the sensor without
    angle-distorting range clamps. Averages blockage over both ±across_unit looks.
    When `target_mask` is supplied, only masked floor cells are evaluated as targets
    while rays march across the full surrounding DEM (preventing crop-edge bias).
    """
    if not (math.isfinite(dx_m) and dx_m > 0.0):
        raise ValueError("dx_m must be finite and positive")
    if not (math.isfinite(grazing_deg) and 0.0 < grazing_deg < 90.0):
        raise ValueError("grazing_deg must be finite and strictly in (0, 90)")
    if not (math.isfinite(altitude_m) and altitude_m > 0.0):
        raise ValueError("altitude_m must be finite and positive")
    u_norm = math.hypot(across_unit[0], across_unit[1])
    if not (math.isfinite(u_norm) and u_norm > 0.0):
        raise ValueError("across_unit must have finite non-zero norm")
    ux, uy = across_unit[0] / u_norm, across_unit[1] / u_norm

    ny, nx = z_grid.shape
    tan_g = math.tan(math.radians(grazing_deg))
    floor_mask = np.isfinite(z_grid) & (z_grid <= floor_threshold_m)
    if target_mask is not None:
        floor_mask &= target_mask
    floor_ys, floor_xs = np.where(floor_mask)
    if len(floor_xs) == 0:
        return 0.0

    interp = RegularGridInterpolator(
        (np.arange(ny, dtype=float), np.arange(nx, dtype=float)),
        z_grid,
        bounds_error=False,
        fill_value=np.nan,
    )

    # Fixed metric march step (half DEM pixel) capped at grid diagonal so rays never distort angle
    step_m = 0.5 * dx_m
    max_grid_m = math.hypot(nx * dx_m, ny * dx_m)

    shadow_counts = 0
    total_rays = 0
    for sign in (-1.0, 1.0):
        z_t = z_grid[floor_ys, floor_xs]
        if sensor_mode == "surface":
            # Exact grazing slope tan(g) all the way up to z = 0 (or grid boundary)
            horiz_range = np.maximum(-z_t, 1.0) / tan_g
            ray_slope = np.full_like(z_t, tan_g)
        elif sensor_mode == "plateau_towed":
            z_s = np.full_like(z_t, rim_elevation_m + altitude_m)
            horiz_range = np.maximum(z_s - z_t, 15.0) / tan_g
            ray_slope = np.maximum(z_s - z_t, 15.0) / horiz_range
        elif sensor_mode == "terrain_auv":
            # AUV flies `altitude_m` above local seabed at sensor position (x_s, y_s)
            horiz_range = np.full_like(z_t, min(altitude_m / tan_g, max_grid_m))
            sx = floor_xs + sign * ux * (horiz_range / dx_m)
            sy = floor_ys + sign * uy * (horiz_range / dx_m)
            z_bed_s = interp(np.column_stack([sy, sx]))
            z_s = np.where(np.isfinite(z_bed_s), z_bed_s + altitude_m, z_t + altitude_m)
            ray_slope = (z_s - z_t) / horiz_range
        else:
            raise ValueError(f"Unknown sensor_mode: {sensor_mode}")

        max_d = min(float(np.max(horiz_range)), max_grid_m)
        dists = np.arange(step_m, max_d, step_m)
        blocked = np.zeros(len(floor_xs), dtype=bool)
        for d in dists:
            active = (~blocked) & (d < horiz_range - 0.5 * step_m)
            if not np.any(active):
                break
            idx = np.where(active)[0]
            dist_cells = d / dx_m
            rx = floor_xs[idx] + sign * ux * dist_cells
            ry = floor_ys[idx] + sign * uy * dist_cells
            z_ray = z_t[idx] + d * ray_slope[idx]
            z_bed = interp(np.column_stack([ry, rx]))
            blocked[idx] = np.isfinite(z_bed) & (z_bed > z_ray + 0.5)

        shadow_counts += int(np.sum(blocked))
        total_rays += len(floor_xs)

    return 100.0 * shadow_counts / max(1, total_rays)


def analyze_canyon_and_sonar(cache_dir: Path) -> dict:
    """Run full NCEI EM122 vs GMRT registration audit, canyon morphology, and sonar shadows."""
    n_lons, n_lats, n_z, n_blunders = load_ncei_geotiff(cache_dir / "ncei_mb_raw_canyon.tif")
    g_lons, g_lats, g_z = load_gmrt_grid(cache_dir / "gmrt_canyon_topo.nc")
    _, _, g_mask = load_gmrt_grid(cache_dir / "gmrt_canyon_mask.nc")

    # Resample both onto a unified 50 m Azimuthal Equidistant metric grid (±6 km around wreck)
    half_km = 6000.0
    step_m = 50.0
    coords_m = np.arange(-half_km, half_km + step_m, step_m)
    X, Y = np.meshgrid(coords_m, coords_m)
    # Inverse transform metric grid -> lon/lat
    aeqd_inv = Transformer.from_crs(
        f"+proj=aeqd +lat_0={WRECK_LAT} +lon_0={WRECK_LON} +datum=WGS84 +units=m",
        "EPSG:4326",
        always_xy=True,
    )
    GLON, GLAT = aeqd_inv.transform(X, Y)
    pts_ll = np.column_stack([GLAT.ravel(), GLON.ravel()])

    n_interp = RegularGridInterpolator((n_lats, n_lons), n_z, bounds_error=False, fill_value=np.nan)
    g_interp = RegularGridInterpolator((g_lats, g_lons), g_z, bounds_error=False, fill_value=np.nan)
    m_interp = RegularGridInterpolator(
        (g_lats, g_lons),
        np.where(np.isfinite(g_mask), 1.0, 0.0),
        method="nearest",
        bounds_error=False,
        fill_value=0.0,
    )

    Z_ncei = n_interp(pts_ll).reshape(X.shape)
    Z_gmrt = g_interp(pts_ll).reshape(X.shape)
    M_gmrt = m_interp(pts_ll).reshape(X.shape) > 0.5

    wreck_z_ncei = float(n_interp([[WRECK_LAT, WRECK_LON]])[0])
    wreck_z_gmrt = float(g_interp([[WRECK_LAT, WRECK_LON]])[0])

    # Registration check over full native NCEI canyon grid where GMRT AT39-02A mask is valid
    n_lon2d, n_lat2d = np.meshgrid(n_lons, n_lats)
    n_pts_full = np.column_stack([n_lat2d.ravel(), n_lon2d.ravel()])
    g_on_n = g_interp(n_pts_full).reshape(n_z.shape)
    m_on_n = m_interp(n_pts_full).reshape(n_z.shape) > 0.5
    overlap_full = m_on_n & np.isfinite(n_z) & np.isfinite(g_on_n)
    diff_ov = n_z[overlap_full] - g_on_n[overlap_full]
    ov_rmse = float(np.sqrt(np.mean(diff_ov**2)))
    ov_med = float(np.median(diff_ov))
    ov_count = int(np.sum(overlap_full))

    R = np.hypot(X, Y)

    # Nearest real GMRT multibeam cell to wreck
    g_valid_dist = np.where(M_gmrt, R, np.inf)
    nearest_gmrt_mb_m = float(np.min(g_valid_dist))

    # 2D shift audit inside r <= 4 km where GMRT uses GEBCO 15" fallback
    inner = (R <= 4000.0) & np.isfinite(Z_ncei) & np.isfinite(Z_gmrt)
    zero_lag_rmse_4km = float(np.sqrt(np.mean((Z_ncei[inner] - Z_gmrt[inner]) ** 2)))
    best_rmse = zero_lag_rmse_4km
    best_shift_xy = (0.0, 0.0)
    for dy_px in range(-12, 13):
        for dx_px in range(-12, 13):
            shifted = np.roll(np.roll(Z_gmrt, dy_px, axis=0), dx_px, axis=1)
            m = inner & np.isfinite(shifted)
            rmse = float(np.sqrt(np.mean((Z_ncei[m] - shifted[m]) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                # Rolling Z_gmrt by (+dy_px, +dx_px) aligns it onto Z_ncei, meaning
                # GMRT features were shifted by (-dx_px*step_m E, -dy_px*step_m N)
                best_shift_xy = (-dx_px * step_m, -dy_px * step_m)

    # Fit upper-30% interfluve rim plane within r <= 5 km (analogous to Vetamore seabed.py)
    in_5km = (R <= 5000.0) & np.isfinite(Z_ncei)
    z_p70 = float(np.percentile(Z_ncei[in_5km], 70.0))
    rim_mask = in_5km & (Z_ncei >= z_p70)
    rim_coef = fit_plane(X[rim_mask], Y[rim_mask], Z_ncei[rim_mask])
    Z_rim_plane = rim_coef[0] * X + rim_coef[1] * Y + rim_coef[2]
    Z_detrend = Z_ncei - Z_rim_plane
    rim_at_wreck = float(rim_coef[2])
    wreck_incision = rim_at_wreck - wreck_z_ncei

    # Local 2D slopes (degrees)
    dz_dy, dz_dx = np.gradient(Z_ncei, step_m, step_m)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    in_3km = (R <= 3000.0) & np.isfinite(Z_ncei)
    relief_3km = float(np.nanmax(Z_ncei[in_3km]) - np.nanmin(Z_ncei[in_3km]))
    slope_p95_3km = float(np.nanpercentile(slope_deg[in_3km], 95.0))
    slope_max_3km = float(np.nanmax(slope_deg[in_3km]))

    # Across-canyon profile (azimuth 321.5°, SE->NW) through wreck
    az_across_rad = math.radians(321.5)
    ux, uy = math.sin(az_across_rad), math.cos(az_across_rad)
    s_prof = np.linspace(-4500.0, 4500.0, 361)
    px, py = s_prof * ux, s_prof * uy
    zi = RegularGridInterpolator((coords_m, coords_m), Z_ncei, bounds_error=False, fill_value=np.nan)
    gi = RegularGridInterpolator((coords_m, coords_m), Z_gmrt, bounds_error=False, fill_value=np.nan)
    prof_ncei = zi(np.column_stack([py, px]))
    prof_gmrt = gi(np.column_stack([py, px]))
    prof_rim = rim_coef[0] * px + rim_coef[1] * py + rim_coef[2]

    # Exact local trough & rim-to-floor relief
    near_trough = np.abs(s_prof) <= 1000.0
    trough_z = float(np.nanmin(prof_ncei[near_trough]))
    se_rim_z = float(np.nanmax(prof_ncei[(s_prof >= -2000.0) & (s_prof <= -500.0)]))
    nw_rim_z = float(np.nanmax(prof_ncei[(s_prof >= 500.0) & (s_prof <= 2000.0)]))
    local_relief_m = 0.5 * (se_rim_z + nw_rim_z) - trough_z

    # 3D ray-casting shadow curves across grazing angles: evaluate inner ±3 km floor
    # cells against the FULL ±6 km DEM so outward-marching AUV/towed rays never clip at edges.
    inner_box_mask = (np.abs(X) <= 3000.0) & (np.abs(Y) <= 3000.0)
    grazing_angles = [3, 5, 7, 10, 12, 15, 20, 30, 45, 60]
    shadow_rows = []
    for g in grazing_angles:
        sh_towed = raycast_shadow_fraction(
            Z_ncei, step_m, g, "plateau_towed", (ux, uy), rim_elevation_m=-845.0, altitude_m=50.0, target_mask=inner_box_mask
        )
        sh_auv = raycast_shadow_fraction(
            Z_ncei, step_m, g, "terrain_auv", (ux, uy), altitude_m=60.0, target_mask=inner_box_mask
        )
        sh_surf = raycast_shadow_fraction(
            Z_ncei, step_m, g, "surface", (ux, uy), target_mask=inner_box_mask
        )
        sh_gmrt_towed = raycast_shadow_fraction(
            Z_gmrt, step_m, g, "plateau_towed", (ux, uy), rim_elevation_m=-845.0, altitude_m=50.0, target_mask=inner_box_mask
        )
        shadow_rows.append(
            {
                "grazing_deg": g,
                "plateau_towed_50m_shadow_pct": sh_towed,
                "terrain_auv_60m_shadow_pct": sh_auv,
                "surface_mbes_shadow_pct": sh_surf,
                "gmrt_gebco_towed_50m_shadow_pct": sh_gmrt_towed,
            }
        )

    atlantis_df = compute_atlantis_passes(
        cache_dir / "ncei_multibeam_wreck_geom.json",
        wreck_depth_m=abs(wreck_z_ncei),
    )

    return {
        "coords_m": coords_m,
        "Z_ncei": Z_ncei,
        "Z_gmrt": Z_gmrt,
        "M_gmrt": M_gmrt,
        "Z_detrend": Z_detrend,
        "slope_deg": slope_deg,
        "n_blunders_masked": n_blunders,
        "wreck_z_ncei_m": wreck_z_ncei,
        "wreck_z_gmrt_m": wreck_z_gmrt,
        "nearest_gmrt_multibeam_m": nearest_gmrt_mb_m,
        "at39_02a_overlap_rmse_m": ov_rmse,
        "at39_02a_overlap_median_diff_m": ov_med,
        "at39_02a_overlap_cells": ov_count,
        "gebco_4km_zero_lag_rmse_m": zero_lag_rmse_4km,
        "gebco_4km_shifted_rmse_m": best_rmse,
        "gebco_shift_east_m": best_shift_xy[0],
        "gebco_shift_north_m": best_shift_xy[1],
        "gebco_total_shift_m": math.hypot(*best_shift_xy),
        "rim_plane_at_wreck_m": rim_at_wreck,
        "wreck_incision_m": wreck_incision,
        "trough_z_m": trough_z,
        "se_rim_z_m": se_rim_z,
        "nw_rim_z_m": nw_rim_z,
        "local_relief_m": local_relief_m,
        "relief_3km_m": relief_3km,
        "slope_p95_3km_deg": slope_p95_3km,
        "slope_max_3km_deg": slope_max_3km,
        "profile_s_m": s_prof,
        "profile_ncei_m": prof_ncei,
        "profile_gmrt_m": prof_gmrt,
        "profile_rim_m": prof_rim,
        "shadow_curves": pd.DataFrame(shadow_rows),
        "atlantis_passes": atlantis_df,
    }


def analyze_basin_profiles(cache_dir: Path) -> pd.DataFrame:
    """Summarize bathymetric SOFAR blockage across 9 basin-scale GMRT geodesic paths (incl. II.SHEL)."""
    raw = json.loads((cache_dir / "gmrt_basin_geodesic_profiles.json").read_text())
    shel_path = cache_dir / "gmrt_profile_ii_shel.json"
    if shel_path.is_file():
        shel = json.loads(shel_path.read_text())
        raw["II_SHEL"] = shel

    rows = []
    for code, entry in raw.items():
        pts = entry.get("points") or entry.get("profile") or []
        if not pts:
            continue
        # Handle both [lat, lon, depth, dist_m] and dict list formats
        if isinstance(pts[0], dict):
            dists_km = np.array([p["dist_km"] for p in pts], dtype=float)
            depths = np.array([p["depth_m"] for p in pts], dtype=float)
        else:
            dists_km = np.array([p[3] / 1000.0 for p in pts], dtype=float)
            depths = np.array([p[2] for p in pts], dtype=float)

        total_km = float(entry.get("dist_km", entry.get("geodesic_km", dists_km[-1])))
        az_val = entry.get("az_deg", entry.get("azimuth_deg", np.nan))
        tail_margin = 85.0 if total_km > 2500.0 else 35.0
        open_mask = (dists_km >= 15.0) & (dists_km <= total_km - tail_margin) & np.isfinite(depths)
        if not np.any(open_mask):
            open_mask = np.isfinite(depths)
        od = depths[open_mask]
        okm = dists_km[open_mask]
        i_max = int(np.argmax(od))
        pct_lt200 = float(100.0 * np.mean(od > -200.0))
        pct_lt1000 = float(100.0 * np.mean(od > -1000.0))
        if pct_lt200 > 1.0:
            status = "BLOCKED_<200m"
        elif pct_lt1000 > 5.0:
            status = "PARTIALLY_OBSTRUCTED"
        else:
            status = "CLEAR_SOFAR"

        raw_name = entry.get("name", entry.get("station", code))
        clean_name = raw_name["name"] if isinstance(raw_name, dict) else str(raw_name)
        rows.append(
            {
                "station": code.replace("_", "."),
                "name": clean_name,
                "dist_km": total_km,
                "az_deg": float(az_val),
                "open_shallowest_m": float(od[i_max]),
                "shallowest_at_km": float(okm[i_max]),
                "median_depth_m": float(np.median(od)),
                "pct_shallower_200m": pct_lt200,
                "pct_shallower_1000m": pct_lt1000,
                "sofar_status": status,
            }
        )
    return pd.DataFrame(rows).sort_values("dist_km").reset_index(drop=True)
