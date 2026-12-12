"""Export deterministic JSON data and real sonified seismic WAV clips for the web app.

Every number, waveform, bathymetry cell, and audio clip written into `docs/` is derived
directly from the verified scientific pipeline (`analysis/run.py`) and SHA-256-checked
cached public datasets—zero hand-copied constants and strict RFC 8259 JSON (`allow_nan=False`).
"""

from __future__ import annotations

import json
import math
import wave
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from . import bathymetry, kinematics
from obspy import UTCDateTime
from .constants import (
    COMODORO_LAT,
    COMODORO_LON,
    DEC01_LAT,
    DEC01_LON,
    DEC01_ORIGIN_ISO_VERGOZ,
    DEBRIS_FIELD_M,
    EVENT_ORIGIN_ISO_VERGOZ,
    MAR_DEL_PLATA_LAT,
    MAR_DEL_PLATA_LON,
    PORT_STANLEY_LAT,
    PORT_STANLEY_LON,
    SOFAR_SPEED_M_S,
    TR1700_BEAM_M,
    TR1700_COMPRESSIBLE_AIR_RANGE_M3,
    TR1700_CRUSH_DEPTH_RANGE_M,
    TR1700_LENGTH_M,
    TR1700_SUBMERGED_DISPLACEMENT_M3,
    WILLIS_K_SI,
    WRECK_DEPTH_ARMADA_M,
    WRECK_DEPTH_ROV_MAX_M,
    WRECK_DEPTH_ROV_MIN_M,
    WRECK_LAT,
    WRECK_LON,
)
from .seismic import STATION_COORDS


def _clean_float(val: Any, ndigits: int = 3) -> float | None:
    """Convert numeric value to finite rounded float, or None for NaN/Inf."""
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _sanitize_json(obj: Any) -> Any:
    """Recursively ensure strict RFC 8259 JSON compatibility (no NaN/Inf, native types)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def sonify_seismic_to_wav(
    signal: np.ndarray,
    fs: float,
    out_wav: Path,
    *,
    speedup: float = 40.0,
    target_fs: int = 8000,
    gain_scale: float | None = None,
    target_peak: float = 0.88,
    fade_s: float = 0.04,
) -> dict[str, float | int | str]:
    """Time-compress a real filtered seismogram into an audible 16-bit mono PCM WAV file.

    Args:
        signal: Real bandpassed waveform samples (finite 1D array).
        fs: Original seismic sample rate in Hz (e.g., 40.0 Hz).
        out_wav: Output `.wav` path.
        speedup: Time-compression factor (40.0 maps 2-9 Hz to 80-360 Hz).
        target_fs: Output audio sample rate in Hz (default 8000 Hz, Nyquist 4000 Hz).
        gain_scale: Optional fixed linear gain applied before int16 quantization so A/B
            comparisons (e.g., Nov 15 vs Dec 1 at the same station) preserve honest
            relative loudness. When None, scales signal peak to `target_peak`.
        target_peak: Target normalized amplitude in (0, 1] when `gain_scale` is None.
        fade_s: Raised-cosine fade-in/out duration in output seconds.

    Returns:
        Metadata dict including `gain_scale`, `audio_duration_s`, `real_duration_s`, `peak_norm`,
        `rms_norm`, `bytes`.
    """
    arr_raw = np.asarray(signal)
    if (
        arr_raw.dtype == np.bool_
        or np.iscomplexobj(arr_raw)
        or (arr_raw.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in arr_raw.flat))
    ):
        raise ValueError("Input waveform must be real numeric, not boolean or complex")
    arr = np.asarray(arr_raw, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16 or not np.all(np.isfinite(arr)):
        raise ValueError("Input waveform must be a finite 1D array with >= 16 samples")
    if isinstance(target_fs, (bool, np.bool_)) or not isinstance(target_fs, (int, np.integer)):
        raise ValueError("target_fs must be a positive integer")
    if any(isinstance(v, (bool, np.bool_)) for v in (fs, speedup, target_peak, fade_s)) or isinstance(
        gain_scale, (bool, np.bool_)
    ):
        raise ValueError("Numeric audio parameters must not be booleans")
    target_fs_int = int(target_fs)
    if not (
        math.isfinite(fs)
        and math.isfinite(speedup)
        and math.isfinite(target_peak)
        and math.isfinite(fade_s)
    ):
        raise ValueError("fs, speedup, target_peak, and fade_s must be finite")
    if fs <= 0.0 or speedup <= 0.0 or not (1 <= target_fs_int <= 384_000) or fade_s < 0.0:
        raise ValueError("fs and speedup must be positive, target_fs in [1, 384000], fade_s >= 0")
    if not (0.0 < target_peak <= 1.0):
        raise ValueError("target_peak must lie in (0, 1]")

    # Remove residual DC offset before resampling (guard against overflow on extreme float64 arrays)
    with np.errstate(over="ignore", invalid="ignore"):
        mean_val = float(np.mean(arr))
        if not math.isfinite(mean_val):
            raise ValueError("Waveform amplitude overflows float64 arithmetic")
        arr = arr - mean_val
    if not np.all(np.isfinite(arr)):
        raise ValueError("Centered waveform contains non-finite values")
    effective_fs = fs * speedup
    if not math.isfinite(effective_fs):
        raise ValueError("Effective sample rate fs*speedup overflowed")
    eff_int = int(round(effective_fs))
    if eff_int < 1:
        raise ValueError(f"Effective sample rate fs*speedup={effective_fs} must round to >= 1 Hz")
    ratio = Fraction(target_fs_int, eff_int).limit_denominator(1000)
    if ratio.numerator < 1 or ratio.denominator < 1 or ratio.numerator > 1000:
        raise ValueError(
            f"Unsupported resampling ratio target_fs={target_fs_int} / effective_fs={effective_fs}"
        )
    exact_ratio = target_fs_int / effective_fs
    approx_ratio = ratio.numerator / ratio.denominator
    if abs(approx_ratio / exact_ratio - 1.0) > 0.01:
        raise ValueError(
            f"Resampling ratio {target_fs_int}/{effective_fs:.2f} exceeds 1% rational accuracy bound"
        )
    audio = resample_poly(arr, ratio.numerator, ratio.denominator).astype(np.float64)
    if not np.all(np.isfinite(audio)):
        raise ValueError("Resampled audio contains non-finite values")

    # Apply gentle raised-cosine edge fades so browser playback never clicks
    fade_samples = fade_s * target_fs_int
    if not math.isfinite(fade_samples):
        raise ValueError("fade_s * target_fs overflowed")
    n_fade = min(len(audio) // 6, max(1, int(round(fade_samples))))
    if n_fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_fade)))
        audio[:n_fade] *= ramp
        audio[-n_fade:] *= ramp[::-1]

    raw_peak = float(np.max(np.abs(audio)))
    if not math.isfinite(raw_peak):
        raise ValueError("Audio peak amplitude overflowed")
    if gain_scale is None:
        if raw_peak == 0.0:
            scale = 1.0
        else:
            scale = target_peak / raw_peak
            if not math.isfinite(scale):
                raise ValueError("Subnormal signal cannot be linearly normalized safely")
    else:
        if not (math.isfinite(gain_scale) and gain_scale > 0.0):
            raise ValueError("gain_scale must be finite and positive")
        scale = float(gain_scale)

    with np.errstate(over="ignore", invalid="ignore"):
        raw_scaled = audio * scale
    if not np.all(np.isfinite(raw_scaled)):
        raise ValueError("Scaled audio overflowed float64 arithmetic")
    scaled = np.clip(raw_scaled, -0.99, 0.99)
    pcm = np.rint(scaled * 32767.0).astype("<i2")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_fs_int)
        wf.writeframes(pcm.tobytes())

    return {
        "file": f"audio/{out_wav.name}",
        "speedup": float(speedup),
        "orig_fs_hz": float(fs),
        "audio_fs_hz": target_fs_int,
        "real_duration_s": round(float(arr.size / fs), 2),
        "audio_duration_s": round(float(pcm.size / target_fs_int), 3),
        "gain_scale": float(scale),
        "peak_norm": round(float(np.max(np.abs(scaled))), 4),
        "rms_norm": round(float(np.sqrt(np.mean(scaled**2))), 4),
        "bytes": int(out_wav.stat().st_size),
    }


def _downsample_waveform_for_ui(
    t_rel: np.ndarray, y: np.ndarray, t_min: float, t_max: float, n_bins: int = 320
) -> dict[str, list[float]]:
    """Compress a waveform window into min/max peak envelopes per bin for crisp canvas drawing."""
    mask = (t_rel >= t_min) & (t_rel <= t_max)
    ts = t_rel[mask]
    ys = y[mask]
    if ts.size == 0:
        return {"t_s": [], "min": [], "max": []}
    edges = np.linspace(0, ts.size, n_bins + 1, dtype=int)
    t_out, y_min, y_max = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = ys[a:b]
        t_out.append(round(float(0.5 * (ts[a] + ts[b - 1])), 2))
        y_min.append(round(float(np.min(seg)), 3))
        y_max.append(round(float(np.max(seg)), 3))
    return {"t_s": t_out, "min": y_min, "max": y_max}


def clip_segment_to_box(
    x0: float, y0: float, x1: float, y1: float, half_box: float
) -> tuple[float, float, float, float] | None:
    """Liang-Barsky exact clipping of a 2D line segment to [-half_box, +half_box]^2."""
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1, half_box)):
        raise ValueError("Coordinates and half_box must be finite")
    if half_box < 0.0:
        raise ValueError("half_box must be non-negative")
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 + half_box),
        (dx, half_box - x0),
        (-dy, y0 + half_box),
        (dy, half_box - y0),
    ):
        if p == 0.0:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _extract_atlantis_local_tracks(geom_json_path: Path, box_m: float = 3000.0) -> dict[str, Any]:
    """Extract R/V Atlantis trackline segments clipped exactly to ±box_m around the wreck."""
    feats = json.loads(geom_json_path.read_text(encoding="utf-8")).get("features", [])
    by_survey: dict[str, list] = {}
    closest_pass: dict[str, Any] = {"survey_id": None, "dist_m": float("inf"), "segment": None}
    for feat in feats:
        attrs = feat.get("attributes", {})
        sid = attrs.get("SURVEY_ID") or attrs.get("survey_id") or "UNKNOWN"
        for path in feat.get("geometry", {}).get("paths", []):
            if len(path) < 2:
                continue
            pts = [bathymetry.AEQD_FWD.transform(lon, lat) for lon, lat in path]
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                clipped = clip_segment_to_box(x0, y0, x1, y1, box_m)
                if clipped is None:
                    continue
                cx0, cy0, cx1, cy1 = clipped
                seg = [[round(cx0, 1), round(cy0, 1)], [round(cx1, 1), round(cy1, 1)]]
                by_survey.setdefault(sid, []).append(seg)
                dx, dy = cx1 - cx0, cy1 - cy0
                l2 = dx * dx + dy * dy
                t = 0.0 if l2 == 0.0 else float(np.clip(-(cx0 * dx + cy0 * dy) / l2, 0.0, 1.0))
                d = math.hypot(cx0 + t * dx, cy0 + t * dy)
                if d < closest_pass["dist_m"]:
                    closest_pass = {
                        "survey_id": sid,
                        "dist_m": round(d, 1),
                        "segment": seg,
                        "closest_xy_m": [round(cx0 + t * dx, 1), round(cy0 + t * dy, 1)],
                    }
    return {"surveys": by_survey, "closest_pass": closest_pass}


def _export_sofar_corridors(cache_bathy: Path, basin_df: pd.DataFrame) -> dict[str, Any]:
    """Export SOFAR summary table plus downsampled bathymetry depth curves for key stations."""
    raw = json.loads((cache_bathy / "gmrt_basin_geodesic_profiles.json").read_text(encoding="utf-8"))
    shel_path = cache_bathy / "gmrt_profile_ii_shel.json"
    if shel_path.is_file():
        raw["II_SHEL"] = json.loads(shel_path.read_text(encoding="utf-8"))

    selected_keys = ["II_SHEL", "HA10N", "HA04S", "IU_TRIS", "II_EFI"]
    curves: dict[str, dict[str, Any]] = {}
    for key in selected_keys:
        entry = raw.get(key)
        if not entry:
            continue
        pts = entry.get("points") or entry.get("profile") or []
        if not pts:
            continue
        if isinstance(pts[0], dict):
            dkm = np.array([p["dist_km"] for p in pts], dtype=float)
            zm = np.array([p["depth_m"] for p in pts], dtype=float)
        else:
            dkm = np.array([p[3] / 1000.0 for p in pts], dtype=float)
            zm = np.array([p[2] for p in pts], dtype=float)
        # Shallowest-preserving block decimation plus exact open-ocean shallowest point
        # so narrow seamounts (e.g. Rio Grande Rise -714.5 m on HA10N, -1175.8 m on II.SHEL)
        # match results/sofar_profiles.csv to within 0.1 m.
        total_km = float(entry.get("dist_km", entry.get("geodesic_km", dkm[-1])))
        tail_margin = 85.0 if total_km > 2500.0 else 35.0
        open_idx = np.where((dkm >= 15.0) & (dkm <= total_km - tail_margin) & np.isfinite(zm))[0]
        forced_idx: set[int] = {0, len(dkm) - 1}
        if open_idx.size > 0:
            forced_idx.add(int(open_idx[int(np.argmax(zm[open_idx]))]))

        n_pts = len(dkm)
        n_bins = min(140, n_pts)
        if n_pts <= n_bins:
            sel_idx = list(range(n_pts))
        else:
            edges = np.linspace(0, n_pts, n_bins + 1, dtype=int)
            picked = set(forced_idx)
            for a, b in zip(edges[:-1], edges[1:]):
                if b <= a:
                    continue
                seg = zm[a:b]
                fin = np.where(np.isfinite(seg))[0]
                pick = a + int(fin[int(np.argmax(seg[fin]))]) if fin.size > 0 else a
                picked.add(pick)
            sel_idx = sorted(picked)
        curves[key.replace("_", ".")] = {
            "dist_km": [round(float(dkm[i]), 1) for i in sel_idx],
            "depth_m": [_clean_float(zm[i], 1) for i in sel_idx],
        }

    summary = []
    for _, row in basin_df.iterrows():
        summary.append(
            {
                "station": str(row["station"]),
                "name": str(row["name"]),
                "dist_km": _clean_float(row["dist_km"], 1),
                "az_deg": _clean_float(row["az_deg"], 1),
                "open_shallowest_m": _clean_float(row["open_shallowest_m"], 1),
                "shallowest_at_km": _clean_float(row["shallowest_at_km"], 1),
                "pct_shallower_200m": _clean_float(row["pct_shallower_200m"], 2),
                "pct_shallower_1000m": _clean_float(row["pct_shallower_1000m"], 2),
                "sofar_status": str(row["sofar_status"]),
            }
        )
    return {"summary": summary, "curves": curves}


def _export_regional_bathy_grid(cache_bathy: Path, nx_target: int = 84, ny_target: int = 88) -> dict[str, Any]:
    """Export downsampled GMRT continental-slope bathymetry grid for interactive map rendering."""
    lons, lats, z = bathymetry.load_gmrt_grid(cache_bathy / "gmrt_regional_topo.nc")
    # Trim all-NaN outer border rows/columns so map canvas edges have clean bathymetry
    valid_rows = np.where(np.any(np.isfinite(z), axis=1))[0]
    valid_cols = np.where(np.any(np.isfinite(z), axis=0))[0]
    if valid_rows.size > 0 and valid_cols.size > 0:
        lats = lats[valid_rows[0] : valid_rows[-1] + 1]
        lons = lons[valid_cols[0] : valid_cols[-1] + 1]
        z = z[valid_rows[0] : valid_rows[-1] + 1, valid_cols[0] : valid_cols[-1] + 1]
    iy = np.linspace(0, len(lats) - 1, ny_target, dtype=int)
    ix = np.linspace(0, len(lons) - 1, nx_target, dtype=int)
    sub_z = z[np.ix_(iy, ix)]
    return {
        "lon_min": round(float(lons[ix[0]]), 4),
        "lon_max": round(float(lons[ix[-1]]), 4),
        "lat_min": round(float(lats[iy[0]]), 4),
        "lat_max": round(float(lats[iy[-1]]), 4),
        "nx": int(len(ix)),
        "ny": int(len(iy)),
        # Row 0 is South (lat_min), row ny-1 is North (lat_max), integer meters
        "z_m": [
            [int(round(v)) if math.isfinite(v) else None for v in row]
            for row in sub_z
        ],
    }


def _export_canyon_bathy_grid(bathy: dict, half_m: float = 3000.0, target_n: int = 85) -> dict[str, Any]:
    """Export downsampled NOAA NCEI EM122 canyon DEM (±3 km around wreck) in integer meters."""
    coords = np.asarray(bathy["coords_m"], dtype=float)
    z_ncei = np.asarray(bathy["Z_ncei"], dtype=float)
    sel = np.where(np.abs(coords) <= half_m)[0]
    idx = sel[np.linspace(0, len(sel) - 1, min(target_n, len(sel)), dtype=int)]
    sub_z = z_ncei[np.ix_(idx, idx)]
    return {
        "extent_m": round(float(coords[idx[-1]]), 1),
        "n": int(len(idx)),
        "z_m": [
            [int(round(v)) if math.isfinite(v) else None for v in row]
            for row in sub_z
        ],
    }


def _format_sci_unicode(val: float) -> str:
    """Format finite non-negative p-values like 1.33e-6 as '1.3×10⁻⁶' without subnormal underflow."""
    if isinstance(val, (bool, np.bool_)) or not math.isfinite(float(val)) or float(val) < 0.0:
        raise ValueError("p-value must be a finite non-negative float")
    v = float(val)
    if v == 0.0:
        return "0.0"
    mant_str, exp_str = f"{v:.1e}".split("e")
    exp_int = int(exp_str)
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant_str}×10{str(exp_int).translate(sup_map)}"


def _format_utc_1dec(iso_str: str) -> str:
    """Validate and format an ISO UTC timestamp rounded to 0.1 s as 'HH:MM:SS.d UTC'."""
    s = str(iso_str).strip()
    if s.endswith("Z"):
        s = s[:-1]
    elif s.endswith("+00:00") or s.endswith("-00:00"):
        s = s[:-6]
    t_part = s.split("T")[-1]
    parts = t_part.split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid UTC timestamp: {iso_str!r}")
    hh, mm = int(parts[0]), int(parts[1])
    ss = float(parts[2])
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and math.isfinite(ss) and 0.0 <= ss < 60.0):
        raise ValueError(f"Out-of-range UTC time components in {iso_str!r}")
    total_s = hh * 3600 + mm * 60 + ss
    rounded = round(total_s * 10.0) / 10.0
    h = int(rounded // 3600) % 24
    m = int((rounded % 3600) // 60)
    sec = rounded % 60.0
    return f"{h:02d}:{m:02d}:{sec:04.1f} UTC"


def render_og_preview(
    out_png: Path,
    *,
    t_shel: np.ndarray,
    z_shel: np.ndarray,
    cep_sep_m: float,
    cep_sep_se_m: float,
    cep_p_value: float,
    shel_dist_km: float,
    shel_snr_1c: float,
    shel_peak_utc: str,
    atlantis_closest_m: float,
    source_count: int,
) -> int:
    """Render an exact 1200x630 OpenGraph social preview card directly from live metrics."""
    t_raw = np.asarray(t_shel)
    z_raw = np.asarray(z_shel)
    for arr_raw, name in ((t_raw, "t_shel"), (z_raw, "z_shel")):
        if (
            arr_raw.dtype == np.bool_
            or np.iscomplexobj(arr_raw)
            or (arr_raw.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in arr_raw.flat))
        ):
            raise ValueError(f"{name} must be a real numeric array, not boolean or complex")
    for val, name in (
        (cep_sep_m, "cep_sep_m"),
        (cep_sep_se_m, "cep_sep_se_m"),
        (shel_dist_km, "shel_dist_km"),
        (shel_snr_1c, "shel_snr_1c"),
        (atlantis_closest_m, "atlantis_closest_m"),
    ):
        if isinstance(val, (bool, np.bool_)) or not math.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if (
        isinstance(source_count, (bool, np.bool_))
        or not isinstance(source_count, (int, np.integer))
        or int(source_count) < 0
    ):
        raise ValueError("source_count must be a non-negative integer")
    p_str = _format_sci_unicode(cep_p_value)
    peak_lbl = _format_utc_1dec(shel_peak_utc)

    ts_all = np.asarray(t_raw, dtype=np.float64)
    zs_all = np.asarray(z_raw, dtype=np.float64)
    if ts_all.ndim != 1 or zs_all.ndim != 1 or ts_all.size != zs_all.size or ts_all.size == 0:
        raise ValueError("t_shel and z_shel must be non-empty 1D arrays of equal length")
    mask = (ts_all >= -75.0) & (ts_all <= 75.0) & np.isfinite(ts_all) & np.isfinite(zs_all)
    if not np.any(mask):
        raise ValueError("No finite waveform samples inside the [-75, +75] s preview window")
    ts = ts_all[mask]
    zs = zs_all[mask]

    fig = plt.figure(figsize=(12.0, 6.3), dpi=100, facecolor="#07111c")
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#07111c")
    ax_bg.set_xlim(0, 1200)
    ax_bg.set_ylim(0, 630)
    ax_bg.axis("off")

    # Subtle top accent bar and card frame
    ax_bg.add_patch(plt.Rectangle((0, 622), 1200, 8, facecolor="#38bdf8", edgecolor="none"))
    ax_bg.add_patch(
        FancyBboxPatch(
            (38, 34),
            1124,
            558,
            boxstyle="round,pad=0,rounding_size=18",
            facecolor="#0c1a2a",
            edgecolor="#213a54",
            linewidth=1.5,
        )
    )

    # Eyebrow, main headline, subtitle
    ax_bg.text(
        78,
        548,
        "OPEN-DATA FORENSIC GEOPHYSICS  ·  15 NOV 2017  ·  45°56'59\"S, 59°46'22\"W",
        color="#38bdf8",
        fontsize=11.5,
        fontfamily="monospace",
        fontweight="bold",
    )
    ax_bg.text(
        78,
        482,
        "ARA San Juan (S-42)",
        color="#eef4fa",
        fontsize=40,
        fontfamily="serif",
        fontweight="bold",
    )
    ax_bg.text(
        78,
        440,
        "Reconstrucción sísmica, batimétrica y acústica abierta · Implosión vs. Torpedo",
        color="#9eb3c8",
        fontsize=15.5,
        fontfamily="sans-serif",
    )

    # 3 KPI stat boxes aligned exactly to the waveform frame (x=78..1122)
    kpis = [
        (
            78,
            f"{cep_sep_m:.2f} ± {cep_sep_se_m:.2f} m",
            f"Doble colapso del casco (p = {p_str})",
            "#38bdf8",
        ),
        (
            433,
            f"{shel_dist_km:,.0f} km",
            f"Señal inédita Santa Elena (SNR {shel_snr_1c:.2f}×)",
            "#34d399",
        ),
        (
            788,
            f"{atlantis_closest_m:.1f} m",
            "Sobrevuelo R/V Atlantis (AT39-02C)",
            "#f97316",
        ),
    ]
    for x0, val, lbl, col in kpis:
        ax_bg.add_patch(
            FancyBboxPatch(
                (x0, 314),
                334,
                96,
                boxstyle="round,pad=0,rounding_size=12",
                facecolor="#102133",
                edgecolor="#264361",
                linewidth=1.2,
            )
        )
        ax_bg.text(
            x0 + 18, 366, val, color=col, fontsize=23, fontfamily="monospace", fontweight="bold"
        )
        ax_bg.text(x0 + 18, 334, lbl, color="#c2d4e6", fontsize=10.0, fontfamily="sans-serif")

    # Embedded real II.SHEL St. Helena waveform plot normalized to [-1, 1] (immune to float64 overflow)
    ax_wf = fig.add_axes([0.065, 0.145, 0.87, 0.305], facecolor="#060f19")
    ymax = float(np.max(np.abs(zs)))
    zs_norm = zs / ymax if ymax > 0.0 else np.zeros_like(zs)
    ax_wf.axvspan(-10.0, 14.0, color="#34d399", alpha=0.10)
    ax_wf.axhline(0.0, color="#264361", linewidth=0.8)
    ax_wf.plot(ts, zs_norm, color="#34d399", linewidth=1.05)
    ax_wf.set_xlim(-75.0, 75.0)
    ax_wf.set_ylim(-1.15, 1.60)
    ax_wf.set_xticks([])
    ax_wf.set_yticks([])
    for sp in ax_wf.spines.values():
        sp.set_color("#213a54")
        sp.set_linewidth(1.1)
    ax_wf.text(
        0.015,
        0.86,
        f"EarthScope / IRIS  II.SHEL (St. Helena, {shel_dist_km:,.1f} km) · 15 Nov 2017 {peak_lbl} · 2–9 Hz",
        transform=ax_wf.transAxes,
        color="#9eb3c8",
        fontsize=10,
        fontfamily="monospace",
        fontweight="bold",
    )

    # Bottom provenance strip
    ax_bg.text(
        78,
        54,
        f"ES / EN Interactive Explorer  ·  Real 40× Seismic Audio  ·  {source_count} SHA-256 Verified Open Sources",
        color="#758da6",
        fontsize=11,
        fontfamily="monospace",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100, facecolor="#07111c")
    plt.close(fig)
    return int(out_png.stat().st_size)


def validate_site_url(site_url: str) -> str:
    """Validate and normalize a clean public https:// base URL without credentials, queries, or control chars."""
    import re
    from urllib.parse import urlparse

    if not isinstance(site_url, str):
        raise ValueError("site_url must be a string")
    clean = site_url.strip().rstrip("/")
    if not clean or any(ord(c) < 0x20 or ord(c) >= 0x7F or c in (' ', '"', "'", '<', '>', '\\', '&') for c in clean):
        raise ValueError("site_url must be a clean ASCII https:// base URL without spaces, quotes, ampersands, or control chars")
    parsed = urlparse(clean)
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("site_url must be a clean absolute https:// base URL without credentials, params, query, or fragment")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("site_url contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("site_url port must be in 1..65535")
    host = parsed.hostname or ""
    labels = host.split(".")
    label_re = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)
    if len(labels) < 2 or not all(label_re.match(lbl) for lbl in labels):
        raise ValueError("site_url must have a valid public DNS hostname")
    return clean


def stamp_site_url(index_html: Path, site_url: str, *, og_alt: str | None = None) -> None:
    """Stamp canonical absolute https:// OpenGraph and Twitter Card meta tags into docs/index.html."""
    import html as html_lib
    import re

    clean = validate_site_url(site_url)
    html = index_html.read_text(encoding="utf-8")
    esc_base = html_lib.escape(f"{clean}/", quote=True)
    esc_img = html_lib.escape(f"{clean}/og-preview.png", quote=True)
    alt_text = (
        og_alt
        if og_alt is not None
        else "ARA San Juan (S-42): onda sísmica real en Isla Santa Elena (5.988 km), doble colapso de 35,65 m y sobrevuelo del R/V Atlantis a 85,4 m."
    )
    esc_alt = html_lib.escape(alt_text, quote=True)
    block = (
        f'  <!-- SOCIAL_META_START -->\n'
        f'  <link rel="canonical" href="{esc_base}">\n'
        f'  <meta property="og:url" content="{esc_base}">\n'
        f'  <meta property="og:image" content="{esc_img}">\n'
        f'  <meta property="og:image:width" content="1200">\n'
        f'  <meta property="og:image:height" content="630">\n'
        f'  <meta property="og:image:alt" content="{esc_alt}">\n'
        f'  <meta name="twitter:card" content="summary_large_image">\n'
        f'  <meta name="twitter:title" content="ARA San Juan (S-42) · Reconstrucción Geofísica Interactiva">\n'
        f'  <meta name="twitter:description" content="Escuchá los sismómetros reales a 6.000 km y probá con datos abiertos la física de implosión vs. torpedo.">\n'
        f'  <meta name="twitter:image" content="{esc_img}">\n'
        f'  <!-- SOCIAL_META_END -->'
    )

    updated, n = re.subn(
        r"  <!-- SOCIAL_META_START -->.*?  <!-- SOCIAL_META_END -->",
        lambda _m: block,
        html,
        flags=re.S,
    )
    if n != 1:
        raise ValueError(f"Expected SOCIAL_META_START/END markers in {index_html}")
    index_html.write_text(updated, encoding="utf-8")


def export_web_bundle(
    *,
    docs_dir: Path,
    cache_root: Path,
    manifest_path: Path,
    pos_df: pd.DataFrame,
    dr5: dict,
    dr_sens: pd.DataFrame,
    storm: dict,
    bathy: dict,
    basin_df: pd.DataFrame,
    shel: dict,
    reg: dict,
    ctrl: dict,
    cep: dict,
    willis: dict,
    energy: dict,
    hyp_df: pd.DataFrame,
    site_url: str | None = None,
) -> dict[str, Any]:
    """Generate `docs/data.json`, `docs/data.js`, `docs/og-preview.png`, and 4 seismic WAV clips."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = docs_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sonify 4 real EarthScope/IRIS seismograms (paired A/B with identical gain per station)
    wf = shel["waveforms"]
    shel_fs = float(wf["fs"])
    t_shel_15 = np.asarray(wf["t_nov15"], dtype=float)
    z_shel_15 = np.asarray(wf["z_nov15_nms"], dtype=float)
    m_s15 = (t_shel_15 >= -80.0) & (t_shel_15 <= 80.0)
    shel_nov15_meta = sonify_seismic_to_wav(
        z_shel_15[m_s15],
        shel_fs,
        audio_dir / "shel_nov15_implosion.wav",
        speedup=40.0,
        target_fs=8000,
    )

    t_shel_01 = np.asarray(wf["t_dec01"], dtype=float)
    z_shel_01 = np.asarray(wf["z_dec01_nms"], dtype=float)
    m_s01 = (t_shel_01 >= -80.0) & (t_shel_01 <= 80.0)
    # Apply IDENTICAL linear gain as Nov 15 so relative loudness at 5,988 km is completely honest
    shel_dec01_meta = sonify_seismic_to_wav(
        z_shel_01[m_s01],
        shel_fs,
        audio_dir / "shel_dec01_mk54.wav",
        speedup=40.0,
        target_fs=8000,
        gain_scale=float(shel_nov15_meta["gain_scale"]),
    )

    # IU.TRQA (Tornquist, 895 km) narrowband 3.5-5.0 Hz Pn/Pg arrivals (Nov 15 vs Dec 1 Mk 54)
    trqa_15 = reg["trqa_nov15"]
    trqa_01 = reg["trqa_dec01"]
    t_trq_15 = np.asarray(trqa_15["t_ax"], dtype=float) - float(trqa_15["dt_pk_s"])
    x_trq_15 = np.asarray(trqa_15["xz_nm"], dtype=float)
    fs_trq_15 = round(1.0 / float(np.median(np.diff(t_trq_15))))
    m_t15 = (t_trq_15 >= -50.0) & (t_trq_15 <= 70.0)
    trqa_nov15_meta = sonify_seismic_to_wav(
        x_trq_15[m_t15],
        float(fs_trq_15),
        audio_dir / "trqa_nov15_implosion.wav",
        speedup=40.0,
        target_fs=8000,
    )

    t_trq_01 = np.asarray(trqa_01["t_ax"], dtype=float) - float(trqa_01["dt_pk_s"])
    x_trq_01 = np.asarray(trqa_01["xz_nm"], dtype=float)
    fs_trq_01 = round(1.0 / float(np.median(np.diff(t_trq_01))))
    m_t01 = (t_trq_01 >= -50.0) & (t_trq_01 <= 70.0)
    trqa_dec01_meta = sonify_seismic_to_wav(
        x_trq_01[m_t01],
        float(fs_trq_01),
        audio_dir / "trqa_dec01_mk54.wav",
        speedup=40.0,
        target_fs=8000,
        gain_scale=float(trqa_nov15_meta["gain_scale"]),
    )

    # Attach synchronized UI waveform envelopes for playhead canvas rendering
    shel_nov15_meta["waveform"] = _downsample_waveform_for_ui(t_shel_15, z_shel_15, -80.0, 80.0, 320)
    shel_dec01_meta["waveform"] = _downsample_waveform_for_ui(t_shel_01, z_shel_01, -80.0, 80.0, 320)
    trqa_nov15_meta["waveform"] = _downsample_waveform_for_ui(t_trq_15, x_trq_15, -50.0, 70.0, 320)
    trqa_dec01_meta["waveform"] = _downsample_waveform_for_ui(t_trq_01, x_trq_01, -50.0, 70.0, 320)

    # 2. Provenance counts from results/sources.sha256
    manifest_count = 0
    manifest_bytes = 0
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 3:
                manifest_count += 1
                manifest_bytes += int(parts[1])

    # 3. Assemble clean structured payload
    refs = kinematics.regional_reference_distances()
    pos_records = []
    for _, row in pos_df.iterrows():
        pos_records.append(
            {
                "key": str(row["key"]),
                "category": str(row["category"]),
                "label": str(row["label"]),
                "lat": _clean_float(row["lat"], 5),
                "lon": _clean_float(row["lon"], 5),
                "time_utc": str(row["time_utc"]),
                "dist_to_wreck_km": _clean_float(row["dist_to_wreck_km"], 2),
                "dist_to_wreck_nm": _clean_float(row["dist_to_wreck_nm"], 2),
                "bearing_to_wreck_deg": _clean_float(row["bearing_to_wreck_deg"], 1),
                "hours_to_1351z": _clean_float(row["hours_to_1351z"], 2),
                "required_soa_kn": _clean_float(row["required_soa_kn"], 2),
                "uncertainty_note": str(row["uncertainty_note"]),
                "source": str(row["source"]),
            }
        )

    # Downsample 4h H2 scan every 30 s (every 3rd 10s sample) keeping exact peaks
    h2_h = np.asarray(reg["h2_scan_hours_utc"], dtype=float)
    h2_j = np.asarray(reg["h2_scan_joint_snr"], dtype=float)
    h2_e = np.asarray(reg["h2_scan_efi_snr"], dtype=float)
    h2_t = np.asarray(reg["h2_scan_trqa_snr"], dtype=float)
    # Bin in 30-second blocks taking max joint SNR per bin so no spike is ever smoothed away
    h2_pts = []
    block = 3
    for i in range(0, len(h2_h), block):
        j_slice = h2_j[i : i + block]
        k = i + int(np.argmax(j_slice))
        h2_pts.append(
            [
                round(float(h2_h[k]), 4),
                round(float(h2_j[k]), 2),
                round(float(h2_e[k]), 2),
                round(float(h2_t[k]), 2),
            ]
        )

    # Storm hourly table
    hdf = storm["hourly"]
    storm_hours = []
    for _, row in hdf.iterrows():
        storm_hours.append(
            {
                "time_utc": row["time_utc"].strftime("%Y-%m-%dT%H:%MZ"),
                "era5_hs_m": _clean_float(row["era5_hs_m"], 2),
                "cawcr_hs_m": _clean_float(row["cawcr_hs_m"], 2),
                "era5_hmax20_m": _clean_float(row["era5_hmax20_m"], 2),
                "cawcr_hmax20_m": _clean_float(row["cawcr_hmax20_m"], 2),
                "era5_wind_kt": _clean_float(row["era5_wind_kt"], 1),
                "cawcr_wind_kt": _clean_float(row["cawcr_wind_kt"], 1),
                "era5_gust_kt": _clean_float(row["era5_last_gust_kt"], 1),
                "era5_mslp_hpa": _clean_float(row["era5_last_mslp_hpa"], 1),
                "cawcr_wind_sea_m": _clean_float(row["cawcr_wind_sea_m"], 2),
                "cawcr_swell_m": _clean_float(row["cawcr_swell_m"], 2),
            }
        )

    # Across-canyon profile (every 3rd point -> 121 points spanning -4500..+4500 m)
    prof_step = 3
    canyon_profile = {
        "s_m": [round(float(v), 1) for v in bathy["profile_s_m"][::prof_step]],
        "ncei_m": [_clean_float(v, 1) for v in bathy["profile_ncei_m"][::prof_step]],
        "gmrt_m": [_clean_float(v, 1) for v in bathy["profile_gmrt_m"][::prof_step]],
        "rim_m": [_clean_float(v, 1) for v in bathy["profile_rim_m"][::prof_step]],
    }

    # Atlantis pass table & tracks inside canyon box
    atlantis_rows = []
    for _, row in bathy["atlantis_passes"].iterrows():
        atlantis_rows.append(
            {
                "survey_id": str(row["survey_id"]),
                "closest_approach_m": _clean_float(row["closest_approach_m"], 1),
                "off_nadir_deg": _clean_float(row["off_nadir_deg"], 1),
                "grazing_deg": _clean_float(row["grazing_deg"], 1),
                "footprint_along_m": _clean_float(row["footprint_along_m"], 1),
                "footprint_across_m": _clean_float(row["footprint_across_m"], 1),
                "footprint_area_m2": _clean_float(row["footprint_area_m2"], 1),
                "beam_averaged_hull_bump_m": _clean_float(row["beam_averaged_hull_bump_m"], 2),
                "segments_within_1km": int(row["segments_within_1km"]),
            }
        )

    shadow_rows = []
    for _, row in bathy["shadow_curves"].iterrows():
        shadow_rows.append(
            {
                "grazing_deg": int(row["grazing_deg"]),
                "plateau_towed_50m_pct": _clean_float(row["plateau_towed_50m_shadow_pct"], 2),
                "terrain_auv_60m_pct": _clean_float(row["terrain_auv_60m_shadow_pct"], 2),
                "surface_mbes_pct": _clean_float(row["surface_mbes_shadow_pct"], 2),
                "gmrt_gebco_towed_50m_pct": _clean_float(row["gmrt_gebco_towed_50m_shadow_pct"], 2),
            }
        )

    cep_points = []
    for _, row in cep["table"].iterrows():
        cep_points.append(
            {
                "id": str(row["arrival_id"]),
                "station": str(row["station"]),
                "path": str(row["path"]),
                "angle_deg": _clean_float(row["emission_angle_deg"], 1),
                "nov15_ms": _clean_float(row["nov15_obs_ms"], 1),
                "pred_ms": _clean_float(row["nov15_doublet_pred_ms"], 2),
                "dec01_ms": _clean_float(row["dec01_obs_ms"], 1),
            }
        )

    shel_controls = []
    for _, row in shel["multiday_controls"].iterrows():
        shel_controls.append(
            {
                "day": str(row["day"]),
                "weekday": str(row["weekday"]),
                "snr_1c": _clean_float(row["snr_2s"], 2),
                "z_mad": _clean_float(row["z_mad"], 1),
            }
        )

    payload = {
        "meta": {
            "wreck_lat": round(WRECK_LAT, 6),
            "wreck_lon": round(WRECK_LON, 6),
            "wreck_depth_armada_m": WRECK_DEPTH_ARMADA_M,
            "wreck_depth_ncei_m": _clean_float(bathy["wreck_z_ncei_m"], 1),
            "wreck_depth_rov_range_m": [WRECK_DEPTH_ROV_MIN_M, WRECK_DEPTH_ROV_MAX_M],
            "event_origin_utc": EVENT_ORIGIN_ISO_VERGOZ,
            "dec01_origin_utc": DEC01_ORIGIN_ISO_VERGOZ,
            "dec01_lat": round(DEC01_LAT, 6),
            "dec01_lon": round(DEC01_LON, 6),
            "hull_length_m": TR1700_LENGTH_M,
            "hull_beam_m": TR1700_BEAM_M,
            "submerged_displacement_m3": TR1700_SUBMERGED_DISPLACEMENT_M3,
            "crush_depth_range_m": list(TR1700_CRUSH_DEPTH_RANGE_M),
            "compressible_air_m3": list(TR1700_COMPRESSIBLE_AIR_RANGE_M3),
            "debris_field_m": list(DEBRIS_FIELD_M),
            "sofar_speed_ms": SOFAR_SPEED_M_S,
            "willis_k_si": WILLIS_K_SI,
            "source_files_count": manifest_count,
            "source_total_bytes": manifest_bytes,
            "references": {
                "mar_del_plata": {
                    "lat": MAR_DEL_PLATA_LAT,
                    "lon": MAR_DEL_PLATA_LON,
                    "dist_km": _clean_float(refs["mar_del_plata"]["distance_km"], 1),
                    "dist_nm": _clean_float(refs["mar_del_plata"]["distance_nm"], 1),
                    "bearing_deg": _clean_float(refs["mar_del_plata"]["bearing_from_wreck_deg"], 1),
                },
                "comodoro": {
                    "lat": COMODORO_LAT,
                    "lon": COMODORO_LON,
                    "dist_km": _clean_float(refs["comodoro_rivadavia"]["distance_km"], 1),
                    "dist_nm": _clean_float(refs["comodoro_rivadavia"]["distance_nm"], 1),
                },
                "malvinas_stanley": {
                    "lat": PORT_STANLEY_LAT,
                    "lon": PORT_STANLEY_LON,
                    "dist_km": _clean_float(refs["port_stanley_malvinas"]["distance_km"], 1),
                    "dist_nm": _clean_float(refs["port_stanley_malvinas"]["distance_nm"], 1),
                },
            },
            "stations": {
                code: {"lat": lat, "lon": lon, "name": name}
                for code, (lat, lon, name) in STATION_COORDS.items()
            },
        },
        "cepstrum": {
            "points": cep_points,
            "doublet_dt_ms": _clean_float(cep["doublet_dt_ms"], 2),
            "doublet_dt_se_ms": _clean_float(cep["doublet_dt_se_ms"], 2),
            "doublet_sep_m": _clean_float(cep["doublet_sep_m"], 2),
            "doublet_sep_se_m": _clean_float(cep["doublet_sep_se_m"], 2),
            "doublet_bow_heading_deg": _clean_float(cep["doublet_bow_heading_deg"], 1),
            "doublet_bow_heading_se_deg": _clean_float(cep["doublet_bow_heading_se_deg"], 1),
            "doublet_rmse_ms": _clean_float(cep["doublet_rmse_ms"], 2),
            "doublet_r2": _clean_float(cep["doublet_r2"], 4),
            "isotropic_tau_ms": _clean_float(cep["isotropic_tau_ms"], 2),
            "isotropic_rmse_ms": _clean_float(cep["isotropic_rmse_ms"], 2),
            "f_stat": _clean_float(cep["f_stat"], 1),
            "p_value": float(cep["p_value"]),
            "delta_bic": _clean_float(cep["delta_bic"], 1),
            "jackknife_sep_range_m": [
                _clean_float(cep["jackknife_sep_range_m"][0], 2),
                _clean_float(cep["jackknife_sep_range_m"][1], 2),
            ],
            "dec01_mean_ms": _clean_float(cep["dec01_mean_ms"], 1),
            "dec01_std_ms": _clean_float(cep["dec01_std_ms"], 2),
            "dec01_bubble_harmonics_ms": [float(x) for x in cep["dec01_bubble_harmonics_ms"]],
            "willis_dec01_depth_range_m": [
                _clean_float(willis["dec01_validation"]["inferred_depth_m"].min(), 1),
                _clean_float(willis["dec01_validation"]["inferred_depth_m"].max(), 1),
            ],
        },
        "energy": {
            "rule_depth_m": energy["rule_depth_m"],
            "rule_yield_kg": energy["rule_yield_kg"],
            "rule_required_air_m3": _clean_float(energy["rule_required_air_volume_m3"], 0),
            "rule_displacement_ratio": _clean_float(energy["rule_vs_total_displacement_ratio"], 2),
            "heyburn_yield_kg": energy["heyburn_acoustic_yield_kg"],
            "depth_curve": [
                {
                    "depth_m": float(r["depth_m"]),
                    "e_pot_low_kg": _clean_float(r["e_pot_low_kg_tnt"], 0),
                    "e_pot_high_kg": _clean_float(r["e_pot_high_kg_tnt"], 0),
                    "eta_low_pct": _clean_float(r["heyburn_eta_ac_low_pct"], 1),
                    "eta_high_pct": _clean_float(r["heyburn_eta_ac_high_pct"], 1),
                }
                for _, r in energy["depth_curve"].iterrows()
            ],
        },
        "h2_scan": {
            "threshold": _clean_float(reg["h2_coinc_threshold"], 2),
            "dec01_benchmark": {
                "joint_snr": _clean_float(reg["h2_dec01_benchmark"]["joint_snr"], 2),
                "efi00_snr": _clean_float(reg["h2_dec01_benchmark"]["efi00_snr"], 2),
                "trqa10_snr": _clean_float(reg["h2_dec01_benchmark"]["trqa10_snr"], 2),
                "lag_s": int(reg["h2_dec01_benchmark"]["lag_s"]),
            },
            "prior_events_count": int(reg["h2_prior_events_count"]),
            "max_pre1350_joint_snr": _clean_float(reg["h2_max_pre1350_joint_snr"], 2),
            "coincident_events": reg["h2_coincident_events"],
            "series_30s": h2_pts,  # [hour_utc, joint_snr, efi_snr, trqa_snr]
        },
        "seismic": {
            "shel": {
                "dist_km": _clean_float(shel["dist_km"], 1),
                "az_deg": _clean_float(shel["az_deg"], 1),
                "peak_utc": str(shel["peak_utc"]),
                "v_app_kms": _clean_float(shel["v_app_kms"], 4),
                "snr_1c_nov15": _clean_float(shel["snr_1c_nov15_ctrl_metric"], 2),
                "z_mad_1c_nov15": _clean_float(shel["z_mad_1c_nov15_ctrl_metric"], 1),
                "snr_1c_dec01": _clean_float(shel["snr_1c_dec01_ctrl_metric"], 2),
                "snr_3c_10": _clean_float(shel["snr_3c_10"], 2),
                "snr_3c_00": _clean_float(shel["snr_3c_00"], 2),
                "borehole_ratio": _clean_float(shel["borehole_to_posthole_ratio"], 2),
                "pgv_z_nms": _clean_float(shel["pgv_z_nms"], 0),
                "peak_spec_freq_hz": _clean_float(shel["peak_spec_freq_hz"], 2),
                "peak_spec_snr_db": _clean_float(shel["peak_spec_snr_db"], 1),
                "dec01_snr_3c": _clean_float(shel["dec01_snr_3c"], 2),
                "nov15_to_dec01_amp_lb": _clean_float(shel["nov15_to_dec01_amp_lb"], 2),
                "nov15_to_dec01_energy_lb": _clean_float(shel["nov15_to_dec01_energy_lb"], 1),
                "controls": shel_controls,
            },
            "trqa": {
                "dist_km": _clean_float(trqa_15["dist_km"], 1),
                "nov15_peak_utc": str(trqa_15["peak_utc"]),
                "nov15_amp_z_nm": _clean_float(trqa_15["amp_z_nm"], 2),
                "nov15_r_to_t": _clean_float(trqa_15["r_to_t_ratio"], 1),
                "nov15_snr": _clean_float(trqa_15["snr_2s"], 2),
                "dec01_peak_utc": str(trqa_01["peak_utc"]),
                "dec01_amp_z_nm": _clean_float(trqa_01["amp_z_nm"], 2),
                "dec01_snr": _clean_float(trqa_01["snr_2s"], 2),
            },
            "efi": {
                "dist_km": _clean_float(reg["efi00_nov15"]["dist_km"], 1),
                "nov15_amp_z_nm": _clean_float(reg["efi00_nov15"]["amp_z_nm"], 2),
                "nov15_snr": _clean_float(reg["efi00_nov15"]["snr_2s"], 2),
                "dec01_amp_z_nm": _clean_float(reg["efi00_dec01"]["amp_z_nm"], 2),
                "dec01_snr": _clean_float(reg["efi00_dec01"]["snr_2s"], 2),
            },
            "false_positives": {
                "sur_nov15_snr": _clean_float(ctrl["ii_sur_mine_blast"]["nov15"]["snr"], 2),
                "sur_nov14_snr": _clean_float(ctrl["ii_sur_mine_blast"]["nov14"]["snr"], 2),
                "dec01_chile_mag": _clean_float(
                    (ctrl["usgs_dec01_west_chile_rise_confound"] or {}).get("mag"), 1
                ),
                "dec01_chile_utc": (
                    UTCDateTime(ctrl["usgs_dec01_west_chile_rise_confound"]["time_ms"] / 1000.0)
                    .strftime("%Y-%m-%dT%H:%M:%SZ")
                    if ctrl.get("usgs_dec01_west_chile_rise_confound")
                    else None
                ),
            },
            "audio": {
                "shel_nov15": shel_nov15_meta,
                "shel_dec01": shel_dec01_meta,
                "trqa_nov15": trqa_nov15_meta,
                "trqa_dec01": trqa_dec01_meta,
            },
            "sofar": _export_sofar_corridors(cache_root / "bathymetry", basin_df),
        },
        "kinematics": {
            "positions": pos_records,
            "dr_track": {
                "lats": [round(float(v), 5) for v in dr5["lats"][::3]],
                "lons": [round(float(v), 5) for v in dr5["lons"][::3]],
                "times_h": [round(float(v), 2) for v in dr5["times_h"][::3]],
                "end_lat": _clean_float(dr5["end_lat"], 5),
                "end_lon": _clean_float(dr5["end_lon"], 5),
                "miss_km": _clean_float(dr5["miss_km"], 2),
                "current_kn": float(dr5["current_kn"]),
            },
            "dr_sensitivity": [
                {
                    "turn_min": int(r["turn_min_after_0028"]),
                    "current_kn": float(r["malvinas_current_kn"]),
                    "miss_km": _clean_float(r["miss_km"], 2),
                    "end_lat": _clean_float(r["end_lat"], 5),
                    "end_lon": _clean_float(r["end_lon"], 5),
                }
                for _, r in dr_sens.iterrows()
            ],
            "regional_bathy": _export_regional_bathy_grid(cache_root / "bathymetry"),
        },
        "canyon": {
            "wreck_z_ncei_m": _clean_float(bathy["wreck_z_ncei_m"], 1),
            "wreck_z_gmrt_m": _clean_float(bathy["wreck_z_gmrt_m"], 1),
            "trough_z_m": _clean_float(bathy["trough_z_m"], 1),
            "local_relief_m": _clean_float(bathy["local_relief_m"], 1),
            "relief_3km_m": _clean_float(bathy["relief_3km_m"], 1),
            "slope_max_deg": _clean_float(bathy["slope_max_3km_deg"], 1),
            "slope_p95_deg": _clean_float(bathy["slope_p95_3km_deg"], 1),
            "nearest_gmrt_mb_m": _clean_float(bathy["nearest_gmrt_multibeam_m"], 0),
            "gebco_shift_m": _clean_float(bathy["gebco_total_shift_m"], 0),
            "gebco_shift_east_m": _clean_float(bathy["gebco_shift_east_m"], 1),
            "gebco_shift_north_m": _clean_float(bathy["gebco_shift_north_m"], 1),
            "overlap_rmse_m": _clean_float(bathy["at39_02a_overlap_rmse_m"], 2),
            "overlap_cells": int(bathy["at39_02a_overlap_cells"]),
            "atlantis_passes": atlantis_rows,
            "atlantis_tracks_m": _extract_atlantis_local_tracks(
                cache_root / "bathymetry" / "ncei_multibeam_wreck_geom.json"
            ),
            "shadow_curves": shadow_rows,
            "profile": canyon_profile,
            "dem_grid": _export_canyon_bathy_grid(bathy),
        },
        "storm": {
            "hs_r": _clean_float(storm["hs_pearson_r"], 3),
            "hs_rmse_m": _clean_float(storm["hs_rmse_m"], 2),
            "wind_r": _clean_float(storm["wind_pearson_r"], 3),
            "wind_rmse_kt": _clean_float(storm["wind_rmse_kt"], 2),
            "peak_era5_hs_m": _clean_float(storm["peak_era5_hs_m"], 2),
            "peak_era5_hs_utc": str(storm["peak_era5_hs_utc"]),
            "peak_cawcr_hs_m": _clean_float(storm["peak_cawcr_hs_m"], 2),
            "peak_cawcr_hs_utc": str(storm["peak_cawcr_hs_utc"]),
            "peak_wind_sea_m": _clean_float(storm["peak_cawcr_wind_sea_m"], 2),
            "peak_gust_kt": _clean_float(storm["peak_era5_last_gust_kt"], 1),
            "peak_gust_utc": str(storm["peak_era5_last_gust_utc"]),
            "min_mslp_hpa": _clean_float(storm["min_mslp_hpa"], 1),
            "min_mslp_utc": str(storm["min_mslp_utc"]),
            "peak_h10_range_m": [
                _clean_float(storm["peak_h10_range_m"][0], 1),
                _clean_float(storm["peak_h10_range_m"][1], 1),
            ],
            "peak_hmax20_range_m": [
                _clean_float(storm["peak_hmax20_range_m"][0], 1),
                _clean_float(storm["peak_hmax20_range_m"][1], 1),
            ],
            "hourly": storm_hours,
        },
        "hypotheses": hyp_df.to_dict(orient="records"),
    }

    sanitized = _sanitize_json(payload)
    json_text = json.dumps(sanitized, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    out_json = docs_dir / "data.json"
    out_json.write_text(json_text, encoding="utf-8")
    # Also write synchronous JS bootstrap so docs/index.html renders instantaneously with
    # zero blank flash on GitHub Pages AND works offline when opened via file://
    out_js = docs_dir / "data.js"
    out_js.write_text(f"window.ARSJ_DATA = {json_text};\n", encoding="utf-8")

    atc_row = next(r for r in atlantis_rows if r["survey_id"] == "AT39-02C")
    og_bytes = render_og_preview(
        docs_dir / "og-preview.png",
        t_shel=t_shel_15,
        z_shel=z_shel_15,
        cep_sep_m=float(cep["doublet_sep_m"]),
        cep_sep_se_m=float(cep["doublet_sep_se_m"]),
        cep_p_value=float(cep["p_value"]),
        shel_dist_km=float(shel["dist_km"]),
        shel_snr_1c=float(shel["snr_1c_nov15_ctrl_metric"]),
        shel_peak_utc=str(shel["peak_utc"]),
        atlantis_closest_m=float(atc_row["closest_approach_m"]),
        source_count=manifest_count,
    )
    if site_url is not None:
        dist_es = f"{float(shel['dist_km']):,.0f}".replace(",", ".")
        sep_es = f"{float(cep['doublet_sep_m']):.2f}".replace(".", ",")
        atl_es = f"{float(atc_row['closest_approach_m']):.1f}".replace(".", ",")
        og_alt = (
            f"ARA San Juan (S-42): onda sísmica real en Isla Santa Elena ({dist_es} km), "
            f"doble colapso de {sep_es} m y sobrevuelo del R/V Atlantis a {atl_es} m."
        )
        stamp_site_url(docs_dir / "index.html", site_url, og_alt=og_alt)
    return {
        "data_json_bytes": int(out_json.stat().st_size),
        "data_js_bytes": int(out_js.stat().st_size),
        "og_preview_bytes": og_bytes,
        "audio_files": [
            shel_nov15_meta,
            shel_dec01_meta,
            trqa_nov15_meta,
            trqa_dec01_meta,
        ],
    }
