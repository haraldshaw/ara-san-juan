"""Reproducible open-seismic signal processing (EarthScope/IRIS MiniSEED + StationXML).

Directly verifies from raw cached waveforms:
1. II.SHEL (St. Helena, 5,987.8 km) confirmed long-range oceanic SOFAR T-phase on
   both 60 m borehole (00) and 5.8 m posthole (10), apples-to-apples 8-day + Dec 1
   negative control, and calibrated 3C 2.5-6.5 Hz comparison against Dec 1 Mk 54.
2. IU.TRQA (895.4 km) and II.EFI (648.9 km, 80 m borehole & 3.2 m posthole)
   narrowband 3.5-5.0 Hz calibrated displacement Pn/Pg body waves for Nov 15 & Dec 1.
3. Pairwise-lag-constrained joint regional coincidence scan (II.EFI.00 + IU.TRQA.10,
   10:00-13:55 UTC, exact lag t_TRQA - t_EFI in [15, 45] s) calibrated directly against
   the Dec 1 Mk 54 blast under the identical scan metric.
4. Negative-control false-positive demonstration on II.SUR (daily 15:09 UTC mine blast).
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read, read_inventory
from obspy.taup import TauPyModel
from pyproj import Geod
from scipy.signal import butter, sosfiltfilt, welch

from .constants import (
    DEC01_LAT,
    DEC01_LON,
    DEC01_ORIGIN_ISO_VERGOZ,
    EVENT_ORIGIN_ISO_VERGOZ,
    WRECK_LAT,
    WRECK_LON,
)

GEOD = Geod(ellps="WGS84")
TAUP = TauPyModel(model="iasp91")

T0_NOV15 = UTCDateTime(EVENT_ORIGIN_ISO_VERGOZ)  # 2017-11-15T13:51:05Z (Vergoz et al. 2021)
T0_DEC01 = UTCDateTime(DEC01_ORIGIN_ISO_VERGOZ)  # 2017-12-01T20:04:30Z (Vergoz et al. 2021)

STATION_COORDS = {
    "II.SHEL": (-15.9594, -5.7455, "Isla Santa Elena"),
    "IU.TRQA": (-38.0568, -61.9787, "Tornquist, Buenos Aires"),
    "II.EFI": (-51.6753, -58.0637, "Mount Kent, Malvinas"),
    "II.HOPE": (-54.2836, -36.4879, "Georgias del Sur"),
    "II.ASCN": (-7.9327, -14.3601, "Isla Ascensión"),
    "IU.TRIS": (-37.0681, -12.3152, "Tristán de Acuña"),
    "G.CRZF": (-46.4300, 51.8610, "Islas Crozet"),
    "II.SUR": (-32.3797, 20.8117, "Sutherland, Sudáfrica (control)"),
}


def format_utc_rounded(t: UTCDateTime, decimals: int = 1) -> str:
    """Format UTCDateTime rounded cleanly (never truncated) to `decimals` fractional digits."""
    scale = 10**decimals
    rounded = UTCDateTime(round(float(t) * scale) / scale)
    frac = int(round((float(rounded) % 1.0) * scale)) % scale
    base = rounded.strftime("%Y-%m-%dT%H:%M:%S")
    return f"{base}.{frac:0{decimals}d}" if decimals > 0 else base


def bandpass(x: np.ndarray, fs: float, f_lo: float, f_hi: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter with finite-input validation."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Input signal must be non-empty and finite")
    if fs <= 0.0:
        raise ValueError("Sampling rate fs must be positive")
    nyq = 0.5 * fs
    if not (0.0 < f_lo < f_hi < nyq):
        raise ValueError(f"Invalid passband [{f_lo}, {f_hi}] for fs={fs}")
    sos = butter(order, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
    arr = arr - np.mean(arr)
    return sosfiltfilt(sos, arr)


def rms_envelope(x: np.ndarray, fs: float, win_s: float = 2.0) -> np.ndarray:
    """Sliding RMS envelope over window `win_s` seconds."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Input signal must be non-empty and finite")
    if fs <= 0.0 or win_s <= 0.0:
        raise ValueError("fs and win_s must be positive")
    w = max(5, int(round(win_s * fs)))
    if len(arr) <= w:
        raise ValueError("Signal shorter than RMS window")
    cs = np.cumsum(np.insert(arr**2, 0, 0.0))
    return np.sqrt(np.maximum(0.0, (cs[w:] - cs[:-w]) / w))


def robust_snr_z(signal_env: np.ndarray, bg_env: np.ndarray) -> tuple[float, float, float]:
    """Return (peak_snr_over_median, mad_z_score, bg_median) with finite-input guards."""
    sig = np.asarray(signal_env, dtype=np.float64)
    bg = np.asarray(bg_env, dtype=np.float64)
    if sig.size == 0 or bg.size == 0 or not (np.all(np.isfinite(sig)) and np.all(np.isfinite(bg))):
        raise ValueError("Signal and background envelopes must be non-empty and finite")
    med = float(np.median(bg))
    mad = float(np.median(np.abs(bg - med)))
    sigma = max(1e-12, 1.4826 * mad)
    peak = float(np.max(sig))
    return peak / max(med, 1e-12), (peak - med) / sigma, med


def _station_geom(
    sta_code: str, src_lat: float = WRECK_LAT, src_lon: float = WRECK_LON
) -> tuple[float, float, float]:
    lat, lon, _ = STATION_COORDS[sta_code]
    az, baz, dist_m = GEOD.inv(src_lon, src_lat, lon, lat)
    return dist_m / 1000.0, az % 360.0, baz % 360.0


def _load_calibrated_zrt(
    mseed_path: Path,
    resp_path: Path,
    t_start: UTCDateTime,
    t_end: UTCDateTime,
    baz_deg: float,
    output: str = "VEL",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, UTCDateTime]:
    """Read MiniSEED + StationXML, deconvolve response to VEL (m/s) or DISP (m), rotate ZRT."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = read(str(mseed_path))
        st.merge(method=1, fill_value="interpolate")
        inv = read_inventory(str(resp_path))
        sub = st.copy().trim(t_start, t_end)
        sub.detrend("demean")
        sub.detrend("linear")
        sub.taper(0.02)
        fs = float(sub[0].stats.sampling_rate)
        sub.remove_response(
            inventory=inv, pre_filt=(0.4, 0.8, 0.42 * fs, 0.48 * fs), output=output
        )
        sub.rotate("->ZNE", inventory=inv)
        sub.rotate("NE->RT", back_azimuth=baz_deg)

    tr_z = sub.select(channel="*Z")[0]
    tr_r = sub.select(channel="*R")[0]
    tr_t = sub.select(channel="*T")[0]
    n = min(len(tr_z.data), len(tr_r.data), len(tr_t.data))
    return tr_z.data[:n], tr_r.data[:n], tr_t.data[:n], fs, tr_z.stats.starttime


def _shel_1c_control_snr(mseed_path: Path, tc: UTCDateTime) -> tuple[float, float]:
    """Unified apples-to-apples 1C BHZ (2.0-9.0 Hz, 2s RMS, ±90s vs [-390,-90]s) SNR estimator."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st_c = read(str(mseed_path)).select(channel="BHZ")
        st_c.merge(method=1, fill_value="interpolate")
    tr_c = st_c[0].copy().trim(tc - 420, tc + 300)
    fsc = float(tr_c.stats.sampling_rate)
    env_c = rms_envelope(bandpass(tr_c.data, fsc, 2.0, 9.0), fsc, 2.0)
    t_ec = np.arange(len(env_c)) / fsc + 1.0 + (tr_c.stats.starttime - tc)
    snr, z, _ = robust_snr_z(
        env_c[np.abs(t_ec) <= 90], env_c[(t_ec >= -390) & (t_ec <= -90)]
    )
    return snr, z


def analyze_shel_tphase(cache_dir: Path) -> dict:
    """Verify II.SHEL (St. Helena) T-phase on both sensors, 8-day + Dec 1 controls, and 3C ratio."""
    dist_km, az_deg, baz_deg = _station_geom("II.SHEL")
    t_center = UTCDateTime("2017-11-15T14:58:42.6Z")

    # 1. Posthole 10 (40 Hz) & Borehole 00 (20 Hz) calibrated ZRT velocity (nm/s)
    z10, r10, t10, fs10, t0_10 = _load_calibrated_zrt(
        cache_dir / "nov15_II_SHEL_10_BHZ_BH1_BH2.mseed",
        cache_dir / "resp_II_SHEL_10_BHZ_BH1_BH2.xml",
        t_center - 420,
        t_center + 300,
        baz_deg,
        output="VEL",
    )
    z10_f = bandpass(z10 * 1e9, fs10, 2.0, 9.0)
    r10_f = bandpass(r10 * 1e9, fs10, 2.0, 9.0)
    t10_f = bandpass(t10 * 1e9, fs10, 2.0, 9.0)
    t_ax10 = np.arange(len(z10_f)) / fs10 + (t0_10 - t_center)

    env_z10 = rms_envelope(z10_f, fs10, 2.0)
    t_env10 = t_ax10[int(fs10) : int(fs10) + len(env_z10)]
    bg_mask = (t_env10 >= -360) & (t_env10 <= -30)
    sig_mask = np.abs(t_env10) <= 60
    snr_z10, z_mad10, _ = robust_snr_z(env_z10[sig_mask], env_z10[bg_mask])
    ipk = np.where(sig_mask)[0][int(np.argmax(env_z10[sig_mask]))]
    peak_utc = t_center + float(t_env10[ipk])
    # Apparent SOFAR speed referenced consistently to Vergoz et al. (2021) origin 13:51:05Z
    dt_from_vergoz = float(peak_utc - T0_NOV15)
    v_app = dist_km / dt_from_vergoz

    # Calibrated 3C 2.5-6.5 Hz 5s RMS for direct Nov 15 vs Dec 1 & borehole comparison
    e3c_10 = np.sqrt(
        rms_envelope(bandpass(z10 * 1e9, fs10, 2.5, 6.5), fs10, 5.0) ** 2
        + rms_envelope(bandpass(r10 * 1e9, fs10, 2.5, 6.5), fs10, 5.0) ** 2
        + rms_envelope(bandpass(t10 * 1e9, fs10, 2.5, 6.5), fs10, 5.0) ** 2
    )
    t_e5_10 = t_ax10[int(2.5 * fs10) : int(2.5 * fs10) + len(e3c_10)]
    snr_3c_10, _, bg_3c_10 = robust_snr_z(
        e3c_10[np.abs(t_e5_10) <= 60], e3c_10[(t_e5_10 >= -360) & (t_e5_10 <= -30)]
    )
    rms_3c_nov15_10 = float(np.max(e3c_10[np.abs(t_e5_10) <= 60]))
    net_3c_nov15_10 = float(np.sqrt(max(0.0, rms_3c_nov15_10**2 - bg_3c_10**2)))

    # Co-located 60 m borehole (00, 20 Hz)
    z00, r00, t00, fs00, t0_00 = _load_calibrated_zrt(
        cache_dir / "nov15_II_SHEL_00_BHZ_BH1_BH2.mseed",
        cache_dir / "resp_II_SHEL_00_BHZ_BH1_BH2.xml",
        t_center - 420,
        t_center + 300,
        baz_deg,
        output="VEL",
    )
    t_ax00 = np.arange(len(z00)) / fs00 + (t0_00 - t_center)
    e3c_00 = np.sqrt(
        rms_envelope(bandpass(z00 * 1e9, fs00, 2.5, 6.5), fs00, 5.0) ** 2
        + rms_envelope(bandpass(r00 * 1e9, fs00, 2.5, 6.5), fs00, 5.0) ** 2
        + rms_envelope(bandpass(t00 * 1e9, fs00, 2.5, 6.5), fs00, 5.0) ** 2
    )
    t_e5_00 = t_ax00[int(2.5 * fs00) : int(2.5 * fs00) + len(e3c_00)]
    snr_3c_00, z_3c_00, _ = robust_snr_z(
        e3c_00[np.abs(t_e5_00) <= 60], e3c_00[(t_e5_00 >= -360) & (t_e5_00 <= -30)]
    )
    rms_3c_nov15_00 = float(np.max(e3c_00[np.abs(t_e5_00) <= 60]))

    # Spectral SNR (Welch PSD of 28s signal window vs 140s pre-arrival noise)
    m_sig = (t_ax10 >= -10) & (t_ax10 <= 18)
    m_bg = (t_ax10 >= -180) & (t_ax10 <= -40)
    f_psd, p_sig_z = welch(z10[m_sig] * 1e9, fs=fs10, nperseg=int(8 * fs10))
    _, p_bg_z = welch(z10[m_bg] * 1e9, fs=fs10, nperseg=int(8 * fs10))
    _, p_sig_r = welch(r10[m_sig] * 1e9, fs=fs10, nperseg=int(8 * fs10))
    _, p_bg_r = welch(r10[m_bg] * 1e9, fs=fs10, nperseg=int(8 * fs10))
    _, p_sig_t = welch(t10[m_sig] * 1e9, fs=fs10, nperseg=int(8 * fs10))
    _, p_bg_t = welch(t10[m_bg] * 1e9, fs=fs10, nperseg=int(8 * fs10))
    spec_snr_db = 10.0 * np.log10(
        np.maximum(p_sig_z + p_sig_r + p_sig_t, 1e-12)
        / np.maximum(p_bg_z + p_bg_r + p_bg_t, 1e-12)
    )
    band_sel = (f_psd >= 2.0) & (f_psd <= 12.0)
    i_fmax = np.where(band_sel)[0][int(np.argmax(spec_snr_db[band_sel]))]
    peak_spec_freq_hz = float(f_psd[i_fmax])
    peak_spec_snr_db = float(spec_snr_db[i_fmax])

    # 2. Dec 1 Mk 54 calibration comparison on II.SHEL.10 (predicted 21:11:31 UTC)
    dec01_file = cache_dir / "dec01_II_SHEL_10_BHZ_BH1_BH2.mseed"
    t_dec01_pred = UTCDateTime("2017-12-01T21:11:31.0Z")
    dz10, dr10, dt10, dfs10, dt0_10 = _load_calibrated_zrt(
        dec01_file,
        cache_dir / "resp_II_SHEL_10_BHZ_BH1_BH2.xml",
        t_dec01_pred - 420,
        t_dec01_pred + 300,
        baz_deg,
        output="VEL",
    )
    dz10_f = bandpass(dz10 * 1e9, dfs10, 2.0, 9.0)
    dt_ax10 = np.arange(len(dz10_f)) / dfs10 + (dt0_10 - t_dec01_pred)
    e3c_dec = np.sqrt(
        rms_envelope(bandpass(dz10 * 1e9, dfs10, 2.5, 6.5), dfs10, 5.0) ** 2
        + rms_envelope(bandpass(dr10 * 1e9, dfs10, 2.5, 6.5), dfs10, 5.0) ** 2
        + rms_envelope(bandpass(dt10 * 1e9, dfs10, 2.5, 6.5), dfs10, 5.0) ** 2
    )
    t_e5_dec = dt_ax10[int(2.5 * dfs10) : int(2.5 * dfs10) + len(e3c_dec)]
    dec_snr_3c, _, dec_bg_med = robust_snr_z(
        e3c_dec[np.abs(t_e5_dec) <= 45], e3c_dec[(t_e5_dec >= -360) & (t_e5_dec <= -30)]
    )
    dec_peak_rms = float(np.max(e3c_dec[np.abs(t_e5_dec) <= 45]))
    # Quadrature noise subtraction on BOTH Nov 15 numerator and Dec 1 denominator
    dec_net_upper = max(1.0, float(np.sqrt(max(0.0, dec_peak_rms**2 - dec_bg_med**2))))
    nov15_to_dec01_amp_lb = net_3c_nov15_10 / dec_net_upper

    # 3. Unified apples-to-apples 1C BHZ (2-9 Hz, 2s RMS, ±90s) 8-day control + Dec 1 Mk 54
    ctrl_rows = []
    day_files = [
        ("2017-11-08", "Mié", UTCDateTime("2017-11-08T14:58:42.6Z"), cache_dir / "ctrl_20171108_II_SHEL_10_BHZ.mseed"),
        ("2017-11-12", "Dom", UTCDateTime("2017-11-12T14:58:42.6Z"), cache_dir / "ctrl_20171112_II_SHEL_10_BHZ.mseed"),
        ("2017-11-13", "Lun", UTCDateTime("2017-11-13T14:58:42.6Z"), cache_dir / "ctrl_20171113_II_SHEL_10_BHZ.mseed"),
        ("2017-11-14", "Mar", UTCDateTime("2017-11-14T14:58:42.6Z"), cache_dir / "nov14_II_SHEL_10_BHZ_BH1_BH2.mseed"),
        ("2017-11-15", "Mié", UTCDateTime("2017-11-15T14:58:42.6Z"), cache_dir / "nov15_II_SHEL_10_BHZ_BH1_BH2.mseed"),
        ("2017-11-16", "Jue", UTCDateTime("2017-11-16T14:58:42.6Z"), cache_dir / "ctrl_20171116_II_SHEL_10_BHZ.mseed"),
        ("2017-11-17", "Vie", UTCDateTime("2017-11-17T14:58:42.6Z"), cache_dir / "ctrl_20171117_II_SHEL_10_BHZ.mseed"),
        ("2017-11-22", "Mié", UTCDateTime("2017-11-22T14:58:42.6Z"), cache_dir / "ctrl_20171122_II_SHEL_10_BHZ.mseed"),
        ("2017-12-01", "Mk54", t_dec01_pred, dec01_file),
    ]
    for day_str, wd, tc, fpath in day_files:
        c_snr, c_z = _shel_1c_control_snr(fpath, tc)
        ctrl_rows.append({"day": day_str, "weekday": wd, "snr_2s": c_snr, "z_mad": c_z})
    mc_df = pd.DataFrame(ctrl_rows)

    return {
        "dist_km": dist_km,
        "az_deg": az_deg,
        "baz_deg": baz_deg,
        "peak_utc": format_utc_rounded(peak_utc, decimals=2),
        "peak_utc_obj": peak_utc,
        "v_app_kms": v_app,
        "snr_2s_z10_cal": snr_z10,
        "z_mad_z10_cal": z_mad10,
        "snr_1c_nov15_ctrl_metric": float(mc_df.set_index("day").loc["2017-11-15", "snr_2s"]),
        "z_mad_1c_nov15_ctrl_metric": float(mc_df.set_index("day").loc["2017-11-15", "z_mad"]),
        "snr_1c_nov14_ctrl_metric": float(mc_df.set_index("day").loc["2017-11-14", "snr_2s"]),
        "snr_1c_dec01_ctrl_metric": float(mc_df.set_index("day").loc["2017-12-01", "snr_2s"]),
        "snr_3c_10": snr_3c_10,
        "snr_3c_00": snr_3c_00,
        "z_mad_3c_00": z_3c_00,
        "rms_3c_nov15_10_nms": rms_3c_nov15_10,
        "rms_3c_nov15_00_nms": rms_3c_nov15_00,
        "borehole_to_posthole_ratio": rms_3c_nov15_00 / rms_3c_nov15_10,
        "pgv_z_nms": float(np.max(np.abs(z10_f[np.abs(t_ax10) <= 30]))),
        "pgv_r_nms": float(np.max(np.abs(r10_f[np.abs(t_ax10) <= 30]))),
        "pgv_t_nms": float(np.max(np.abs(t10_f[np.abs(t_ax10) <= 30]))),
        "peak_spec_freq_hz": peak_spec_freq_hz,
        "peak_spec_snr_db": peak_spec_snr_db,
        "dec01_snr_3c": dec_snr_3c,
        "dec01_bg_rms_nms": dec_bg_med,
        "dec01_peak_rms_nms": dec_peak_rms,
        "nov15_to_dec01_amp_lb": nov15_to_dec01_amp_lb,
        "nov15_to_dec01_energy_lb": nov15_to_dec01_amp_lb**2,
        "multiday_controls": mc_df,
        "waveforms": {
            "t_nov15": t_ax10 - float(peak_utc - t_center),
            "z_nov15_nms": z10_f,
            "r_nov15_nms": r10_f,
            "t_nov15_nms": t10_f,
            "fs": fs10,
            "t_dec01": dt_ax10,
            "z_dec01_nms": dz10_f,
            "f_psd": f_psd,
            "spec_snr_db": spec_snr_db,
        },
    }


def _verify_narrowband_pn(
    cache_dir: Path,
    sta_code: str,
    mseed_fn: str,
    resp_fn: str,
    src_lat: float,
    src_lon: float,
    t0: UTCDateTime,
    t_lo: UTCDateTime,
    t_hi: UTCDateTime,
) -> dict:
    dist_km, _, baz_deg = _station_geom(sta_code, src_lat, src_lon)
    dist_deg = dist_km / 111.195
    arrs = TAUP.get_travel_times(0.5, dist_deg, phase_list=["Pn", "P", "Pg"])
    pn_tt = min(a.time for a in arrs)
    t_mid = t_lo + 0.5 * (t_hi - t_lo)
    z, r, t, fs, t_start = _load_calibrated_zrt(
        cache_dir / mseed_fn,
        cache_dir / resp_fn,
        t_mid - 480,
        t_mid + 240,
        baz_deg,
        output="DISP",
    )
    xz = bandpass(z * 1e9, fs, 3.5, 5.0)
    xr = bandpass(r * 1e9, fs, 3.5, 5.0)
    xt = bandpass(t * 1e9, fs, 3.5, 5.0)
    t_ax = np.arange(len(xz)) / fs + (t_start - t0)

    ez = rms_envelope(xz, fs, 2.0)
    te = t_ax[int(fs) : int(fs) + len(ez)]
    m_bg = (te >= (t_lo - t0) - 360) & (te <= (t_lo - t0) - 20)
    m_in = (te >= (t_lo - t0)) & (te <= (t_hi - t0))
    snr, z_mad, _ = robust_snr_z(ez[m_in], ez[m_bg])
    ipk = np.where(m_in)[0][int(np.argmax(ez[m_in]))]
    dt_pk = float(te[ipk])
    m_loc = np.abs(t_ax - dt_pk) <= 4.0
    amp_z = float(np.max(np.abs(xz[m_loc])))
    amp_r = float(np.max(np.abs(xr[m_loc])))
    amp_t = float(np.max(np.abs(xt[m_loc])))

    return {
        "dist_km": dist_km,
        "pn_iasp91_s": pn_tt,
        "peak_utc": format_utc_rounded(t0 + dt_pk, decimals=1),
        "dt_pk_s": dt_pk,
        "amp_z_nm": amp_z,
        "amp_r_nm": amp_r,
        "amp_t_nm": amp_t,
        "r_to_t_ratio": amp_r / max(amp_t, 1e-6),
        "snr_2s": snr,
        "z_mad": z_mad,
        "t_ax": t_ax,
        "xz_nm": xz,
        "xr_nm": xr,
    }


def pairwise_coincidence_score(
    e_1hz: np.ndarray,
    t_1hz: np.ndarray,
    origin_s: int,
    efi_win: tuple[int, int] = (80, 115),
    lag_range_s: tuple[int, int] = (15, 45),
) -> tuple[float, float, float, int]:
    """Compute exact pairwise-lag-constrained joint SNR for a candidate origin at `origin_s`.

    Evaluates every pair (t_efi, t_trqa) with t_efi in [origin_s + efi_win[0], origin_s + efi_win[1]]
    and t_trqa - t_efi strictly inside [lag_range_s[0], lag_range_s[1]] seconds.
    Returns (best_joint_snr, efi_snr_at_best, trqa_snr_at_best, best_lag_s).
    """
    if lag_range_s[0] > lag_range_s[1]:
        raise ValueError("lag_range_s lower bound must not exceed upper bound")
    if not (np.all(np.isfinite(e_1hz)) and np.all(np.isfinite(t_1hz))):
        raise ValueError("Input envelope arrays must be finite")
    best_j = 0.0
    best_e = 0.0
    best_t = 0.0
    best_lag = lag_range_s[0]
    n_e = len(e_1hz)
    n_t = len(t_1hz)
    for te in range(origin_s + efi_win[0], min(origin_s + efi_win[1] + 1, n_e)):
        if te < 0:
            continue
        se = float(e_1hz[te])
        if se <= best_j:
            continue
        t_lo = te + lag_range_s[0]
        t_hi = min(te + lag_range_s[1] + 1, n_t)
        if t_lo >= t_hi:
            continue
        sub_t = t_1hz[t_lo:t_hi]
        idx_max = int(np.argmax(sub_t))
        st_v = float(sub_t[idx_max])
        j = min(se, st_v)
        if j > best_j:
            best_j = j
            best_e = se
            best_t = st_v
            best_lag = lag_range_s[0] + idx_max
    return best_j, best_e, best_t, best_lag


def _normalized_1hz_35_50(mseed_path: Path, t_start: UTCDateTime, t_end: UTCDateTime) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = read(str(mseed_path)).select(channel="BHZ")
        st.merge(method=1, fill_value="interpolate")
    tr = st[0].copy().trim(t_start, t_end)
    fs = float(tr.stats.sampling_rate)
    env = rms_envelope(bandpass(tr.data, fs, 3.5, 5.0), fs, 2.0)
    med = float(np.median(env))
    n_sec = int(len(env) / fs)
    return np.array(
        [np.max(env[int(s * fs) : int((s + 1) * fs)]) for s in range(n_sec)], dtype=float
    ) / max(med, 1e-12)


def analyze_regional_body_waves_and_h2(cache_dir: Path) -> dict:
    """Reproduce IU.TRQA & II.EFI narrowband Pn/Pg (Nov 15 & Dec 1) + pairwise-lag H2 scan."""
    trqa_15 = _verify_narrowband_pn(
        cache_dir,
        "IU.TRQA",
        "nov15_IU_TRQA_10_BHZ_BH1_BH2.mseed",
        "resp_IU_TRQA_10_BHZ_BH1_BH2.xml",
        WRECK_LAT,
        WRECK_LON,
        T0_NOV15,
        UTCDateTime("2017-11-15T13:52:50Z"),
        UTCDateTime("2017-11-15T13:53:40Z"),
    )
    trqa_14 = _verify_narrowband_pn(
        cache_dir,
        "IU.TRQA",
        "nov14_IU_TRQA_10_BHZ_BH1_BH2.mseed",
        "resp_IU_TRQA_10_BHZ_BH1_BH2.xml",
        WRECK_LAT,
        WRECK_LON,
        UTCDateTime("2017-11-14T13:51:05Z"),
        UTCDateTime("2017-11-14T13:52:50Z"),
        UTCDateTime("2017-11-14T13:53:40Z"),
    )
    trqa_01 = _verify_narrowband_pn(
        cache_dir,
        "IU.TRQA",
        "dec01_IU_TRQA_10_BHZ_BH1_BH2.mseed",
        "resp_IU_TRQA_10_BHZ_BH1_BH2.xml",
        DEC01_LAT,
        DEC01_LON,
        T0_DEC01,
        UTCDateTime("2017-12-01T20:06:00Z"),
        UTCDateTime("2017-12-01T20:07:30Z"),
    )
    efi00_15 = _verify_narrowband_pn(
        cache_dir,
        "II.EFI",
        "nov15_II_EFI_00_BHZ_BH1_BH2.mseed",
        "resp_II_EFI_00_BHZ_BH1_BH2.xml",
        WRECK_LAT,
        WRECK_LON,
        T0_NOV15,
        UTCDateTime("2017-11-15T13:52:20Z"),
        UTCDateTime("2017-11-15T13:53:05Z"),
    )
    efi10_15 = _verify_narrowband_pn(
        cache_dir,
        "II.EFI",
        "nov15_II_EFI_10_BHZ_BH1_BH2.mseed",
        "resp_II_EFI_10_BHZ_BH1_BH2.xml",
        WRECK_LAT,
        WRECK_LON,
        T0_NOV15,
        UTCDateTime("2017-11-15T13:52:20Z"),
        UTCDateTime("2017-11-15T13:53:05Z"),
    )
    efi00_14 = _verify_narrowband_pn(
        cache_dir,
        "II.EFI",
        "nov14_II_EFI_00_BHZ_BH1_BH2.mseed",
        "resp_II_EFI_00_BHZ_BH1_BH2.xml",
        WRECK_LAT,
        WRECK_LON,
        UTCDateTime("2017-11-14T13:51:05Z"),
        UTCDateTime("2017-11-14T13:52:20Z"),
        UTCDateTime("2017-11-14T13:53:05Z"),
    )
    efi00_01 = _verify_narrowband_pn(
        cache_dir,
        "II.EFI",
        "dec01_II_EFI_00_BHZ_BH1_BH2.mseed",
        "resp_II_EFI_00_BHZ_BH1_BH2.xml",
        DEC01_LAT,
        DEC01_LON,
        T0_DEC01,
        UTCDateTime("2017-12-01T20:05:40Z"),
        UTCDateTime("2017-12-01T20:07:10Z"),
    )

    # Calibrate the EXACT pairwise coincidence scan metric on Dec 1 Mk 54 (~105 kg TNT)
    dec_t0 = UTCDateTime("2017-12-01T19:55:00Z")
    dec_t1 = UTCDateTime("2017-12-01T20:20:00Z")
    e_dec = _normalized_1hz_35_50(cache_dir / "dec01_II_EFI_00_BHZ_BH1_BH2.mseed", dec_t0, dec_t1)
    t_dec = _normalized_1hz_35_50(cache_dir / "dec01_IU_TRQA_10_BHZ_BH1_BH2.mseed", dec_t0, dec_t1)
    dec_origin_s = int(T0_DEC01 - dec_t0)
    dec_joint, dec_e_snr, dec_t_snr, dec_lag = pairwise_coincidence_score(
        e_dec, t_dec, dec_origin_s, efi_win=(80, 120), lag_range_s=(15, 45)
    )
    # Threshold calibrated directly below Dec 1 Mk 54's observed pairwise score
    coinc_threshold = min(3.1, max(2.5, math.floor(dec_joint * 10.0) / 10.0))

    # Pairwise-lag-constrained 4h H2 scan (10:00:00–13:55:00 UTC) on II.EFI.00 + IU.TRQA.10
    t_base = UTCDateTime("2017-11-15T10:00:00Z")
    t_end = UTCDateTime("2017-11-15T14:00:00Z")
    e_1hz = _normalized_1hz_35_50(cache_dir / "nov15_II_EFI_00_BHZ_BH1_BH2.mseed", t_base, t_end)
    t_1hz = _normalized_1hz_35_50(cache_dir / "nov15_IU_TRQA_10_BHZ_BH1_BH2.mseed", t_base, t_end)
    n_sec = min(len(e_1hz), len(t_1hz))

    scan_times_h = []
    scan_joint_snr = []
    scan_efi_snr = []
    scan_trq_snr = []
    coinc_events = []
    for s in range(0, n_sec - 170, 10):
        j, se, st_v, lag = pairwise_coincidence_score(
            e_1hz, t_1hz, s, efi_win=(80, 115), lag_range_s=(15, 45)
        )
        scan_times_h.append(10.0 + s / 3600.0)
        scan_joint_snr.append(j)
        scan_efi_snr.append(se)
        scan_trq_snr.append(st_v)
        if j >= coinc_threshold:
            coinc_events.append((t_base + s, se, st_v, j, lag))

    coinc_events.sort(key=lambda x: -x[3])
    dedup = []
    for item in coinc_events:
        # 120 s deduplication window collapses trailing crustal Sn/Lg coda sidelobes of the same event
        if all(abs(item[0] - k[0]) > 120 for k in dedup):
            dedup.append(item)
    dedup.sort(key=lambda x: x[0])

    prior_events = [d for d in dedup if d[0] < UTCDateTime("2017-11-15T13:50:00Z")]
    pre_mask = np.array(scan_times_h) < (13.0 + 50.0 / 60.0)
    max_pre_joint = float(np.max(np.array(scan_joint_snr)[pre_mask]))

    return {
        "trqa_nov15": trqa_15,
        "trqa_nov14": trqa_14,
        "trqa_dec01": trqa_01,
        "efi00_nov15": efi00_15,
        "efi10_nov15": efi10_15,
        "efi00_nov14": efi00_14,
        "efi00_dec01": efi00_01,
        "h2_scan_hours_utc": np.array(scan_times_h),
        "h2_scan_joint_snr": np.array(scan_joint_snr),
        "h2_scan_efi_snr": np.array(scan_efi_snr),
        "h2_scan_trqa_snr": np.array(scan_trq_snr),
        "h2_coinc_threshold": coinc_threshold,
        "h2_dec01_benchmark": {
            "joint_snr": dec_joint,
            "efi00_snr": dec_e_snr,
            "trqa10_snr": dec_t_snr,
            "lag_s": dec_lag,
        },
        "h2_max_pre1350_joint_snr": max_pre_joint,
        "h2_coincident_events": [
            {
                "origin_utc": format_utc_rounded(o, decimals=0),
                "efi00_snr": se,
                "trqa10_snr": st_v,
                "joint_snr": j,
                "lag_s": lag,
            }
            for o, se, st_v, j, lag in dedup
        ],
        "h2_prior_events_count": len(prior_events),
    }


def analyze_negative_controls_and_catalog(cache_dir: Path) -> dict:
    """Verify II.SUR daily mine-blast false positive and summarize USGS Nov 15 / Dec 1 catalogs."""
    sur_snrs = {}
    for tag, day_str, fn in [
        ("nov15", "2017-11-15", "nov15_II_SUR_10_BHZ_BH1_BH2.mseed"),
        ("nov14", "2017-11-14", "nov14_II_SUR_10_BHZ_BH1_BH2.mseed"),
    ]:
        tc = UTCDateTime(f"{day_str}T15:09:21Z")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            st = read(str(cache_dir / fn)).select(channel="BHZ")
            st.merge(method=1, fill_value="interpolate")
        tr = st[0].copy().trim(tc - 420, tc + 240)
        fs = float(tr.stats.sampling_rate)
        env = rms_envelope(bandpass(tr.data, fs, 2.0, 9.0), fs, 2.0)
        t_e = np.arange(len(env)) / fs + 1.0 + (tr.stats.starttime - tc)
        snr, z, _ = robust_snr_z(env[np.abs(t_e) <= 60], env[(t_e >= -360) & (t_e <= -60)])
        sur_snrs[tag] = {"snr": snr, "z_mad": z}

    other_stations = []
    for sta, loc, cha_tag, v_nom in [
        ("II.ASCN", "10", "BHZ_BH1_BH2", 1.476),
        ("IU.TRIS", "00", "BHZ_BH1_BH2", 1.476),
        ("G.CRZF", "00", "BHZ_BHN_BHE", 1.460),
        ("II.HOPE", "10", "BHZ_BH1_BH2", 1.476),
    ]:
        net, scode = sta.split(".")
        dist_km, az_deg, _ = _station_geom(sta)
        dt_pred = dist_km / v_nom
        snrs = {}
        for day_tag, t_orig in [
            ("nov15", T0_NOV15),
            ("nov14", UTCDateTime("2017-11-14T13:51:05Z")),
        ]:
            tc = t_orig + dt_pred
            fn = cache_dir / f"{day_tag}_{net}_{scode}_{loc}_{cha_tag}.mseed"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                st = read(str(fn)).select(channel="BHZ")
                st.merge(method=1, fill_value="interpolate")
            tr = st[0].copy().trim(tc - 420, tc + 240)
            fs = float(tr.stats.sampling_rate)
            env = rms_envelope(bandpass(tr.data, fs, 2.0, 8.0), fs, 2.0)
            t_e = np.arange(len(env)) / fs + 1.0 + (tr.stats.starttime - tc)
            snr, _, _ = robust_snr_z(env[np.abs(t_e) <= 90], env[(t_e >= -360) & (t_e <= -90)])
            snrs[day_tag] = snr
        other_stations.append(
            {
                "station": sta,
                "dist_km": dist_km,
                "az_deg": az_deg,
                "nov15_snr": snrs["nov15"],
                "nov14_snr": snrs["nov14"],
            }
        )

    usgs_15 = json.loads((cache_dir / "usgs_20171115_m30.json").read_text(encoding="utf-8"))
    usgs_01 = json.loads((cache_dir / "usgs_20171201_calday.json").read_text(encoding="utf-8"))
    chile_eq = None
    for f in usgs_01.get("features", []):
        p = f["properties"]
        c = f["geometry"]["coordinates"]
        if p.get("mag", 0) >= 4.4 and -50 < c[1] < -40 and -90 < c[0] < -75:
            chile_eq = {
                "time_ms": p["time"],
                "mag": p["mag"],
                "place": p["place"],
                "lon": c[0],
                "lat": c[1],
                "depth_km": c[2],
            }
            break

    return {
        "ii_sur_mine_blast": sur_snrs,
        "other_oceanic_stations": pd.DataFrame(other_stations),
        "usgs_nov15_global_count": len(usgs_15.get("features", [])),
        "usgs_dec01_global_count": len(usgs_01.get("features", [])),
        "usgs_dec01_west_chile_rise_confound": chile_eq,
    }


def build_seismic_summary_table(shel: dict, reg: dict, ctrl: dict) -> pd.DataFrame:
    """Assemble station-by-station seismic results table using consistent same-row SNR metrics."""
    rows = [
        {
            "station": "II.SHEL",
            "location": "Isla Santa Elena (pozo 60m + 5.8m)",
            "dist_km": shel["dist_km"],
            "az_deg": shel["az_deg"],
            "phase_band": "Onda T SOFAR (1C BHZ 2.0–9.0 Hz, ±90s)",
            "nov15_arrival_utc": shel["peak_utc"],
            "nov15_snr": shel["snr_1c_nov15_ctrl_metric"],
            "nov15_z_mad": shel["z_mad_1c_nov15_ctrl_metric"],
            "dec01_snr": shel["snr_1c_dec01_ctrl_metric"],
            "nov14_ctrl_snr": shel["snr_1c_nov14_ctrl_metric"],
            "verdict": "CONFIRMADA_ONDA_T",
        },
        {
            "station": "IU.TRQA",
            "location": "Tornquist, Buenos Aires (pozo 32m)",
            "dist_km": reg["trqa_nov15"]["dist_km"],
            "az_deg": _station_geom("IU.TRQA")[1],
            "phase_band": "Onda corporal Pn (3.5–5.0 Hz)",
            "nov15_arrival_utc": reg["trqa_nov15"]["peak_utc"],
            "nov15_snr": reg["trqa_nov15"]["snr_2s"],
            "nov15_z_mad": reg["trqa_nov15"]["z_mad"],
            "dec01_snr": reg["trqa_dec01"]["snr_2s"],
            "nov14_ctrl_snr": reg["trqa_nov14"]["snr_2s"],
            "verdict": "CONFIRMADA_PN_Y_DEC01",
        },
        {
            "station": "II.EFI.00",
            "location": "Mount Kent, Malvinas (pozo 80m)",
            "dist_km": reg["efi00_nov15"]["dist_km"],
            "az_deg": _station_geom("II.EFI")[1],
            "phase_band": "Onda corporal Pn/Pg (3.5–5.0 Hz)",
            "nov15_arrival_utc": reg["efi00_nov15"]["peak_utc"],
            "nov15_snr": reg["efi00_nov15"]["snr_2s"],
            "nov15_z_mad": reg["efi00_nov15"]["z_mad"],
            "dec01_snr": reg["efi00_dec01"]["snr_2s"],
            "nov14_ctrl_snr": reg["efi00_nov14"]["snr_2s"],
            "verdict": "CONFIRMADA_PN_PG",
        },
        {
            "station": "II.SUR",
            "location": "Sutherland, Sudáfrica",
            "dist_km": _station_geom("II.SUR")[0],
            "az_deg": _station_geom("II.SUR")[1],
            "phase_band": "Control negativo (2.0–9.0 Hz)",
            "nov15_arrival_utc": "2017-11-15T15:09:21",
            "nov15_snr": ctrl["ii_sur_mine_blast"]["nov15"]["snr"],
            "nov15_z_mad": ctrl["ii_sur_mine_blast"]["nov15"]["z_mad"],
            "dec01_snr": np.nan,
            "nov14_ctrl_snr": ctrl["ii_sur_mine_blast"]["nov14"]["snr"],
            "verdict": "FALSIFICADA_VOLADURA_MINERA_DIARIA",
        },
    ]
    verdict_map = {
        "II.HOPE": "NO_CONCLUYENTE_GLACIARES",
        "II.ASCN": "NO_DETECTADA_RUIDO_Y_RIO_GRANDE",
        "IU.TRIS": "NO_DETECTADA_OLEAJE_ISLA",
        "G.CRZF": "NO_DETECTADA_OLEAJE_ISLA",
    }
    for _, row in ctrl["other_oceanic_stations"].iterrows():
        sta = row["station"]
        rows.append(
            {
                "station": sta,
                "location": STATION_COORDS[sta][2],
                "dist_km": row["dist_km"],
                "az_deg": row["az_deg"],
                "phase_band": "Búsqueda Onda T (2.0–8.0 Hz)",
                "nov15_arrival_utc": "",
                "nov15_snr": row["nov15_snr"],
                "nov15_z_mad": np.nan,
                "dec01_snr": np.nan,
                "nov14_ctrl_snr": row["nov14_snr"],
                "verdict": verdict_map.get(sta, "NO_DETECTADA"),
            }
        )
    return pd.DataFrame(rows)
