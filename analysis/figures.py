"""Generate all five publication-grade forensic plates for the ARA San Juan (S-42) study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from . import bathymetry, constants, kinematics, physics

# Cohesive, colorblind-safe editorial palette
C_RED = "#B91C1C"
C_BLUE = "#1D4ED8"
C_TEAL = "#0F766E"
C_AMBER = "#D97706"
C_SLATE = "#475569"
C_PURPLE = "#6D28D9"
C_LIGHT = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.framealpha": 0.92,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 220,
    }
)


def plot_kinematics(cache_dir: Path, pos_df, dr_sens, out_path: Path) -> None:
    """Plate 1: Regional slope map, 2-leg dead-reckoning track, acoustic fixes, and offset chart."""
    rlons, rlats, rz = bathymetry.load_gmrt_grid(cache_dir / "bathymetry/gmrt_regional_topo.nc")
    dr0 = kinematics.propagate_two_leg_dr(
        -(46.0 + 47.75 / 60.0), -(60.0 + 8.88 / 60.0), turn_after_hours=0.75, current_kn=0.0
    )
    dr5 = kinematics.propagate_two_leg_dr(
        -(46.0 + 47.75 / 60.0), -(60.0 + 8.88 / 60.0), turn_after_hours=0.75, current_kn=0.5
    )

    fig = plt.figure(figsize=(15.6, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.18, 1.0], wspace=0.52, hspace=0.38)

    # Panel A: Regional Patagonian slope map
    ax = fig.add_subplot(gs[:, 0])
    im = ax.pcolormesh(rlons, rlats, rz, cmap="ocean", vmin=-3000, vmax=0, shading="auto")
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.92)
    cb.set_label("Profundidad GMRT (m)")
    cs = ax.contour(rlons, rlats, rz, levels=[-2000, -1000, -500, -200], colors=["#cbd5e1", "#e2e8f0", "#f8fafc", "#fef08a"], linewidths=[0.6, 0.8, 0.8, 1.3], linestyles=["-", "-", "--", "-"])
    ax.clabel(cs, fmt="%d m", fontsize=7.5, inline=True)

    # Dead-reckoning tracks
    ax.plot(dr0["lons"], dr0["lats"], color="#FDE047", ls="--", lw=1.8, label=f"Estima 080°→015° (sin corriente; err. {dr0['miss_km']:.1f} km)")
    ax.plot(dr5["lons"], dr5["lats"], color="#FB923C", lw=2.3, label=f"Estima + Cte. Malvinas 0.5 kn (err. {dr5['miss_km']:.1f} km)")

    # Key points from pos_df
    pidx = pos_df.set_index("key")
    pts_cfg = [
        ("fix_gps_0328z", "o", "#22C55E", "GPS 00:28 ART (98.4 km)"),
        ("fix_submiss_dr_1030z", "s", "#EAB308", "Estima SUBMISS 07:30 ART (22.7 km)"),
        ("ctbto_nov23", "^", "#38BDF8", "CTBTO 23/11 (20.0 km)"),
        ("vergoz_joint", "D", "#A855F7", "Vergoz et al. 2021 (3.7 km)"),
        ("dec01_calibration", "P", "#F43F5E", "Calibración Mk 54 01/12 (42.0 km)"),
    ]
    for key, mk, col, lbl in pts_cfg:
        row = pidx.loc[key]
        ax.scatter(row["lon"], row["lat"], marker=mk, s=70, color=col, edgecolor="black", lw=0.8, zorder=7, label=lbl)

    ax.scatter(constants.WRECK_LON, constants.WRECK_LAT, marker="*", s=240, color=C_RED, edgecolor="white", lw=0.9, zorder=10, label="Pecio ARA San Juan (45°56′59″S, 59°46′22″W)")

    # Direct line from GPS 00:28 toward Mar del Plata (exact WGS84 ref)
    refs = kinematics.regional_reference_distances()
    ax.annotate(
        f"Hacia Mar del Plata\n({refs['mar_del_plata']['distance_km']:.0f} km NNE, az. {refs['mar_del_plata']['bearing_from_wreck_deg']:.0f}°)",
        xy=(-59.55, -45.35),
        xytext=(-60.85, -45.30),
        color="white",
        fontsize=8.3,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="white", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#0f172a", ec="white", alpha=0.8),
    )
    ax.annotate(
        "Pecio (-932 m EM122 /\n940–947 m ROV)",
        xy=(constants.WRECK_LON, constants.WRECK_LAT),
        xytext=(-61.18, -45.90),
        color="white",
        fontsize=8.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#FCA5A5", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc=C_RED, ec="white", alpha=0.9),
    )
    ax.set_xlim(-61.55, -58.65)
    ax.set_ylim(-47.12, -45.15)
    ax.set_xlabel("Longitud (°)")
    ax.set_ylabel("Latitud (°)")
    ax.set_title("A. Talud Patagónico: Posición GPS 00:28, Estima 080°→015° y Localizaciones Acústicas")
    ax.legend(loc="lower left", fontsize=7.1, framealpha=0.93)
    ax.grid(alpha=0.2, color="white")

    # Panel B: Localization error comparison (horizontal bar chart)
    axB = fig.add_subplot(gs[0, 1])
    comp = [
        ("Vergoz et al. (2021)\n(directas + reflectores)", pidx.loc["vergoz_joint", "dist_to_wreck_km"], C_PURPLE),
        ("Estima 2 tramos + Cte. Malvinas\n(10.4 h desde GPS 00:28)", dr5["miss_km"], C_AMBER),
        ("Nielsen et al. (2020)\n(HA10 + HA04 + IU.TRQA)", pidx.loc["nielsen_hydro_trqa", "dist_to_wreck_km"], C_TEAL),
        ("CTBTO inicial (23/11/2017)\n(HA10 + HA04)", pidx.loc["ctbto_nov23", "dist_to_wreck_km"], C_BLUE),
        ("Estima SUBMISS (07:30 ART)\n(3.35 h antes de implosión)", pidx.loc["fix_submiss_dr_1030z", "dist_to_wreck_km"], "#64748B"),
        ("Bruce Rule (24/11/2017)\n(no revisada; +7 min)", pidx.loc["rule_nov24", "dist_to_wreck_km"], C_RED),
    ]
    y_pos = np.arange(len(comp))
    vals = [c[1] for c in comp]
    axB.barh(y_pos, vals, color=[c[2] for c in comp], edgecolor="black", lw=0.6, height=0.62)
    for i, v in enumerate(vals):
        axB.text(v + 0.4, i, f"{v:.1f} km", va="center", fontsize=8.3, fontweight="bold")
    axB.set_yticks(y_pos)
    axB.set_yticklabels([c[0] for c in comp], fontsize=8.0)
    axB.invert_yaxis()
    axB.set_xlim(0, 29.5)
    axB.set_xlabel("Distancia geodésica WGS84 al pecio (km)")
    axB.set_title("B. Precisión de Reconstrucciones Acústicas y Estima")
    axB.grid(axis="x", alpha=0.3)

    # Panel C: Distance & bearing from wreck to key geographic references (testing H2 Malvinas proximity)
    axC = fig.add_subplot(gs[1, 1])
    ref_items = [
        (f"Comodoro Rivadavia\n(costa Chubut, az. {refs['comodoro_rivadavia']['bearing_from_wreck_deg']:.0f}°)", refs["comodoro_rivadavia"]["distance_km"], C_SLATE),
        (f"Puerto Argentino / Stanley\n(Malvinas, az. {refs['port_stanley_malvinas']['bearing_from_wreck_deg']:.0f}° S)", refs["port_stanley_malvinas"]["distance_km"], C_RED),
        (f"Base Naval Mar del Plata\n(destino, az. {refs['mar_del_plata']['bearing_from_wreck_deg']:.0f}° NNE)", refs["mar_del_plata"]["distance_km"], C_BLUE),
    ]
    yr = np.arange(len(ref_items))
    vr = [r[1] for r in ref_items]
    axC.barh(yr, vr, color=[r[2] for r in ref_items], edgecolor="black", lw=0.6, height=0.55)
    for i, v in enumerate(vr):
        axC.text(v + 12, i, f"{v:.0f} km ({v/1.852:.0f} mn)", va="center", fontsize=8.3, fontweight="bold")
    axC.axvline(150 * 1.852, color=C_RED, ls=":", lw=1.2, label="Radio zona exclusión 150 mn (278 km)")
    axC.set_yticks(yr)
    axC.set_yticklabels([r[0] for r in ref_items], fontsize=8.2)
    axC.invert_yaxis()
    axC.set_xlim(0, 1180)
    axC.set_xlabel("Distancia geodésica WGS84 desde el pecio (km)")
    axC.set_title("C. Contexto Regional: Ruta a Mar del Plata vs. Malvinas")
    axC.legend(loc="lower right", fontsize=7.6)
    axC.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "ARA San Juan (S-42) · Cinemática de las Últimas 10 Horas y Reconciliación Geodésica",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_storm(storm: dict, out_path: Path) -> None:
    """Plate 2: Dual-reanalysis storm verification (ERA5-Ocean vs CSIRO CAWCR WW3)."""
    df = storm["hourly"]
    t = df["time_utc"]

    t_snork_a = np.datetime64("2017-11-14T22:00:00")
    t_fire = np.datetime64("2017-11-15T02:42:00")
    t_last = np.datetime64("2017-11-15T10:33:00")
    t_imp = np.datetime64("2017-11-15T13:51:05")

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 9.4), sharex=True, gridspec_kw={"hspace": 0.18})

    for ax in axes:
        ax.axvspan(t_snork_a, t_fire, color="#FEF08A", alpha=0.45, zorder=0)
        ax.axvline(t_fire, color=C_AMBER, ls="--", lw=1.3)
        ax.axvline(t_last, color=C_TEAL, ls="-.", lw=1.2)
        ax.axvline(t_imp, color=C_RED, ls="-", lw=1.5)
        ax.grid(alpha=0.25)

    # Panel A: Winds
    ax0 = axes[0]
    ax0.plot(t, df["era5_wind_kt"], color=C_BLUE, lw=1.8, label="ERA5 viento sostenido 10 m (punto medio)")
    ax0.plot(t, df["era5_last_gust_kt"], color=C_BLUE, ls="--", lw=1.4, label=f"ERA5 ráfagas 10 m en pos. 00:28 (pico {storm['peak_era5_last_gust_kt']:.1f} kn)")
    ax0.plot(t, df["cawcr_wind_kt"], color=C_RED, lw=1.6, marker="o", ms=2.4, label=f"CFSR / CAWCR viento 10 m (pico {storm['peak_cawcr_wind_kt']:.1f} kn; r = {storm['wind_pearson_r']:.2f})")
    ax0.axhline(40.0, color="#7F1D1D", ls=":", lw=1.1, label="Temporal reportado (~40 kn / Fuerza 8–9)")
    ax0.set_ylabel("Viento 10 m (nudos)")
    ax0.set_ylim(0, 56)
    ax0.set_title("A. Viento en Superficie (10 m): ECMWF ERA5 vs. NCEP CFSR/CAWCR")
    ax0.legend(loc="upper right", ncol=1, fontsize=7.6)
    ax0.text(t_fire, 47.0, "Incendio bat.\n(02:42Z) ", color="#B45309", fontsize=7.9, fontweight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.18", fc="#FEFCE8", ec=C_AMBER, alpha=0.9))
    ax0.text(t_last, 47.0, "Últ. HF\n(10:33Z) ", color=C_TEAL, fontsize=7.9, fontweight="bold", ha="right")
    ax0.text(t_imp, 47.0, " Implosión\n (13:51Z)", color=C_RED, fontsize=7.9, fontweight="bold", ha="left")

    # Panel B: Waves + Rayleigh
    ax1 = axes[1]
    ax1.axhspan(5.0, 7.0, color="#FECACA", alpha=0.35, label="Oleaje reportado (5–7 m / Mar 6)")
    ax1.fill_between(t, df["era5_hs_m"], df["cawcr_h10_m"], color="#BFDBFE", alpha=0.45, label=f"Banda Rayleigh H₁/₁₀ (1.27×Hs; hasta {storm['peak_h10_range_m'][1]:.1f} m)")
    ax1.plot(t, df["cawcr_hmax20_m"], color=C_BLUE, ls=":", lw=1.4, label=f"Rayleigh H_max en 20 min de snorkel (hasta {storm['peak_hmax20_range_m'][1]:.1f} m)")
    ax1.plot(t, df["era5_hs_m"], color=C_BLUE, lw=2.0, label=f"ERA5-Ocean Hs (pico {storm['peak_era5_hs_m']:.2f} m a 05Z)")
    ax1.plot(t, df["cawcr_hs_m"], color=C_RED, lw=1.8, marker="o", ms=2.4, label=f"CSIRO CAWCR WW3 Hs (pico {storm['peak_cawcr_hs_m']:.2f} m a 03Z; r = {storm['hs_pearson_r']:.3f})")
    ax1.plot(t, df["cawcr_wind_sea_m"], color=C_AMBER, ls="-.", lw=1.3, label=f"Mar de viento local phs0 (pico {storm['peak_cawcr_wind_sea_m']:.2f} m)")
    ax1.set_ylabel("Altura de ola (m)")
    ax1.set_ylim(0, 10.6)
    ax1.set_title("B. Altura Significativa de Ola (Hs), Mar de Viento Local y Extremos de Rayleigh")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.4)

    # Panel C: Cyclone pressure + wave period
    ax2 = axes[2]
    l1 = ax2.plot(t, df["era5_last_mslp_hpa"], color="#0F172A", lw=2.0, label=f"Presión MSL ERA5 (mín. {storm['min_mslp_hpa']:.1f} hPa a 14 Nov 21Z)")
    ax2.set_ylabel("Presión MSL (hPa)")
    ax2.set_ylim(991, 1013)
    ax2r = ax2.twinx()
    l2 = ax2r.plot(t, df["era5_tm_s"], color=C_TEAL, ls="--", lw=1.6, label="Período medio ERA5-Ocean (Tm, s)")
    l3 = ax2r.plot(t, df["cawcr_tp_s"], color=C_PURPLE, ls="-.", lw=1.5, label="Período pico CAWCR WW3 (Tp, s)")
    ax2r.set_ylabel("Período de ola (s)")
    ax2r.set_ylim(4, 12.8)
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.6)
    ax2.set_title("C. Paso del Ciclón Extratropical y Evolución del Período de Oleaje")
    ax2.set_xlabel("Fecha y hora UTC (noviembre de 2017)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d Nov\n%HZ"))
    ax2.xaxis.set_major_locator(mdates.HourLocator(interval=6))

    fig.suptitle(
        "Verificación Meteorológica Independiente (14–16 Nov 2017): Ciclón y Oleaje en la Noche de la Falla",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_canyon_and_sonar(cache_dir: Path, bathy: dict, out_path: Path) -> None:
    """Plate 3: Native NCEI EM122 canyon map + Atlantis 85 m pass + 3D sonar shadows + resolution leap."""
    coords_km = bathy["coords_m"] / 1000.0
    Z_n = bathy["Z_ncei"]
    Z_g = bathy["Z_gmrt"]

    # Load Atlantis trackline segments projected to km around wreck
    feats = json.loads((cache_dir / "bathymetry/ncei_multibeam_wreck_geom.json").read_text()).get("features", [])
    at_tracks = {"AT39-02B": [], "AT39-02C": []}
    for feat in feats:
        sid = feat.get("attributes", {}).get("SURVEY_ID", "")
        if sid in at_tracks:
            for path in feat.get("geometry", {}).get("paths", []):
                pts = [bathymetry.AEQD_FWD.transform(lon, lat) for lon, lat in path]
                at_tracks[sid].append((np.array([p[0] / 1000.0 for p in pts]), np.array([p[1] / 1000.0 for p in pts])))

    fig = plt.figure(figsize=(14.2, 10.2))
    gs = fig.add_gridspec(2, 2, wspace=0.25, hspace=0.30)

    # Panel A: Native NCEI AT39-02B/C EM122 map with AT39-02C tracklines & shifted GMRT contour
    axA = fig.add_subplot(gs[0, 0])
    im = axA.pcolormesh(coords_km, coords_km, Z_n, cmap="turbo_r", vmin=-990, vmax=-820, shading="auto")
    cb = fig.colorbar(im, ax=axA, pad=0.02, shrink=0.92)
    cb.set_label("Profundidad NCEI EM122 (m)")
    axA.contour(coords_km, coords_km, Z_n, levels=np.arange(-980, -820, 20), colors="black", linewidths=0.45, alpha=0.6)
    axA.contour(coords_km, coords_km, Z_g, levels=[-910], colors="white", linewidths=1.3, linestyles="--")

    at_df = bathy["atlantis_passes"].set_index("survey_id")
    at_c = at_df.loc["AT39-02C"]
    at_b = at_df.loc["AT39-02B"]
    sh = bathy["shadow_curves"]
    sh_idx = sh.set_index("grazing_deg")
    towed_7 = float(sh_idx.loc[7, "plateau_towed_50m_shadow_pct"])
    auv_7 = float(sh_idx.loc[7, "terrain_auv_60m_shadow_pct"])
    gmrt_7 = float(sh_idx.loc[7, "gmrt_gebco_towed_50m_shadow_pct"])

    for i, (tx, ty) in enumerate(at_tracks["AT39-02C"]):
        axA.plot(
            tx,
            ty,
            color="white",
            lw=0.7,
            alpha=0.65,
            label=f"Derrotas R/V Atlantis AT39-02C (pasa a {at_c['closest_approach_m']:.0f} m)" if i == 0 else None,
        )

    # Across-canyon transect line
    az_rad = np.radians(321.5)
    s_km = np.array([-3.0, 3.0])
    axA.plot(s_km * np.sin(az_rad), s_km * np.cos(az_rad), color="#FEF08A", ls="-.", lw=1.6, label="Perfil transversal del cañón (az. 322°)")
    axA.scatter(0, 0, marker="*", s=240, color="white", edgecolor="black", lw=1.0, zorder=10, label=f"Pecio (EM122: {bathy['wreck_z_ncei_m']:.1f} m / ROV: 940–947 m)")
    axA.plot([], [], color="white", ls="--", lw=1.3, label=f"Isobata -910 m GMRT/GEBCO (desplazada {bathy['gebco_total_shift_m']:.0f} m SE)")
    axA.set_xlim(-4.5, 4.5)
    axA.set_ylim(-4.5, 4.5)
    axA.set_xlabel("Este desde el pecio (km)")
    axA.set_ylabel("Norte desde el pecio (km)")
    axA.set_title("A. Cañón Submarino en Multihaz Nativo NOAA NCEI (AT39-02C)")
    axA.legend(loc="lower left", fontsize=7.3, facecolor="#0f172a", labelcolor="white", framealpha=0.82)

    # Panel B: Across-canyon profile + sonar geometry
    axB = fig.add_subplot(gs[0, 1])
    skm = bathy["profile_s_m"] / 1000.0
    zn = bathy["profile_ncei_m"]
    zg = bathy["profile_gmrt_m"]
    axB.fill_between(skm, -975, zn, color="#D6CCC2", alpha=0.75)
    axB.plot(skm, zn, color="#0F172A", lw=2.0, label=f"NCEI EM122 nativo (piso {bathy['trough_z_m']:.0f} m, relieve {bathy['local_relief_m']:.0f} m)")
    axB.plot(skm, zg, color=C_RED, ls="--", lw=1.5, label=f"GMRT v4.5.1 / GEBCO 15″ (corrido {bathy['gebco_total_shift_m']:.0f} m SE)")
    axB.plot(skm, bathy["profile_rim_m"], color=C_SLATE, ls=":", lw=1.2, label=f"Plano de bordes interfluviales ({bathy['rim_plane_at_wreck_m']:.0f} m)")

    # Illustrate plateau-towed SSS ray from SE rim (-1.45 km, -795 m) blocked by rim shoulder
    src_s, src_z = -1.45, -795.0
    axB.scatter([src_s], [src_z], marker="v", s=85, color=C_RED, edgecolor="black", zorder=8, label="Sonar remolcado (+50 m sobre borde)")
    slope_ray = (-856.0 - src_z) / (-0.78 - src_s)
    s_ray = np.linspace(src_s, -0.05, 80)
    z_ray = src_z + slope_ray * (s_ray - src_s)
    axB.plot(s_ray, z_ray, color=C_RED, ls="-.", lw=1.2)
    z_bed_ray = np.interp(s_ray, skm, zn)
    axB.fill_between(s_ray, z_bed_ray, z_ray, where=(z_ray > z_bed_ray) & (s_ray > -0.78), color="#FCA5A5", alpha=0.55, label="Zona de sombra acústica tras borde SE")

    axB.scatter([-0.20], [-872.0], marker=">", s=90, color=C_TEAL, edgecolor="black", zorder=9, label="AUV Hugin 6000 (+60 m local, HISAS 4 cm)")
    axB.plot([-0.20, 0.0], [-872.0, bathy["wreck_z_ncei_m"]], color=C_TEAL, lw=1.3)
    axB.scatter([0.0], [bathy["wreck_z_ncei_m"]], marker="*", s=200, color=C_RED, edgecolor="white", lw=0.8, zorder=10)

    axB.annotate(
        f"R/V Atlantis AT39-02C (z=0 m)\npasó a {at_c['closest_approach_m']:.0f} m (haz {at_c['footprint_along_m']:.1f}×{at_c['footprint_across_m']:.1f} m)\n→ casco diluido ({at_c['beam_averaged_hull_bump_m']:.2f} m < RMSE {bathy['at39_02a_overlap_rmse_m']:.2f} m)",
        xy=(0.08, bathy["wreck_z_ncei_m"] + 15),
        xytext=(0.28, -768),
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=C_BLUE),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2, ls="-."),
    )
    axB.set_xlim(-2.6, 2.6)
    axB.set_ylim(-975, -700)
    axB.set_xlabel("Distancia transversal al cañón desde el pecio (km, SE → NW)")
    axB.set_ylabel("Profundidad (m)")
    axB.set_title("B. Geometría Acústica: Sombra del Borde vs. AUV Hugin 6000")
    axB.legend(loc="upper left", fontsize=7.0)
    axB.grid(alpha=0.25)

    # Panel C: 3D ray-casting shadow fraction vs grazing angle (exact fixed-step straight rays)
    axC = fig.add_subplot(gs[1, 0])
    axC.axvspan(5, 15, color="#FEE2E2", alpha=0.45, label="Ángulo rasante típico sonar remolcado (5°–15°)")
    axC.axvspan(30, 60, color="#DBEAFE", alpha=0.45, label="Dominio operativo multihaz superficie (30°–60°)")
    axC.plot(sh["grazing_deg"], sh["plateau_towed_50m_shadow_pct"], color=C_RED, marker="o", lw=2.0, label=f"Remolcado (+50 m borde, NCEI: {towed_7:.1f}% a 7°)")
    axC.plot(sh["grazing_deg"], sh["gmrt_gebco_towed_50m_shadow_pct"], color=C_AMBER, marker="s", ls="--", lw=1.5, label=f"Remolcado sobre GMRT/GEBCO (subestima {towed_7/max(gmrt_7, 0.1):.1f}× a 7°)")
    axC.plot(sh["grazing_deg"], sh["terrain_auv_60m_shadow_pct"], color=C_TEAL, marker="D", lw=2.0, label=f"AUV Hugin terreno (+60 m: {auv_7:.1f}% a 7°, {towed_7/max(auv_7, 0.1):.1f}× menos)")
    # Plot surface MBES strictly over its physical swath domain (30°-60° grazing, 0.0% shadow)
    sh_surf = sh[sh["grazing_deg"] >= 30]
    axC.plot(sh_surf["grazing_deg"], sh_surf["surface_mbes_shadow_pct"], color=C_BLUE, marker="x", ms=7, lw=2.2, label="Multihaz superficie z=0 m en banda 30°–60° (0.0%)")
    axC.set_xlim(2, 62)
    axC.set_ylim(-2, 84)
    axC.set_xlabel("Ángulo rasante nominal (°)")
    axC.set_ylabel("Piso del cañón en sombra geométrica (%)")
    axC.set_title("C. Trazado de Rayos 3D Sobre el Terreno Real del Cañón")
    axC.legend(loc="upper right", fontsize=7.4)
    axC.grid(alpha=0.25)

    # Panel D: Resolution leap vs hull dimensions (evaluated at measured EM122 depth)
    axD = fig.add_subplot(gs[1, 1])
    em122_60 = bathymetry.multibeam_footprint_m(abs(bathy["wreck_z_ncei_m"]), 60.0)[1]
    res_items = [
        ("Hugin 6000 AUV\nHISAS 1030 (SAS)", 0.04, C_TEAL),
        ("Hugin 6000 AUV\nEM2040 (+60 m)", 1.40, "#10B981"),
        (f"R/V Atlantis AT39-02C\nEM122 ({at_c['closest_approach_m']:.0f} m / {at_c['off_nadir_deg']:.1f}° off-nadir)", float(at_c["footprint_across_m"]), C_PURPLE),
        (f"R/V Atlantis AT39-02B\nEM122 ({at_b['closest_approach_m']:.0f} m / {at_b['off_nadir_deg']:.1f}° off-nadir)", float(at_b["footprint_across_m"]), C_AMBER),
        ("Multihaz 1°×1° superficie\n(60° off-nadir / 30° rasante)", em122_60, C_RED),
    ]
    lin_gain = float(at_c["footprint_across_m"]) / 0.04
    area_gain = float(at_c["footprint_area_m2"]) / (0.04 * 0.04)
    y_r = np.arange(len(res_items))
    v_r = [r[1] for r in res_items]
    axD.barh(y_r, v_r, color=[r[2] for r in res_items], edgecolor="black", lw=0.7, height=0.58)
    axD.axvline(constants.TR1700_BEAM_M, color=C_RED, ls="--", lw=1.5, label=f"Manga casco resistente ({constants.TR1700_BEAM_M:.1f} m)")
    axD.axvline(constants.TR1700_LENGTH_M, color=C_BLUE, ls=":", lw=1.5, label=f"Eslora total ({constants.TR1700_LENGTH_M:.1f} m)")
    for i, v in enumerate(v_r):
        axD.text(v * 1.18, i, f"{v:.2f} m" if v < 1 else f"{v:.1f} m", va="center", fontsize=8.3, fontweight="bold")
    axD.set_xscale("log")
    axD.set_xlim(0.02, 260)
    axD.set_yticks(y_r)
    axD.set_yticklabels([r[0] for r in res_items], fontsize=8.0)
    axD.invert_yaxis()
    axD.set_xlabel("Ancho de celda / huella transversal de haz (m, escala log)")
    axD.set_title(f"D. Salto de Resolución ({lin_gain:.0f}× lineal / {area_gain:,.0f}× en área)")
    axD.legend(loc="upper right", fontsize=7.6)
    axD.grid(axis="x", which="both", alpha=0.25)

    fig.suptitle(
        "Por Qué Tardó Un Año en Aparecer: R/V Atlantis Pasó a 85 m, Pero la Huella de Haz y las Sombras Ocultaron el Casco",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_seismic(cache_dir: Path, shel: dict, reg: dict, ctrl: dict, basin_df, out_path: Path) -> None:
    """Plate 4: Open EarthScope/IRIS discoveries (II.SHEL T-phase, IU.TRQA/II.EFI Pn, controls, SOFAR)."""
    fig = plt.figure(figsize=(15.0, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.05], wspace=0.28, hspace=0.40)

    wf = shel["waveforms"]
    fs = wf["fs"]
    m15 = (wf["t_nov15"] >= -120) & (wf["t_nov15"] <= 120)
    m01 = (wf["t_dec01"] >= -120) & (wf["t_dec01"] <= 120)

    # Panel A (top-left): II.SHEL Nov 15 vs Dec 1 on IDENTICAL amplitude scale (1C Z, 2-9 Hz)
    axA = fig.add_subplot(gs[0, 0])
    axA.plot(wf["t_nov15"][m15], wf["z_nov15_nms"][m15] + 420, color=C_RED, lw=0.75, label=f"15 Nov S-42 (1C Z SNR={shel['snr_1c_nov15_ctrl_metric']:.2f}, Z={shel['z_mad_1c_nov15_ctrl_metric']:.1f}, PGV={shel['pgv_z_nms']:.0f} nm/s)")
    axA.plot(wf["t_dec01"][m01], wf["z_dec01_nms"][m01] - 240, color=C_BLUE, lw=0.75, label=f"01 Dic Mk 54 ~105 kg TNT (misma escala; 1C SNR={shel['snr_1c_dec01_ctrl_metric']:.2f}, 3C={shel['dec01_snr_3c']:.2f})")
    axA.axvline(0, color="#0F172A", ls="--", lw=0.9, alpha=0.65)
    axA.axhline(420, color=C_SLATE, lw=0.4, alpha=0.4)
    axA.axhline(-240, color=C_SLATE, lw=0.4, alpha=0.4)
    axA.set_yticks([-240, 420])
    axA.set_yticklabels(["01 Dic\nMk 54", "15 Nov\nS-42"], fontweight="bold")
    axA.set_ylim(-550, 980)
    axA.set_xlim(-120, 120)
    axA.set_xlabel(f"Segundos desde arribo esperado (15 Nov: {shel['peak_utc'][11:]}Z | 01 Dic: 21:11:31Z)")
    axA.set_title("A. Onda T en II.SHEL (Sta. Elena, 5,988 km)")
    axA.legend(loc="upper right", fontsize=7.6)
    axA.text(-116, -490, f"Razón amplitud 15 Nov / 01 Dic (2.5–6.5 Hz): ≥{shel['nov15_to_dec01_amp_lb']:.1f}× (energía ≥{shel['nov15_to_dec01_energy_lb']:.0f}×)", fontsize=7.8, color=C_BLUE, fontweight="bold")
    axA.grid(alpha=0.25)

    # Panel B (top-right): Spectrogram of II.SHEL Nov 15 T-phase
    axB = fig.add_subplot(gs[0, 1])
    f_sp, t_sp, Sxx = spectrogram(wf["z_nov15_nms"][m15], fs=fs, nperseg=int(4 * fs), noverlap=int(3.5 * fs))
    t_sp = t_sp - 120.0
    fmask = (f_sp >= 1.0) & (f_sp <= 15.0)
    pcm = axB.pcolormesh(t_sp, f_sp[fmask], 10 * np.log10(np.maximum(Sxx[fmask], 1e-6)), shading="auto", cmap="inferno", vmin=5, vmax=44)
    cb = fig.colorbar(pcm, ax=axB, pad=0.02)
    cb.set_label("dB rel (nm/s)²/Hz")
    axB.axvline(0, color="#38BDF8", ls="--", lw=1.0)
    axB.set_xlim(-110, 110)
    axB.set_ylim(1, 15)
    axB.set_xlabel(f"Segundos respecto a {shel['peak_utc'][11:]} UTC")
    axB.set_ylabel("Frecuencia (Hz)")
    axB.set_title(f"B. Espectrograma II.SHEL (pico +{shel['peak_spec_snr_db']:.1f} dB @ {shel['peak_spec_freq_hz']:.2f} Hz; V={shel['v_app_kms']:.4f} km/s)")

    # Panel C (middle-left): Narrowband 3.5-5.0 Hz Pn/Pg on IU.TRQA (Nov 15 & Dec 1) & II.EFI.00
    axC = fig.add_subplot(gs[1, 0])
    d_t15 = reg["trqa_nov15"]
    d_t01 = reg["trqa_dec01"]
    d_e15 = reg["efi00_nov15"]
    mt15 = (d_t15["t_ax"] >= 70) & (d_t15["t_ax"] <= 170)
    mt01 = (d_t01["t_ax"] >= 70) & (d_t01["t_ax"] <= 170)
    me15 = (d_e15["t_ax"] >= 45) & (d_e15["t_ax"] <= 145)

    axC.plot(d_t15["t_ax"][mt15] - d_t15["dt_pk_s"], d_t15["xz_nm"][mt15] + 1.0, color=C_RED, lw=0.85, label=f"IU.TRQA 15 Nov (0.50 nm, R/T=4.0, SNR={d_t15['snr_2s']:.2f})")
    axC.plot(d_t01["t_ax"][mt01] - d_t01["dt_pk_s"], d_t01["xz_nm"][mt01] + 0.2, color=C_BLUE, lw=0.85, label=f"IU.TRQA 01 Dic Mk 54 (0.26 nm exacto Heyburn, SNR={d_t01['snr_2s']:.2f})")
    axC.plot(d_e15["t_ax"][me15] - d_e15["dt_pk_s"], d_e15["xz_nm"][me15] - 0.55, color=C_TEAL, lw=0.85, label=f"II.EFI.00 pozo 80 m 15 Nov (0.25 nm, SNR={d_e15['snr_2s']:.2f})")
    axC.axvline(0, color="#0F172A", ls=":", lw=0.9)
    axC.set_xlim(-45, 45)
    axC.set_ylim(-1.05, 1.70)
    axC.set_yticks([-0.55, 0.2, 1.0])
    axC.set_yticklabels(["II.EFI.00\n15 Nov", "IU.TRQA\n01 Dic", "IU.TRQA\n15 Nov"], fontsize=8.0, fontweight="bold")
    axC.set_xlabel("Segundos alineados al pico Pn/Pg (desplazamiento calibrado 3.5–5.0 Hz, nm)")
    axC.set_title("C. Ondas Corporales Regionales Pn/Pg (Reproducción Heyburn 2020)")
    axC.legend(loc="upper right", fontsize=7.3)
    axC.grid(alpha=0.25)

    # Panel D (middle-right): Unified apples-to-apples 1C BHZ (2-9 Hz, 2s RMS, ±90s) 8-day + Dec 1 control
    axD = fig.add_subplot(gs[1, 1])
    mc = shel["multiday_controls"]
    labels = [f"{d[5:]}\n({w})" for d, w in zip(mc["day"], mc["weekday"])]
    vals = list(mc["snr_2s"].values)
    cols = [C_RED if "11-15" in l else (C_BLUE if "12-01" in l else "#64748B") for l in labels]
    axD.bar(range(len(labels)), vals, color=cols, edgecolor="black", lw=0.7)
    axD.axhline(3.0, color=C_AMBER, ls="--", lw=1.2, label="Umbral detección (SNR = 3.0)")
    for i, v in enumerate(vals):
        axD.text(i, v + 0.22, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold" if i == 4 else "normal")
    axD.set_xticks(range(len(labels)))
    axD.set_xticklabels(labels, fontsize=7.8)
    axD.set_ylim(0, 11.2)
    axD.set_ylabel("SNR pico 1C BHZ (2–9 Hz, ±90 s)")
    axD.set_title("D. Control Negativo Unificado en II.SHEL (8 Días + 01 Dic Mk 54)")
    axD.legend(loc="upper right", fontsize=7.8)
    axD.grid(axis="y", alpha=0.25)

    # Panel E (bottom full-width): GMRT Bathymetric SOFAR Path Comparison explaining II.SHEL vs II.ASCN vs blocked shelf
    axE = fig.add_subplot(gs[2, :])
    raw_prof = json.loads((cache_dir / "bathymetry/gmrt_basin_geodesic_profiles.json").read_text())
    shel_prof = json.loads((cache_dir / "bathymetry/gmrt_profile_ii_shel.json").read_text())
    raw_prof["II_SHEL"] = shel_prof

    prof_styles = [
        ("II_SHEL", C_RED, "-", 2.1, "II.SHEL Sta. Elena (5,988 km, az. 74.7° — 0.0% < 1,000 m, esquiva Elev. Río Grande → ¡DETECTADA!)"),
        ("HA10N", C_BLUE, "--", 1.5, "HA10N / II.ASCN Ascensión (6,041 km, az. 60.2° — roza Elev. Río Grande a -715 m, ~20 dB pérdida)"),
        ("II_EFI", C_TEAL, "-", 1.7, "II.EFI Malvinas (649 km — bloqueada por plataforma <200 m → solo Pn/Pg)"),
        ("IU_TRQA", C_AMBER, "-", 1.7, "IU.TRQA Tornquist (895 km — 91% plataforma <200 m + tierra → solo Pn)"),
    ]
    for code, col, ls, lw, lbl in prof_styles:
        pts = raw_prof[code]["points"]
        dkm = np.array([p[3] / 1000.0 for p in pts])
        dep = np.array([p[2] for p in pts])
        axE.plot(dkm, dep, color=col, ls=ls, lw=lw, label=lbl)

    axE.axhspan(-1200, -600, color="#DBEAFE", alpha=0.35, label="Eje aproximado del canal SOFAR Atlántico Sur (600–1,200 m)")
    axE.axhline(0, color="#0F172A", lw=0.7)
    axE.annotate(
        "Elevación de Río Grande (-715 m)\nbloquea parcialmente a Ascensión (60°),\npero II.SHEL (75°) pasa libre al sur",
        xy=(2698, -715),
        xytext=(3150, -1800),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=C_AMBER),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
    )
    axE.set_xlim(0, 6100)
    axE.set_ylim(-6100, 450)
    axE.set_xlabel("Distancia geodésica WGS84 desde el pecio del ARA San Juan (km)")
    axE.set_ylabel("Elevación batimétrica GMRT (m)")
    axE.set_title("E. Explicación Física por Batimetría GMRT: Por Qué Santa Elena (II.SHEL) Captó la Onda T y Ascensión/Plataforma No")
    axE.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.6)
    axE.grid(alpha=0.25)

    fig.suptitle(
        "Evidencia Sísmica Abierta (EarthScope/IRIS): 3 Estaciones Confirmadas, Control de 8 Días y Corredor SOFAR",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_implosion_vs_torpedo(cep: dict, willis: dict, energy: dict, reg: dict, out_path: Path) -> None:
    """Plate 5: Direct physical falsification test of H1 (implosion) vs H2 (torpedo/explosion)."""
    fig = plt.figure(figsize=(14.4, 9.8))
    gs = fig.add_gridspec(2, 2, wspace=0.26, hspace=0.32)

    # Panel A: Azimuthal cepstral anisotropy (Nov 15 doublet vs flat isotropic Dec 1 Mk 54)
    axA = fig.add_subplot(gs[0, 0])
    ct = cep["table"]
    th_grid = np.linspace(0, 160, 200)
    y_fit = physics.doublet_delay_ms(
        th_grid, cep["doublet_dt_ms"], cep["doublet_sep_m"], cep["doublet_bow_heading_signed_deg"]
    )
    axA.axhline(cep["dec01_mean_ms"], color=C_BLUE, ls="--", lw=1.8, label="01 Dic Mk 54 (explosivo real): 454 ± 1 ms ISOTRÓPICO (+861, +1243 ms)")
    dec_pts = ct[ct["dec01_obs_ms"].notna()]
    axA.scatter(dec_pts["emission_angle_deg"], dec_pts["dec01_obs_ms"], marker="s", s=55, color=C_BLUE, edgecolor="black", zorder=7)

    axA.axhline(cep["isotropic_tau_ms"], color="#94A3B8", ls=":", lw=1.4, label=f"Modelo M0 (explosión isotrópica en 15 Nov): RMSE = {cep['isotropic_rmse_ms']:.1f} ms")
    axA.plot(th_grid, y_fit, color=C_RED, lw=2.3, label=f"Modelo M1 (doblete libre): R={cep['doublet_sep_m']:.1f}±{cep['doublet_sep_se_m']:.1f} m, δt={cep['doublet_dt_ms']:.1f} ms, θ₀={cep['doublet_bow_heading_deg']:.0f}°")
    axA.scatter(ct["emission_angle_deg"], ct["nov15_obs_ms"], marker="o", s=65, color=C_RED, edgecolor="black", zorder=8, label="15 Nov ARA San Juan (9 azimuts, Vergoz et al. 2021)")

    axA.text(
        5, 392,
        f"Test F vs. explosión isotrópica:\nF(2,6) = {cep['f_stat']:.1f}, p = {cep['p_value']:.1e}\nR² = {cep['doublet_r2']:.4f}, RMSE = {cep['doublet_rmse_ms']:.2f} ms\nΔBIC = {cep['delta_bic']:.1f} (rechazo decisivo)",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec=C_RED),
    )
    axA.set_xlim(0, 155)
    axA.set_ylim(265, 488)
    axA.set_xlabel("Ángulo de emisión acústica θ (° respecto al Norte)")
    axA.set_ylabel("Primer pico cepstral τ(θ) (ms)")
    axA.set_title("A. Firma Decisiva: Anisotropía de Doblete vs. Explosivo Isotrópico")
    axA.legend(loc="lower left", fontsize=7.2)
    axA.grid(alpha=0.25)

    # Panel B: Joint regional H2 pre-event scan (10:00–13:55 UTC, II.EFI.00 + IU.TRQA.10, pairwise lag 15–45 s)
    axB = fig.add_subplot(gs[0, 1])
    hrs = reg["h2_scan_hours_utc"]
    jsnr = reg["h2_scan_joint_snr"]
    thr = reg["h2_coinc_threshold"]
    dec_b = reg["h2_dec01_benchmark"]
    ev_main = (
        max(reg["h2_coincident_events"], key=lambda x: x["joint_snr"])
        if reg["h2_coincident_events"]
        else {"efi00_snr": 0.0, "trqa10_snr": 0.0, "joint_snr": 0.0}
    )
    axB.plot(hrs, jsnr, color="#334155", lw=1.0, label="Coincidencia pareada mín(SNR II.EFI.00, IU.TRQA.10) [retardo 15–45 s]")
    axB.axhline(thr, color=C_AMBER, ls="--", lw=1.3, label=f"Umbral calibrado ({thr:.1f}; Mk 54 ~105 kg TNT alcanzó {dec_b['joint_snr']:.2f})")
    axB.axvline(10.3167, color=C_TEAL, ls="-.", lw=1.1, label="Última llamada voz (10:19Z) / último logon Iridium (11:36Z)")
    axB.axvline(11.60, color=C_TEAL, ls=":", lw=1.1)
    axB.axvline(13.8514, color=C_RED, ls="-", lw=1.5, alpha=0.8)
    axB.annotate(
        f"Único evento en 4 horas:\nImplosión 13:51 UTC\n(II.EFI {ev_main['efi00_snr']:.2f}, IU.TRQA {ev_main['trqa10_snr']:.2f})",
        xy=(13.85, ev_main["joint_snr"]),
        xytext=(12.22, 4.35),
        fontsize=7.9,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=C_RED),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
    )
    axB.text(
        10.42,
        4.15,
        f"CERO detecciones previas\nentre 10:00 y 13:50 UTC\n(máx {reg['h2_max_pre1350_joint_snr']:.2f} < Mk 54 {dec_b['joint_snr']:.2f})",
        fontsize=7.9,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#94A3B8"),
    )
    axB.set_xlim(10.0, 14.0)
    axB.set_ylim(0.5, 7.2)
    axB.set_xlabel("Hora de origen hipotética el 15 Nov 2017 (UTC)")
    axB.set_ylabel("SNR mínimo coincidente (II.EFI.00 & IU.TRQA.10)")
    axB.set_title("B. Escaneo Conjunto H2 (10:00–13:55 UTC): Sin Detonaciones Previas")
    axB.legend(loc="upper left", fontsize=7.2)
    axB.grid(alpha=0.25)

    # Panel C: Willis-Cole bubble pulse curves (Dec 1 validation + heavyweight torpedo predictions)
    axC = fig.add_subplot(gs[1, 0])
    d_grid = np.linspace(15, 450, 200)
    for mass, col, ls, lbl in [
        (108.0, C_BLUE, "-", "Mk 54 calibración (108 kg TNT eq.)"),
        (450.0, C_RED, "--", "Torpedo Spearfish (~300 kg PBX ≈ 450 kg TNT)"),
        (500.0, C_PURPLE, "-.", "Torpedo Mk 48 (~500 kg TNT eq.)"),
    ]:
        tb_ms = [physics.willis_bubble_period_s(mass, d) * 1000.0 for d in d_grid]
        axC.plot(d_grid, tb_ms, color=col, ls=ls, lw=2.0, label=lbl)

    axC.scatter([31.0], [454.0], s=95, color=C_BLUE, edgecolor="black", zorder=9, label="01 Dic observado (454 ms → d = 31 m)")
    axC.axhspan(314, 354, color="#FEE2E2", alpha=0.55, label="Banda anisotrópica 15 Nov (314–354 ms; NO es burbuja)")
    axC.annotate(
        "Un Spearfish a 40 m daría\nTb ≈ 620 ms ISOTRÓPICO\n+ 2ª y 3ª burbuja",
        xy=(40, 620),
        xytext=(105, 445),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1F2", ec=C_RED),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
    )
    axC.set_xlim(10, 420)
    axC.set_ylim(50, 960)
    axC.set_xlabel("Profundidad de detonación (m)")
    axC.set_ylabel("Período de 1ª burbuja Willis-Cole Tb (ms)")
    axC.set_title("C. Física de Burbuja (Willis-Cole): Validación 01 Dic vs. Torpedos")
    axC.legend(loc="upper right", fontsize=7.2)
    axC.grid(alpha=0.25)

    # Panel D: Hydrostatic potential energy E_pot = P * V_air & Bruce Rule falsification
    axD = fig.add_subplot(gs[1, 1])
    dc = energy["depth_curve"]
    axD.fill_between(dc["depth_m"], dc["e_pot_low_kg_tnt"], dc["e_pot_high_kg_tnt"], color="#BAE6FD", alpha=0.65, label="Energía potencial hidrostática P·V_aire (900–1,300 m³)")
    axD.plot(dc["depth_m"], dc["e_pot_low_kg_tnt"], color=C_BLUE, lw=1.2)
    axD.plot(dc["depth_m"], dc["e_pot_high_kg_tnt"], color=C_BLUE, lw=1.2)
    axD.axvspan(550, 750, color="#DCFCE7", alpha=0.55, label="Profundidad teórica de colapso TR-1700 (550–750 m)")
    axD.axhline(428.0, color=C_TEAL, ls="--", lw=1.8, label="Energía acústica radiada Heyburn et al. 2020 (~428 kg TNT → η=18–35%)")
    axD.scatter([388.0], [5700.0], marker="X", s=130, color=C_RED, edgecolor="black", zorder=10, label="Bruce Rule (5,700 kg @ 388 m): exige 5,949 m³ = 2.63× desplazamiento")
    axD.annotate(
        "Falsificación Bruce Rule:\nexige 5,949 m³ de aire\n(>2.6× todo el submarino!)",
        xy=(388, 5700),
        xytext=(510, 5400),
        fontsize=7.9,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=C_RED),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
    )
    axD.set_xlim(280, 960)
    axD.set_ylim(0, 6700)
    axD.set_xlabel("Profundidad de colapso (m)")
    axD.set_ylabel("Energía equivalente (kg TNT)")
    axD.set_title("D. Balance Energético P·ΔV, Eficiencia Acústica y Cota Física")
    axD.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=7.0)
    axD.grid(alpha=0.25)

    fig.suptitle(
        "Test Cuantitativo H1 (Implosión Hidrostática) vs. H2 (Torpedo / Explosivo Externo)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
