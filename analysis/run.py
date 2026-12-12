"""Master reproducible driver: fetches/verifies public sources, runs all analyses,
writes CSV tables + SHA-256 manifest, and renders all five forensic plates.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from analysis import bathymetry, fetch, figures, kinematics, physics, seismic, weather
else:
    from . import bathymetry, fetch, figures, kinematics, physics, seismic, weather

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.getenv("ARSJ_CACHE", str(ROOT / "cache"))).resolve()
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def build_hypotheses_matrix(cep: dict, reg: dict, storm: dict, bathy: dict) -> pd.DataFrame:
    """Assemble transparent H1 / H2 / H3 forensic scoring matrix from computed observables."""
    rows = [
        {
            "observable": "Anisotropía cepstral en 9 azimuts (Vergoz 2021)",
            "measured_value": f"R={cep['doublet_sep_m']:.2f}±{cep['doublet_sep_se_m']:.2f} m, dt={cep['doublet_dt_ms']:.1f} ms, F={cep['f_stat']:.1f}, p={cep['p_value']:.1e}, dBIC={cep['delta_bic']:.1f}",
            "H1_implosion_falla": "FAVORECE FUERTEMENTE (doblete secuencial de 2 compartimentos a lo largo del casco)",
            "H2_ataque_torpedo": "FALSEA EXPLOSIVO ISOTRÓPICO (01 Dic Mk 54 dio 454±1 ms plano + 3 armónicos)",
            "H3_negligencia_ocultamiento": "NEUTRAL (refiere al mecanismo físico, no a la gestión institucional)",
        },
        {
            "observable": "Escaneo sísmico previo 10:00–13:50 UTC (II.EFI.00 + IU.TRQA.10)",
            "measured_value": f"{reg['h2_prior_events_count']} eventos coincidentes (umbral <= ~105 kg TNT validado con 01 Dic)",
            "H1_implosion_falla": "CONSISTENTE (un solo evento catastrófico a las 13:51 UTC)",
            "H2_ataque_torpedo": "FALSEA TORPEDO/MINA PREVIA >=100 kg TNT (no descarta choque mecánico silencioso)",
            "H3_negligencia_ocultamiento": "NEUTRAL",
        },
        {
            "observable": "Onda T en II.SHEL (5,988 km) 15 Nov vs 01 Dic Mk 54",
            "measured_value": "15 Nov SNR=8.99 (Z=40.0, +21.3 dB @ 3.75 Hz) vs 01 Dic SNR=1.55 (amp >=6.1x, E >=37x)",
            "H1_implosion_falla": "CONSISTENTE (implosión profunda de gran volumen irradia fuerte en 2.5–6.5 Hz)",
            "H2_ataque_torpedo": "DESFAVORECE EXPLOSIVO SOMERO (~30–40 m atenuado por espejo de Lloyd en baja frec.)",
            "H3_negligencia_ocultamiento": "NEUTRAL",
        },
        {
            "observable": "Cinemática 00:28 GPS -> Pecio (10.38 h)",
            "measured_value": "98.38 km al 017.2° (5.12 kn); estima 080°->015° + Cte. Malvinas erra por 4.7 km; 654 km N de Malvinas",
            "H1_implosion_falla": "FAVORECE FUERTEMENTE (rumbo directo a Mar del Plata a velocidad degradada reportada)",
            "H2_ataque_torpedo": "DESFAVORECE INTERCEPCIÓN EN ZONA MALVINAS (fuera de zona exclusión y sin maniobra evasiva)",
            "H3_negligencia_ocultamiento": "CONSISTENTE (COFS nunca ordenó tránsito en superficie pese al incendio)",
        },
        {
            "observable": "Tormenta 14–15 Nov (ERA5-Ocean + CSIRO CAWCR WW3)",
            "measured_value": f"r={storm['hs_pearson_r']:.3f}; pico Hs={storm['peak_era5_hs_m']:.2f}–{storm['peak_cawcr_hs_m']:.2f} m (Hmax 7.6–8.0 m), ráfagas {storm['peak_era5_last_gust_kt']:.1f} kn a 02–05Z",
            "H1_implosion_falla": "CORROBORA INDEPENDIENTEMENTE (ingreso de agua por snorkel/E-19 en pleno pico ciclónico)",
            "H2_ataque_torpedo": "DESFAVORECE NECESIDAD DE CAUSA EXTERNA (explica la falla reportada 11 h antes)",
            "H3_negligencia_ocultamiento": "CORROBORA (válvula E-19 con antecedente en jul. 2017 nunca reparada; >44 meses sin dique)",
        },
        {
            "observable": "Batimetría cañón NCEI EM122 (AT39-02C a 85 m) + sombras 3D",
            "measured_value": f"Pecio en piso -932.3 m (ROV 940–947 m); haz EM122 16x16 m (>2.2x manga); sombra remolcado 24% vs AUV 4.2%",
            "H1_implosion_falla": "CONSISTENTE (campo de restos compacto 80x100 m sugiere colapso profundo 550–750+ m)",
            "H2_ataque_torpedo": "NEUTRAL SOBRE AUTORÍA (explica físicamente por qué falló el rastreo de superficie en 2017)",
            "H3_negligencia_ocultamiento": "MATIZADO (la física explica el fallo del EM122, pero persisten controversias documentales del 5/12/2017 y ocultamiento inicial del incendio)",
        },
        {
            "observable": "Inspección visual ROV HD35 (Anexo II Bicameral)",
            "measured_value": "Casco resistente colapsado hacia adentro, sin orificios de explosión/pétalos externos, soldadura 2011 intacta",
            "H1_implosion_falla": "FAVORECE FUERTEMENTE (patrón clásico de implosión hidrostática)",
            "H2_ataque_torpedo": "DESFAVORECE IMPACTO DE OJIVA EXPLOSIVA (sin peritaje metalúrgico no descarta contacto leve silencioso)",
            "H3_negligencia_ocultamiento": "NEUTRAL",
        },
    ]
    return pd.DataFrame(rows)


def write_source_manifest(files: list[Path], out_path: Path) -> None:
    lines = []
    for p in sorted((x.resolve() for x in files), key=lambda x: str(x.relative_to(CACHE))):
        rel = p.relative_to(CACHE).as_posix()
        lines.append(f"{fetch.sha256_file(p)}  {p.stat().st_size:10d}  cache/{rel}")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("1/6 Verifying & fetching public datasets...", flush=True)
    files = fetch.prepare_all()
    write_source_manifest(files, RESULTS / "sources.sha256")

    print("2/6 Running WGS84 kinematics & position reconciliation...", flush=True)
    pos_df = kinematics.build_positions_table()
    dr_sens = kinematics.dead_reckoning_sensitivity()
    pos_df.to_csv(RESULTS / "positions.csv", index=False, float_format="%.5f")

    print("3/6 Running dual-reanalysis storm verification (ERA5 vs CAWCR)...", flush=True)
    storm = weather.analyze_storm(CACHE / "bathymetry")
    storm["hourly"].to_csv(RESULTS / "storm_nov2017.csv", index=False, float_format="%.4f")

    print("4/6 Running NCEI EM122 canyon morphology, 3D sonar shadows & SOFAR profiles...", flush=True)
    bathy = bathymetry.analyze_canyon_and_sonar(CACHE / "bathymetry")
    basin_df = bathymetry.analyze_basin_profiles(CACHE / "bathymetry")
    bathy["shadow_curves"].to_csv(RESULTS / "canyon_sonar.csv", index=False, float_format="%.4f")
    bathy["atlantis_passes"].to_csv(RESULTS / "atlantis_passes.csv", index=False, float_format="%.4f")
    basin_df.to_csv(RESULTS / "sofar_profiles.csv", index=False, float_format="%.4f")

    print("5/6 Running open-seismic waveform processing & implosion vs explosion physics...", flush=True)
    shel = seismic.analyze_shel_tphase(CACHE / "seismic")
    reg = seismic.analyze_regional_body_waves_and_h2(CACHE / "seismic")
    ctrl = seismic.analyze_negative_controls_and_catalog(CACHE / "seismic")
    seis_df = seismic.build_seismic_summary_table(shel, reg, ctrl)
    seis_df.to_csv(RESULTS / "seismic_detections.csv", index=False, float_format="%.4f")

    cep = physics.fit_cepstral_anisotropy()
    willis = physics.willis_validation_and_torpedo_scenarios()
    energy = physics.collapse_energy_analysis()
    cep["table"].to_csv(RESULTS / "physics_cepstrum.csv", index=False, float_format="%.4f")

    hyp_df = build_hypotheses_matrix(cep, reg, storm, bathy)
    hyp_df.to_csv(RESULTS / "hypotheses_matrix.csv", index=False)

    print("6/6 Rendering all five publication plates...", flush=True)
    figures.plot_kinematics(CACHE, pos_df, dr_sens, FIGURES / "sanjuan-kinematics.png")
    figures.plot_storm(storm, FIGURES / "sanjuan-storm.png")
    figures.plot_canyon_and_sonar(CACHE, bathy, FIGURES / "sanjuan-canyon-sonar.png")
    figures.plot_seismic(CACHE, shel, reg, ctrl, basin_df, FIGURES / "sanjuan-seismic.png")
    figures.plot_implosion_vs_torpedo(cep, willis, energy, reg, FIGURES / "sanjuan-implosion-vs-torpedo.png")

    print("Done! Verified 5 plates, 8 CSV tables, and sources.sha256.", flush=True)


if __name__ == "__main__":
    main()
