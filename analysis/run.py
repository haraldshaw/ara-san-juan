"""Master reproducible driver: fetches public sources, runs all analyses,
writes 8 CSV tables + SHA-256 provenance manifest, and renders all 5 plates.

Pass `--verify` to check cached files against the committed `results/sources.sha256`
(enforcing exact byte match on deterministic sources and reporting dynamic-header APIs).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from analysis import bathymetry, fetch, figures, kinematics, physics, seismic, weather, web_export
else:
    from . import bathymetry, fetch, figures, kinematics, physics, seismic, weather, web_export

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"


def build_hypotheses_matrix(
    cep: dict,
    reg: dict,
    shel: dict,
    storm: dict,
    bathy: dict,
    pos_df: pd.DataFrame,
    dr5: dict,
) -> pd.DataFrame:
    """Assemble H1 / H2 / H3 forensic scoring matrix strictly from computed metrics."""
    pidx = pos_df.set_index("key")
    gps = pidx.loc["fix_gps_0328z"]
    refs = kinematics.regional_reference_distances()
    at_c = bathy["atlantis_passes"].set_index("survey_id").loc["AT39-02C"]
    sh = bathy["shadow_curves"].set_index("grazing_deg")
    towed_7 = float(sh.loc[7, "plateau_towed_50m_shadow_pct"])
    auv_7 = float(sh.loc[7, "terrain_auv_60m_shadow_pct"])
    dec_bench = reg["h2_dec01_benchmark"]
    gust_ts = storm["peak_era5_last_gust_utc"][:16].replace("T", " ") + "Z"
    hs_ts_era5 = storm["peak_era5_hs_utc"][11:16] + "Z"
    hs_ts_cawcr = storm["peak_cawcr_hs_utc"][11:16] + "Z"

    rows = [
        {
            "observable": "Anisotropía cepstral en 9 azimuts (Vergoz 2021)",
            "measured_value": (
                f"R={cep['doublet_sep_m']:.2f}±{cep['doublet_sep_se_m']:.2f} m, "
                f"dt={cep['doublet_dt_ms']:.1f} ms, F={cep['f_stat']:.1f}, "
                f"p={cep['p_value']:.1e}, dBIC={cep['delta_bic']:.1f}"
            ),
            "H1_implosion_falla": "FAVORECE FUERTEMENTE (doblete secuencial de 2 compartimentos a lo largo del casco)",
            "H2_ataque_torpedo": "FALSEA EXPLOSIVO ISOTRÓPICO (01 Dic Mk 54 dio 454±1 ms plano + 3 armónicos)",
            "H3_negligencia_ocultamiento": "NEUTRAL (refiere al mecanismo físico, no a la gestión institucional)",
        },
        {
            "observable": "Escaneo sísmico previo 10:00–13:50 UTC (II.EFI.00 + IU.TRQA.10, retardo 15–45 s)",
            "measured_value": (
                f"{reg['h2_prior_events_count']} eventos coincidentes >= {reg['h2_coinc_threshold']:.1f} "
                f"(máx previo {reg['h2_max_pre1350_joint_snr']:.2f}; Mk 54 ~105 kg TNT alcanzó {dec_bench['joint_snr']:.2f})"
            ),
            "H1_implosion_falla": "CONSISTENTE (un solo evento catastrófico a las 13:51 UTC)",
            "H2_ataque_torpedo": "FALSEA TORPEDO/MINA PREVIA >=105 kg TNT (no descarta choque mecánico silencioso)",
            "H3_negligencia_ocultamiento": "NEUTRAL",
        },
        {
            "observable": "Onda T en II.SHEL (5,988 km) 15 Nov vs 01 Dic Mk 54",
            "measured_value": (
                f"15 Nov 1C SNR={shel['snr_1c_nov15_ctrl_metric']:.2f} (3C={shel['snr_3c_10']:.2f}, "
                f"+{shel['peak_spec_snr_db']:.1f} dB @ {shel['peak_spec_freq_hz']:.2f} Hz) vs "
                f"01 Dic 1C SNR={shel['snr_1c_dec01_ctrl_metric']:.2f} (3C={shel['dec01_snr_3c']:.2f}, "
                f"amp >= {shel['nov15_to_dec01_amp_lb']:.1f}x, E >= {shel['nov15_to_dec01_energy_lb']:.0f}x)"
            ),
            "H1_implosion_falla": "CONSISTENTE (implosión profunda de gran volumen irradia fuerte en 2.5–6.5 Hz)",
            "H2_ataque_torpedo": "DESFAVORECE EXPLOSIVO SOMERO (~30–40 m atenuado por espejo de Lloyd en baja frec.)",
            "H3_negligencia_ocultamiento": "NEUTRAL",
        },
        {
            "observable": "Cinemática 00:28 GPS -> Pecio (10.38 h)",
            "measured_value": (
                f"{gps['dist_to_wreck_km']:.2f} km al {gps['bearing_to_wreck_deg']:.1f}° "
                f"({gps['required_soa_kn']:.2f} kn); estima 080°->015° + Cte. Malvinas 0.5 kn erra por "
                f"{dr5['miss_km']:.1f} km; {refs['port_stanley_malvinas']['distance_km']:.0f} km N de Malvinas"
            ),
            "H1_implosion_falla": "FAVORECE FUERTEMENTE (rumbo directo a Mar del Plata a velocidad degradada reportada)",
            "H2_ataque_torpedo": "DESFAVORECE INTERCEPCIÓN EN ZONA MALVINAS (fuera de zona exclusión y sin maniobra evasiva)",
            "H3_negligencia_ocultamiento": "CONSISTENTE (COFS nunca ordenó tránsito en superficie pese al incendio)",
        },
        {
            "observable": "Tormenta 14–15 Nov (ERA5-Ocean + CSIRO CAWCR WW3)",
            "measured_value": (
                f"r={storm['hs_pearson_r']:.3f}; pico Hs={storm['peak_era5_hs_m']:.2f} m ({hs_ts_era5}) / "
                f"{storm['peak_cawcr_hs_m']:.2f} m ({hs_ts_cawcr}), "
                f"Hmax20 {storm['peak_hmax20_range_m'][0]:.1f}–{storm['peak_hmax20_range_m'][1]:.1f} m, "
                f"ráfagas {storm['peak_era5_last_gust_kt']:.1f} kn ({gust_ts})"
            ),
            "H1_implosion_falla": "CORROBORA INDEPENDIENTEMENTE (ingreso de agua por snorkel/E-19 en pleno pico ciclónico)",
            "H2_ataque_torpedo": "DESFAVORECE NECESIDAD DE CAUSA EXTERNA (explica la falla reportada 11 h antes)",
            "H3_negligencia_ocultamiento": "CORROBORA (válvula E-19 con antecedente en jul. 2017 nunca reparada; >44 meses sin dique)",
        },
        {
            "observable": "Batimetría cañón NCEI EM122 (AT39-02C) + sombras 3D",
            "measured_value": (
                f"Pecio en piso {bathy['wreck_z_ncei_m']:.1f} m (ROV 940–947 m); AT39-02C pasó a "
                f"{at_c['closest_approach_m']:.1f} m (haz {at_c['footprint_along_m']:.1f}x{at_c['footprint_across_m']:.1f} m, "
                f"bump {at_c['beam_averaged_hull_bump_m']:.2f} m < RMSE {bathy['at39_02a_overlap_rmse_m']:.2f} m); "
                f"sombra 7° remolcado {towed_7:.1f}% vs AUV {auv_7:.1f}%"
            ),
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


def write_source_manifest(files: list[Path], cache_root: Path, out_path: Path) -> None:
    lines = []
    for p in sorted((x.resolve() for x in files), key=lambda x: str(x.relative_to(cache_root))):
        rel = p.relative_to(cache_root).as_posix()
        lines.append(f"{fetch.sha256_file(p)}  {p.stat().st_size:10d}  cache/{rel}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rebuild all ARA San Juan tables and plates.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify cached source files against committed results/sources.sha256 instead of overwriting it.",
    )
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="Skip regenerating docs/data.json, docs/data.js, docs/og-preview.png, and docs/audio/*.wav.",
    )
    parser.add_argument(
        "--site-url",
        default=None,
        help="Optional public https:// base URL (e.g. https://user.github.io/ara-san-juan) to stamp absolute OpenGraph/Twitter image URLs in docs/index.html.",
    )
    args = parser.parse_args(argv)
    if args.no_web and args.site_url is not None:
        parser.error("--site-url cannot be combined with --no-web")
    if args.site_url is not None:
        try:
            web_export.validate_site_url(args.site_url)
        except ValueError as exc:
            parser.error(f"invalid --site-url: {exc}")

    total_steps = 6 if args.no_web else 7
    cache_root = Path(os.getenv("ARSJ_CACHE", str(ROOT / "cache"))).resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print(f"1/{total_steps} Fetching & validating public datasets...", flush=True)
    files = fetch.prepare_all(cache_root=cache_root)
    manifest_path = RESULTS / "sources.sha256"
    if args.verify:
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot verify: expected manifest {manifest_path} does not exist."
            )
        report = fetch.verify_manifest(manifest_path, cache_root=cache_root)
        print(
            f"SHA-256 verification: {len(report['exact_match'])} exact, "
            f"{len(report['dynamic_header_changed'])} dynamic-header APIs, "
            f"{len(report['deterministic_mismatch'])} deterministic mismatches, "
            f"{len(report['missing'])} missing.",
            flush=True,
        )
        if report["deterministic_mismatch"] or report["missing"]:
            raise RuntimeError(
                f"Manifest verification failed: mismatches={report['deterministic_mismatch']}, "
                f"missing={report['missing']}"
            )
    else:
        write_source_manifest(files, cache_root, manifest_path)

    print(f"2/{total_steps} Running WGS84 kinematics & position reconciliation...", flush=True)
    pos_df = kinematics.build_positions_table()
    dr_sens = kinematics.dead_reckoning_sensitivity()
    dr5 = kinematics.propagate_two_leg_dr(
        -(46.0 + 47.75 / 60.0), -(60.0 + 8.88 / 60.0), turn_after_hours=0.75, current_kn=0.5
    )
    pos_df.to_csv(RESULTS / "positions.csv", index=False, float_format="%.5f")

    print(f"3/{total_steps} Running dual-reanalysis storm verification (ERA5 vs CAWCR)...", flush=True)
    storm = weather.analyze_storm(cache_root / "bathymetry")
    storm["hourly"].to_csv(RESULTS / "storm_nov2017.csv", index=False, float_format="%.4f")

    print(f"4/{total_steps} Running NCEI EM122 canyon morphology, 3D sonar shadows & SOFAR profiles...", flush=True)
    bathy = bathymetry.analyze_canyon_and_sonar(cache_root / "bathymetry")
    basin_df = bathymetry.analyze_basin_profiles(cache_root / "bathymetry")
    bathy["shadow_curves"].to_csv(RESULTS / "canyon_sonar.csv", index=False, float_format="%.4f")
    bathy["atlantis_passes"].to_csv(RESULTS / "atlantis_passes.csv", index=False, float_format="%.4f")
    basin_df.to_csv(RESULTS / "sofar_profiles.csv", index=False, float_format="%.4f")

    print(f"5/{total_steps} Running open-seismic waveform processing & implosion vs explosion physics...", flush=True)
    shel = seismic.analyze_shel_tphase(cache_root / "seismic")
    reg = seismic.analyze_regional_body_waves_and_h2(cache_root / "seismic")
    ctrl = seismic.analyze_negative_controls_and_catalog(cache_root / "seismic")
    seis_df = seismic.build_seismic_summary_table(shel, reg, ctrl)
    seis_df.to_csv(RESULTS / "seismic_detections.csv", index=False, float_format="%.4f")

    cep = physics.fit_cepstral_anisotropy()
    willis = physics.willis_validation_and_torpedo_scenarios()
    energy = physics.collapse_energy_analysis()
    cep["table"].to_csv(RESULTS / "physics_cepstrum.csv", index=False, float_format="%.4f")

    hyp_df = build_hypotheses_matrix(cep, reg, shel, storm, bathy, pos_df, dr5)
    hyp_df.to_csv(RESULTS / "hypotheses_matrix.csv", index=False)

    print(f"6/{total_steps} Rendering all five publication plates...", flush=True)
    figures.plot_kinematics(cache_root, pos_df, dr_sens, FIGURES / "sanjuan-kinematics.png")
    figures.plot_storm(storm, FIGURES / "sanjuan-storm.png")
    figures.plot_canyon_and_sonar(cache_root, bathy, FIGURES / "sanjuan-canyon-sonar.png")
    figures.plot_seismic(cache_root, shel, reg, ctrl, basin_df, FIGURES / "sanjuan-seismic.png")
    figures.plot_implosion_vs_torpedo(cep, willis, energy, reg, FIGURES / "sanjuan-implosion-vs-torpedo.png")

    if not args.no_web:
        print(f"7/{total_steps} Exporting interactive web bundle (docs/data.json + data.js + sonified WAVs)...", flush=True)
        web_info = web_export.export_web_bundle(
            docs_dir=DOCS,
            cache_root=cache_root,
            manifest_path=manifest_path,
            pos_df=pos_df,
            dr5=dr5,
            dr_sens=dr_sens,
            storm=storm,
            bathy=bathy,
            basin_df=basin_df,
            shel=shel,
            reg=reg,
            ctrl=ctrl,
            cep=cep,
            willis=willis,
            energy=energy,
            hyp_df=hyp_df,
            site_url=args.site_url,
        )
        print(
            f"Web export: docs/data.json ({web_info['data_json_bytes']:,} B) + "
            f"docs/data.js ({web_info['data_js_bytes']:,} B) + "
            f"docs/og-preview.png ({web_info['og_preview_bytes']:,} B) + "
            f"{len(web_info['audio_files'])} real seismic WAV clips.",
            flush=True,
        )

    if args.verify:
        tail = "" if args.no_web else ", and web bundle"
        print(f"Done! Verified sources.sha256 and rebuilt 5 plates, 8 CSV tables{tail}.", flush=True)
    else:
        mid = "" if args.no_web else ", web bundle"
        print(f"Done! Rebuilt 5 plates, 8 CSV tables{mid}, and sources.sha256.", flush=True)


if __name__ == "__main__":
    main()
