"""Primary cited constants, coordinates, timestamps, and published measurements.

Every number in this module is traced to a verified primary source:
- Comisión Bicameral Especial Investigadora (Congreso de la Nación Argentina,
  Informe Final, Expte. 0001/18, 18 Jul 2019, Annexes I & II).
- Leaked COFS MHB-04 PLAN SARSUB SUBMISS message (16 Nov 2017).
- Nielsen, Zampolli, Le Bras et al. (2020/2021), Pure Appl. Geophys. 178:2557-2577.
- Vergoz, Cansi, Cano, & Gaillard (2021), Pure Appl. Geophys. 178:2527-2556.
- Heyburn, Bowers, & Green (2020), Geophys. J. Int. 223(1):289-300.
- Prario et al. (2022/2023), Pure Appl. Geophys. 180(4):1317-1342.
- Dall'Osto (2019), J. Acoust. Soc. Am. 146(3):2104-2112.
"""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Ground-truth wreck site & TR-1700 engineering specifications
# ---------------------------------------------------------------------------
# Armada Argentina / Ocean Infinity discovery (16 Nov 2018 23:50 ART / 17 Nov 02:50 UTC)
# 45°56'59"S, 59°46'22"W
WRECK_LAT = -(45.0 + 56.0 / 60.0 + 59.0 / 3600.0)  # -45.949722222...
WRECK_LON = -(59.0 + 46.0 / 60.0 + 22.0 / 3600.0)  # -59.772777777...

WRECK_DEPTH_ARMADA_M = 907.0
WRECK_DEPTH_OI_PRESS_M = 920.0
WRECK_DEPTH_ROV_MIN_M = 940.39  # ROV HD35 Plate A (proa), Bicameral Annex II p. 163
WRECK_DEPTH_ROV_MAX_M = 946.83  # ROV HD35 Plate B (hélice), Bicameral Annex II p. 161

# TR-1700 (ARA San Juan S-42) nominal design specifications
TR1700_LENGTH_M = 65.93
TR1700_BEAM_M = 7.30
TR1700_SUBMERGED_DISPLACEMENT_M3 = 2264.0  # ~2,264 tonnes seawater ≈ 2,205-2,264 m^3
TR1700_TEST_DEPTH_M = 300.0
TR1700_PREC_DEPTH_LIMIT_2017_M = 100.0  # Informe Lezana, 20 Dec 2016
TR1700_SNORKEL_TEST_DEPTH_M = 630.0  # 62.5 bar double-flap test (Bicameral p. 32)
TR1700_CRUSH_DEPTH_RANGE_M = (550.0, 750.0)  # HY-80 ~33 mm plate, Bicameral p. 30
TR1700_COMPRESSIBLE_AIR_RANGE_M3 = (900.0, 1300.0)  # Pressure hull free internal air
DEBRIS_FIELD_M = (80.0, 100.0)  # Observed compact debris field (Bicameral p. 40)

# Reference geographic points
MAR_DEL_PLATA_LAT, MAR_DEL_PLATA_LON = -38.0370, -57.5300  # Base Naval Mar del Plata
COMODORO_LAT, COMODORO_LON = -45.8641, -67.4966  # Comodoro Rivadavia
PORT_STANLEY_LAT, PORT_STANLEY_LON = -51.6930, -57.8570  # Puerto Argentino / Stanley

# Event origin times (UTC)
EVENT_ORIGIN_ISO_NIELSEN = "2017-11-15T13:51:00Z"
EVENT_ORIGIN_ISO_VERGOZ = "2017-11-15T13:51:05Z"  # ±9 s
DEC01_ORIGIN_ISO_VERGOZ = "2017-12-01T20:04:30Z"  # ±14 s (aircraft drop 20:04 UTC)
DEC01_ORIGIN_ISO_NIELSEN = "2017-12-01T20:04:55Z"

# December 1, 2017 Mk 54 depth charge calibration explosion (Nielsen / Heyburn Table 1)
DEC01_LAT = -(45.0 + 40.0 / 60.0)  # -45.666667 (45°40.0'S)
DEC01_LON = -(59.0 + 24.90 / 60.0)  # -59.415000 (59°24.90'W)
DEC01_CHARGE_MASS_VARIANTS_KG = {
    "Nielsen et al. (2020) TNT eq.": 102.0,
    "Vergoz et al. (2021) TNT eq.": 108.0,
    "Heyburn et al. (2020) raw 250 lb Torpex": 113.4,
}
DEC01_BUBBLE_PULSES_MS = (454.0, 861.0, 1243.0)  # Vergoz et al. (2021), ±1 ms on 1st


@dataclass(frozen=True)
class PositionRecord:
    key: str
    category: str  # "reported_fix", "dead_reckoning", "acoustic_fix", "calibration", "artifact"
    label: str
    lat: float
    lon: float
    time_utc: str
    hours_before_implosion: float | None
    uncertainty_note: str
    source: str


# Reconciled position fixes & acoustic localizations
POSITION_RECORDS: tuple[PositionRecord, ...] = (
    PositionRecord(
        key="fix_oral_0242z",
        category="reported_fix",
        label="Llamada #1 falla baterías (23:42 ART)",
        lat=-(46.0 + 45.4 / 60.0),
        lon=-(60.0 + 8.5 / 60.0),
        time_utc="2017-11-15T02:42:00Z",
        hours_before_implosion=11.1514,
        uncertainty_note="Posición oral en superficie (080°, 5 kn)",
        source="Comisión Bicameral 2019, Anexo I p. 146",
    ),
    PositionRecord(
        key="fix_gps_0328z",
        category="reported_fix",
        label="Posición GPS rectificada (00:28 ART)",
        lat=-(46.0 + 47.75 / 60.0),
        lon=-(60.0 + 8.88 / 60.0),
        time_utc="2017-11-15T03:28:00Z",
        hours_before_implosion=10.3847,
        uncertainty_note="Fix GPS directo en superficie",
        source="Comisión Bicameral 2019, Anexo I p. 148",
    ),
    PositionRecord(
        key="fix_submiss_0330z",
        category="reported_fix",
        label="Cable SUBMISS MHB-04 (00:30 ART)",
        lat=-(46.0 + 44.0 / 60.0),
        lon=-(60.0 + 8.0 / 60.0),
        time_utc="2017-11-15T03:30:00Z",
        hours_before_implosion=10.3514,
        uncertainty_note="Redondeo/corrimiento ~6.9 km N respecto a GPS 00:28",
        source="Mensaje naval COFS MHB-04 PLAN SARSUB (16/11/2017)",
    ),
    PositionRecord(
        key="fix_submiss_dr_1030z",
        category="dead_reckoning",
        label="Estima SUBMISS (07:30 ART)",
        lat=-(46.0 + 8.0 / 60.0),
        lon=-(59.0 + 54.0 / 60.0),
        time_utc="2017-11-15T10:30:00Z",
        hours_before_implosion=3.3514,
        uncertainty_note="Estima 7 h × 5 kn al 015° desde 46°44'S 60°08'W",
        source="Mensaje naval COFS MHB-04 PLAN SARSUB (16/11/2017)",
    ),
    PositionRecord(
        key="artifact_media_hybrid",
        category="artifact",
        label="Variante prensa (híbrido lat 00:30 + lon 07:30)",
        lat=-(46.0 + 44.0 / 60.0),
        lon=-(59.0 + 54.0 / 60.0),
        time_utc="N/A",
        hours_before_implosion=None,
        uncertainty_note="Artefacto periodístico por mezcla de dos líneas del cable SUBMISS",
        source="Reconciliación documental sobre MHB-04",
    ),
    PositionRecord(
        key="ctbto_nov23",
        category="acoustic_fix",
        label="Anomalía hidroacústica CTBTO (23/11/2017)",
        lat=-46.12,
        lon=-59.69,
        time_utc="2017-11-15T13:51:00Z",
        hours_before_implosion=0.0,
        uncertainty_note="Elipse 90%: 487 × 22 km (~33,659 km²)",
        source="CTBTO Media Advisory (23/11/2017)",
    ),
    PositionRecord(
        key="rule_nov24",
        category="acoustic_fix",
        label="Estimación Bruce Rule (24/11/2017, no revisada)",
        lat=-(46.0 + 10.0 / 60.0),
        lon=-(59.0 + 42.0 / 60.0),
        time_utc="2017-11-15T13:58:00Z",
        hours_before_implosion=0.0,
        uncertainty_note="Origen +7 min tardío; sin elipse formal",
        source="Bruce Rule (ex-ONI, 24/11/2017; Bicameral p. 102)",
    ),
    PositionRecord(
        key="nielsen_hydro_trqa",
        category="acoustic_fix",
        label="Nielsen et al. (2020) H10N+H04S+IU.TRQA",
        lat=-46.1175,
        lon=-59.7257,
        time_utc="2017-11-15T13:51:00Z",
        hours_before_implosion=0.0,
        uncertainty_note="Elipse 90%: 19 × 12 km (748 km², az 137°)",
        source="Nielsen et al. (2020), PAGEOPH Table 1",
    ),
    PositionRecord(
        key="vergoz_joint",
        category="acoustic_fix",
        label="Vergoz et al. (2021) Inversión conjunta + reflectores",
        lat=-45.97,
        lon=-59.81,
        time_utc="2017-11-15T13:51:05Z",
        hours_before_implosion=0.0,
        uncertainty_note="Elipse 95%: ±29 × ±15 km (1,400 km²; mejora 100×)",
        source="Vergoz et al. (2021), PAGEOPH",
    ),
    PositionRecord(
        key="dec01_calibration",
        category="calibration",
        label="Carga de calibración Mk 54 (01/12/2017)",
        lat=DEC01_LAT,
        lon=DEC01_LON,
        time_utc="2017-12-01T20:04:30Z",
        hours_before_implosion=None,
        uncertainty_note="250 lb Torpex (~102-113 kg eq. TNT), prof. real 30-33 m",
        source="Nielsen et al. (2020) & Heyburn et al. (2020) Table 1",
    ),
)

# Exact published azimuthal cepstral delays (Vergoz et al. 2021, Tables 1 & 2)
# Columns: (arrival_id, station, path_label, emission_angle_deg, nov15_ms, dec01_ms_or_None)
VERGOZ_CEPSTRUM_TABLE: tuple[tuple[str, str, str, float, float, float | None], ...] = (
    ("5", "H10N", "Talud sudamericano (refr. Dall'Osto)", 20.0, 352.0, 454.0),
    ("8", "H10N", "Talud sudamericano (sector N)", 27.0, 354.0, 454.0),
    ("3", "H10N", "Islas Trindade y Martim Vaz", 55.0, 346.0, 454.0),
    ("1", "H10N", "Trayectoria directa HA10 (Ascensión)", 60.0, 345.0, 454.0),
    ("2", "H10N", "Monte submarino E de Elevación Río Grande", 66.0, 340.0, 454.0),
    ("14", "H10N", "Islas Georgias del Sur (W2)", 126.0, 314.0, 454.0),
    ("13", "H10N", "Islas Georgias del Sur (W1)", 127.0, 319.0, None),
    ("12", "H10N", "Black Rock (W de Georgias del Sur)", 130.0, 317.0, 454.0),
    ("1b", "H04S", "Trayectoria directa HA04 (Crozet)", 134.0, 315.0, 454.0),
)

# Physical constants
SEAWATER_DENSITY_KG_M3 = 1027.0
GRAVITY_M_S2 = 9.807
ATM_PRESSURE_PA = 101325.0
TNT_ENERGY_J_PER_KG = 4.184e6
SOFAR_SPEED_M_S = 1470.0  # Effective South Atlantic sound speed (Vergoz et al. 2021)
WILLIS_K_SI = 2.11  # s * m^(5/6) / kg^(1/3) for TNT in seawater
NAUTICAL_MILE_M = 1852.0
