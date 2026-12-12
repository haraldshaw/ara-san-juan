# ARA *San Juan* (S-42) · Open Geophysical, Seismic & Bathymetric Reconstruction

**Español:** [`README.md`](README.md) · **English** · **Interactive Web Explorer:** [haraldshaw.github.io/ara-san-juan](https://haraldshaw.github.io/ara-san-juan/) *(source in [`docs/`](docs/index.html); serve locally with `python3 -m http.server -d docs 8000`)*

On November 15, 2017 at **13:51 UTC** (10:51 ART), the Argentine Navy submarine **ARA *San Juan* (S-42)** imploded along the Patagonian continental slope, 599 km east of Comodoro Rivadavia and 654 km north of the Falkland/Malvinas Islands. One year later, on November 16, 2018 at 23:50 ART, R/V *Seabed Constructor* (Ocean Infinity) confirmed the wreck at **`45°56′59″S, 59°46′22″W`** inside a submarine canyon over 900 m deep.

This repository — inspired by the reproducible forensic workflow of [`byrohan/Vetamore`](https://github.com/byrohan/Vetamore) — relies strictly on **open scientific data** (EarthScope/IRIS seismology, USGS ComCat, raw NOAA NCEI multibeam sonar, GMRT v4.5.1 grids/profiles, ECMWF ERA5-Ocean and CSIRO CAWCR WaveWatch III reanalyses, plus cited primary records) to run **quantitative, falsifiable tests** on three competing hypotheses:

- **H1 — Technical failure & hydrostatic implosion:** seawater ingress through snorkel/valve E-19 during a severe storm → Battery Tank No. 3 short circuit & fire → loss of control after submerging → sequential hull collapse past TR-1700 crush depth (~550–750 m).
- **H2 — External attack / torpedo / explosive ("Was it sunk?"):** detonation of an external warhead (e.g., heavyweight *Spearfish* torpedo or mine) or hostile strike.
- **H3 — Institutional, maintenance, and search failures:** overdue dry-dock maintenance, communication delays regarding the battery fire, and physical vs. operational causes of the one-year search.

**Main conclusion:** five independent lines of open data **falsify a detectable isotropic torpedo or explosive blast (≥ ~105 kg TNT)** and converge on a **sequential two-compartment hydrostatic implosion following an internal failure reported 11 hours earlier**. The open-data audit also exposes **two under-reported findings**: (1) an unmistakable **oceanic *T*-phase at the open St. Helena Island seismometer (`II.SHEL`, 5,988 km away)** omitted from the main hydroacoustic papers, and (2) **R/V *Atlantis* (`AT39-02C`) sailing directly 85.4 m over the wreck** in December 2017, whose raw public multibeam mosaic explains physically why 2017 surface sonars could not resolve the hull.

---

## 1. Implosion vs. Torpedo: The Physical Proof

![Quantitative test between hydrostatic implosion (H1) and external torpedo/explosive (H2).](figures/sanjuan-implosion-vs-torpedo.png)

Three physical observables separate a chemical underwater explosive from a hydrostatic hull collapse:

1. **Azimuthal cepstral anisotropy vs. the real Dec 1, 2017 depth charge (decisive signature):**
   - On **December 1, 2017** (`~20:04:30 UTC`), the Argentine Navy dropped a real **Mark 54 depth charge** (250 lb Torpex ≈ 102–113 kg TNT eq.) in the same area (`45°40.0′S, 59°24.90′W`, 42.0 km NE of the wreck). Across every azimuth recorded by CTBTO hydrophones (Vergoz et al., 2021), that explosion produced **three strictly isotropic bubble pulses** (`454 ± 1 ms`, `861 ms`, `1,243 ms`), matching the Willis-Cole equation at `30.1–31.8 m` depth.
   - Despite higher SNR, the **November 15** event exhibited **one dominant cepstral peak** whose delay shifts smoothly with emission azimuth: **`354 ms`** toward the NNE (`27°`, South American slope) versus **`314 ms`** toward the ESE (`126°`, South Georgia).
   - A free 3-parameter nonlinear fit $\tau(\theta) = \delta t + (R/c)\cos(\theta - \theta_0)$ across all 9 published azimuths ([`results/physics_cepstrum.csv`](results/physics_cepstrum.csv)) **without constraining hull length** recovers **`R = 35.65 ± 1.97 m`** (half the `65.93 m` TR-1700 hull; leave-one-out *jackknife* `[34.56, 36.92] m`), **`δt = 330.2 ± 3.2 ms`**, and bow heading **`θ₀ = 004.1° ± 10.0°`** (forward compartment collapsing first). Residual RMSE drops from `15.98 ms` (isotropic blast) to **`1.68 ms`** (**`R² = 0.9890`**, **`F(2,6) = 269.5`**, **`p = 1.33 × 10⁻⁶`**, **`ΔBIC = 36.2`**). A heavyweight torpedo (e.g., *Spearfish*, ~300 kg PBX ≈ 450 kg TNT at 40 m) would generate an isotropic bubble train near **`~620 ms`**, not a 36 m directional doublet.
2. **Pre-implosion regional seismic scan (10:00–13:50 UTC) — zero prior blasts ≥ ~105 kg TNT:**
   - A torpedo strike preceding collapse would generate an initial warhead detonation before implosion. The Dec 1 Mk 54 calibration charge (~105 kg TNT eq.) is clearly recorded on open **`IU.TRQA`** (`0.26 nm`, `SNR = 4.90`, `Z = 12.4`) and the 80 m borehole **`II.EFI.00`** (`0.11 nm`, `SNR = 3.31`), scoring **`3.14`** under our exact pairwise coincidence metric.
   - Scanning **`II.EFI.00 + IU.TRQA.10`** (`3.5–5.0 Hz`, enforcing exact physical travel-time lag `t_TRQA − t_EFI ∈ [15, 45] s`) across 10:00–13:50 UTC yields **zero coincident events** above the calibrated **`3.1`** threshold (maximum pre-13:50 score `2.96 < 3.14`) before the sole event at `13:51:10 UTC` (`II.EFI.00 SNR = 5.53`, `IU.TRQA.10 SNR = 7.83`). Ambient noise at `II.EFI.00` was ~7–15% higher on Nov 15 than Dec 1 (partially offset by Dec 1 being +27 km farther), leaving a ~300–500 kg heavyweight torpedo well above threshold.
3. **Energy budget & mathematical falsification of Bruce Rule's estimate:**
   - Bruce Rule's unreviewed note (Nov 24, 2017) claimed **`5,700 kg TNT` at `388 m`** (`4.01 MPa`), origin `13:58 UTC` (+7 min late). Releasing `5,700 kg TNT` (`23.85 GJ`) via hydrostatic work $P \cdot V_{\text{air}}$ at `388 m` requires **`5,949 m³`** of compressible air — **`2.63×` the entire submerged displacement** of the ARA *San Juan* (`2,264 m³`).
   - By contrast, Heyburn et al.'s (2020) peer-reviewed **`~428 kg TNT eq.`** radiated acoustic yield implies realistic **`18%–35%`** acoustic radiation efficiency on `900–1,300 m³` internal free air at TR-1700 crush depth (**`550–750 m`**), matching the compact **`80 × 100 m`** debris field and inward-crushed hull with zero blast perforations in ROV `HD35` imagery.

> **Honest evidentiary boundary:** open geophysics **falsifies an isotropic torpedo or explosive ≥ ~105 kg TNT**, but **cannot attribute state responsibility nor rule out 100% a silent non-explosive mechanical collision** without direct metallurgical examination of the hull. As Sections 2 and 3 show, no external agent is needed to explain the failure.

---

## 2. Kinematics: 98 km Straight Toward Mar del Plata

![WGS84 position reconciliation, two-leg dead reckoning, and acoustic localizations.](figures/sanjuan-kinematics.png)

Reconciling **Annex I of the Argentine Congressional Bicameral Report (2019)** with the leaked **`MHB-04 PLAN SARSUB` (SUBMISS)** naval cable resolves every press coordinate variant (e.g., `46°44′S, 59°54′W` is a media hybrid mixing the 00:30 latitude with the 07:30 DR longitude; see [`results/positions.csv`](results/positions.csv)):

- From the **00:28 ART (`03:28 UTC`) direct GPS fix** (`46°47.75′S, 60°08.88′W`), the wreck lies **`98.38 km` (`53.12 nm`)** at **`017.2°`**, requiring **`5.12 kn`** average speed over `10.38 h`.
- Propagating the commander's verbatim two-leg course (**`080°` @ `5 kn`** on the surface, turning to **`015°` @ `5 kn`** upon submerging, plus `0.5 kn` Malvinas Current toward `018°`) on WGS84 misses the wreck by only **`4.9 km`** (`7.0 km` with zero current).
- The wreck lies **`654 km` (`353 nm`) north of Port Stanley / Malvinas** — well outside the 150 nm zone — and squarely along the direct line home to Mar del Plata (`898 km`, bearing `013°`).

---

## 3. Dual-Reanalysis Storm Verification (Nov 14–16, 2017)

![Dual-reanalysis storm cross-validation: ECMWF ERA5-Ocean vs. CSIRO CAWCR WaveWatch III.](figures/sanjuan-storm.png)

Two independent ocean-atmosphere reanalyses — **ECMWF ERA5 / ERA5-Ocean** and **CSIRO CAWCR WaveWatch III** (NCEP CFSR-forced) — closely agree across all 72 hours (**`r = 0.978`**, `RMSE = 0.27 m` in significant wave height $H_s$; **`r = 0.957`**, `RMSE = 2.96 kn` in 10 m wind; [`results/storm_nov2017.csv`](results/storm_nov2017.csv)):

- An extratropical cyclone deepened to **`994.1 hPa`** (`14 Nov 21:00 UTC`), driving **`32–36 kn`** sustained winds and **`44.9 kn`** gusts (`15 Nov 01:00 UTC`).
- Significant wave height climbed throughout the snorkel/water-ingress window and peaked at `03:00–05:00 UTC` at **`H_s = 4.82 m`** (ERA5-Ocean) and **`5.06 m`** (CAWCR WW3, dominated by steep **`4.97 m`** wind sea, $T_p = 10.2\text{ s}$), corresponding to Rayleigh **`H₁/₁₀ = 6.1–6.4 m`** and expected 20-minute snorkel maxima **`7.6–8.0 m`** — matching the crew's "Sea State 6 / 5–7 m waves" report prior to the Battery Tank No. 3 fire.

---

## 4. Original Open-Seismic Finding: St. Helena Island (`II.SHEL`)

![Open EarthScope/IRIS seismology: confirmed II.SHEL T-phase (5,988 km), IU.TRQA/II.EFI body waves, 8-day control, and SOFAR bathymetry.](figures/sanjuan-seismic.png)

While CTBTO hydrophones (`HA10`, `HA04`) remain restricted, open **EarthScope/IRIS** waveforms audited against the **USGS** catalog and multi-day negative controls ([`results/seismic_detections.csv`](results/seismic_detections.csv)) confirm **three real stations**:

1. **Unreported open-data detection — `II.SHEL` (St. Helena Island, `5,987.8 km`, az. `74.7°`):** a compact ~25 s oceanic *T*-phase arrives at **`14:58:42.69 UTC`** ($V_{\text{app}} = \mathbf{1.4757\text{ km/s}}$ from Vergoz's `13:51:05Z` origin), confirmed on all 3 axes of **both co-located sensors** (60 m borehole `00` `3C SNR = 8.71`; 5.8 m posthole `10` `3C SNR = 9.41`, `PGV = 489 nm/s`, spectral peak **`+21.3 dB @ 3.75 Hz`**, borehole/posthole ratio `0.85`). Under the unified 1C BHZ metric (`2–9 Hz`, `±90 s`), it clears an **8-day + Dec 1 negative control** (`SNR = 9.22`, `Z = 41.4` on Nov 15 vs `1.22–3.38` on 7 control days and `1.84` on Dec 1) and matches `HA10N` (`14:59:18Z`) minus its `35.8 s` geodesic offset to **`~0.5 s`**.
   - **Why St. Helena heard it cleanly:** GMRT geodesic profiles ([`results/sofar_profiles.csv`](results/sofar_profiles.csv)) show `II.SHEL` (`az. 74.7°`) has **`0.00% < 1,000 m`** (min `-1,175.8 m`), passing south of the **Rio Grande Rise (`-714.5 m` along `HA10N` `az. 60.2°`)**. On `II.SHEL` (`3C 2.5–6.5 Hz`), Nov 15 radiated **`≥ 6.1×` more amplitude (`6.05×`, energy `≥ 36.6×`)** than the shallow Dec 1 Mk 54 charge (`3C SNR = 1.55`).
2. **Exact reproduction of regional `Pn/Pg` (`3.5–5.0 Hz`) body waves** on `IU.TRQA.10` (`895.4 km`: Nov 15 `0.50 nm`, `R/T = 4.0`, `SNR = 6.80`; Dec 1 `0.26 nm` exact match to Heyburn et al. 2020, `SNR = 4.90`) and `II.EFI.00` (`648.9 km`, 80 m borehole: Nov 15 `0.25 nm`, `SNR = 4.26`).
3. **Negative-control confounds exposed:** `II.SUR` (South Africa) shows a daily mine blast at `15:09:21 UTC` (`Nov 15 SNR 6.33`, `Nov 14 SNR 19.44`), and a USGS **`M 4.6` West Chile Rise quake (`20:02:18.55 UTC`)** on Dec 1 confounds the Pacific window (`C1.VA04`/`H03S`).

---

## 5. Submarine Canyon: R/V *Atlantis* Passed 85.4 m Overhead in 2017

![Raw NOAA NCEI EM122 bathymetry (AT39-02C), canyon geometry, 3D ray-cast sonar shadows, and Hugin 6000 AUV resolution leap.](figures/sanjuan-canyon-sonar.png)

Auditing public bathymetry around the wreck ([`results/atlantis_passes.csv`](results/atlantis_passes.csv), [`results/canyon_sonar.csv`](results/canyon_sonar.csv)) reveals:

1. **GMRT offset vs. raw NOAA NCEI multibeam:** GMRT v4.5.1 includes only `AT39-02A` (ending `3.0 km` south) and falls back to GEBCO 15″ shifted **`391 m SE`** (`-901.7 m`). Raw public **NOAA NCEI (`AT39-02C`, Dec 2017)** passes **`85.4 m`** (`5.2°` off-nadir, 12 segments `< 1 km`) directly over the wreck, placing it on the canyon floor at **`-932.3 m`** (trough `-934.4 m`, local relief `89.7 m`, 3 km relief `171.2 m`, max slope `24.6°`) — reconciling the `907 m` press figure with raw **ROV `HD35` depth stamps (`940.39–946.83 m`)** in Bicameral Annex II.
2. **Why *Atlantis* missed it at 85 m:** surface EM122 has `0.0%` macro shadow at `≥ 30°`, but fails via **beam-footprint dilution**: at `932.3 m`, a `1°×1°` beam covers **`16.3 × 16.4 m` (`268.1 m²`, `2.25×` the `7.3 m` beam)**, averaging the hull down to a **`2.45 m`** max bump — below the **`3.86 m` native overlap RMSE** across `102,458` cells.
3. **Why the Hugin 6000 AUV succeeded:** full-DEM (`±6 km`) 3D ray-casting shows plateau-towed side-scan sonar loses **`24.5%`** of the canyon floor at `7°` (`50.0%` at `5°`, `76.9%` at `3°`; GMRT underestimates this `3.2×`). Terrain-following Hugin 6000 AUVs cut `7°` shadowing **`9.3×`** (to **`2.6%`**) and achieve **`410×` linear (`167,587×` areal)** resolution with `4 cm` HISAS 1030 SAS.

---

## 6. Reproducing Everything & Interactive Web App

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s analysis -v
.venv/bin/python analysis/run.py --verify
python3 -m http.server -d docs 8000
# Before deploying GitHub Pages, stamp absolute https:// OpenGraph/Twitter image URLs:
.venv/bin/python analysis/run.py --verify --site-url https://<user>.github.io/<repo>
```

[Full technical guide (`analysis/README.md`)](analysis/README.md) · [Interactive Web Explorer (`docs/`)](docs/index.html) · [SHA-256 Source Manifest](results/sources.sha256) · [MIT License](LICENSE)

Public scientific datasets from [EarthScope/IRIS FDSN](https://service.earthscope.org/), [USGS](https://earthquake.usgs.gov/), [NOAA NCEI Multibeam](https://www.ncei.noaa.gov/), [GMRT v4.5.1](https://www.gmrt.org/), [Open-Meteo / ECMWF ERA5](https://open-meteo.com/), and [CSIRO CAWCR WaveWatch III](https://data-cbr.csiro.au/). For reproducible scientific analysis only.
