# ARA *San Juan* (S-42) · Reconstrucción Geofísica, Sísmica y Batimétrica Abierta

**Español** · **English:** [`README.en.md`](README.en.md) · **Web interactiva:** [haraldshaw.github.io/ara-san-juan](https://haraldshaw.github.io/ara-san-juan/) *(código en [`docs/`](docs/index.html); local: `python3 -m http.server -d docs 8000`)*

El 15 de noviembre de 2017 a las **13:51 UTC** (10:51 ART), el submarino argentino **ARA *San Juan* (S-42)** implosionó en el talud continental patagónico, 599 km al este de Comodoro Rivadavia y 654 km al norte de las Islas Malvinas. Un año después, el 16 de noviembre de 2018 a las 23:50 ART, el buque *Seabed Constructor* (Ocean Infinity) confirmó el pecio en **`45°56′59″S, 59°46′22″W`**, dentro de un cañón submarino a más de 900 m de profundidad.

Este repositorio —inspirado en la metodología de investigación forense reproducible de [`byrohan/Vetamore`](https://github.com/byrohan/Vetamore)— reúne únicamente **datos científicos abiertos** (sismología EarthScope/IRIS, catálogo sísmico USGS, batimetría multihaz nativa NOAA NCEI, grillas y perfiles GMRT v4.5.1, reanálisis meteorológicos ECMWF ERA5-Ocean y CSIRO CAWCR WaveWatch III, y registros primarios publicados) para someter a **prueba cuantitativa y falsable** tres hipótesis:

- **H1 — Falla técnica e implosión hidrostática:** ingreso de agua por snorkel/válvula E-19 durante temporal → cortocircuito e incendio en Tanque de Baterías N.º 3 → pérdida de control tras inmersión → colapso secuencial del casco más allá de su profundidad de aplastamiento (~550–750 m).
- **H2 — Hundimiento por ataque externo / torpedo / explosivo ("¿lo hundieron?"):** detonación de ojiva explosiva (p. ej., torpedo pesado *Spearfish* británico o mina) o impacto externo.
- **H3 — Fallas institucionales, búsqueda y ocultamiento:** despliegue con mantenimiento vencido, errores/demoras en la comunicación del incendio y causas físicas vs. operativas del año que tardó el hallazgo.

**Conclusión principal:** cinco líneas independientes de datos crudos **falsean un ataque por torpedo o explosivo isotrópico detectable** y convergen sobre una **implosión hidrostática secuencial de dos compartimentos tras una falla interna documentada 11 horas antes**. Al mismo tiempo, la auditoría abierta revela **dos hallazgos poco o nada difundidos**: (1) una **onda *T* oceánica inconfundible en el sismómetro abierto de Isla Santa Elena (`II.SHEL`, a 5.988 km)** no reportada en los estudios hidroacústicos principales, y (2) el paso directo del **R/V *Atlantis* (`AT39-02C`) a solo 85,4 m horizontales por encima del pecio** en diciembre de 2017, cuyo relevamiento multihaz público explica físicamente por qué los sonares de superficie no lograron distinguirlo del cañón.

---

## 1. ¿Lo hundió un torpedo o fue una implosión? La prueba física

![Test cuantitativo entre implosión hidrostática (H1) y torpedo/explosivo externo (H2).](figures/sanjuan-implosion-vs-torpedo.png)

Tres líneas de observables físicos permiten distinguir un explosivo químico (torpedo/mina) de un colapso hidrostático del casco:

1. **Anisotropía cepstral frente a la bomba real del 1 de diciembre de 2017 (la firma decisiva):**
   - El **1 de diciembre de 2017** (`~20:04:30 UTC`), la Armada Argentina arrojó en la misma zona (`45°40,0′S, 59°24,90′W`, 42,0 km al NE del pecio) una **carga de profundidad real Mark 54** (250 lb Torpex ≈ 102–113 kg eq. TNT). En todos los azimuts medidos por los hidrófonos del CTBTO (Vergoz et al., 2021), esa explosión produjo **tres pulsos de burbuja estrictamente isotrópicos** (`454 ± 1 ms`, `861 ms` y `1.243 ms`), validando la ecuación de Willis-Cole exactamente en `30,1–31,8 m` de profundidad.
   - El evento del **15 de noviembre**, pese a tener mayor relación señal/ruido, mostró **un solo pico cepstral principal** cuyo retardo varía sistemáticamente con el azimut de emisión: **`354 ms`** hacia el NNE (`27°`, talud sudamericano) frente a **`314 ms`** hacia el ESE (`126°`, Georgias del Sur).
   - Ajustando libremente el modelo de doblete secuencial $\tau(\theta) = \delta t + (R/c)\cos(\theta - \theta_0)$ sobre los 9 azimuts publicados ([`results/physics_cepstrum.csv`](results/physics_cepstrum.csv)) **sin fijar la longitud del casco**, los datos exigen dos fuentes separadas **`R = 35,65 ± 1,97 m`** (mitad de los `65,93 m` de eslora del TR-1700; estabilidad *jackknife* `[34,56; 36,92] m`), desfasadas **`δt = 330,2 ± 3,2 ms`**, orientadas al norte (**`θ₀ = 004,1° ± 10,0°`**, compartimento de proa primero). Frente al modelo de explosión isotrópica, el error cae de `15,98 ms` a **`1,68 ms`** (**`R² = 0,9890`**, **`F(2,6) = 269,5`**, **`p = 1,33 × 10⁻⁶`**, **`ΔBIC = 36,2`**). Un torpedo pesado (ej. *Spearfish*, ~300 kg PBX ≈ 450 kg TNT a 40 m) habría generado un tren de burbujas isotrópico en **`~620 ms`**, no un doblete direccional de 36 m.
2. **Escaneo sísmico previo (10:00–13:50 UTC) — cero detonaciones previas ≥ ~105 kg TNT:**
   - Un ataque con torpedo previo a la implosión debería generar primero la detonación de la ojiva y luego el colapso del casco. La carga de calibración Mk 54 (~105 kg eq. TNT) del 1 de diciembre quedó registrada con claridad en el sismómetro abierto **`IU.TRQA`** (`0,26 nm`, `SNR = 4,90`, `Z = 12,4`) y en el pozo de 80 m **`II.EFI.00`** (`0,11 nm`, `SNR = 3,31`), alcanzando un puntaje de coincidencia pareada de **`3,14`** bajo la métrica exacta del escaneo conjunto.
   - El escaneo de coincidencia pareada **`II.EFI.00 + IU.TRQA.10`** (`3,5–5,0 Hz`, exigiendo retardo físico estricto `t_TRQA − t_EFI ∈ [15, 45] s`) entre las 10:00 y 13:50 UTC arrojó **cero eventos coincidentes** sobre el umbral calibrado de **`3,1`** (máximo previo `2,96 < 3,14`) antes del único evento del período a las `13:51:10 UTC` (`II.EFI.00 SNR = 5,53`, `IU.TRQA.10 SNR = 7,83` sobre mediana global de 4 h; compárese con `4,26` y `6,80` en ventana local de la Sección 4). Aunque el piso de ruido ambiental en `II.EFI.00` fue `~7%–15%` mayor el 15/11 que el 01/12 (compensado parcialmente por la mayor distancia del 01/12 en `+27 km`), un torpedo pesado (~300–500 kg eq. TNT) en esas casi 4 horas habría superado ampliamente ese umbral.
3. **Balance energético y falsación matemática del informe de Bruce Rule:**
   - El análisis no revisado de Bruce Rule (24/11/2017) —muy citado en prensa— estimó **`5.700 kg TNT` a `388 m`** (`4,01 MPa`), con hora de origen `13:58 UTC` (+7 min tardía) y burbuja de `4,4 Hz`. Físicamente, liberar `5.700 kg TNT` (`23,85 GJ`) por trabajo hidrostático $P \cdot V_{\text{aire}}$ a `388 m` exigiría **`5.949 m³`** de aire comprimible: **`2,63×` el desplazamiento sumergido total** del ARA *San Juan* (`2.264 m³`).
   - En contraste, la energía acústica radiada medida por Heyburn et al. (2020) (**`~428 kg eq. TNT`**) corresponde a una eficiencia de radiación acústica de **`18%–35%`** sobre el potencial hidrostático real del casco (`900–1.300 m³` de aire a la profundidad estructural de colapso TR-1700 de **`550–750 m`**), compatible además con un campo de restos compacto de **`80 × 100 m`** y el colapso uniforme hacia adentro sin orificios de penetración documentado por el ROV `HD35`.

> **Límite honesto de la evidencia abierta:** la geofísica pública **falsea un torpedo o explosivo isotrópico ≥ ~105 kg TNT**, pero **no puede probar atribución estatal ni descartar al 100% un contacto mecánico silencioso** (sin explosivo) que hubiera inducido pérdida de control seguida de implosión, cuestión que solo un peritaje metalúrgico directo sobre el casco podría cerrar definitivamente. Sin embargo, como muestran las secciones 2 y 3, **no hace falta invocar ningún agente externo** para explicar la falla.

---

## 2. Cinemática: 98 km en rumbo directo a Mar del Plata

![Reconciliación geodésica de posiciones reportadas, estima de dos tramos y localizaciones acústicas.](figures/sanjuan-kinematics.png)

Reconciliando el **Anexo I del Informe Final de la Comisión Bicameral (2019)** con el mensaje naval **`MHB-04 PLAN SARSUB` (SUBMISS)** se resuelven todas las variantes de "última posición" publicadas en prensa (por ejemplo, `46°44′S, 59°54′W` es un artefacto periodístico que mezcla la latitud de las 00:30 con la longitud de la estima de las 07:30; ver [`results/positions.csv`](results/positions.csv)).

- Partiendo del **fix GPS directo de las 00:28 ART (`03:28 UTC`)** en **`46°47,75′S, 60°08,88′W`**, el pecio se encuentra a **`98,38 km` (`53,12 mn`)** al **`017,2°`**, lo que exige una velocidad media de **`5,12 nudos`** durante las `10,38 h` hasta la implosión.
- Propagando sobre WGS84 la derrota exacta declarada por el comandante (**`080°` a `5 kn`** en superficie cargando aire y luego giro al **`015°` a `5 kn`** tras sumergirse, sumando una corriente de Malvinas de `0,5 kn` hacia el `018°`), la estima termina a solo **`4,9 km` del pecio** (`7,0 km` sin corriente).
- Desde la estima SUBMISS de las 07:30 ART (`46°08′S, 59°54′W`) al pecio hay **`22,66 km`**, equivalentes a **`3,65 kn`** durante las últimas `3 h 21 min`. El pecio yace **`654 km` (`353 mn`) al norte de Puerto Argentino / Stanley** —muy por fuera de la zona de exclusión de 150 mn— y alineado sobre el regreso directo hacia Mar del Plata (`898 km` NNE, az. `013°`).

---

## 3. Verificación meteorológica independiente del temporal

![Doble reanálisis meteorológico y de oleaje (ERA5-Ocean vs. CSIRO CAWCR WaveWatch III) del 14 al 16 de noviembre de 2017.](figures/sanjuan-storm.png)

Dos reanálisis oceánicos y atmosféricos independientes —**ECMWF ERA5 / ERA5-Ocean** y **CSIRO CAWCR WaveWatch III** (forzado por NCEP CFSR)— coinciden estrechamente a lo largo de las 72 horas del 14 al 16 de noviembre de 2017 (**`r = 0,978`**, `RMSE = 0,27 m` en altura significativa de ola $H_s$; **`r = 0,957`**, `RMSE = 2,96 kn` en viento a 10 m; [`results/storm_nov2017.csv`](results/storm_nov2017.csv)):

- Un ciclón extratropical descendió hasta **`994,1 hPa`** (`14 Nov 21:00 UTC`), con vientos sostenidos de **`32–36 kn`** y ráfagas de **`44,9 kn`** (`15 Nov 01:00 UTC`) en la zona de reporte.
- La altura significativa de ola creció durante toda la ventana de snorkel e ingreso de agua (`~22:00–02:42 UTC`, antes de la primera llamada de incendio a las `02:42 UTC`) y culminó inmediatamente después (`03:00–05:00 UTC`) en **`H_s = 4,82 m`** (ERA5-Ocean) y **`5,06 m`** (CAWCR WW3, dominado por un mar de viento local muy empinado de **`4,97 m`**, $T_p = 10,2\text{ s}$). Bajo estadística de Rayleigh, eso implica **`H₁/₁₀ = 6,1–6,4 m`** y olas máximas de **`7,6–8,0 m`** en una ventana de 20 minutos de snorkel, corroborando el "Mar 6 / olas de 5–7 m y vientos de 40 kn" reportado antes del cortocircuito en el Tanque de Baterías N.º 3 (sumado al antecedente documentado en julio de 2017 de filtración en la válvula Eco-19 que nunca fue recorrida).

---

## 4. Hallazgo sísmico en datos abiertos: Isla Santa Elena (`II.SHEL`) y control negativo

![Evidencia sísmica abierta EarthScope/IRIS: onda T confirmada en II.SHEL (5.988 km), ondas corporales Pn/Pg en IU.TRQA e II.EFI, control negativo de 8 días y corredor batimétrico SOFAR.](figures/sanjuan-seismic.png)

Los hidrófonos del CTBTO (`HA10` Ascensión y `HA04` Crozet) son de acceso restringido a Estados signatarios, pero el escaneo de estaciones sísmicas abiertas de **EarthScope/IRIS** (con verificación obligatoria contra el catálogo sísmico **USGS** y controles negativos multi-día; [`results/seismic_detections.csv`](results/seismic_detections.csv)) confirmó **tres estaciones reales**:

1. **Hallazgo en datos abiertos — `II.SHEL` (Isla Santa Elena, `5.987,8 km`, az. `74,7°`):** una onda *T* oceánica compacta (~25 s) arriba a las **`14:58:42,69 UTC`** ($V_{\text{app}} = \mathbf{1,4757\text{ km/s}}$ tomando el origen `13:51:05 UTC` de Vergoz et al., 2021), registrada simultáneamente en los 3 ejes de **ambos sensores independientes** (pozo profundo de 60 m `00` con `SNR 3C = 8,71` y posthole `10` de 5,8 m con `SNR 3C = 9,41`, `PGV = 489 nm/s`, pico espectral **`+21,3 dB` en `3,75 Hz`**; razón pozo/superficie `0,85`). Bajo la métrica unificada 1C BHZ (`2–9 Hz`, `±90 s`), aprobó un **control negativo de 8 días + 01 Dic** (`SNR = 9,22`, `Z = 41,4` el 15/11 frente a `1,22–3,38` en los 7 días de control y `1,84` en la carga del 01/12) y coincide con el arribo publicado en `HA10N` (`14:59:18 UTC`) descontando el desfasaje geodésico de `35,8 s` (`52,8 km / 1,476 km/s`) a **`~0,5 s`**.
   - **Por qué Santa Elena sí y Ascensión no:** nuestros perfiles geodésicos en GMRT ([`results/sofar_profiles.csv`](results/sofar_profiles.csv)) muestran que el corredor a `II.SHEL` (`az. 74,7°`) tiene **`0,00% < 1.000 m`** (profundidad mínima oceánica `-1.175,8 m`), esquivando por el sur la **Elevación de Río Grande (`-714,5 m` en el corredor de `HA10N`, `az. 60,2°`, contiguo a `II.ASCN`)**, donde Vergoz et al. (2021) modelaron ~20 dB de pérdida por dispersión batimétrica.
   - En `II.SHEL` (calibrada 3C `2,5–6,5 Hz`), la carga Mk 54 del 1 de diciembre queda enterrada bajo el ruido (`SNR 3C = 1,55`), estableciendo por sustracción en cuadratura de fondo en ambos eventos que la implosión del 15 de noviembre radió **`≥ 6,1×` más amplitud (`6,05×`, energía `≥ 36,6×`) en `2,5–6,5 Hz`** que una carga somera de ~105 kg TNT (atenuada en baja frecuencia por el efecto espejo de Lloyd).
2. **Reproducción exacta de ondas corporales `Pn/Pg` (`3,5–5,0 Hz`) en `IU.TRQA` (`895,4 km`) e `II.EFI.00` (`648,9 km`, pozo 80 m):**
   - `IU.TRQA.10`: `Pn` del 15/11 a las `13:53:14,4 UTC` (`A_Z = 0,50 nm`, polarización radial `R/T = 4,0`, `SNR = 6,80`) y `Pn` del 01/12 a las `20:06:27,3 UTC` (**`A_Z = 0,26 nm`**, calco exacto de Heyburn et al. 2020, `SNR = 4,90`), contra `0,08 nm` (`SNR = 1,39`) el 14/11.
   - `II.EFI.00`: `Pn/Pg` del 15/11 en ambos sensores (`13:52:59,2 UTC`, `A_Z = 0,25 nm` pozo 80 m, `SNR = 4,26`; `0,35 nm` posthole). Sus trayectorias SOFAR están bloqueadas por la plataforma `< 200 m`, por lo que solo captan ondas corporales.
3. **Falsos positivos cazados por controles:** en `II.SUR` (Sutherland, Sudáfrica), un pico aparente de `Z = 31,4` (`15:09:21 UTC`) se repitió **idéntico y más fuerte (`SNR = 19,44`)** el 14 de noviembre a la misma hora (voladura minera programada a las 17:09 SAST). Además, el catálogo USGS del 1 de diciembre muestra un sismo **`M 4,6` en la Dorsal de Chile Occidental (`20:02:18,55 UTC`)** cuya onda *T* contamina la ventana de Juan Fernández (`C1.VA04` / `H03S`).

---

## 5. El cañón submarino: el *R/V Atlantis* pasó a 85 m del pecio en 2017

![Batimetría multihaz nativa NOAA NCEI (AT39-02C), geometría del cañón, trazado de rayos 3D de sombras de sonar y salto de resolución hacia el AUV Hugin 6000.](figures/sanjuan-canyon-sonar.png)

Al auditar la procedencia de la batimetría pública alrededor del pecio surgieron tres hechos clave ([`results/atlantis_passes.csv`](results/atlantis_passes.csv), [`results/canyon_sonar.csv`](results/canyon_sonar.csv)):

1. **Desplazamiento en GMRT vs. multihaz nativo NOAA NCEI:** GMRT v4.5.1 solo incorporó la pierna `AT39-02A` del **R/V *Atlantis*** (que termina `3,0 km` al sur del pecio) y rellenó la zona del pecio con fondo GEBCO 15″ desplazado **`391 m` hacia el SE** (`300 m E, 250 m S`; profundidad `-901,7 m`, ubicando falsamente el pecio a media ladera). Sin embargo, el mosaico crudo público de **NOAA NCEI (`multibeam_mosaic_raw`, `AT39-02B/C`)** contiene las piernas de diciembre de 2017 del *R/V Atlantis* —incluyendo **`AT39-02C` pasando a `85,4 m` horizontales (`5,2°` off-nadir a `932 m`, 12 segmentos `< 1 km`) directamente por encima del ARA *San Juan***— y sitúa el pecio **exacto en el piso del cañón a `-932,3 m`** (vaguada `-934,4 m`, relieve local `89,7 m`, complejo de cañones a 3 km `171,2 m`, pendientes hasta `24,6°`). Esta profundidad explica la brecha entre los `907 m` comunicados por prensa y la telemetría cruda del **ROV `HD35` (`940,39–946,83 m`)** impresa en las fotos oficiales del Anexo II de la Comisión Bicameral.
2. **Por qué el *Atlantis* no lo vio pese a pasar 85 m por arriba:** el trazado de rayos 3D de paso métrico fijo sobre el DEM real prueba que el multihaz de superficie (`z = 0 m`) opera libre de sombra geométrica macroscópica en su banda de trabajo (`0,0%` a `≥ 30°` rasantes), pero fracasa por **dilución de huella de haz**: incluso casi en el nadir (`5,2°` a `932,3 m`), un haz `1°×1°` del Kongsberg EM122 cubre **`16,3 × 16,4 m` (`268,1 m²`, `2,25×` más ancho que la manga de `7,3 m`)**, diluyendo un casco equivalente en un resalto teórico máximo de **`2,45 m`**, por debajo del ruido empírico de solape nativo del propio EM122 (**`3,86 m` RMSE** sobre `102.458` celdas nativas solapadas de `AT39-02A`).
3. **Por qué ganó el AUV Hugin 6000:** evaluado sin recorte de borde sobre el DEM completo de `±6 km`, un sonar lateral remolcado sobre la meseta (`+50 m` sobre el borde) pierde **`24,5%`** del piso del cañón en sombra geométrica a `7°` rasantes (**`50,0%`** a `5°`, **`76,9%`** a `3°`; GMRT/GEBCO suavizado subestima esta sombra `3,2×` a `7°`). Al descender siguiendo el terreno (`+60 m` locales), el AUV **Hugin 6000** reduce la sombra a `7°` en **`9,3×`** (`2,6%`) y su sonar de apertura sintética **HISAS 1030 (`0,04 × 0,04 m`)** logra un salto de resolución de **`410×` lineal (`167.587×` en área)** frente al EM122 de superficie.

---

## 6. Matriz consolidada de hipótesis

Ver tabla completa generada dinámicamente en [`results/hypotheses_matrix.csv`](results/hypotheses_matrix.csv):

| Hipótesis | Balance frente a los datos abiertos |
| :--- | :--- |
| **H1 · Falla técnica (E-19 / baterías) + implosión hidrostática** | **Sólidamente corroborada** por cinco líneas independientes: temporal ERA5/CAWCR exacto en la noche del incendio, cinemática 080°→015° a 4,9 km del pecio, anisotropía cepstral de doblete (`R = 35,65 m`, `p = 1,3×10⁻⁶`), ausencia de eventos previos `10:00–13:50Z`, y deformación hacia adentro en ROV. |
| **H2 · Hundimiento por torpedo / explosivo externo ("¿lo hundieron?")** | **Falseada para cualquier explosivo detectable (≥ ~105 kg TNT):** contradicha por la anisotropía de doblete (frente a la isotropía + 3 armónicos de la Mk 54 del 01/12), el escaneo previo en cero en `II.EFI.00 + IU.TRQA.10`, la ruta 654 km al norte de Malvinas y la ausencia de perforaciones en el casco. *Límite:* los datos geofísicos abiertos no pueden descartar al 100% un contacto mecánico silencioso sin peritaje metalúrgico. |
| **H3 · Negligencia institucional y demoras en el hallazgo** | **Parcialmente corroborada en lo documental, matizada en lo físico:** el Informe Bicameral documentó >44 meses sin dique seco, la falla previa sin reparar de la E-19 (jul. 2017) y el ocultamiento inicial del incendio; en paralelo, la física de huella EM122 y sombras del cañón sí explica por qué los buques de superficie de 2017 fallaron incluso pasando a 85 m del pecio (más allá de las controversias judiciales por el contacto *Cabo de Hornos* del 5/12/2017). |

---

[Reproducir todo el análisis](analysis/README.md) · [Explorador Web Interactivo (`docs/`)](docs/index.html) · [English README](README.en.md) · [Posiciones reconciliadas](results/positions.csv) · [Detecciones sísmicas](results/seismic_detections.csv) · [Ajuste cepstral](results/physics_cepstrum.csv) · [Pasadas del *Atlantis*](results/atlantis_passes.csv) · [Manifiesto SHA-256](results/sources.sha256) · [Licencia MIT](LICENSE)

Datos públicos de [EarthScope/IRIS FDSN](https://service.earthscope.org/), [USGS](https://earthquake.usgs.gov/), [NOAA NCEI Multibeam](https://www.ncei.noaa.gov/), [GMRT v4.5.1](https://www.gmrt.org/), [Open-Meteo / ECMWF ERA5](https://open-meteo.com/), [CSIRO CAWCR WaveWatch III](https://data-cbr.csiro.au/), y fuentes primarias citadas (Comisión Bicameral 2019; Vergoz et al. 2021; Nielsen et al. 2020; Heyburn et al. 2020; Dall'Osto 2019; Prario et al. 2022/2023). Solo para fines de investigación científica reproducible.
