# Reproducción del análisis del ARA *San Juan* (S-42)

Ejecutar desde la raíz del repositorio. El pipeline descarga de forma serial los 54 archivos de fuentes públicas abiertas (**`~59,5 MB` / `56,7 MiB`** totales en `cache/`, ignorado por Git; ~3 minutos desde caché vacía), valida cada respuesta antes de guardarla, calcula todos los modelos y verificación estadística, escribe 8 tablas CSV más el manifiesto de procedencia [`results/sources.sha256`](../results/sources.sha256), regenera las 5 láminas PNG en [`figures/`](../figures) y exporta el paquete estático de la web bilingüe ([`docs/data.json`](../docs/data.json) + 4 clips de audio WAV reales en [`docs/audio/`](../docs/audio)). Probado en Python 3.13.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s analysis -v
.venv/bin/python analysis/run.py
# Verificación de integridad SHA-256 contra results/sources.sha256:
.venv/bin/python analysis/run.py --verify
# Abrir la web interactiva bilingüe localmente (o activar GitHub Pages en /docs):
python3 -m http.server -d docs 8000
# Al publicar en GitHub Pages, estampar las URL absolutas https:// de OpenGraph/Twitter:
.venv/bin/python analysis/run.py --verify --site-url https://<usuario>.github.io/<repo>
```

*(Nota para sistemas NixOS: si los wheels binarios de `numpy`/`scipy` requieren `libstdc++.so.6` y `libz.so.1`, exportar `LD_LIBRARY_PATH` apuntando a `gcc-lib/lib` y `zlib/lib` en `/nix/store`, o usar un `nix-shell` con los paquetes de Python.)*

## Módulos de `analysis/`

| Archivo | Función |
| :--- | :--- |
| [`constants.py`](constants.py) | Coordenadas primarias, timestamps UTC/ART, parámetros del TR-1700 y tabla cepstral de Vergoz et al. (2021) con citas exactas. |
| [`fetch.py`](fetch.py) | Descargador serial con reintentos, validación de payloads (rechaza errores JSON HTTP 200 y archivos truncados), renombrado atómico, caché local y verificación SHA-256 (`verify_manifest`). |
| [`kinematics.py`](kinematics.py) | Geodesia WGS84, reconciliación de fixes (00:28 GPS, cable `MHB-04` SUBMISS, localizaciones acústicas) y propagación de estima de dos tramos (`080° → 015°`) + corriente de Malvinas. |
| [`weather.py`](weather.py) | Validación cruzada horaria ERA5-Ocean vs. CSIRO CAWCR WW3 (`72/72` h) y estadística extrema de Rayleigh ($H_{1/10}$, $H_{\max}$). |
| [`bathymetry.py`](bathymetry.py) | Auditoría de registro NCEI EM122 vs. GMRT/GEBCO, morfología del cañón detendenciada por plano de bordes, trazado de rayos 3D de paso métrico fijo sin *clamping*, huella de haz del R/V *Atlantis* y 9 perfiles geodésicos SOFAR (incluyendo `II.SHEL`). |
| [`seismic.py`](seismic.py) | Deconvolución instrumental (StationXML) y rotación Z-R-T en MiniSEED reales: onda *T* en `II.SHEL` (pozo `00` + `10`, control unificado 1C de 8 días + 01 Dic, razón calibrada 3C), ondas `Pn/Pg` `3,5–5,0 Hz` en `IU.TRQA` e `II.EFI.00`, escaneo conjunto H2 con retardo pareado `15–45 s` calibrado con la Mk 54 del 01/12, y falsos positivos de control (`II.SUR`, sismo USGS Chile). |
| [`physics.py`](physics.py) | Ajuste no lineal libre + test F + ΔBIC + *jackknife* de la anisotropía cepstral, ecuación de burbuja Willis-Cole (validación 01 Dic y torpedos), balance hidrostático $P \cdot V_{\text{aire}}$ (falsación de Bruce Rule) y dispersión gravitacional de restos. |
| [`figures.py`](figures.py) | Generación de las 5 láminas PNG finales en [`figures/`](../figures). |
| [`web_export.py`](web_export.py) | Exportador determinista de [`docs/data.json`](../docs/data.json) / [`docs/data.js`](../docs/data.js) (JSON RFC 8259 estricto, grillas batimétricas, perfiles SOFAR preservando montes submarinos, trazas de *Atlantis* recortadas por Liang-Barsky), tarjeta social [`docs/og-preview.png`](../docs/og-preview.png) (`1200×630`) y 4 clips de audio WAV reales sonificados a 40× con ganancia pareada A/B (`II.SHEL` e `IU.TRQA`, 15 Nov vs. 01 Dic Mk 54). |
| [`run.py`](run.py) | Orquestador único reproducible (soporta `--verify`, con fallo cerrado si falta `results/sources.sha256` o si muta un archivo determinista —incluidos los grids NetCDF de GMRT—, distinguiendo únicamente las APIs con encabezados dinámicos: StationXML, USGS, Open-Meteo y CAWCR NetCDF4; soporta `--no-web` y `--site-url`). |
| `test_*.py` | 34 pruebas unitarias y de regresión rápidas (< 1 s, cero warnings) sobre validación de descargas/cabeceras binarias, geodesia, física de doblete/Willis-Cole, trazado de rayos 3D, coincidencia pareada 15–45 s, Rayleigh, DSP sísmico, sonificación WAV, tarjeta OpenGraph, validación CLI de `--site-url`, recorte de segmentos, contrato frontend ES/EN e invariantes negativos. |

## Criterios metodológicos y salvedades

1. **Controles negativos obligatorios:** ninguna detección sísmica se acepta por un pico aislado. Se verifica contra catálogo sísmico USGS, día control (14/11/2017), control unificado de 8 días + 01 Dic (incluyendo miércoles adyacentes en `II.SHEL`), y sensores co-localizados en pozo profundo vs. superficie (`II.SHEL.00` 60 m, `II.EFI.00` 80 m).
2. **Fuentes no públicas declaradas:** las formas de onda crudas de los hidrófonos CTBTO (`HA10`, `HA04`) y el sonar/video crudo de Ocean Infinity no son de acceso público; el análisis los incorpora únicamente a través de los parámetros y mediciones citados en literatura revisada por pares (Vergoz et al., 2021; Nielsen et al., 2020; Heyburn et al., 2020; Prario et al., 2022/2023) y en el Informe Final de la Comisión Bicameral (2019).
3. **Diferencia entre energía potencial y radiada:** las simulaciones distinguen explícitamente la energía potencial hidrostática total ($E_{\text{pot}} = P \Delta V$) de la energía acústica radiada en campo lejano (~18%–35% de $E_{\text{pot}}$).
