# Reproducción del análisis del ARA *San Juan* (S-42)

Ejecutar desde la raíz del repositorio. El pipeline descarga de forma serial los 54 archivos de fuentes públicas abiertas (~55 MB totales en `cache/`, ignorado por Git), calcula todos los modelos y verificación estadística, escribe 8 tablas CSV más el manifiesto [`results/sources.sha256`](../results/sources.sha256) y regenera las 5 láminas PNG en [`figures/`](../figures). Probado en Python 3.13.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s analysis -v
.venv/bin/python analysis/run.py
```

*(Nota para sistemas NixOS: si los wheels binarios de `numpy`/`scipy` requieren `libstdc++.so.6` y `libz.so.1`, exportar `LD_LIBRARY_PATH` apuntando a `gcc-lib/lib` y `zlib/lib` en `/nix/store`, o usar un `nix-shell` con los paquetes de Python.)*

## Módulos de `analysis/`

| Archivo | Función |
| :--- | :--- |
| [`constants.py`](constants.py) | Coordenadas primarias, timestamps UTC/ART, parámetros del TR-1700 y tabla cepstral de Vergoz et al. (2021) con citas exactas. |
| [`fetch.py`](fetch.py) | Descargador serial con reintentos, caché local y verificación SHA-256 de NOAA NCEI, GMRT, Open-Meteo ERA5/ERA5-Ocean, CSIRO CAWCR WW3, USGS y EarthScope/IRIS FDSN. |
| [`kinematics.py`](kinematics.py) | Geodesia WGS84, reconciliación de fixes (00:28 GPS, cable `MHB-04` SUBMISS, localizaciones acústicas) y propagación de estima de dos tramos (`080° → 015°`) + corriente de Malvinas. |
| [`weather.py`](weather.py) | Validación cruzada horaria ERA5-Ocean vs. CSIRO CAWCR WW3 (`72/72` h) y estadística extrema de Rayleigh ($H_{1/10}$, $H_{\max}$). |
| [`bathymetry.py`](bathymetry.py) | Auditoría de registro NCEI EM122 vs. GMRT/GEBCO, morfología del cañón detendenciada por plano de bordes, trazado de rayos 3D de sombras de sonar, huella de haz del R/V *Atlantis* y 9 perfiles geodésicos SOFAR (incluyendo `II.SHEL`). |
| [`seismic.py`](seismic.py) | Deconvolución instrumental (StationXML) y rotación Z-R-T en MiniSEED reales: onda *T* en `II.SHEL` (pozo `00` + `10`, control de 8 días, 01 Dic), ondas `Pn/Pg` `3,5–5,0 Hz` en `IU.TRQA` e `II.EFI.00`, escaneo conjunto H2 (`10:00–13:55 UTC`), y falsos positivos de control (`II.SUR`, sismo USGS Chile). |
| [`physics.py`](physics.py) | Ajuste no lineal libre + test F + ΔBIC + *jackknife* de la anisotropía cepstral, ecuación de burbuja Willis-Cole (validación 01 Dic y torpedos), balance hidrostático $P \cdot V_{\text{aire}}$ (falsación de Bruce Rule) y dispersión gravitacional de restos. |
| [`figures.py`](figures.py) | Generación de las 5 láminas PNG finales en [`figures/`](../figures). |
| [`run.py`](run.py) | Orquestador único reproducible. |
| `test_*.py` | 17 pruebas unitarias rápidas (<0,1 s) sobre geodesia, física de doblete/Willis-Cole, trazado de rayos 3D, Rayleigh y DSP sísmico. |

## Criterios metodológicos y salvedades

1. **Controles negativos obligatorios:** ninguna detección sísmica se acepta por un pico aislado. Se verifica contra catálogo sísmico USGS, día control (14/11/2017), control de 8 días (incluyendo miércoles adyacentes en `II.SHEL`), y sensores co-localizados en pozo profundo vs. superficie (`II.SHEL.00` 60 m, `II.EFI.00` 80 m).
2. **Fuentes no públicas declaradas:** las formas de onda crudas de los hidrófonos CTBTO (`HA10`, `HA04`) y el sonar/video crudo de Ocean Infinity no son de acceso público; el análisis los incorpora únicamente a través de los parámetros y mediciones citados en literatura revisada por pares (Vergoz et al., 2021; Nielsen et al., 2020; Heyburn et al., 2020; Prario et al., 2022/2023) y en el Informe Final de la Comisión Bicameral (2019).
3. **Diferencia entre energía potencial y radiada:** las simulaciones distinguen explícitamente la energía potencial hidrostática total ($E_{\text{pot}} = P \Delta V$) de la energía acústica radiada en campo lejano (~18%–35% de $E_{\text{pot}}$).
