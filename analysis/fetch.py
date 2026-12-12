"""Serial public dataset fetcher with local caching and SHA-256 verification.

Downloads only open scientific datasets required to reproduce every table and
figure in this repository from scratch:
- NOAA NCEI Multibeam Bathymetry (R/V Atlantis AT39-02A/B/C EM122 Float32 mosaic + tracklines)
- GMRT v4.5.1 Bathymetry Grids (topo + topo-mask) & 9 basin-scale WGS84 geodesic profiles
- ECMWF ERA5 + ERA5-Ocean (Open-Meteo Archive & Marine) + CSIRO CAWCR WaveWatch III hindcast
- EarthScope/IRIS FDSN MiniSEED waveforms + StationXML responses (Nov 15, Dec 1, negative controls)
- USGS FDSN Earthquake Catalog GeoJSON (Nov 14, Nov 15, Dec 1)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import requests
from pyproj import Geod
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .constants import WRECK_LAT, WRECK_LON

CACHE = Path(os.getenv("ARSJ_CACHE", str(Path(__file__).resolve().parent.parent / "cache"))).resolve()
HEADERS = {"User-Agent": "ARA-San-Juan-Reproducible-Forensics/1.0"}
GEOD = Geod(ellps="WGS84")

session = requests.Session()
session.headers.update(HEADERS)
session.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=3,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504],
        )
    ),
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_url(rel_path: str, url: str, params: dict | None = None, timeout: int = 90) -> Path:
    """Download a public file serially into CACHE/rel_path if missing."""
    out = CACHE / rel_path
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.is_file() or out.stat().st_size == 0:
        tmp = out.with_suffix(out.suffix + ".part")
        time.sleep(0.3)
        print(f"Fetching {rel_path} ...", flush=True)
        with session.get(url, params=params, stream=True, timeout=(30, timeout)) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    if chunk:
                        f.write(chunk)
        if tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"Empty download for {rel_path}")
        tmp.rename(out)
    return out


def fetch_gmrt_profile(rel_path: str, stations: dict[str, dict]) -> Path:
    """Fetch chunked WGS84 geodesic bathymetry profiles from GMRT ProfileServer."""
    out = CACHE / rel_path
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and out.stat().st_size > 100:
        return out

    result = {}
    for code, st in stations.items():
        az12, az21, dist_m = GEOD.inv(WRECK_LON, WRECK_LAT, st["lon"], st["lat"])
        dist_km = dist_m / 1000.0
        n_chunks = max(2, int(math.ceil(dist_km / 750.0)))
        mids = GEOD.npts(WRECK_LON, WRECK_LAT, st["lon"], st["lat"], n_chunks - 1)
        endpoints = [(WRECK_LON, WRECK_LAT)] + list(mids) + [(st["lon"], st["lat"])]

        pts = []
        cum_m = 0.0
        for ci in range(len(endpoints) - 1):
            lon0, lat0 = endpoints[ci]
            lon1, lat1 = endpoints[ci + 1]
            bp = json.dumps(
                [[round(lon0, 6), round(lat0, 6)], [round(lon1, 6), round(lat1, 6)]],
                separators=(",", ":"),
            )
            r = session.get(
                "https://www.gmrt.org/services/ProfileServer",
                params={"boundspath": bp, "format": "json"},
                timeout=45,
            )
            r.raise_for_status()
            seg = r.json()
            seg_len = seg[-1][3] if seg else 0.0
            for row in seg[(0 if ci == 0 else 1) :]:
                pts.append([row[0], row[1], row[2], cum_m + row[3]])
            cum_m += seg_len

        result[code] = {
            "station": st["name"],
            "lat": st["lat"],
            "lon": st["lon"],
            "geodesic_km": dist_km,
            "azimuth_deg": az12 % 360.0,
            "back_azimuth_deg": az21 % 360.0,
            "points": pts,
        }
        time.sleep(0.2)

    out.write_text(json.dumps(result if len(result) > 1 else next(iter(result.values()))))
    return out


# Canonical public source registry used by analysis/run.py
BASIN_STATIONS_MAIN = {
    "HA10N": {"name": "CTBTO HA10N (Ascension N)", "lat": -7.846, "lon": -14.480},
    "HA10S": {"name": "CTBTO HA10S (Ascension S)", "lat": -8.941, "lon": -14.648},
    "HA04S": {"name": "CTBTO HA04S (Crozet S)", "lat": -46.430, "lon": 51.850},
    "IU_TRIS": {"name": "IU.TRIS (Tristan da Cunha)", "lat": -37.0681, "lon": -12.3152},
    "II_EFI": {"name": "II.EFI (East Falkland / Malvinas)", "lat": -51.6753, "lon": -58.0637},
    "IU_TRQA": {"name": "IU.TRQA (Tornquist, Argentina)", "lat": -38.0568, "lon": -61.9787},
    "AI_ORCD": {"name": "AI.ORCD (Orcadas, South Orkneys)", "lat": -60.7381, "lon": -44.7361},
    "AI_JUBA": {"name": "AI.JUBA (Carlini / King George Is.)", "lat": -62.2373, "lon": -58.6627},
}
BASIN_STATION_SHEL = {
    "II_SHEL": {"name": "II.SHEL (St. Helena Island)", "lat": -15.9594, "lon": -5.7455},
}

FDSN_DATA = "https://service.earthscope.org/fdsnws/dataselect/1/query"
FDSN_STA = "https://service.earthscope.org/fdsnws/station/1/query"
USGS_EQ = "https://earthquake.usgs.gov/fdsnws/event/1/query"


def prepare_all() -> list[Path]:
    """Download/verify all public source datasets and return ordered paths for SHA-256 manifest."""
    files: list[Path] = []

    # 1. Bathymetry: GMRT grids + NOAA NCEI EM122 Float32 mosaic + tracklines
    gmrt_grid = "https://www.gmrt.org/services/GridServer"
    files.append(
        fetch_url(
            "bathymetry/gmrt_canyon_topo.nc",
            gmrt_grid,
            {"west": -60.05, "east": -59.50, "south": -46.20, "north": -45.75, "resolution": "max", "format": "netcdf", "layer": "topo"},
        )
    )
    files.append(
        fetch_url(
            "bathymetry/gmrt_canyon_mask.nc",
            gmrt_grid,
            {"west": -60.05, "east": -59.50, "south": -46.20, "north": -45.75, "resolution": "max", "format": "netcdf", "layer": "topo-mask"},
        )
    )
    files.append(
        fetch_url(
            "bathymetry/gmrt_regional_topo.nc",
            gmrt_grid,
            {"west": -61.5, "east": -58.5, "south": -47.2, "north": -45.0, "resolution": "default", "format": "netcdf", "layer": "topo"},
        )
    )
    files.append(
        fetch_url(
            "bathymetry/ncei_mb_raw_canyon.tif",
            "https://gis.ngdc.noaa.gov/arcgis/rest/services/multibeam_mosaics/multibeam_mosaic_raw/ImageServer/exportImage",
            {
                "bbox": "-60.05,-46.20,-59.50,-45.75",
                "bboxSR": 4326,
                "imageSR": 4326,
                "size": "660,540",
                "format": "tiff",
                "pixelType": "F32",
                "noData": -99999,
                "interpolation": "RSP_NearestNeighbor",
                "f": "image",
            },
        )
    )
    files.append(
        fetch_url(
            "bathymetry/ncei_multibeam_wreck_geom.json",
            "https://gis.ngdc.noaa.gov/arcgis/rest/services/web_mercator/multibeam_dynamic/MapServer/0/query",
            {
                "geometry": "-59.87,-46.05,-59.67,-45.85",
                "geometryType": "esriGeometryEnvelope",
                "inSR": 4326,
                "outSR": 4326,
                "spatialRel": "esriSpatialRelIntersects",
                "outFields": "SURVEY_ID,PLATFORM,START_DATE,END_DATE,INSTRUMENT",
                "returnGeometry": "true",
                "f": "json",
            },
        )
    )
    files.append(fetch_gmrt_profile("bathymetry/gmrt_basin_geodesic_profiles.json", BASIN_STATIONS_MAIN))
    files.append(fetch_gmrt_profile("bathymetry/gmrt_profile_ii_shel.json", BASIN_STATION_SHEL))

    # 2. Weather & Ocean Waves (ERA5 + ERA5-Ocean + CSIRO CAWCR WW3)
    for tag, lat, lon in [("mid", -46.3, -59.9), ("lastpos", -46.733333, -60.133333)]:
        files.append(
            fetch_url(
                f"bathymetry/openmeteo_era5_{tag}.json",
                "https://archive-api.open-meteo.com/v1/archive",
                {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": "2017-11-14",
                    "end_date": "2017-11-16",
                    "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,pressure_msl",
                    "wind_speed_unit": "kn",
                    "timezone": "UTC",
                },
            )
        )
        files.append(
            fetch_url(
                f"bathymetry/openmeteo_marine_era5ocean_{tag}.json",
                "https://marine-api.open-meteo.com/v1/marine",
                {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": "2017-11-14",
                    "end_date": "2017-11-16",
                    "hourly": "wave_height,wave_direction,wave_period",
                    "models": "era5_ocean",
                    "timezone": "UTC",
                },
            )
        )
    files.append(
        fetch_url(
            "bathymetry/csiro_cawcr_ww3_20171114_16.nc",
            "https://data-cbr.csiro.au/thredds/ncss/grid/catch_all/CMAR_CAWCR-Wave_archive/CAWCR_Wave_Hindcast_aggregate/gridded/ww3.glob_24m.201711.nc",
            {
                "var": ["hs", "fp", "dp", "dir", "phs0", "phs1", "pdir0", "pdir1", "uwnd", "vwnd"],
                "north": -45.2,
                "west": -61.0,
                "east": -58.8,
                "south": -47.2,
                "time_start": "2017-11-14T00:00:00Z",
                "time_end": "2017-11-16T23:00:00Z",
                "accept": "netcdf4",
            },
        )
    )

    # 3. USGS Earthquake Catalogs (mandatory seismic confound veto)
    files.append(
        fetch_url(
            "seismic/usgs_20171115_m30.json",
            USGS_EQ,
            {"format": "geojson", "starttime": "2017-11-15T09:00:00", "endtime": "2017-11-15T16:30:00", "minmagnitude": 3.0},
        )
    )
    files.append(
        fetch_url(
            "seismic/usgs_20171114_control.json",
            USGS_EQ,
            {"format": "geojson", "starttime": "2017-11-14T12:00:00", "endtime": "2017-11-14T16:30:00", "minmagnitude": 3.5},
        )
    )
    files.append(
        fetch_url(
            "seismic/usgs_20171201_calday.json",
            USGS_EQ,
            {"format": "geojson", "starttime": "2017-12-01T00:00:00", "endtime": "2017-12-01T23:59:59", "minmagnitude": 3.5},
        )
    )

    # 4. EarthScope/IRIS FDSN Core Seismic Waveforms & StationXML Responses
    core_streams = [
        ("II", "SHEL", "00", "BHZ,BH1,BH2"),
        ("II", "SHEL", "10", "BHZ,BH1,BH2"),
        ("IU", "TRQA", "10", "BHZ,BH1,BH2"),
        ("II", "EFI", "00", "BHZ,BH1,BH2"),
        ("II", "EFI", "10", "BHZ,BH1,BH2"),
        ("II", "SUR", "10", "BHZ,BH1,BH2"),
        ("II", "ASCN", "10", "BHZ,BH1,BH2"),
        ("IU", "TRIS", "00", "BHZ,BH1,BH2"),
        ("G", "CRZF", "00", "BHZ,BHN,BHE"),
        ("II", "HOPE", "10", "BHZ,BH1,BH2"),
    ]
    for net, sta, loc, cha in core_streams:
        cha_tag = cha.replace(",", "_")
        files.append(
            fetch_url(
                f"seismic/resp_{net}_{sta}_{loc}_{cha_tag}.xml",
                FDSN_STA,
                {"net": net, "sta": sta, "loc": loc, "cha": cha, "start": "2017-11-14T00:00:00", "end": "2017-12-02T23:59:59", "level": "response"},
            )
        )
        files.append(
            fetch_url(
                f"seismic/nov15_{net}_{sta}_{loc}_{cha_tag}.mseed",
                FDSN_DATA,
                {"net": net, "sta": sta, "loc": loc, "cha": cha, "start": "2017-11-15T10:00:00", "end": "2017-11-15T15:40:00", "nodata": "404"},
            )
        )
        files.append(
            fetch_url(
                f"seismic/nov14_{net}_{sta}_{loc}_{cha_tag}.mseed",
                FDSN_DATA,
                {"net": net, "sta": sta, "loc": loc, "cha": cha, "start": "2017-11-14T13:30:00", "end": "2017-11-14T15:40:00", "nodata": "404"},
            )
        )

    # Dec 1 calibration windows (compact windows around 20:04:30Z detonation & 21:11:31Z SHEL T-phase)
    dec01_specs = [
        ("IU", "TRQA", "10", "BHZ,BH1,BH2", "2017-12-01T19:50:00", "2017-12-01T20:25:00", "dec01_IU_TRQA_10_BHZ_BH1_BH2.mseed"),
        ("II", "EFI", "00", "BHZ,BH1,BH2", "2017-12-01T19:50:00", "2017-12-01T20:25:00", "dec01_II_EFI_00_BHZ_BH1_BH2.mseed"),
        ("II", "SHEL", "10", "BHZ,BH1,BH2", "2017-12-01T20:55:00", "2017-12-01T21:30:00", "dec01_II_SHEL_10_BHZ_BH1_BH2.mseed"),
    ]
    for net, sta, loc, cha, t1, t2, fname in dec01_specs:
        files.append(
            fetch_url(
                f"seismic/{fname}",
                FDSN_DATA,
                {"net": net, "sta": sta, "loc": loc, "cha": cha, "start": t1, "end": t2, "nodata": "404"},
            )
        )

    # II.SHEL 8-day multi-day negative control windows (around 14:58:42Z ± 15 min)
    for ymd in ("20171108", "20171112", "20171113", "20171116", "20171117", "20171122"):
        iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
        files.append(
            fetch_url(
                f"seismic/ctrl_{ymd}_II_SHEL_10_BHZ.mseed",
                FDSN_DATA,
                {"net": "II", "sta": "SHEL", "loc": "10", "cha": "BHZ", "start": f"{iso}T14:43:00", "end": f"{iso}T15:13:00", "nodata": "404"},
            )
        )

    return files
