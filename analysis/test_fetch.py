"""Unit tests for fetch payload validation, ArcGIS error-JSON rejection, and SHA-256 verification."""

import tempfile
import unittest
from pathlib import Path

from analysis import fetch


class FetchValidationTests(unittest.TestCase):
    def test_rejects_arcgis_http200_error_json(self):
        """Regression test for Finding #1: ArcGIS HTTP-200 error JSON must never be accepted."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ncei.json"
            p.write_text('{"error":{"code":400,"message":"Failed to execute query.","details":[]}}')
            with self.assertRaises(ValueError):
                fetch.validate_payload("bathymetry/ncei.json", p, required_json_keys=("features",))

    def test_rejects_empty_features_or_missing_required_keys(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty_features.json"
            p.write_text('{"features": []}')
            with self.assertRaises(ValueError):
                fetch.validate_payload("bathymetry/x.json", p, required_json_keys=("features",))

            p2 = Path(td) / "no_hourly.json"
            p2.write_text('{"latitude": -46.3}')
            with self.assertRaises(ValueError):
                fetch.validate_payload("bathymetry/era5.json", p2, required_json_keys=("hourly",))

    def test_rejects_bad_xml_and_bad_geotiff_headers(self):
        with tempfile.TemporaryDirectory() as td:
            px = Path(td) / "resp.xml"
            px.write_text("<html>502 Bad Gateway</html>")
            with self.assertRaises(ValueError):
                fetch.validate_payload("seismic/resp.xml", px)

            pt = Path(td) / "grid.tif"
            pt.write_bytes(b"NOT_A_TIFF_FILE")
            with self.assertRaises(ValueError):
                fetch.validate_payload("bathymetry/grid.tif", pt)

            pnc = Path(td) / "gmrt.nc"
            pnc.write_text("<html>502 Bad Gateway</html>")
            with self.assertRaises(ValueError):
                fetch.validate_payload("bathymetry/gmrt.nc", pnc)

            pms = Path(td) / "trace.mseed"
            pms.write_text("<html>503 Service Unavailable</html>")
            with self.assertRaises(ValueError):
                fetch.validate_payload("seismic/trace.mseed", pms)

            plist = Path(td) / "arr.json"
            plist.write_text("[1, 2, 3]")
            with self.assertRaises(ValueError):
                fetch.validate_payload("bathymetry/arr.json", plist, required_json_keys=("features",))

    def test_verify_manifest_enforces_deterministic_gmrt_nc_and_catches_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "cache"
            (root / "seismic").mkdir(parents=True)
            (root / "bathymetry").mkdir(parents=True)
            f_det = root / "seismic" / "nov15_test.mseed"
            f_det.write_bytes(b"000001D " + b"\x00" * 64)
            f_gmrt = root / "bathymetry" / "gmrt_canyon_topo.nc"
            f_gmrt.write_bytes(b"CDF\x01" + b"\x00" * 32)
            f_cawcr = root / "bathymetry" / "csiro_cawcr_ww3_20171114_16.nc"
            f_cawcr.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 32)

            man = Path(td) / "sources.sha256"
            man.write_text(
                f"{fetch.sha256_file(f_det)}  {f_det.stat().st_size:10d}  cache/seismic/nov15_test.mseed\n"
                f"0000000000000000000000000000000000000000000000000000000000000000  {f_gmrt.stat().st_size:10d}  cache/bathymetry/gmrt_canyon_topo.nc\n"
                f"0000000000000000000000000000000000000000000000000000000000000000  {f_cawcr.stat().st_size:10d}  cache/bathymetry/csiro_cawcr_ww3_20171114_16.nc\n"
            )
            rep = fetch.verify_manifest(man, cache_root=root)
            self.assertEqual(rep["exact_match"], ["seismic/nov15_test.mseed"])
            # Deterministic GMRT .nc mismatch MUST be flagged; dynamic CAWCR .nc is exempted
            self.assertEqual(rep["deterministic_mismatch"], ["bathymetry/gmrt_canyon_topo.nc"])
            self.assertEqual(rep["dynamic_header_changed"], ["bathymetry/csiro_cawcr_ww3_20171114_16.nc"])

    def test_verify_manifest_catches_deterministic_tampering_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "cache"
            (root / "seismic").mkdir(parents=True)
            f_det = root / "seismic" / "nov15_test.mseed"
            f_det.write_bytes(b"original-seed-bytes")
            f_dyn = root / "seismic" / "resp_test.xml"
            f_dyn.write_text("<?xml version='1.0'?><FDSNStationXML/>")

            man = Path(td) / "sources.sha256"
            man.write_text(
                f"{fetch.sha256_file(f_det)}  {f_det.stat().st_size:10d}  cache/seismic/nov15_test.mseed\n"
                f"0000000000000000000000000000000000000000000000000000000000000000  {f_dyn.stat().st_size:10d}  cache/seismic/resp_test.xml\n"
                f"1111111111111111111111111111111111111111111111111111111111111111         10  cache/seismic/missing.mseed\n"
            )
            rep = fetch.verify_manifest(man, cache_root=root)
            self.assertEqual(rep["exact_match"], ["seismic/nov15_test.mseed"])
            self.assertEqual(rep["dynamic_header_changed"], ["seismic/resp_test.xml"])
            self.assertEqual(rep["deterministic_mismatch"], [])
            self.assertEqual(rep["missing"], ["seismic/missing.mseed"])

            # Tamper with deterministic MiniSEED file -> must be flagged
            f_det.write_bytes(b"corrupted-seed-bytes")
            rep2 = fetch.verify_manifest(man, cache_root=root)
            self.assertEqual(rep2["deterministic_mismatch"], ["seismic/nov15_test.mseed"])


if __name__ == "__main__":
    unittest.main()
