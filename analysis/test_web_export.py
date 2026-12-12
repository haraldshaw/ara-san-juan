"""Unit and regression tests for analysis.web_export and the docs/ bilingual web explorer."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from analysis import web_export


class TestWebExport(unittest.TestCase):
    def test_sonify_seismic_to_wav_frequency_duration_and_paired_gain(self) -> None:
        fs = 40.0
        duration_real_s = 120.0
        t = np.arange(int(fs * duration_real_s)) / fs
        # Synthetic 4.0 Hz burst; 40x speedup maps 4.0 Hz -> 160 Hz
        env = np.exp(-0.5 * ((t - 60.0) / 6.0) ** 2)
        sig_strong = env * np.sin(2.0 * np.pi * 4.0 * t)
        sig_weak = 0.25 * sig_strong

        with tempfile.TemporaryDirectory() as td:
            wav_a = Path(td) / "a.wav"
            wav_b = Path(td) / "b.wav"
            meta_a = web_export.sonify_seismic_to_wav(
                sig_strong, fs, wav_a, speedup=40.0, target_fs=8000, target_peak=0.88
            )
            meta_b = web_export.sonify_seismic_to_wav(
                sig_weak,
                fs,
                wav_b,
                speedup=40.0,
                target_fs=8000,
                gain_scale=float(meta_a["gain_scale"]),
            )

            with wave.open(str(wav_a), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 8000)
                self.assertAlmostEqual(wf.getnframes() / 8000.0, 3.0, places=2)
                pcm_a = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            with wave.open(str(wav_b), "rb") as wf:
                pcm_b = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

            peak_ratio = float(np.max(np.abs(pcm_a))) / max(1.0, float(np.max(np.abs(pcm_b))))
            self.assertAlmostEqual(peak_ratio, 4.0, delta=0.05)

            freqs = np.fft.rfftfreq(len(pcm_a), d=1.0 / 8000.0)
            spec = np.abs(np.fft.rfft(pcm_a.astype(float)))
            dom_hz = float(freqs[int(np.argmax(spec))])
            self.assertAlmostEqual(dom_hz, 160.0, delta=2.0)

            wav_a2 = Path(td) / "a2.wav"
            web_export.sonify_seismic_to_wav(
                sig_strong, fs, wav_a2, speedup=40.0, target_fs=8000, target_peak=0.88
            )
            self.assertEqual(wav_a.read_bytes(), wav_a2.read_bytes())

    def test_sonify_rejects_invalid_and_degenerate_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bad.wav"
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.array([0.0, np.nan] * 20), 40.0, out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.zeros(40), -1.0, out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.zeros(40), 40.0, out, gain_scale=0.0)
            # Regression tests for audit edge cases (must raise ValueError, never ZeroDivision/Overflow)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(32), 0.01, out, speedup=1.0)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), float("inf"), out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, speedup=float("nan"))
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, fade_s=-0.1)
            # Regression tests for target_fs type/NaN and Fraction.limit_denominator distortion
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, target_fs=float("nan"))  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, target_fs=True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, speedup=5e5)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, speedup=40.0, target_fs=1)
            # Regression tests for extreme overflow, huge target_fs, subnormals, and bool coercion
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 1e308, out, speedup=10.0)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, fade_s=1e308)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, target_fs=2**32)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.array([1e-320, -1e-320] * 32), 40.0, out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.array([1e308, -1e308] * 32), 40.0, out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), True, out)  # type: ignore[arg-type]
            # Regression tests for np.bool_, boolean signal array, and gain_scale overflow before clip
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), np.bool_(True), out)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.ones(64), 40.0, out, gain_scale=np.bool_(True))  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.array([True, False] * 32), 40.0, out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(
                    np.array([True, False] * 32, dtype=object), 40.0, out
                )
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.array([1.0 + 2.0j] * 32), 40.0, out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(
                    np.array([1e200, -1e200] * 32), 40.0, out, gain_scale=1e308
                )

    def test_render_og_preview_and_stamp_site_url(self) -> None:
        from PIL import Image

        # Formatters handle subnormals, mantissa rollover, +00:00, and reject out-of-range times
        self.assertEqual(web_export._format_sci_unicode(5e-324), "4.9×10⁻³²⁴")
        self.assertEqual(web_export._format_sci_unicode(9.96e-7), "1.0×10⁻⁶")
        self.assertEqual(web_export._format_utc_1dec("2017-11-15T14:58:42.69+00:00"), "14:58:42.7 UTC")
        for bad_ts in ("2017-11-15T25:00:00Z", "2017-11-15T-1:00:00Z", "not-a-time"):
            with self.assertRaises(ValueError):
                web_export._format_utc_1dec(bad_ts)

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "og.png"
            out_png_alt = Path(td) / "og_alt.png"
            t = np.linspace(-80.0, 80.0, 320)
            z = 1e-6 * np.sin(2.0 * np.pi * 0.2 * t)  # sub-unit m/s scale must render cleanly
            base_kw = dict(
                t_shel=t,
                z_shel=z,
                cep_sep_m=35.65,
                cep_sep_se_m=1.97,
                cep_p_value=1.33e-6,
                shel_dist_km=5987.8,
                shel_snr_1c=9.22,
                shel_peak_utc="2017-11-15T14:58:42.69",
                atlantis_closest_m=85.4,
                source_count=54,
            )
            nbytes = web_export.render_og_preview(out_png, **base_kw)
            self.assertGreater(nbytes, 10000)
            with Image.open(out_png) as im:
                self.assertEqual(im.size, (1200, 630))
            # Dynamic metrics must actually alter the rendered card (not hardcoded)
            web_export.render_og_preview(
                out_png_alt, **{**base_kw, "cep_p_value": 5e-324, "shel_dist_km": 1234.5, "source_count": 99}
            )
            self.assertNotEqual(out_png.read_bytes(), out_png_alt.read_bytes())
            # Extreme float64 amplitude must normalize cleanly without RuntimeWarning overflow
            web_export.render_og_preview(
                out_png_alt, **{**base_kw, "z_shel": np.array([1e308, -1e308] * 160)}
            )
            # Negative invariants: empty window, NaN/Inf/negative metrics, bool arrays must raise
            for bad_overrides in (
                {"t_shel": np.linspace(100.0, 200.0, 320)},
                {"z_shel": np.array([True, False] * 160)},
                {"cep_sep_m": float("nan")},
                {"shel_snr_1c": float("inf")},
                {"source_count": -5},
                {"source_count": True},
            ):
                with self.assertRaises(ValueError):
                    web_export.render_og_preview(out_png, **{**base_kw, **bad_overrides})

            # stamp_site_url enforces strict public https:// URLs and escapes attributes cleanly
            tmp_html = Path(td) / "index.html"
            tmp_html.write_text(
                (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            for bad_url in (
                "og-preview.png",
                "http://example.github.io/ara-san-juan",
                'https://example.github.io/a"b',
                "https://example.github.io/ara?x=1",
                "https://user:pass@example.github.io/ara-san-juan",
                "https://.",
                "https://..",
                "https://.com",
                "https://example.",
                "https://example.com:99999/repo",
                "https://example.com:abc/repo",
                "https://example.com/a;param=1",
                "https://example.com/a&copy=1",
                "https://example.com/a\x00b",
                "https://example.com/a\x0bb",
                "https://example.com/a\x7fb",
            ):
                with self.assertRaises(ValueError, msg=f"Should reject {bad_url!r}"):
                    web_export.stamp_site_url(tmp_html, bad_url)
            web_export.stamp_site_url(tmp_html, "https://example.github.io/ara-san-juan/")
            # Calling twice must stay idempotent and replace cleanly
            web_export.stamp_site_url(
                tmp_html,
                "https://example.github.io/ara-san-juan",
                og_alt='Test "quoted" & dynamic alt',
            )
            stamped = tmp_html.read_text(encoding="utf-8")
            self.assertEqual(stamped.count('property="og:image"'), 1)
            self.assertIn('name="twitter:card" content="summary_large_image"', stamped)
            self.assertIn(
                'property="og:image:alt" content="Test &quot;quoted&quot; &amp; dynamic alt"',
                stamped,
            )
            self.assertIn(
                'property="og:image" content="https://example.github.io/ara-san-juan/og-preview.png"',
                stamped,
            )
            self.assertIn(
                'name="twitter:image" content="https://example.github.io/ara-san-juan/og-preview.png"',
                stamped,
            )

    def test_run_cli_rejects_bad_site_url_and_no_web_combo_before_mutating(self) -> None:
        import contextlib
        import io
        import run as run_mod

        for bad_argv in (
            ["--no-web", "--site-url", "https://example.github.io/ara-san-juan"],
            ["--verify", "--site-url", "http://bad.example.com"],
            ["--verify", "--site-url", "https://user:pass@example.github.io/ara"],
        ):
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                with self.assertRaises(SystemExit) as ctx:
                    run_mod.main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

    def test_sanitize_json_enforces_strict_rfc8259_and_numpy_bool(self) -> None:
        raw = {
            "ok": np.float64(3.14),
            "nan": float("nan"),
            "inf": float("inf"),
            "arr": np.array([1.0, np.nan, -np.inf]),
            "int": np.int64(42),
            "flag_t": np.bool_(True),
            "flag_f": np.bool_(False),
        }
        clean = web_export._sanitize_json(raw)
        encoded = json.dumps(clean, allow_nan=False)
        parsed = json.loads(encoded)
        self.assertEqual(parsed["ok"], 3.14)
        self.assertIsNone(parsed["nan"])
        self.assertIsNone(parsed["inf"])
        self.assertEqual(parsed["arr"], [1.0, None, None])
        self.assertEqual(parsed["int"], 42)
        self.assertIs(parsed["flag_t"], True)
        self.assertIs(parsed["flag_f"], False)

    def test_clip_segment_to_box_keeps_long_crossing_segments_and_rejects_nan(self) -> None:
        clipped = web_export.clip_segment_to_box(-10000.0, 85.4, 10000.0, 85.4, 3000.0)
        self.assertIsNotNone(clipped)
        assert clipped is not None
        self.assertAlmostEqual(clipped[0], -3000.0)
        self.assertAlmostEqual(clipped[1], 85.4)
        self.assertAlmostEqual(clipped[2], 3000.0)
        self.assertAlmostEqual(clipped[3], 85.4)
        self.assertIsNone(web_export.clip_segment_to_box(-5000.0, 4000.0, 5000.0, 4000.0, 3000.0))
        with self.assertRaises(ValueError):
            web_export.clip_segment_to_box(float("nan"), 0.0, 1.0, 0.0, 10.0)
        with self.assertRaises(ValueError):
            web_export.clip_segment_to_box(0.0, 0.0, 1.0, 0.0, -5.0)

    def test_docs_frontend_i18n_timestamps_and_bundle_contract(self) -> None:
        """Strict audit of docs/ HTML, JS, bounded I18N.es/en keys, timestamps, paired WAV gain."""
        docs_dir = Path(__file__).resolve().parent.parent / "docs"
        html = (docs_dir / "index.html").read_text(encoding="utf-8")
        js = (docs_dir / "app.js").read_text(encoding="utf-8")

        # 1. DOM ID contract
        ids_in_html = set(re.findall(r'id="([^"]+)"', html))
        ids_in_js = set(re.findall(r'getElementById\("([^"]+)"\)', js))
        self.assertEqual(ids_in_js - ids_in_html, set(), "JS references missing HTML IDs")

        # 2. Strictly bounded I18N.es and I18N.en blocks
        m_i18n = re.search(
            r"const I18N = \{\n    es: \{(.*?)\n    \},\n    en: \{(.*?)\n    \},\n  \};",
            js,
            flags=re.S,
        )
        self.assertIsNotNone(m_i18n, "Could not locate bounded I18N.es and I18N.en blocks")
        assert m_i18n is not None
        es_block, en_block = m_i18n.group(1), m_i18n.group(2)

        es_keys = set(re.findall(r"^\s{6}([a-zA-Z0-9_]+):", es_block, flags=re.M))
        en_keys = set(re.findall(r"^\s{6}([a-zA-Z0-9_]+):", en_block, flags=re.M))
        used_keys = set(re.findall(r'data-i18n="([^"]+)"', html)) | set(
            re.findall(r'\bt\("([a-zA-Z0-9_]+)"\)', js)
        )

        # Every HTML data-i18n and JS t(...) key must exist in BOTH ES and EN
        self.assertEqual(used_keys - es_keys, set(), "Missing keys in I18N.es")
        self.assertEqual(used_keys - en_keys, set(), "Missing keys in I18N.en")

        # No stale unused scalar keys (excluding structured arrays)
        extra_es = es_keys - used_keys - {"myths", "timeline", "limits"}
        extra_en = en_keys - used_keys - {"myths", "timeline", "limits", "hypotheses_en"}
        self.assertEqual(extra_es, set(), f"Unused keys in I18N.es: {extra_es}")
        self.assertEqual(extra_en, set(), f"Unused keys in I18N.en: {extra_en}")

        # Verify bilingual structured editorial blocks parity (10 timeline, 7 myths, 3 data limits)
        for block_name, expected_len in (("timeline", 10), ("myths", 7), ("limits", 3)):
            for lang_name, blk in (("es", es_block), ("en", en_block)):
                m_blk = re.search(rf"{block_name}:\s*\[(.*?)\n      \],", blk, flags=re.S)
                self.assertIsNotNone(m_blk, f"Missing {block_name} in {lang_name}")
                assert m_blk is not None
                n_items = len(re.findall(r"\n        \{", m_blk.group(1)))
                self.assertEqual(
                    n_items,
                    expected_len,
                    f"Expected {expected_len} entries in {lang_name}.{block_name}, got {n_items}",
                )

        # OpenGraph social preview card (1200x630), favicon SVG, and OGP-compliant meta slot
        from PIL import Image

        self.assertIn("<!-- SOCIAL_META_START -->", html)
        # Never ship an invalid relative og:image URL (OGP/Twitter require absolute https://)
        self.assertNotIn('property="og:image" content="og-preview.png"', html)
        self.assertNotIn('name="twitter:image" content="og-preview.png"', html)
        m_og_img = re.search(r'<meta property="og:image" content="([^"]+)">', html)
        m_tw_img = re.search(r'<meta name="twitter:image" content="([^"]+)">', html)
        if m_og_img or m_tw_img:
            self.assertIsNotNone(m_og_img, "twitter:image requires matching og:image")
            self.assertIsNotNone(m_tw_img, "og:image requires matching twitter:image")
            assert m_og_img is not None and m_tw_img is not None
            self.assertTrue(m_og_img.group(1).startswith("https://"))
            self.assertTrue(m_og_img.group(1).endswith("/og-preview.png"))
            self.assertEqual(m_og_img.group(1), m_tw_img.group(1))
            self.assertIn('name="twitter:card" content="summary_large_image"', html)
        else:
            self.assertIn('name="twitter:card" content="summary"', html)
        self.assertIn('href="favicon.svg"', html)
        self.assertTrue((docs_dir / "favicon.svg").is_file())
        og_path = docs_dir / "og-preview.png"
        self.assertTrue(og_path.is_file(), "Missing docs/og-preview.png")
        with Image.open(og_path) as im:
            self.assertEqual(im.size, (1200, 630))

        # 3. Pointer/touch support on canvases and HTML escaping helper present
        self.assertIn('addEventListener("pointerdown"', js)
        self.assertIn("function escapeHtml(", js)

        # 4. Strict JSON, data.js parity, paired WAV gain, clean regional edges, & timestamp sync
        data_json_text = (docs_dir / "data.json").read_text(encoding="utf-8")
        data = json.loads(data_json_text)
        data_js_text = (docs_dir / "data.js").read_text(encoding="utf-8")
        self.assertEqual(data_js_text, f"window.ARSJ_DATA = {data_json_text};\n")

        # Regression: IU.TRQA Nov 15 timestamp (13:53:14.4) & II.SHEL (14:58:42.7) must match data.json
        trqa_time = data["seismic"]["trqa"]["nov15_peak_utc"].split("T")[1] + " UTC"
        self.assertEqual(trqa_time, "13:53:14.4 UTC")
        self.assertIn(trqa_time, html)
        self.assertNotIn("13:53:09", html)
        self.assertNotIn("13:53:09", js)
        self.assertIn("14:58:42.7 UTC", html)
        self.assertNotIn("621 ms", html)

        # Regression: no all-null edge row in regional bathymetry grid
        z_rows = data["kinematics"]["regional_bathy"]["z_m"]
        self.assertTrue(any(v is not None for v in z_rows[0]))
        self.assertTrue(any(v is not None for v in z_rows[-1]))

        # Regression: exported SOFAR curves must preserve shallowest open-ocean seamounts
        # within 1.0 m of results/sofar_profiles.csv (e.g. Rio Grande Rise -714.5 m on HA10N)
        import pandas as pd

        sofar_df = pd.read_csv(
            Path(__file__).resolve().parent.parent / "results" / "sofar_profiles.csv"
        ).set_index("station")
        for sta in data["seismic"]["sofar"]["curves"]:
            curve = data["seismic"]["sofar"]["curves"][sta]
            dists = np.array(curve["dist_km"], dtype=float)
            depths = np.array(
                [np.nan if v is None else float(v) for v in curve["depth_m"]], dtype=float
            )
            total_km = float(sofar_df.loc[sta, "dist_km"])
            tail_margin = 85.0 if total_km > 2500.0 else 35.0
            open_mask = (dists >= 15.0) & (dists <= total_km - tail_margin) & np.isfinite(depths)
            exported_shallowest = float(np.max(depths[open_mask]))
            expected_shallowest = float(sofar_df.loc[sta, "open_shallowest_m"])
            self.assertAlmostEqual(
                exported_shallowest,
                expected_shallowest,
                delta=1.0,
                msg=f"SOFAR peak erased for {sta}: exported {exported_shallowest} vs {expected_shallowest}",
            )

        # Regression: EN lookup dictionaries cover every data row (hypotheses, cepstrum, weekdays)
        m_cep_en = re.search(r"const CEP_PATH_EN = \{(.*?)\n  \};", js, flags=re.S)
        self.assertIsNotNone(m_cep_en)
        assert m_cep_en is not None
        cep_en_ids = set(re.findall(r'"([^"]+)"\s*:', m_cep_en.group(1)))
        for p in data["cepstrum"]["points"]:
            self.assertIn(p["id"], cep_en_ids, f"Missing EN cepstrum path for id={p['id']}")

        m_wd_en = re.search(r"const WEEKDAY_EN = \{(.*?)\n  \};", js, flags=re.S)
        self.assertIsNotNone(m_wd_en)
        assert m_wd_en is not None
        wd_en_keys = set(re.findall(r'"([^"]+)"\s*:', m_wd_en.group(1)))
        for ctrl_row in data["seismic"]["shel"]["controls"]:
            self.assertIn(ctrl_row["weekday"], wd_en_keys)

        m_hyp_en = re.search(r"hypotheses_en:\s*\[(.*?)\n      \],", en_block, flags=re.S)
        self.assertIsNotNone(m_hyp_en)
        assert m_hyp_en is not None
        en_hyp_count = len(re.findall(r"\n        \[", m_hyp_en.group(1)))
        self.assertEqual(en_hyp_count, len(data["hypotheses"]))

        m_pos_en = re.search(r"const POS_EN = \{(.*?)\n  \};", js, flags=re.S)
        self.assertIsNotNone(m_pos_en)
        assert m_pos_en is not None
        pos_en_keys = set(re.findall(r"^\s{4}([a-z0-9_]+):\s*\{", m_pos_en.group(1), flags=re.M))
        for k in ("fix_gps_0328z", "fix_submiss_dr_1030z", "ctbto_nov23", "nielsen_hydro_trqa", "vergoz_joint", "dec01_calibration"):
            self.assertIn(k, pos_en_keys)

        # Exact paired gain_scale per station + valid WAV files
        audio = data["seismic"]["audio"]
        self.assertEqual(audio["shel_nov15"]["gain_scale"], audio["shel_dec01"]["gain_scale"])
        self.assertEqual(audio["trqa_nov15"]["gain_scale"], audio["trqa_dec01"]["gain_scale"])
        for clip in audio.values():
            wav_path = docs_dir / clip["file"]
            self.assertTrue(wav_path.is_file(), f"Missing WAV: {wav_path}")
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 8000)
                self.assertGreater(wf.getnframes(), 1000)


if __name__ == "__main__":
    unittest.main()
