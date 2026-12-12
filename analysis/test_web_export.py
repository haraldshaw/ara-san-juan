"""Unit tests for analysis.web_export (deterministic seismic WAV sonification & JSON export)."""

from __future__ import annotations

import json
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
        # Synthetic 4.0 Hz burst inside low-level noise; 40x speedup maps 4.0 Hz -> 160 Hz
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

            # Verify valid WAV container headers & exact duration (120 s / 40 = 3.0 s)
            with wave.open(str(wav_a), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 8000)
                self.assertAlmostEqual(wf.getnframes() / 8000.0, 3.0, places=2)
                pcm_a = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            with wave.open(str(wav_b), "rb") as wf:
                pcm_b = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

            # Paired gain must preserve exact 4:1 relative amplitude ratio
            peak_ratio = float(np.max(np.abs(pcm_a))) / max(1.0, float(np.max(np.abs(pcm_b))))
            self.assertAlmostEqual(peak_ratio, 4.0, delta=0.05)

            # Dominant frequency of 40x sped-up 4.0 Hz wave must be ~160 Hz
            freqs = np.fft.rfftfreq(len(pcm_a), d=1.0 / 8000.0)
            spec = np.abs(np.fft.rfft(pcm_a.astype(float)))
            dom_hz = float(freqs[int(np.argmax(spec))])
            self.assertAlmostEqual(dom_hz, 160.0, delta=2.0)

            # Deterministic bytes on identical second run
            wav_a2 = Path(td) / "a2.wav"
            web_export.sonify_seismic_to_wav(
                sig_strong, fs, wav_a2, speedup=40.0, target_fs=8000, target_peak=0.88
            )
            self.assertEqual(wav_a.read_bytes(), wav_a2.read_bytes())

    def test_sonify_rejects_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bad.wav"
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.array([0.0, np.nan] * 20), 40.0, out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.zeros(40), -1.0, out)
            with self.assertRaises(ValueError):
                web_export.sonify_seismic_to_wav(np.zeros(40), 40.0, out, gain_scale=0.0)

    def test_sanitize_json_enforces_strict_rfc8259(self) -> None:
        raw = {
            "ok": np.float64(3.14),
            "nan": float("nan"),
            "inf": float("inf"),
            "arr": np.array([1.0, np.nan, -np.inf]),
            "int": np.int64(42),
        }
        clean = web_export._sanitize_json(raw)
        encoded = json.dumps(clean, allow_nan=False)
        parsed = json.loads(encoded)
        self.assertEqual(parsed["ok"], 3.14)
        self.assertIsNone(parsed["nan"])
        self.assertIsNone(parsed["inf"])
        self.assertEqual(parsed["arr"], [1.0, None, None])
        self.assertEqual(parsed["int"], 42)

    def test_clip_segment_to_box_keeps_long_crossing_segments(self) -> None:
        # Regression test: AT39-02C lines have both endpoints far outside ±3000 m yet pass 85 m from origin
        clipped = web_export.clip_segment_to_box(-10000.0, 85.4, 10000.0, 85.4, 3000.0)
        self.assertIsNotNone(clipped)
        assert clipped is not None
        self.assertAlmostEqual(clipped[0], -3000.0)
        self.assertAlmostEqual(clipped[1], 85.4)
        self.assertAlmostEqual(clipped[2], 3000.0)
        self.assertAlmostEqual(clipped[3], 85.4)
        # Segment completely outside box returns None
        self.assertIsNone(web_export.clip_segment_to_box(-5000.0, 4000.0, 5000.0, 4000.0, 3000.0))

    def test_docs_frontend_and_bundle_contract(self) -> None:
        """Verify docs/ HTML, JS, i18n keys, data.json/data.js parity, and WAV files."""
        import re

        docs_dir = Path(__file__).resolve().parent.parent / "docs"
        html = (docs_dir / "index.html").read_text(encoding="utf-8")
        js = (docs_dir / "app.js").read_text(encoding="utf-8")

        ids_in_html = set(re.findall(r'id="([^"]+)"', html))
        ids_in_js = set(re.findall(r'getElementById\("([^"]+)"\)', js))
        self.assertEqual(ids_in_js - ids_in_html, set(), "JS references missing HTML IDs")

        # Every data-i18n key in HTML must exist in BOTH Spanish and English dictionaries
        i18n_keys = set(re.findall(r'data-i18n="([^"]+)"', html))
        en_split = js.split("\n    en: {", 1)
        self.assertEqual(len(en_split), 2, "Expected both es and en sections in I18N")
        es_block, en_block = en_split[0], en_split[1]
        for key in i18n_keys:
            self.assertRegex(es_block, rf"\b{re.escape(key)}\s*:", f"Missing ES key: {key}")
            self.assertRegex(en_block, rf"\b{re.escape(key)}\s*:", f"Missing EN key: {key}")

        # Strict JSON & data.js parity + valid WAV files
        data_json_text = (docs_dir / "data.json").read_text(encoding="utf-8")
        data = json.loads(data_json_text)
        data_js_text = (docs_dir / "data.js").read_text(encoding="utf-8")
        self.assertEqual(data_js_text, f"window.ARSJ_DATA = {data_json_text};\n")
        for clip in data["seismic"]["audio"].values():
            wav_path = docs_dir / clip["file"]
            self.assertTrue(wav_path.is_file(), f"Missing WAV: {wav_path}")
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertGreater(wf.getnframes(), 1000)


if __name__ == "__main__":
    unittest.main()
