"""Unit tests for seismic DSP primitives (bandpass, RMS envelope, robust MAD SNR/Z)."""

import unittest

import numpy as np

from analysis import seismic


class SeismicDSPTests(unittest.TestCase):
    def test_bandpass_preserves_inband_rejects_outofband(self):
        fs = 40.0
        t = np.arange(0.0, 20.0, 1.0 / fs)
        inband = np.sin(2.0 * np.pi * 4.0 * t)
        outband = np.sin(2.0 * np.pi * 12.0 * t)
        y = seismic.bandpass(inband + outband, fs, 3.0, 5.5)
        # Drop edge transients
        core = slice(int(2 * fs), int(18 * fs))
        rms_in = np.sqrt(np.mean(inband[core] ** 2))
        rms_y = np.sqrt(np.mean(y[core] ** 2))
        self.assertAlmostEqual(rms_y / rms_in, 1.0, delta=0.05)

    def test_rms_envelope_and_robust_snr_detects_injected_pulse(self):
        rng = np.random.default_rng(42)
        fs = 40.0
        t = np.arange(0.0, 120.0, 1.0 / fs)
        noise = rng.normal(0.0, 1.0, size=len(t))
        pulse = 8.0 * np.exp(-0.5 * ((t - 80.0) / 1.5) ** 2) * np.sin(2.0 * np.pi * 4.0 * t)
        sig = seismic.bandpass(noise + pulse, fs, 2.5, 6.5)
        env = seismic.rms_envelope(sig, fs, win_s=2.0)
        te = np.arange(len(env)) / fs + 1.0
        snr, z_mad, _ = seismic.robust_snr_z(env[(te >= 70) & (te <= 90)], env[(te >= 10) & (te <= 60)])
        self.assertGreater(snr, 6.0)
        self.assertGreater(z_mad, 20.0)

    def test_bandpass_invalid_passband_raises(self):
        x = np.zeros(200)
        with self.assertRaises(ValueError):
            seismic.bandpass(x, fs=20.0, f_lo=2.0, f_hi=12.0)  # exceeds Nyquist 10 Hz
        with self.assertRaises(ValueError):
            seismic.bandpass(np.array([0.0, np.nan, 1.0]), fs=20.0, f_lo=2.0, f_hi=6.0)
        with self.assertRaises(ValueError):
            seismic.robust_snr_z(np.array([1.0, np.nan]), np.array([1.0, 2.0]))

    def test_pairwise_coincidence_enforces_exact_lag_window(self):
        """Regression test (Finding #6): spikes separated by <15s or >45s must NOT trigger."""
        e = np.ones(400)
        t = np.ones(400)
        # Put EFI spike at s=100, TRQA spike at s=105 (lag = +5 s, outside [15, 45] s!)
        e[100] = 8.0
        t[105] = 8.0
        j_bad, _, _, _ = seismic.pairwise_coincidence_score(e, t, origin_s=10, efi_win=(80, 115), lag_range_s=(15, 45))
        self.assertAlmostEqual(j_bad, 1.0, places=6)

        # Put TRQA spike at s=130 (lag = +30 s, strictly inside [15, 45] s) -> must trigger!
        t[130] = 7.5
        j_ok, se, st, lag = seismic.pairwise_coincidence_score(e, t, origin_s=10, efi_win=(80, 115), lag_range_s=(15, 45))
        self.assertAlmostEqual(j_ok, 7.5, places=6)
        self.assertEqual(lag, 30)

    def test_format_utc_rounded_rounds_instead_of_truncating(self):
        from obspy import UTCDateTime

        self.assertEqual(seismic.format_utc_rounded(UTCDateTime("2017-11-15T14:58:42.694Z"), 2), "2017-11-15T14:58:42.69")
        self.assertEqual(seismic.format_utc_rounded(UTCDateTime("2017-11-15T13:53:14.369Z"), 1), "2017-11-15T13:53:14.4")


if __name__ == "__main__":
    unittest.main()
