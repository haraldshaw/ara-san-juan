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


if __name__ == "__main__":
    unittest.main()
