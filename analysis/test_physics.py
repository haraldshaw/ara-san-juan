"""Unit tests for cepstral anisotropy inversion, Willis-Cole, and hydrostatic implosion physics."""

import unittest

import numpy as np

from analysis import constants, physics


class PhysicsTests(unittest.TestCase):
    def test_doublet_sign_convention_first_principles(self):
        """If bow (north, 0°) implodes first, northern azimuth sees LONGER delay than southern."""
        tau_n = physics.doublet_delay_ms(0.0, dt_ms=330.0, sep_m=35.0, bow_heading_deg=0.0)
        tau_s = physics.doublet_delay_ms(180.0, dt_ms=330.0, sep_m=35.0, bow_heading_deg=0.0)
        tau_e = physics.doublet_delay_ms(90.0, dt_ms=330.0, sep_m=35.0, bow_heading_deg=0.0)
        self.assertGreater(tau_n, tau_e)
        self.assertGreater(tau_e, tau_s)
        self.assertAlmostEqual(tau_n - tau_s, 2.0 * 35.0 / 1.47, places=3)

    def test_cepstral_fit_rejects_isotropic_explosion(self):
        fit = physics.fit_cepstral_anisotropy()
        self.assertGreater(fit["doublet_r2"], 0.98)
        self.assertLess(fit["doublet_rmse_ms"], 2.0)
        self.assertGreater(fit["isotropic_rmse_ms"], 15.0)
        self.assertLess(fit["p_value"], 1e-5)
        self.assertGreater(fit["delta_bic"], 30.0)
        # Free separation R must lie physically inside TR-1700 hull length (65.93 m)
        self.assertTrue(25.0 < fit["doublet_sep_m"] < constants.TR1700_LENGTH_M)
        # Jackknife stability
        jk_lo, jk_hi = fit["jackknife_sep_range_m"]
        self.assertGreater(jk_lo, 30.0)
        self.assertLess(jk_hi, 42.0)

    def test_willis_cole_roundtrip_and_dec01_validation(self):
        for w_kg in (102.0, 108.0, 450.0):
            for depth in (25.0, 40.0, 200.0):
                tb = physics.willis_bubble_period_s(w_kg, depth)
                d_rec = physics.solve_willis_depth_m(w_kg, tb)
                self.assertAlmostEqual(d_rec, depth, places=6)

        val = physics.willis_validation_and_torpedo_scenarios()["dec01_validation"]
        # Dec 1 Mk 54 (102-113 kg, 454 ms) must recover ~30-33 m detonation depth
        self.assertTrue((val["inferred_depth_m"] >= 29.0).all())
        self.assertTrue((val["inferred_depth_m"] <= 34.0).all())

    def test_bruce_rule_volume_exceeds_entire_submarine_displacement(self):
        en = physics.collapse_energy_analysis()
        self.assertGreater(
            en["rule_required_air_volume_m3"],
            2.5 * constants.TR1700_SUBMERGED_DISPLACEMENT_M3,
        )
        # At realistic TR-1700 crush depth (650 m), Heyburn's 428 kg gives 15-35% acoustic efficiency
        row_650 = en["depth_curve"].set_index("depth_m").loc[650.0]
        self.assertTrue(15.0 <= row_650["heyburn_eta_ac_low_pct"] <= 35.0)
        self.assertTrue(15.0 <= row_650["heyburn_eta_ac_high_pct"] <= 35.0)

    def test_debris_dispersion_monotonic_with_breakup_depth(self):
        df = physics.debris_settling_dispersion()
        spreads = df["differential_spread_m"].values
        self.assertTrue(np.all(np.diff(spreads) < 0))
        # Shallow breakup at 40 m spreads > 150 m (exceeding 80x100 m field); deep collapse at 750 m < 50 m
        self.assertGreater(df.set_index("breakup_depth_m").loc[40.0, "differential_spread_m"], 150.0)
        self.assertLess(df.set_index("breakup_depth_m").loc[750.0, "differential_spread_m"], 50.0)

    def test_domain_guards_reject_unphysical_inputs(self):
        with self.assertRaises(ValueError):
            physics.solve_willis_depth_m(100.0, 10.0)  # unphysical negative depth
        with self.assertRaises(ValueError):
            physics.hydrostatic_pressure_pa(-500.0)
        with self.assertRaises(ValueError):
            physics.doublet_delay_ms(60.0, 330.0, 35.0, 0.0, c_m_s=0.0)
        with self.assertRaises(ValueError):
            physics.debris_settling_dispersion(v_heavy_m_s=0.0)


if __name__ == "__main__":
    unittest.main()
