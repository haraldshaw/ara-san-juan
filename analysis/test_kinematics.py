"""Unit tests for WGS84 kinematics, coordinate reconciliation, and dead reckoning."""

import unittest

from analysis import constants, kinematics


class KinematicsTests(unittest.TestCase):
    def test_wreck_to_itself_is_zero(self):
        dist_km, _, _ = kinematics.geodesic_to_wreck(
            constants.WRECK_LAT, constants.WRECK_LON
        )
        self.assertAlmostEqual(dist_km, 0.0, places=6)

    def test_gps_fix_distance_and_required_speed(self):
        df = kinematics.build_positions_table().set_index("key")
        gps = df.loc["fix_gps_0328z"]
        self.assertAlmostEqual(gps["dist_to_wreck_km"], 98.38, delta=0.1)
        self.assertAlmostEqual(gps["bearing_to_wreck_deg"], 17.2, delta=0.2)
        self.assertAlmostEqual(gps["required_soa_kn"], 5.12, delta=0.05)

    def test_submiss_dr_and_acoustic_offsets(self):
        df = kinematics.build_positions_table().set_index("key")
        self.assertAlmostEqual(
            df.loc["fix_submiss_dr_1030z", "dist_to_wreck_km"], 22.66, delta=0.1
        )
        self.assertAlmostEqual(
            df.loc["ctbto_nov23", "dist_to_wreck_km"], 19.98, delta=0.1
        )
        self.assertAlmostEqual(
            df.loc["vergoz_joint", "dist_to_wreck_km"], 3.66, delta=0.1
        )
        self.assertAlmostEqual(
            df.loc["dec01_calibration", "dist_to_wreck_km"], 41.99, delta=0.1
        )

    def test_two_leg_dead_reckoning_closes_within_10km(self):
        sens = kinematics.dead_reckoning_sensitivity()
        # With verbatim 080° -> 015° @ 5 kn + 0-0.5 kn Malvinas current, all tracks close < 10 km
        sub = sens[sens["malvinas_current_kn"] <= 0.5]
        self.assertTrue((sub["miss_km"] < 10.0).all())
        self.assertLess(sens["miss_km"].min(), 5.0)

    def test_wreck_far_north_of_malvinas(self):
        refs = kinematics.regional_reference_distances()
        self.assertGreater(refs["port_stanley_malvinas"]["distance_km"], 640.0)
        self.assertGreater(refs["port_stanley_malvinas"]["distance_nm"], 345.0)

    def test_invalid_dead_reckoning_inputs_raise(self):
        with self.assertRaises(ValueError):
            kinematics.propagate_two_leg_dr(-46.8, -60.15, n_steps=0)
        with self.assertRaises(ValueError):
            kinematics.propagate_two_leg_dr(-46.8, -60.15, total_hours=10.0, turn_after_hours=12.0)


if __name__ == "__main__":
    unittest.main()
