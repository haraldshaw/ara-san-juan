"""Unit tests for bathymetry plane fitting, beam footprint math, 3D raycasting, and Rayleigh waves."""

import unittest

import numpy as np

from analysis import bathymetry, weather


class BathymetryAndWeatherTests(unittest.TestCase):
    def test_fit_plane_exact_recovery(self):
        x, y = np.meshgrid(np.linspace(-100, 100, 21), np.linspace(-100, 100, 21))
        z = 0.02 * x - 0.015 * y - 850.0
        coef = bathymetry.fit_plane(x.ravel(), y.ravel(), z.ravel())
        self.assertAlmostEqual(coef[0], 0.02, places=9)
        self.assertAlmostEqual(coef[1], -0.015, places=9)
        self.assertAlmostEqual(coef[2], -850.0, places=9)

    def test_em122_nadir_and_oblique_footprint(self):
        along0, across0, area0 = bathymetry.multibeam_footprint_m(907.0, 0.0, 1.0, 1.0)
        self.assertAlmostEqual(along0, across0, places=6)
        self.assertAlmostEqual(along0, 15.83, delta=0.1)
        along60, across60, area60 = bathymetry.multibeam_footprint_m(907.0, 60.0, 1.0, 1.0)
        self.assertAlmostEqual(across60, 2.0 * along60, places=3)
        self.assertGreater(area60, 7.5 * area0)

    def test_synthetic_v_canyon_shadow_physics(self):
        """A steep synthetic canyon must shadow low-grazing plateau-towed sonar far more than surface MBES."""
        n = 121
        dx = 50.0
        x = (np.arange(n) - n // 2) * dx
        X, _ = np.meshgrid(x, x)
        # 100 m deep V-canyon, half-width 600 m (wall slope ~9.5 deg), rim at -845 m
        Z = np.where(np.abs(X) < 600.0, -945.0 + 100.0 * (np.abs(X) / 600.0), -845.0)
        sh_towed_5 = bathymetry.raycast_shadow_fraction(
            Z, dx, 5.0, "plateau_towed", (1.0, 0.0), rim_elevation_m=-845.0, altitude_m=50.0
        )
        sh_auv_5 = bathymetry.raycast_shadow_fraction(
            Z, dx, 5.0, "terrain_auv", (1.0, 0.0), altitude_m=60.0
        )
        sh_surf_30 = bathymetry.raycast_shadow_fraction(
            Z, dx, 30.0, "surface", (1.0, 0.0)
        )
        self.assertGreater(sh_towed_5, 50.0)
        self.assertLess(sh_auv_5, sh_towed_5)
        self.assertAlmostEqual(sh_surf_30, 0.0, places=6)

        # Regression test (Finding #3): at identical low grazing angle (5°), straight rays
        # to z=0 (surface) and z=-795 m (above rim) intersect the exact same canyon wall.
        sh_surf_5 = bathymetry.raycast_shadow_fraction(
            Z, dx, 5.0, "surface", (1.0, 0.0)
        )
        self.assertAlmostEqual(sh_surf_5, sh_towed_5, delta=1.0)

        # Unnormalized across_unit must give identical result to unit vector
        sh_towed_5_scaled = bathymetry.raycast_shadow_fraction(
            Z, dx, 5.0, "plateau_towed", (3.0, 0.0), rim_elevation_m=-845.0, altitude_m=50.0
        )
        self.assertAlmostEqual(sh_towed_5_scaled, sh_towed_5, places=6)

    def test_negative_invariants_and_domain_guards(self):
        with self.assertRaises(ValueError):
            bathymetry.fit_plane(np.array([np.nan, np.nan]), np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        with self.assertRaises(ValueError):
            bathymetry.multibeam_footprint_m(907.0, 90.0)
        with self.assertRaises(ValueError):
            bathymetry.multibeam_footprint_m(-100.0, 10.0)
        z = np.full((11, 11), -900.0)
        with self.assertRaises(ValueError):
            bathymetry.raycast_shadow_fraction(z, 50.0, 0.0, "surface", (1.0, 0.0))
        with self.assertRaises(ValueError):
            bathymetry.raycast_shadow_fraction(z, 50.0, 10.0, "surface", (0.0, 0.0))

    def test_rayleigh_extremes_ratios(self):
        ext = weather.rayleigh_extremes(5.0)
        self.assertAlmostEqual(ext["h_1_10_m"], 6.35, places=2)
        self.assertAlmostEqual(ext["h_max_20min_m"], 7.90, places=2)
        self.assertAlmostEqual(ext["h_max_3hr_m"], 9.30, places=2)


if __name__ == "__main__":
    unittest.main()
