import unittest

import numpy as np

from screen_sites import (
    PATCHES_PER_COLUMN, SLOTS_PER_COLUMN, SLOTS_PER_PATCH,
    screen, summarize_patches, validate_layout,
)


class FakeRestart(dict):
    dimensions = {"cohort": range(2 * SLOTS_PER_COLUMN)}


class ScreenSitesTests(unittest.TestCase):
    def test_patch_area_denominators(self):
        areas = np.array([[60.0, 30.0, 10.0], [20.0, 80.0, 0.0]])
        land = np.array([[1, 1, 2], [1, 2, -1]])
        pfts = np.array([[2, 6, 2], [2, 2, -1]])
        counts = np.array([[3, 0, 1], [0, 1, -1]])
        valid = np.array([[True, True, True], [True, True, False]])
        primary, overall, target_primary, populated = summarize_patches(
            areas, land, pfts, counts, valid, 2
        )
        np.testing.assert_allclose(primary, [0.9, 0.2])
        np.testing.assert_allclose(overall, [0.7, 1.0])
        np.testing.assert_allclose(target_primary, [2 / 3, 1.0])
        np.testing.assert_allclose(populated, [2 / 3, 0.0])

    def test_rejects_unexpected_patch_start(self):
        counts = np.full((1, PATCHES_PER_COLUMN, SLOTS_PER_PATCH), -1)
        counts[0, 0, 0] = 1
        validate_layout(counts, np.array([1]))
        counts[0, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "layout"):
            validate_layout(counts, np.array([1]))

    def test_rejects_invalid_patch_area(self):
        with self.assertRaisesRegex(ValueError, "Invalid patch"):
            summarize_patches(
                np.array([[0.0]]), np.array([[1]]), np.array([[2]]),
                np.array([[1]]), np.array([[True]]), 2
            )

    def test_selects_requested_pft_and_reference_coverage(self):
        restart = FakeRestart({
            "fates_PatchesPerSite": np.array([1, 1]),
            "cols1d_gridcell_index": np.array([1, 2]),
            "cols1d_wtxy": np.array([1.0, 1.0]),
            "grid1d_lat": np.array([0.0, 0.0]),
            "grid1d_lon": np.array([0.0, 1.0]),
            "grid1d_ixy": np.array([1, 2]),
            "grid1d_jxy": np.array([1, 1]),
        })
        for name, value in (
            ("fates_CohortsPerPatch", 1), ("fates_area", 100.0),
            ("fates_patchdistturbcat", 1), ("fates_nocomp_pft_label", 6),
        ):
            arr = np.full(2 * SLOTS_PER_COLUMN, -1.0)
            arr[0] = arr[SLOTS_PER_COLUMN] = value
            restart[name] = arr
        landuse = {
            "lat": np.array([0.0]), "lon": np.array([0.0, 1.0]),
            "primf": np.array([[[0.8, 0.8]]]), "primn": np.array([[[0.1, 0.1]]]),
        }
        domain = {
            "yc": np.array([[0.0, 0.0]]), "xc": np.array([[0.0, 1.0]]),
            "frac": np.array([[1.0, 0.2]]),
        }
        rows = screen(restart, landuse, domain, 0.85, 0.85, (6,), 0.8)
        self.assertEqual([(row[0], row[1]) for row in rows], [(6, 1)])


if __name__ == "__main__":
    unittest.main()
