import unittest

import numpy as np

from check_candidate_forest import footprint


class ForestScreenTests(unittest.TestCase):
    def test_footprint_validates_domain_centre(self):
        class Variable:
            dimensions = ("nj", "ni", "nv")

            def __init__(self, values):
                self.values = np.array([[values]])

            def __getitem__(self, selection):
                return self.values[selection]

        domain = {
            "yc": np.array([[45.0]]), "xc": np.array([[285.0]]),
            "xv": Variable([284.5, 285.5, 285.5, 284.5]),
            "yv": Variable([44.5, 44.5, 45.5, 45.5]),
        }
        row = {"f09_i_1based": "1", "f09_j_1based": "1",
               "latitude": "45", "longitude": "-75", "restart_grid_1based": "42"}
        self.assertEqual(footprint(domain, row), [
            [-75.5, 44.5], [-74.5, 44.5], [-74.5, 45.5],
            [-75.5, 45.5], [-75.5, 44.5],
        ])
        row["longitude"] = "-76"
        with self.assertRaisesRegex(ValueError, "centre mismatch"):
            footprint(domain, row)


if __name__ == "__main__":
    unittest.main()
