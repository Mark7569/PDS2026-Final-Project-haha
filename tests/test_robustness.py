import importlib.util
from pathlib import Path
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("robustness", ROOT / "code/07_robustness.py")
robustness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(robustness)


def fixture():
    rows = []
    for county in range(6):
        state = ("FL", "FL", "CA", "CA", "OR", "OR")[county]
        for t in range(-3, 4):
            if county == 4 and t == -2:
                continue
            rows.append({
                "comparison": "FL",
                "fips": f"{county:05d}",
                "state": state,
                "year": 2010 + t,
                "years_from_policy": t,
                "population_2006": 150_000,
                "treated": state == "FL",
                "post": t >= 0,
                "mme_per_capita": 100 + county * 4 + t * (county + 1)
                    + (t >= 0) * county + (t * t) * (county + 1) * 0.17,
                "deaths_per_100k": None if county == 0 and t == 0 else
                    10 + county + t * 0.1 * (county + 1) + (t >= 0) * county * 0.2
                    + (t * t) * (county + 1) * 0.031,
            })
    return pd.DataFrame(rows)


class RobustnessTests(unittest.TestCase):
    def test_complete_sample_excludes_missing_d1_and_absent_year(self):
        complete = robustness.complete_d1_counties(fixture())
        self.assertEqual(set(complete["fips"]), {"00001", "00002", "00003", "00005"})
        self.assertEqual(len(complete), 28)

    def test_duplicate_county_year_is_rejected(self):
        data = fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate county-years"):
            robustness.complete_d1_counties(pd.concat([data, data.iloc[[0]]]))

    def test_results_match_baseline_and_switch_clusters_without_changing_estimates(self):
        data = fixture()
        results = robustness.robustness_results(data)
        self.assertEqual(len(results), 48)
        mortality = results[
            (results["outcome"] == "deaths_per_100k")
            & (results["sample"] == "primary")
        ].set_index(["cluster", "estimate"])
        baseline = robustness.analysis.regressions(data.dropna(subset=["deaths_per_100k"]),
                                                   "FL", "deaths_per_100k")
        for expected in baseline:
            county = mortality.loc[("county", expected["estimate"])]
            state = mortality.loc[("state", expected["estimate"])]
            self.assertAlmostEqual(county["coef"], expected["coef"])
            self.assertAlmostEqual(county["se"], expected["se"])
            self.assertAlmostEqual(state["coef"], expected["coef"])
        complete = results[
            (results["sample"] == "complete_d1_counties") & (results["cluster"] == "county")
        ]
        self.assertTrue(complete["n_counties"].eq(4).all())
        self.assertTrue(complete["treated_counties"].eq(1).all())
        self.assertTrue(complete["control_counties"].eq(3).all())


if __name__ == "__main__":
    unittest.main()
