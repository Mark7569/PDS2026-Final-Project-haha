import importlib.util
import itertools
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mortality_bounds", ROOT / "code/08_mortality_bounds.py")
bounds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bounds)


def fixture(archive_path, explicit_missing=False):
    rows = []
    with zipfile.ZipFile(archive_path, "w") as archive:
        for t in range(-3, 4):
            year = 2010 + t
            source = ["County Code\tYear\tDrug/Alcohol Induced Cause Code\tDeaths"]
            for county in range(1, 5):
                fips = f"{county:05d}"
                missing = (county, t) in {(1, 0), (3, -1)}
                deaths = None if missing else 10 + county + t + (county == 1 and t >= 0)
                source.append(f"{county}\t{year}\tO9\t100")
                if deaths is not None:
                    source.append(f"{county}\t{year}\tD1\t{deaths}")
                elif explicit_missing and county == 1:
                    source.append(f"{county}\t{year}\tD1\tMissing")
                population = 150_000 + county * 10_000
                rows.append({
                    "comparison": "FL", "fips": fips, "year": year,
                    "population": population, "population_2006": population,
                    "treated": county <= 2, "post": t >= 0, "years_from_policy": t,
                    "overdose_deaths": deaths,
                    "deaths_per_100k": None if deaths is None else deaths / population * 100_000,
                })
            archive.writestr(f"Underlying Cause of Death, {year}.txt", "\n".join(source) + "\n")
    return pd.DataFrame(rows)


class MortalityBoundsTests(unittest.TestCase):
    def test_bounds_match_exhaustive_endpoint_regressions_and_observed_estimates(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "mortality.zip"
            panel = fixture(archive)
            results = bounds.calculate_bounds(panel, archive)
        data = panel.assign(t=panel["years_from_policy"], post=panel["post"].astype(int),
                            treated=panel["treated"].astype(int))
        missing_indices = data.index[data["deaths_per_100k"].isna()]
        for model, (formula, contrasts) in bounds.SPECIFICATIONS.items():
            observed = smf.ols(f"deaths_per_100k ~ {formula}", data=data).fit()
            all_fits = []
            for endpoints in itertools.product((0, 9), repeat=len(missing_indices)):
                hypothetical = data.copy()
                for index, count in zip(missing_indices, endpoints):
                    hypothetical.loc[index, "deaths_per_100k"] = count / hypothetical.loc[index, "population"] * 100_000
                all_fits.append(smf.ols(f"deaths_per_100k ~ {formula}", data=hypothetical).fit())
            for name, expression in contrasts:
                row = results.loc[(results["model"] == model) & (results["contrast"] == name)].iloc[0]
                estimates = [float(fit.t_test(expression).effect.item()) for fit in all_fits]
                self.assertAlmostEqual(row["bound_low"], min(estimates))
                self.assertAlmostEqual(row["bound_high"], max(estimates))
                self.assertAlmostEqual(row["observed_estimate"], float(observed.t_test(expression).effect.item()))

    def test_explicit_missing_is_not_treated_as_suppression(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "mortality.zip"
            panel = fixture(archive, explicit_missing=True)
            with self.assertRaisesRegex(ValueError, "Explicit Missing"):
                bounds.calculate_bounds(panel, archive)

    def test_panel_values_must_match_source(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "mortality.zip"
            panel = fixture(archive)
            panel.loc[0, "overdose_deaths"] += 1
            panel.loc[0, "deaths_per_100k"] = panel.loc[0, "overdose_deaths"] / panel.loc[0, "population"] * 100_000
            with self.assertRaisesRegex(ValueError, "do not match"):
                bounds.calculate_bounds(panel, archive)

    def test_rank_deficient_design_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            bounds.contrast_bounds(np.ones((3, 2)), [1, 0], [1, 2, np.nan], [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
