"""Compare complete-D1 county samples and county- versus state-clustered SEs.

The input must be an analysis panel built using the default D1 mortality outcome.
State-clustered confidence intervals are unreliable with few state clusters,
especially with only one treated state; they are descriptive sensitivity checks.
"""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd


spec = importlib.util.spec_from_file_location("analysis", Path(__file__).with_name("06_analysis.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def complete_d1_counties(data, years_before=3, years_after=3):
    """Keep counties with a nonmissing D1 rate in every year in the window."""
    data = data[data["years_from_policy"].between(-years_before, years_after)]
    if data.duplicated(["fips", "years_from_policy"]).any():
        raise ValueError("Duplicate county-years in comparison")
    grouped = data.groupby("fips")["deaths_per_100k"]
    expected_years = years_before + years_after + 1
    counts = grouped.agg(["size", "count"])
    complete = counts.index[(counts["size"] == expected_years) & (counts["count"] == expected_years)]
    return data[data["fips"].isin(complete)]


def robustness_results(panel, years_before=3, years_after=3, min_population_2006=150_000):
    """Fit the primary and complete-reporting samples under both cluster choices."""
    if years_before < 0 or years_after < 0:
        raise ValueError("Window lengths must be non-negative")
    panel = panel[
        panel["years_from_policy"].between(-years_before, years_after)
        & (panel["population_2006"] >= min_population_2006)
    ].copy()
    if panel.empty:
        raise ValueError("No counties in the requested analysis window and population scope")
    if panel[["comparison", "fips", "state", "years_from_policy", "treated", "post"]].isna().any().any():
        raise ValueError("Missing comparison, county, state, policy year, or treatment information")

    results = []
    for comparison, data in panel.groupby("comparison"):
        complete = complete_d1_counties(data, years_before, years_after)
        for sample_name, sample in [("primary", data), ("complete_d1_counties", complete)]:
            for outcome in analysis.OUTCOMES:
                rows = sample.dropna(subset=[outcome])
                if rows.empty or rows["treated"].nunique() != 2:
                    raise ValueError(f"{comparison}: {sample_name} has no treated/control data for {outcome}")
                for cluster, column in [("county", "fips"), ("state", "state")]:
                    model_rows = analysis.regressions(rows, comparison, outcome, cluster_by=column)
                    for row in model_rows:
                        row.update({
                            "sample": sample_name,
                            "cluster": cluster,
                            "treated_counties": rows.loc[rows["treated"], "fips"].nunique(),
                            "control_counties": rows.loc[~rows["treated"], "fips"].nunique(),
                            "n_states": rows["state"].nunique(),
                        })
                    results.extend(model_rows)
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("panel", help="analysis panel built with the D1 mortality outcome")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--years-before", type=int, default=3)
    parser.add_argument("--years-after", type=int, default=3)
    parser.add_argument("--min-population-2006", type=int, default=150_000)
    args = parser.parse_args()

    results = robustness_results(
        pd.read_parquet(args.panel), args.years_before, args.years_after, args.min_population_2006
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    output_file = output / "robustness_results.csv"
    results.to_csv(output_file, index=False)
    print(f"Wrote {len(results)} estimates to {output_file}")
    print("Caution: conventional state-clustered intervals are unreliable with few treated states.")


if __name__ == "__main__":
    main()
