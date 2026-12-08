"""Bound mortality regression estimates when absent D1 counts are below 10.

These are conditional identification bounds for point estimates, not confidence
intervals. They assume that an absent D1 row in an otherwise present county-year
has a count from 0 through 9, as described in the course brief.
"""

import argparse
import importlib.util
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from patsy import dmatrix


spec = importlib.util.spec_from_file_location(
    "mortality_clean", Path(__file__).with_name("02_mortality_clean.py")
)
mortality_clean = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mortality_clean)

SPECIFICATIONS = {
    "levels": (
        "C(fips) + post + post:treated",
        [("DiD in levels", "post:treated = 0")],
    ),
    "trends": (
        "C(fips) + t + t:treated + post + post:treated + post:t + post:t:treated",
        [
            ("Intercept change", "post:treated = 0"),
            ("Slope change", "post:t:treated = 0"),
            ("Pre-period slope gap", "t:treated = 0"),
            ("Gap change, year -1 to year 2",
             "2*post:t:treated + post:treated + 3*t:treated = 0"),
            ("Year-2 deviation from pre-trend", "post:treated + 2*post:t:treated = 0"),
        ],
    ),
}


def source_missing_d1_rows(archive_path):
    """Find explicit Missing D1 rows, which cannot be bounded as suppressed counts."""
    missing = []
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            if not mortality_clean.MEMBER_PATTERN.fullmatch(member):
                continue
            with archive.open(member) as raw:
                frame = pd.read_csv(raw, sep="\t", usecols=mortality_clean.INPUT_COLUMNS, dtype=str)
            rows = frame[
                frame["Drug/Alcohol Induced Cause Code"].eq("D1")
                & frame["Deaths"].str.strip().eq("Missing")
            ].copy()
            if not rows.empty:
                missing.append(pd.DataFrame({
                    "fips": rows["County Code"].str.strip().str.zfill(5),
                    "year": pd.to_numeric(rows["Year"]).astype(int),
                }))
    if not missing:
        return pd.DataFrame(columns=["fips", "year"])
    return pd.concat(missing, ignore_index=True)


def validate_source(panel, archive_path):
    """Require panel D1 values to match the source and reject unbounded missing rows."""
    source = mortality_clean.clean_archive(archive_path).rename(columns={"county_fips": "fips"})
    source = source[["fips", "year", "d1_deaths"]]
    checked = panel.merge(source, on=["fips", "year"], how="left",
                          validate="many_to_one", indicator=True)
    if checked["_merge"].ne("both").any():
        raise ValueError("A panel county-year is absent from the source; its D1 count cannot be bounded")
    panel_counts = pd.to_numeric(checked["overdose_deaths"], errors="raise")
    source_counts = checked["d1_deaths"]
    equal = (panel_counts.isna() & source_counts.isna()) | panel_counts.eq(source_counts).fillna(False)
    if not equal.all():
        raise ValueError("Panel mortality counts do not match the archive's D1 counts")
    missing = checked.loc[panel_counts.isna(), ["fips", "year"]].drop_duplicates()
    explicit = source_missing_d1_rows(archive_path)
    if not missing.merge(explicit, on=["fips", "year"], how="inner").empty:
        raise ValueError("Explicit Missing D1 counts cannot be assumed to be below 10")


def contrast_bounds(design, contrast, rates, maximum_missing_rates):
    """Optimize a linear OLS contrast over independent intervals for missing rates."""
    x = np.asarray(design, dtype=float)
    c = np.asarray(contrast, dtype=float).reshape(-1)
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Regression design is rank deficient; the contrast may not be identified")
    weights = c @ np.linalg.pinv(x)
    rates = np.asarray(rates, dtype=float)
    maximum_missing_rates = np.asarray(maximum_missing_rates, dtype=float)
    observed = np.isfinite(rates)
    known = weights[observed] @ rates[observed]
    upper_contributions = weights[~observed] * maximum_missing_rates[~observed]
    return (
        float(known + np.minimum(upper_contributions, 0).sum()),
        float(known + np.maximum(upper_contributions, 0).sum()),
    )


def calculate_bounds(panel, archive_path):
    """Use the original seven-year, >=150,000 population comparison samples."""
    required = [
        "comparison", "fips", "year", "population", "population_2006",
        "treated", "post", "years_from_policy", "overdose_deaths", "deaths_per_100k",
    ]
    missing_columns = set(required) - set(panel.columns)
    if missing_columns:
        raise ValueError(f"Panel is missing required columns: {sorted(missing_columns)}")
    rows = panel.loc[
        panel["years_from_policy"].between(-3, 3) & panel["population_2006"].ge(150_000)
    ].copy()
    if rows.empty or rows[required[:8]].isna().any().any():
        raise ValueError("Empty sample or missing comparison, population, or treatment information")
    if rows.duplicated(["comparison", "fips", "year"]).any():
        raise ValueError("Duplicate comparison county-years")
    if not rows.groupby(["comparison", "fips"])["years_from_policy"].agg(
        lambda years: len(years) == 7 and set(years) == set(range(-3, 4))
    ).all():
        raise ValueError("Every county must have all seven policy-window years in the panel")
    if not rows.groupby(["comparison", "fips"])["treated"].nunique().eq(1).all():
        raise ValueError("County treatment status must not change within a comparison")
    if not rows.assign(policy_year=rows["year"] - rows["years_from_policy"]).groupby(
        "comparison"
    )["policy_year"].nunique().eq(1).all():
        raise ValueError("Year and policy-relative year do not agree within a comparison")
    if rows["population"].le(0).any():
        raise ValueError("Population must be positive")
    if not rows["treated"].isin([True, False]).all() or not rows["post"].isin([True, False]).all():
        raise ValueError("Treatment and post indicators must be boolean")
    if not rows["post"].astype(bool).eq(rows["years_from_policy"].ge(0)).all():
        raise ValueError("Post indicator does not match the policy window")
    expected_rates = rows["overdose_deaths"] / rows["population"] * 100_000
    if not np.allclose(rows["deaths_per_100k"], expected_rates, equal_nan=True):
        raise ValueError("Panel mortality rates do not match counts and population")
    validate_source(rows, archive_path)

    results = []
    for comparison, group in rows.groupby("comparison", sort=True):
        if group["treated"].nunique() != 2:
            raise ValueError(f"{comparison}: both treated and control counties are required")
        group = group.assign(
            t=group["years_from_policy"],
            post=group["post"].astype(int),
            treated=group["treated"].astype(int),
        )
        observed = group["deaths_per_100k"].notna().to_numpy()
        max_rates = 9 * 100_000 / group["population"].to_numpy()
        for model, (formula, contrasts) in SPECIFICATIONS.items():
            design = dmatrix(formula, group, return_type="dataframe")
            observed_design = dmatrix(formula, group.loc[observed], return_type="dataframe")
            observed_x = observed_design.to_numpy()
            if np.linalg.matrix_rank(observed_x) < observed_x.shape[1]:
                raise ValueError(f"{comparison}: observed {model} model is rank deficient")
            observed_fit = np.linalg.lstsq(
                observed_x, group.loc[observed, "deaths_per_100k"].to_numpy(), rcond=None
            )[0]
            for name, expression in contrasts:
                contrast = design.design_info.linear_constraint(expression).coefs[0]
                observed_contrast = observed_design.design_info.linear_constraint(expression).coefs[0]
                lower, upper = contrast_bounds(
                    design, contrast, group["deaths_per_100k"], max_rates
                )
                results.append({
                    "comparison": comparison,
                    "model": model,
                    "contrast": name,
                    "observed_estimate": float(observed_contrast @ observed_fit),
                    "bound_low": lower,
                    "bound_high": upper,
                    "missing_county_years": int((~observed).sum()),
                    "eligible_county_years": len(group),
                    "eligible_counties": group["fips"].nunique(),
                })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("panel", help="D1 analysis panel parquet")
    parser.add_argument("mortality_archive", help="original course Vital Statistics ZIP")
    parser.add_argument("--output", default="outputs/mortality_bounds.csv")
    args = parser.parse_args()
    results = calculate_bounds(pd.read_parquet(args.panel), args.mortality_archive)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(results.round(3).to_string(index=False))
    print(f"\nWrote {len(results)} estimates to {output}")
    print("Bounds assume absent D1 counts are 0-9; they are not confidence intervals.")


if __name__ == "__main__":
    main()
