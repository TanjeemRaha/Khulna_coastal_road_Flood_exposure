"""Step 03: intersect roads with flood extents and calculate exposure length."""

from __future__ import annotations

import argparse
import sys

import geopandas as gpd
import pandas as pd

from coastal_flood.common import print_heading
from coastal_flood.exposure import ExposureAnalysisError, calculate_all_exposure
from coastal_flood.hazards import (
    HazardPreparationError,
    validate_hazard_integrity,
    validate_hazard_inventory,
)
from coastal_flood.settings import ConfigurationError, load_scenarios, load_settings
from coastal_flood.vectors import VectorPreparationError, validate_vector_preparation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/project.toml")
    args = parser.parse_args()

    try:
        settings = load_settings(args.config)
        print_heading(
            "STEP 03 - CALCULATE ROAD EXPOSURE",
            f"Intersects the same {settings.analysis_crs} road denominator with each dissolved flood extent.",
        )
        if not settings.roads_output.exists():
            raise ExposureAnalysisError(
                f"Prepared roads are missing: {settings.roads_output}. Run Step 01 first."
            )
        if not settings.hazard_inventory.exists():
            raise ExposureAnalysisError(
                f"Hazard inventory is missing: {settings.hazard_inventory}. Run Step 02 first."
            )
        validate_vector_preparation(settings)
        roads = gpd.read_file(settings.roads_output, layer="khulna_roads")
        inventory = pd.read_csv(settings.hazard_inventory, keep_default_na=False)
        scenarios = load_scenarios(settings)
        validate_hazard_inventory(inventory, scenarios, settings)
        validate_hazard_integrity(settings)
        results = calculate_all_exposure(roads, inventory, settings)

        headline = results["overall"].loc[
            results["overall"]["threshold_m"].eq(settings.headline_threshold_m)
        ]
        print(
            f"\nHeadline results (modeled depth > {settings.headline_threshold_m:g} m):"
        )
        print(
            headline[["display_name", "total_road_km", "exposed_road_km", "exposed_percent"]]
            .to_string(
                index=False,
                formatters={
                    "total_road_km": "{:,.2f}".format,
                    "exposed_road_km": "{:,.2f}".format,
                    "exposed_percent": "{:,.2f}%".format,
                },
            )
        )
        print("\nStep 03 complete. All critical length and reconciliation checks passed.")
        return 0
    except (
        ConfigurationError,
        HazardPreparationError,
        VectorPreparationError,
        ExposureAnalysisError,
        FileNotFoundError,
        ValueError,
    ) as error:
        print(f"\nERROR IN STEP 03: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(
            f"\nUNEXPECTED FILE/GIS ERROR IN STEP 03 ({type(error).__name__}): {error}\n"
            "Close open outputs, check free disk space, and rerun the indicated earlier step.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
