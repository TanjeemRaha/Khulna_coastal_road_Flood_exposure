"""Step 02: validate/crop WRI depth rasters and make flood-extent polygons."""

from __future__ import annotations

import argparse
import sys

import geopandas as gpd

from coastal_flood.common import print_heading
from coastal_flood.hazards import (
    HazardPreparationError,
    obtain_scenario_rasters,
    prepare_all_scenarios,
)
from coastal_flood.settings import ConfigurationError, load_scenarios, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/project.toml")
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Permit downloads of missing global WRI GeoTIFF files",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download configured raster files again even if already present",
    )
    args = parser.parse_args()

    try:
        settings = load_settings(args.config)
        print_heading(
            "STEP 02 - PREPARE COASTAL FLOOD SCENARIOS",
            "Crops depth rasters in their native grid, converts depths to metres, and polygonizes flooded cells.",
        )
        if not settings.boundary_output.exists():
            raise HazardPreparationError(
                f"Prepared boundary is missing: {settings.boundary_output}. Run Step 01 first."
            )
        district = gpd.read_file(settings.boundary_output, layer="khulna_boundary")
        scenarios = load_scenarios(settings)
        print(f"  Enabled scenarios: {len(scenarios)}")
        print(f"  Exposure thresholds (strictly greater than): {settings.thresholds_m} metres")
        obtain_scenario_rasters(
            scenarios,
            allow_download=args.download_missing or args.force_download,
            force_download=args.force_download,
        )
        inventory = prepare_all_scenarios(scenarios, district, settings)
        print(f"\nPrepared {len(inventory)} scenario-threshold combinations.")
        print("Step 02 complete. Inspect hazard_inventory.csv and the flood extents.")
        return 0
    except (ConfigurationError, HazardPreparationError, FileNotFoundError) as error:
        print(f"\nERROR IN STEP 02: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(
            f"\nUNEXPECTED FILE/GIS ERROR IN STEP 02 ({type(error).__name__}): {error}\n"
            "Close open rasters/GeoPackages, check free disk space, and rerun.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
