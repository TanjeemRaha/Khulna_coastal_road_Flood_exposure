"""Step 01: obtain/select Khulna boundary and prepare the OSM road network."""

from __future__ import annotations

import argparse
import sys

from coastal_flood.common import print_heading
from coastal_flood.downloads import DownloadError, obtain_boundary_source, obtain_roads_source
from coastal_flood.settings import ConfigurationError, load_settings
from coastal_flood.vectors import (
    VectorPreparationError,
    create_road_inventory,
    invalidate_vector_manifest,
    prepare_boundary,
    prepare_roads,
    road_scope_summary,
    write_vector_preparation_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/project.toml", help="TOML project configuration")
    parser.add_argument(
        "--download-roads",
        action="store_true",
        help="Permit the relatively large Bangladesh Geofabrik road ZIP download",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download source files again even if cached copies exist",
    )
    args = parser.parse_args()

    try:
        settings = load_settings(args.config)
        invalidate_vector_manifest(settings)
        print_heading(
            "STEP 01 - PREPARE THE STUDY BOUNDARY AND ROAD NETWORK",
            f"Selects ADM2 Khulna, clips motor-vehicle roads, and measures length in {settings.analysis_crs}.",
        )
        boundary_source = obtain_boundary_source(settings, force=args.force_download)
        district = prepare_boundary(boundary_source, settings)
        roads_source = obtain_roads_source(
            settings,
            allow_download=args.download_roads or args.force_download,
            force=args.force_download,
        )
        roads = prepare_roads(roads_source, district, settings)
        create_road_inventory(roads, settings, roads_source)
        write_vector_preparation_manifest(settings, boundary_source, roads_source)
        scope = road_scope_summary(roads)
        print("\nRoad denominator by standardized class:")
        print(scope.to_string(index=False, formatters={"total_road_km": "{:,.2f}".format}))
        print("\nStep 01 complete. Inspect the boundary, road GeoPackage, and road inventory.")
        return 0
    except (ConfigurationError, DownloadError, VectorPreparationError, FileNotFoundError) as error:
        print(f"\nERROR IN STEP 01: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(
            f"\nUNEXPECTED FILE/GIS ERROR IN STEP 01 ({type(error).__name__}): {error}\n"
            "Close this project's GeoPackages in QGIS/Excel, check free disk space, and rerun.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
