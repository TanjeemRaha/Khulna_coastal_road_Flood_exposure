"""Create synthetic test inputs under data/demo and outputs/demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, MultiLineString, Polygon

from coastal_flood.common import print_heading, print_saved
from coastal_flood.settings import load_settings


def create_demo_boundary(path: Path) -> None:
    """Create Khulna plus two neighbours to test exact ADM2 selection."""

    boundaries = gpd.GeoDataFrame(
        {
            "shapeName": ["Khulna", "Bagerhat", "Satkhira"],
            "shapeGroup": ["BGD", "BGD", "BGD"],
            "shapeType": ["ADM2", "ADM2", "ADM2"],
        },
        geometry=[
            Polygon(
                [
                    (89.20, 22.56),
                    (89.66, 22.56),
                    (89.71, 22.70),
                    (89.64, 22.94),
                    (89.30, 22.96),
                    (89.18, 22.80),
                    (89.20, 22.56),
                ]
            ),
            Polygon([(89.66, 22.56), (89.90, 22.56), (89.90, 22.94), (89.66, 22.94)]),
            Polygon([(88.95, 22.56), (89.20, 22.56), (89.20, 22.94), (88.95, 22.94)]),
        ],
        crs="EPSG:4326",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    boundaries.to_file(path, layer="adm2", driver="GPKG")


def create_demo_roads(path: Path) -> None:
    """Create roads with Geofabrik-like attribute names and varied flood contact."""

    records = [
        (1001, "trunk", "Demo National Highway", "N7", "no", "no", "yes", LineString([(89.42, 22.58), (89.44, 22.94)])),
        (1002, "primary", "Demo East-West Road", "R760", "no", "no", "no", LineString([(89.21, 22.68), (89.68, 22.72)])),
        (1003, "secondary", "Riverbank Road", None, "yes", "no", "no", LineString([(89.27, 22.60), (89.34, 22.70), (89.38, 22.84)])),
        (1004, "tertiary", "Northern Connector", None, "no", "no", "no", LineString([(89.22, 22.86), (89.64, 22.88)])),
        (1005, "unclassified", "Village Road A", None, "no", "no", "no", LineString([(89.25, 22.62), (89.60, 22.82)])),
        (1006, "residential", "Neighbourhood Road", None, "no", "no", "no", LineString([(89.31, 22.76), (89.58, 22.76)])),
        (1007, "service", "Port Access", None, "no", "no", "yes", LineString([(89.48, 22.58), (89.55, 22.68)])),
        (1008, "footway", "Excluded Footpath", None, "no", "no", "no", LineString([(89.23, 22.64), (89.62, 22.64)])),
        (
            1009,
            "residential",
            "Multipart Local Road",
            None,
            "no",
            "no",
            "no",
            MultiLineString(
                [
                    [(89.30, 22.80), (89.38, 22.82)],
                    [(89.50, 22.84), (89.60, 22.85)],
                ]
            ),
        ),
    ]
    roads = gpd.GeoDataFrame(
        records,
        columns=["osm_id", "fclass", "name", "ref", "bridge", "tunnel", "oneway", "geometry"],
        crs="EPSG:4326",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    roads.to_file(path, layer="roads", driver="GPKG")


def create_demo_rasters(directory: Path) -> None:
    """Create baseline and future depth grids in metres."""

    directory.mkdir(parents=True, exist_ok=True)
    resolution = 0.01
    width, height = 55, 45
    west, north = 89.18, 22.98
    transform = from_origin(west, north, resolution, resolution)
    longitudes = west + (np.arange(width) + 0.5) * resolution
    latitudes = north - (np.arange(height) + 0.5) * resolution
    lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)

    # Synthetic coastal gradient and tidal channel.
    baseline_coast = np.clip((22.70 - lat_grid) * 8.0, 0.0, 2.4)
    baseline_river = np.exp(-((lon_grid - 89.43) / 0.025) ** 2) * np.clip(
        (22.84 - lat_grid) * 2.0, 0.0, 1.0
    )
    baseline = np.maximum(baseline_coast, baseline_river).astype("float32")

    future_coast = np.clip((22.80 - lat_grid) * 8.0, 0.0, 3.2)
    future_river = np.exp(-((lon_grid - 89.43) / 0.045) ** 2) * np.clip(
        (22.92 - lat_grid) * 2.3, 0.0, 1.5
    )
    future = np.maximum(future_coast, future_river).astype("float32")

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform,
        "nodata": -9999.0,
        "compress": "deflate",
    }
    for filename, values, scenario in (
        ("baseline_demo.tif", baseline, "demo_baseline"),
        ("future_demo.tif", future, "demo_future"),
    ):
        path = directory / filename
        with rasterio.open(path, "w", **profile) as dataset:
            dataset.write(values, 1)
            dataset.update_tags(
                scenario_id=scenario,
                units="metres",
                warning="SYNTHETIC DEMONSTRATION DATA - NOT REAL FLOOD HAZARD",
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/demo_project.toml")
    args = parser.parse_args()
    settings = load_settings(args.config)

    print_heading(
        "DEMO SETUP - CREATE SYNTHETIC INPUTS",
        "Creates invented data only, allowing every analytical step to be tested.",
    )
    boundary_path = settings.boundary_source_file
    roads_path = settings.roads_source_file
    if boundary_path is None or roads_path is None:
        raise ValueError("The demo config must define local boundary and road source paths.")
    create_demo_boundary(boundary_path)
    create_demo_roads(roads_path)
    create_demo_rasters(settings.raw_hazard_dir)
    rhd = pd.DataFrame(
        [
            {
                "rhd_road_number": "N7",
                "rhd_road_name": "Demo National Highway",
                "source_url": "synthetic",
                "checked_date": "",
                "notes": "DEMO ONLY",
            },
            {
                "rhd_road_number": "R760",
                "rhd_road_name": "Demo East-West Road",
                "source_url": "synthetic",
                "checked_date": "",
                "notes": "DEMO ONLY",
            },
        ]
    )
    settings.rhd_reference_file.parent.mkdir(parents=True, exist_ok=True)
    rhd.to_csv(settings.rhd_reference_file, index=False)

    for path in (boundary_path, roads_path, settings.raw_hazard_dir, settings.rhd_reference_file):
        print_saved(path)
    print("\nReminder: every demo output is synthetic and unsuitable for research conclusions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
