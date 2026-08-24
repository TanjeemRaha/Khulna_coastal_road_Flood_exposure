from __future__ import annotations

from dataclasses import replace
import json
import zipfile

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, box

from coastal_flood.common import threshold_slug
from coastal_flood.downloads import DownloadError, extract_geofabrik_roads
from coastal_flood.exposure import _truthy_osm_flag, analyze_one_extent
from coastal_flood.hazards import _exact_inventory_integer
from coastal_flood.settings import (
    ConfigurationError,
    _validate_wri_filename_metadata,
    load_scenarios,
    load_settings,
)
from coastal_flood.vectors import normalize_route_reference


def test_threshold_slug_is_filename_safe():
    assert threshold_slug(0.3) == "depth_0p30m"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("N 7", "N7"), ("R-760", "R760"), ("N7; N 709", "N7;N709"), (None, None)],
)
def test_route_reference_normalization(raw, expected):
    assert normalize_route_reference(raw) == expected


def test_demo_settings_use_utm_45n_and_ordered_thresholds():
    settings = load_settings("config/demo_project.toml")
    assert settings.analysis_crs == "EPSG:32645"
    assert settings.thresholds_m == (0.0, 0.1, 0.3, 0.5, 1.0)


def test_scenario_catalog_columns_are_aligned():
    demo = load_scenarios(load_settings("config/demo_project.toml"))
    real = load_scenarios(load_settings("config/project.toml"))
    assert demo["scenario_id"].tolist() == ["demo_baseline", "demo_future"]
    assert real["scenario_id"].tolist() == [
        "hist_rp100",
        "rcp45_2050_rp100",
        "rcp85_2050_rp100",
    ]
    assert real["depth_unit"].eq("m").all()


def test_scenario_catalog_requires_stable_provenance_columns(tmp_path):
    settings = load_settings("config/demo_project.toml")
    catalog = pd.read_csv(settings.scenario_catalog, dtype=str, keep_default_na=False)
    catalog = catalog.drop(columns="source_url")
    path = tmp_path / "missing_provenance_column.csv"
    catalog.to_csv(path, index=False)

    with pytest.raises(ConfigurationError, match="source_url"):
        load_scenarios(replace(settings, scenario_catalog=path))


def test_scenario_ids_are_unique_on_case_insensitive_windows_filesystems(tmp_path):
    settings = load_settings("config/demo_project.toml")
    catalog = pd.read_csv(settings.scenario_catalog, dtype=str, keep_default_na=False)
    duplicate = catalog.iloc[[0]].copy()
    duplicate.loc[:, "scenario_id"] = catalog.iloc[0]["scenario_id"].upper()
    path = tmp_path / "case_collision.csv"
    pd.concat([catalog, duplicate], ignore_index=True).to_csv(path, index=False)

    with pytest.raises(ConfigurationError, match="capitalization is ignored"):
        load_scenarios(replace(settings, scenario_catalog=path))


def test_nodata_override_must_be_finite(tmp_path):
    settings = load_settings("config/demo_project.toml")
    catalog = pd.read_csv(settings.scenario_catalog, dtype=str, keep_default_na=False)
    catalog.loc[0, "nodata_override"] = "nan"
    path = tmp_path / "nan_nodata.csv"
    catalog.to_csv(path, index=False)

    with pytest.raises(ConfigurationError, match="finite numeric"):
        load_scenarios(replace(settings, scenario_catalog=path))


def test_nanosecond_timestamp_is_parsed_without_float_precision_loss():
    timestamp = "1777777777123456789"
    assert _exact_inventory_integer(timestamp, "timestamp") == 1_777_777_777_123_456_789


def test_failed_geofabrik_reextract_invalidates_old_success_marker(tmp_path):
    archive = tmp_path / "roads.zip"
    output = tmp_path / "extracted"
    output.mkdir()
    marker = output / "extraction_complete.json"
    marker.write_text(json.dumps({"old": True}), encoding="utf-8")
    for suffix in (".shp", ".shx", ".dbf", ".prj"):
        (output / f"gis_osm_roads_free_1{suffix}").write_bytes(b"old")

    # This deliberately incomplete archive represents an interrupted/bad update.
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("gis_osm_roads_free_1.shp", b"new")

    with pytest.raises(DownloadError, match="missing required component"):
        extract_geofabrik_roads(archive, output, force=True)
    assert not marker.exists()


def test_geofabrik_boolean_flags_are_understood():
    values = pd.Series(["T", "F", "yes", "no", "1", "0", None])
    assert _truthy_osm_flag(values).tolist() == [True, False, True, False, True, False, False]


def test_wri_filename_cannot_be_mislabeled():
    scenarios = load_scenarios(load_settings("config/project.toml"))
    scenarios.loc[0, "return_period_years"] = 50
    with pytest.raises(ConfigurationError, match="contradicts"):
        _validate_wri_filename_metadata(scenarios)


def test_measurement_crs_must_use_projected_metre_units(tmp_path):
    source = load_settings("config/demo_project.toml").config_path.read_text(encoding="utf-8")
    invalid = source.replace('analysis_crs = "EPSG:32645"', 'analysis_crs = "EPSG:4326"')
    config = tmp_path / "invalid_crs.toml"
    config.write_text(invalid, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="projected CRS"):
        load_settings(config)


def test_dissolved_overlap_does_not_double_count_road(tmp_path):
    settings = load_settings("config/demo_project.toml")
    geometry = LineString([(0, 0), (1000, 0)])
    roads = gpd.GeoDataFrame(
        {
            "road_part_id": ["road_1"],
            "source_id": ["1"],
            "road_name": ["Test road"],
            "road_ref": [pd.NA],
            "normalized_route_ref": [pd.NA],
            "road_class_raw": ["primary"],
            "road_class_std": ["Major"],
            "bridge": ["no"],
            "tunnel": ["no"],
            "oneway": ["no"],
            "length_km": [1.0],
            "exact_duplicate_geometry": [False],
        },
        geometry=[geometry],
        crs=settings.analysis_crs,
    )
    # The polygons overlap from x=250 to x=500. Dissolving should expose 0.75 km,
    # not 1.00 km from summing the overlap twice.
    extent = gpd.GeoDataFrame(
        {"scenario_id": ["test", "test"], "threshold_m": [0.0, 0.0]},
        geometry=[box(0, -100, 500, 100), box(250, -100, 750, 100)],
        crs=settings.analysis_crs,
    )
    path = tmp_path / "extent.gpkg"
    extent.to_file(path, layer="flood_extent", driver="GPKG")
    inventory_row = pd.Series(
        {
            "scenario_id": "test",
            "display_name": "Test",
            "climate_scenario": "historical",
            "year": "historical",
            "return_period_years": 100,
            "subsidence": "nosub",
            "slr_percentile": "baseline",
            "comparison_family": "test",
            "sort_order": 1,
            "threshold_m": 0.0,
            "flood_extent_path": str(path),
        }
    )
    metrics, exposed = analyze_one_extent(roads, inventory_row, settings)
    assert metrics.loc[0, "exposed_road_km"] == pytest.approx(0.75)
    assert exposed["exposed_road_km"].sum() == pytest.approx(0.75)
