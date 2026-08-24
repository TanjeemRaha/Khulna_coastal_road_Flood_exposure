"""Validate, crop, normalize, and polygonize WRI flood-depth rasters."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes as raster_shapes
from rasterio.mask import mask as raster_mask
from shapely import get_parts, make_valid, union_all
from shapely.geometry import box, mapping, shape

from .common import (
    cached_sha256,
    cleanup_file_manifest,
    print_saved,
    threshold_slug,
    utc_now_iso,
    write_file_manifest,
    write_json,
)
from .downloads import download_file
from .settings import Settings


class HazardPreparationError(RuntimeError):
    """Raised when a hazard raster or its metadata is unsafe to analyze."""


def hazard_integrity_manifest_path(settings: Settings) -> Path:
    return settings.hazard_dir / "hazard_integrity_manifest.json"


def _hazard_fingerprint(path: Path, calculate_checksum: bool) -> dict[str, object]:
    if not path.exists():
        raise HazardPreparationError(f"Prepared hazard file is missing: {path}")
    stat = path.stat()
    result: dict[str, object] = {"path": str(path.resolve()), "size_bytes": stat.st_size}
    if calculate_checksum:
        result["sha256"] = cached_sha256(path)
    else:
        result["modified_time_ns"] = stat.st_mtime_ns
    return result


def write_hazard_integrity_manifest(settings: Settings, generated_files: list[Path]) -> Path:
    """Fingerprint actual Step 02 outputs used by analysis and maps."""

    actual_files = [path for path in generated_files if path.exists()]
    payload = {
        "created_utc": utc_now_iso(),
        "generated_files": [
            _hazard_fingerprint(path, settings.calculate_source_checksums)
            for path in actual_files
        ],
    }
    path = hazard_integrity_manifest_path(settings)
    write_json(path, payload)
    print_saved(path)
    return path


def validate_hazard_integrity(settings: Settings) -> None:
    """Stop if a processed raster/extent changed after Step 02."""

    path = hazard_integrity_manifest_path(settings)
    if not path.exists():
        raise HazardPreparationError(f"Hazard integrity manifest is missing: {path}. Rerun Step 02.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as error:
        raise HazardPreparationError(f"Cannot read {path}; rerun Step 02: {error}") from error
    records = payload.get("generated_files")
    if not isinstance(records, list) or not records:
        raise HazardPreparationError("Hazard integrity manifest is empty; rerun Step 02.")
    for recorded in records:
        recorded_path = Path(str(recorded.get("path", "")))
        current = _hazard_fingerprint(recorded_path, settings.calculate_source_checksums)
        if current != recorded:
            raise HazardPreparationError(
                f"Prepared hazard output changed for {recorded_path}. Rerun Step 02."
            )


def validate_hazard_inventory(
    inventory: pd.DataFrame,
    scenarios: pd.DataFrame,
    settings: Settings,
) -> None:
    """Ensure a saved inventory still matches the current scenario/config files."""

    required = {
        "scenario_id",
        "display_name",
        "climate_scenario",
        "year",
        "return_period_years",
        "subsidence",
        "slr_percentile",
        "depth_unit",
        "unit_to_m",
        "nodata_override",
        "source_url",
        "data_version",
        "download_date",
        "checksum_sha256",
        "comparison_family",
        "sort_order",
        "threshold_m",
        "source_raster_path",
        "source_size_bytes",
        "source_modified_time_ns",
        "source_sha256",
        "boundary_size_bytes",
        "boundary_sha256",
        "boundary_modified_time_ns",
        "processing_all_touched",
        "processing_analysis_crs",
    }
    missing = sorted(required.difference(inventory.columns))
    if missing:
        raise HazardPreparationError(
            "Hazard inventory is incomplete (missing " + ", ".join(missing) + "); rerun Step 02."
        )

    expected_keys = {
        (str(scenario_id), round(float(threshold), 10))
        for scenario_id in scenarios["scenario_id"]
        for threshold in settings.thresholds_m
    }
    actual_keys = [
        (str(row.scenario_id), round(float(row.threshold_m), 10))
        for row in inventory.itertuples(index=False)
    ]
    if len(actual_keys) != len(set(actual_keys)):
        raise HazardPreparationError("Hazard inventory has duplicate scenario/threshold rows; rerun Step 02.")
    if set(actual_keys) != expected_keys:
        missing_keys = sorted(expected_keys.difference(actual_keys))
        extra_keys = sorted(set(actual_keys).difference(expected_keys))
        raise HazardPreparationError(
            "Hazard inventory is stale relative to config/scenarios.csv. "
            f"Missing combinations: {missing_keys}; extra combinations: {extra_keys}. Rerun Step 02."
        )

    boundary_stat = settings.boundary_output.stat()
    boundary_sizes = {
        _exact_inventory_integer(value, "boundary_size_bytes")
        for value in inventory["boundary_size_bytes"]
    }
    if boundary_sizes != {boundary_stat.st_size}:
        raise HazardPreparationError("Prepared boundary changed after Step 02; rerun Step 02.")
    if settings.calculate_source_checksums:
        boundary_hashes = {
            str(value).strip().casefold() for value in inventory["boundary_sha256"]
        }
        if boundary_hashes != {cached_sha256(settings.boundary_output)}:
            raise HazardPreparationError("Prepared boundary checksum changed; rerun Step 02.")
    else:
        boundary_times = {
            _exact_inventory_integer(value, "boundary_modified_time_ns")
            for value in inventory["boundary_modified_time_ns"]
        }
        if boundary_times != {boundary_stat.st_mtime_ns}:
            raise HazardPreparationError("Prepared boundary timestamp changed; rerun Step 02.")
    if set(inventory["processing_all_touched"].astype(str).str.casefold()) != {
        str(settings.all_touched).casefold()
    }:
        raise HazardPreparationError("processing.all_touched changed; rerun Step 02.")
    if set(inventory["processing_analysis_crs"].astype(str)) != {settings.analysis_crs}:
        raise HazardPreparationError("project.analysis_crs changed; rerun Step 02.")

    comparisons = [
        ("display_name", str),
        ("climate_scenario", lambda value: str(value).strip().casefold()),
        ("year", lambda value: _inventory_year(value)),
        ("return_period_years", lambda value: int(float(value))),
        ("subsidence", lambda value: str(value).strip().casefold()),
        ("slr_percentile", lambda value: str(value).strip().casefold().lstrip("0") or "0"),
        ("depth_unit", lambda value: str(value).strip().casefold()),
        ("unit_to_m", float),
        ("nodata_override", lambda value: _optional_number(value)),
        ("source_url", str),
        ("data_version", str),
        ("download_date", str),
        ("checksum_sha256", lambda value: str(value).strip().casefold()),
        ("comparison_family", str),
        ("sort_order", float),
    ]
    problems: list[str] = []
    for scenario in scenarios.itertuples(index=False):
        rows = inventory.loc[inventory["scenario_id"].astype(str).eq(str(scenario.scenario_id))]
        for field, normalize in comparisons:
            expected = normalize(getattr(scenario, field))
            actual_values = {normalize(value) for value in rows[field]}
            if actual_values != {expected}:
                problems.append(
                    f"{scenario.scenario_id}.{field}: current={expected!r}, inventory={sorted(actual_values, key=str)!r}"
                )
        expected_path = str(Path(scenario.raster_path).resolve())
        actual_paths = {str(Path(str(value)).resolve()) for value in rows["source_raster_path"]}
        if actual_paths != {expected_path}:
            problems.append(
                f"{scenario.scenario_id}.raster_path: current={expected_path!r}, inventory={sorted(actual_paths)!r}"
            )
        source_path = Path(expected_path)
        if not source_path.exists():
            problems.append(f"{scenario.scenario_id}.raster_path no longer exists: {source_path}")
            continue
        inventory_sizes = {
            _exact_inventory_integer(value, "source_size_bytes")
            for value in rows["source_size_bytes"]
        }
        if inventory_sizes != {source_path.stat().st_size}:
            problems.append(
                f"{scenario.scenario_id}.source_size_bytes changed from {sorted(inventory_sizes)} "
                f"to {source_path.stat().st_size}"
            )
        if settings.calculate_source_checksums:
            inventory_hashes = {str(value).strip().casefold() for value in rows["source_sha256"]}
            current_hash = cached_sha256(source_path)
            if inventory_hashes != {current_hash}:
                problems.append(
                    f"{scenario.scenario_id}.source_sha256 changed; rerun Step 02"
                )
        else:
            inventory_times = {
                _exact_inventory_integer(value, "source_modified_time_ns")
                for value in rows["source_modified_time_ns"]
            }
            if inventory_times != {source_path.stat().st_mtime_ns}:
                problems.append(
                    f"{scenario.scenario_id}.source_modified_time_ns changed; rerun Step 02"
                )
    if problems:
        raise HazardPreparationError(
            "Hazard inventory metadata is stale; rerun Step 02:\n  " + "\n  ".join(problems)
        )


def _inventory_year(value: object) -> str:
    text = str(value).strip().casefold()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return "historical" if text in {"hist", "historical", "baseline"} else text


def _exact_inventory_integer(value: object, field: str) -> int:
    """Parse large CSV integers without routing nanosecond timestamps through float."""

    text = str(value).strip()
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as error:
        raise HazardPreparationError(
            f"Hazard inventory field {field!r} is not a valid integer; rerun Step 02."
        ) from error
    if not number.is_finite() or number != number.to_integral_value():
        raise HazardPreparationError(
            f"Hazard inventory field {field!r} is not a finite whole number; rerun Step 02."
        )
    return int(number)


def _optional_number(value: object) -> float | None:
    text = str(value).strip().casefold()
    return None if text in {"", "none", "nan"} else float(text)


def obtain_scenario_rasters(
    scenarios: pd.DataFrame,
    allow_download: bool,
    force_download: bool = False,
) -> None:
    """Check raster availability and optionally download direct catalog URLs."""

    missing_without_url: list[str] = []
    missing_needing_permission: list[str] = []
    for row in scenarios.itertuples(index=False):
        path = Path(row.raster_path)
        if path.exists() and not force_download:
            print(f"  Found raster for {row.scenario_id}: {path}")
        elif not allow_download:
            missing_needing_permission.append(f"{row.scenario_id}: {path.name}")
        elif not str(getattr(row, "source_url", "")).startswith(("https://", "http://")):
            missing_without_url.append(f"{row.scenario_id}: {path}")
        else:
            download_file(str(row.source_url), path, force=force_download)

        if path.exists() and str(getattr(row, "checksum_sha256", "")).strip():
            expected = str(row.checksum_sha256).strip().casefold()
            actual = cached_sha256(path)
            if actual.casefold() != expected:
                raise HazardPreparationError(
                    f"Checksum mismatch for {path.name}. Expected {expected}; calculated {actual}."
                )

    if missing_needing_permission:
        lines = "\n    ".join(missing_needing_permission)
        raise HazardPreparationError(
            "The following global WRI raster(s) are missing:\n    "
            + lines
            + "\nRun Step 02 with --download-missing, or download them manually into the "
            "configured raw hazard directory. These files are large."
        )
    if missing_without_url:
        lines = "\n    ".join(missing_without_url)
        raise HazardPreparationError(
            "No usable direct URL is provided for:\n    " + lines
        )


def _polygonal_only(geometry):
    """Retain polygon components after validity repair/intersection."""

    if geometry is None or geometry.is_empty:
        return None
    fixed = make_valid(geometry)
    pieces = []
    for part in get_parts(fixed):
        if part.geom_type == "Polygon":
            pieces.append(part)
        elif part.geom_type == "MultiPolygon":
            pieces.extend(get_parts(part))
        elif part.geom_type == "GeometryCollection":
            pieces.extend(
                child for child in get_parts(part) if child.geom_type in {"Polygon", "MultiPolygon"}
            )
    return make_valid(union_all(pieces)) if pieces else None


def _write_depth_raster(
    path: Path,
    depth_m: np.ndarray,
    valid: np.ndarray,
    profile: dict,
    scenario_id: str,
) -> None:
    nodata = -9999.0
    output = np.full(depth_m.shape, nodata, dtype="float32")
    output[valid] = depth_m[valid].astype("float32")
    updated = profile.copy()
    updated.update(
        driver="GTiff",
        count=1,
        height=output.shape[0],
        width=output.shape[1],
        dtype="float32",
        nodata=nodata,
        compress="deflate",
        predictor=3,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **updated) as target:
        target.write(output, 1)
        target.update_tags(
            scenario_id=scenario_id,
            units="metres",
            processing="cropped to Khulna; source valid values converted to metres",
            processed_utc=utc_now_iso(),
        )


def _write_binary_mask(
    path: Path,
    flooded: np.ndarray,
    valid: np.ndarray,
    profile: dict,
    scenario_id: str,
    threshold_m: float,
) -> None:
    # 1 = flooded, 0 = valid but not flooded, 255 = nodata/outside district.
    output = np.full(flooded.shape, 255, dtype="uint8")
    output[valid] = 0
    output[flooded] = 1
    updated = profile.copy()
    updated.update(
        driver="GTiff",
        count=1,
        height=output.shape[0],
        width=output.shape[1],
        dtype="uint8",
        nodata=255,
        compress="deflate",
        predictor=1,
    )
    with rasterio.open(path, "w", **updated) as target:
        target.write(output, 1)
        target.update_tags(
            scenario_id=scenario_id,
            flooded_definition=f"depth_m > {threshold_m}",
            processed_utc=utc_now_iso(),
        )


def prepare_one_scenario(
    scenario: pd.Series,
    district: gpd.GeoDataFrame,
    settings: Settings,
) -> list[dict[str, object]]:
    """Prepare one depth raster and one dissolved extent for each threshold."""

    scenario_id = str(scenario["scenario_id"])
    source_path = Path(str(scenario["raster_path"]))
    if not source_path.exists():
        raise HazardPreparationError(f"Hazard raster does not exist: {source_path}")

    print(f"\n  Scenario: {scenario_id} - {scenario['display_name']}")
    print(f"  Reading: {source_path}")
    source_stat = source_path.stat()
    source_checksum = ""
    if settings.calculate_source_checksums:
        print("  Recording/reusing the raw-file SHA256 checksum...")
        source_checksum = cached_sha256(source_path)
    boundary_stat = settings.boundary_output.stat()
    boundary_checksum = (
        cached_sha256(settings.boundary_output) if settings.calculate_source_checksums else ""
    )
    try:
        with rasterio.open(source_path) as source:
            if source.count != 1:
                raise HazardPreparationError(
                    f"{source_path.name} has {source.count} bands; a one-band depth raster is required."
                )
            if source.crs is None:
                raise HazardPreparationError(
                    f"{source_path.name} has no CRS. Document/correct it before analysis."
                )
            nodata_override = scenario.get("nodata_override")
            if source.nodata is None and nodata_override is None:
                raise HazardPreparationError(
                    f"{source_path.name} has no nodata metadata. Set nodata_override in scenarios.csv "
                    "only after checking the WRI data dictionary."
                )

            district_native = district.to_crs(source.crs)
            district_geometry = make_valid(district_native.geometry.union_all())
            if not box(*source.bounds).intersects(district_geometry):
                raise HazardPreparationError(
                    f"Raster bounds do not overlap {settings.district_name}: {source.bounds}"
                )

            try:
                clipped, transform = raster_mask(
                    source,
                    [mapping(district_geometry)],
                    crop=True,
                    filled=False,
                    indexes=1,
                    all_touched=settings.all_touched,
                )
            except ValueError as error:
                raise HazardPreparationError(
                    f"Could not crop {source_path.name} to the district: {error}"
                ) from error

            raw_values = np.asarray(clipped.data, dtype="float64")
            valid = ~np.ma.getmaskarray(clipped) & np.isfinite(raw_values)
            if nodata_override is not None:
                valid &= ~np.isclose(raw_values, float(nodata_override))

            scale = float(source.scales[0]) if source.scales else 1.0
            offset = float(source.offsets[0]) if source.offsets else 0.0
            depth_m = (raw_values * scale + offset) * float(scenario["unit_to_m"])
            negative_count = int(np.count_nonzero(valid & (depth_m < 0)))
            valid &= depth_m >= 0
            if not valid.any():
                raise HazardPreparationError(
                    f"No finite non-negative depth values remain in {source_path.name} over Khulna."
                )

            valid_values = depth_m[valid]
            maximum = float(valid_values.max())
            if maximum > settings.depth_sanity_warning_m:
                warnings.warn(
                    f"Maximum depth for {scenario_id} is {maximum:.2f} m, above the configured "
                    f"sanity warning ({settings.depth_sanity_warning_m:.2f} m). Check units/nodata.",
                    stacklevel=2,
                )

            profile = source.profile.copy()
            profile.update(transform=transform, crs=source.crs)
            source_crs = source.crs.to_string()
            source_resolution_x = abs(float(source.res[0]))
            source_resolution_y = abs(float(source.res[1]))
            source_dtype = source.dtypes[0]
            source_nodata = source.nodata
            source_width = source.width
            source_height = source.height
            source_bounds = ",".join(str(float(value)) for value in source.bounds)
    except rasterio.errors.RasterioError as error:
        raise HazardPreparationError(f"Could not read {source_path}: {error}") from error

    depth_path = settings.hazard_dir / f"{scenario_id}_depth_m.tif"
    _write_depth_raster(depth_path, depth_m, valid, profile, scenario_id)
    print_saved(depth_path)

    results: list[dict[str, object]] = []
    for threshold_m in settings.thresholds_m:
        slug = threshold_slug(threshold_m)
        flooded = valid & (depth_m > threshold_m)
        mask_path = settings.hazard_dir / f"{scenario_id}_{slug}_mask.tif"
        _write_binary_mask(mask_path, flooded, valid, profile, scenario_id, threshold_m)

        polygons = [
            shape(geometry)
            for geometry, value in raster_shapes(
                flooded.astype("uint8"),
                mask=flooded,
                transform=transform,
                connectivity=8,
            )
            if int(value) == 1
        ]
        polygon_path_text = ""
        flood_area_km2 = 0.0
        if polygons:
            flood_geometry = _polygonal_only(union_all(polygons).intersection(district_geometry))
            if flood_geometry is not None and not flood_geometry.is_empty:
                extent = gpd.GeoDataFrame(
                    {
                        "scenario_id": [scenario_id],
                        "threshold_m": [threshold_m],
                        "definition": [f"depth_m > {threshold_m}"],
                    },
                    geometry=[flood_geometry],
                    crs=profile["crs"],
                )
                flood_area_km2 = float(extent.to_crs(settings.analysis_crs).geometry.area.iloc[0] / 1e6)
                polygon_path = settings.hazard_dir / f"{scenario_id}_{slug}_extent.gpkg"
                extent.to_file(polygon_path, layer="flood_extent", driver="GPKG")
                polygon_path_text = str(polygon_path)
                print_saved(polygon_path)

        record = {column: scenario.get(column, "") for column in scenario.index}
        record.update(
            {
                "threshold_m": threshold_m,
                "threshold_slug": slug,
                "source_raster_path": str(source_path),
                "source_size_bytes": source_stat.st_size,
                "source_modified_time_ns": source_stat.st_mtime_ns,
                "source_sha256": source_checksum,
                "boundary_size_bytes": boundary_stat.st_size,
                "boundary_sha256": boundary_checksum,
                "boundary_modified_time_ns": boundary_stat.st_mtime_ns,
                "processing_all_touched": settings.all_touched,
                "processing_analysis_crs": settings.analysis_crs,
                "processed_depth_path": str(depth_path),
                "binary_mask_path": str(mask_path),
                "flood_extent_path": polygon_path_text,
                "source_crs": source_crs,
                "source_resolution_x": source_resolution_x,
                "source_resolution_y": source_resolution_y,
                "source_dtype": source_dtype,
                "source_nodata": source_nodata,
                "source_width": source_width,
                "source_height": source_height,
                "source_bounds_left_bottom_right_top": source_bounds,
                "clipped_width": int(depth_m.shape[1]),
                "clipped_height": int(depth_m.shape[0]),
                "valid_cell_count": int(valid.sum()),
                "flooded_cell_count": int(flooded.sum()),
                "negative_cell_count_excluded": negative_count,
                "valid_min_depth_m": float(valid_values.min()),
                "valid_mean_depth_m": float(valid_values.mean()),
                "valid_max_depth_m": maximum,
                "flood_area_km2": flood_area_km2,
                "processed_utc": utc_now_iso(),
            }
        )
        results.append(record)
        print(
            f"  Threshold > {threshold_m:.2f} m: {int(flooded.sum()):,} flooded cells; "
            f"district flood area {flood_area_km2:,.2f} km2"
        )
    return results


def prepare_all_scenarios(
    scenarios: pd.DataFrame,
    district: gpd.GeoDataFrame,
    settings: Settings,
) -> pd.DataFrame:
    """Prepare all enabled scenarios and write a complete hazard inventory."""

    manifest = settings.hazard_dir / "generated_files_manifest.json"
    cleanup_file_manifest(manifest, settings.hazard_dir)
    generated_core_files = [settings.hazard_inventory]
    for scenario_id in scenarios["scenario_id"].astype(str):
        generated_core_files.append(settings.hazard_dir / f"{scenario_id}_depth_m.tif")
        for threshold in settings.thresholds_m:
            slug = threshold_slug(threshold)
            generated_core_files.extend(
                [
                    settings.hazard_dir / f"{scenario_id}_{slug}_mask.tif",
                    settings.hazard_dir / f"{scenario_id}_{slug}_extent.gpkg",
                ]
            )
    integrity_manifest = hazard_integrity_manifest_path(settings)
    expected_files = [*generated_core_files, integrity_manifest]
    if settings.calculate_source_checksums:
        expected_files.extend(
            path.with_name(path.name + ".sha256.json") for path in generated_core_files
        )
    # Register outputs before processing so failed runs can be cleaned.
    write_file_manifest(manifest, expected_files)

    all_records: list[dict[str, object]] = []
    for _, scenario in scenarios.sort_values("sort_order").iterrows():
        all_records.extend(prepare_one_scenario(scenario, district, settings))
    inventory = pd.DataFrame(all_records)
    settings.hazard_inventory.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(settings.hazard_inventory, index=False, float_format="%.8f")
    print_saved(settings.hazard_inventory)
    write_hazard_integrity_manifest(settings, generated_core_files)
    return inventory
