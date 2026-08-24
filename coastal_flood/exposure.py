"""Intersect prepared roads with dissolved flood extents and calculate statistics."""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely import make_valid, union_all

from .common import cached_sha256, percentage, print_saved, utc_now_iso, write_json
from .settings import Settings


class ExposureAnalysisError(RuntimeError):
    """Raised when prepared inputs or calculated exposure fail a critical check."""


def analysis_manifest_path(settings: Settings) -> Path:
    return settings.table_output_dir / "analysis_manifest.json"


def invalidate_analysis_manifest(settings: Settings) -> None:
    analysis_manifest_path(settings).unlink(missing_ok=True)


def _analysis_fingerprint(path: Path, calculate_checksum: bool) -> dict[str, object]:
    if not path.exists():
        raise ExposureAnalysisError(f"Analysis provenance file is missing: {path}")
    stat = path.stat()
    result: dict[str, object] = {"path": str(path.resolve()), "size_bytes": stat.st_size}
    if calculate_checksum:
        result["sha256"] = cached_sha256(path)
    else:
        result["modified_time_ns"] = stat.st_mtime_ns
    return result


def write_analysis_manifest(settings: Settings) -> Path:
    """Record Step 03 input and output fingerprints."""

    exposed_path = settings.geospatial_output_dir / "exposed_road_segments.gpkg"
    output_paths = [
        settings.table_output_dir / "road_scenario_metrics.csv",
        settings.table_output_dir / "scenario_summary.csv",
        settings.table_output_dir / "road_class_summary.csv",
        settings.table_output_dir / "scenario_differences.csv",
        settings.table_output_dir / "validation_report.csv",
    ]
    if exposed_path.exists():
        output_paths.append(exposed_path)
    payload = {
        "created_utc": utc_now_iso(),
        "input_files": [
            _analysis_fingerprint(path, settings.calculate_source_checksums)
            for path in (settings.boundary_output, settings.roads_output, settings.hazard_inventory)
        ],
        "output_files": [
            _analysis_fingerprint(path, settings.calculate_source_checksums) for path in output_paths
        ],
    }
    path = analysis_manifest_path(settings)
    write_json(path, payload)
    print_saved(path)
    return path


def validate_analysis_manifest(settings: Settings) -> None:
    """Ensure Step 03 results still match the current prepared inputs and files."""

    path = analysis_manifest_path(settings)
    if not path.exists():
        raise ExposureAnalysisError(f"Analysis manifest is missing: {path}. Rerun Step 03.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as error:
        raise ExposureAnalysisError(f"Cannot read {path}; rerun Step 03: {error}") from error
    for category in ("input_files", "output_files"):
        records = payload.get(category)
        if not isinstance(records, list) or not records:
            raise ExposureAnalysisError(f"Analysis manifest has no {category}; rerun Step 03.")
        for recorded in records:
            recorded_path = Path(str(recorded.get("path", "")))
            current = _analysis_fingerprint(recorded_path, settings.calculate_source_checksums)
            if current != recorded:
                raise ExposureAnalysisError(
                    f"Analysis provenance changed for {recorded_path}. Rerun Step 03."
                )


ROAD_ATTRIBUTE_COLUMNS = [
    "road_part_id",
    "source_id",
    "road_name",
    "road_ref",
    "normalized_route_ref",
    "road_class_raw",
    "road_class_std",
    "bridge",
    "tunnel",
    "oneway",
    "length_km",
    "exact_duplicate_geometry",
]


SCENARIO_METADATA_COLUMNS = [
    "scenario_id",
    "display_name",
    "climate_scenario",
    "year",
    "return_period_years",
    "subsidence",
    "slr_percentile",
    "comparison_family",
    "sort_order",
    "threshold_m",
]


def _line_parts(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Explode geometries and retain positive-length LineStrings."""

    if frame.empty:
        return frame
    frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
    frame.geometry = frame.geometry.map(make_valid)
    frame = frame.explode(index_parts=False, ignore_index=True)
    frame = frame.loc[frame.geometry.geom_type.eq("LineString")].copy()
    frame = frame.loc[frame.geometry.length > 0].copy()
    return frame


def _truthy_osm_flag(values: pd.Series) -> pd.Series:
    # Boolean encodings vary among OSM exports.
    return values.astype("string").str.strip().str.casefold().isin({"t", "yes", "true", "1"})


def analyze_one_extent(
    roads: gpd.GeoDataFrame,
    inventory_row: pd.Series,
    settings: Settings,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Calculate road-level metrics and return actual exposed line segments."""

    scenario_id = str(inventory_row["scenario_id"])
    threshold_m = float(inventory_row["threshold_m"])
    extent_path_text = str(inventory_row.get("flood_extent_path", "")).strip()

    exposed = roads.iloc[0:0].copy()
    if extent_path_text:
        extent_path = Path(extent_path_text)
        if not extent_path.exists():
            raise ExposureAnalysisError(
                f"Flood extent listed in the inventory does not exist: {extent_path}"
            )
        extent = gpd.read_file(extent_path, layer="flood_extent")
        if extent.crs is None:
            raise ExposureAnalysisError(f"Flood extent has no CRS: {extent_path}")
        if not extent.empty:
            extent = extent.to_crs(settings.analysis_crs)
            dissolved = make_valid(union_all(extent.geometry.values))
            # Dissolving prevents overlapping polygons from double-counting road length.
            exposed = gpd.clip(roads, dissolved, keep_geom_type=True)
            exposed = _line_parts(exposed)

    if exposed.empty:
        exposed_by_road = pd.DataFrame(
            {"road_part_id": roads["road_part_id"], "exposed_road_km": 0.0}
        ).iloc[0:0]
    else:
        exposed["exposed_road_km"] = exposed.geometry.length / 1000.0
        exposed_by_road = (
            exposed.groupby("road_part_id", as_index=False)["exposed_road_km"].sum()
        )
        exposed["scenario_id"] = scenario_id
        exposed["threshold_m"] = threshold_m
        exposed["segment_id"] = [
            f"{scenario_id}_{threshold_m:.2f}_{number:08d}"
            for number in range(1, len(exposed) + 1)
        ]

    metrics = roads[ROAD_ATTRIBUTE_COLUMNS].copy()
    metrics = metrics.rename(columns={"length_km": "total_road_km"})
    metrics = metrics.merge(exposed_by_road, on="road_part_id", how="left")
    metrics["exposed_road_km"] = metrics["exposed_road_km"].fillna(0.0)
    metrics["exposed_percent"] = percentage(
        metrics["exposed_road_km"], metrics["total_road_km"]
    )
    for column in SCENARIO_METADATA_COLUMNS:
        metrics[column] = inventory_row.get(column, "")
    return metrics, exposed


def _overall_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, group in metrics.groupby(["scenario_id", "threshold_m"], sort=False):
        metadata = {column: group[column].iloc[0] for column in SCENARIO_METADATA_COLUMNS}
        total = float(group["total_road_km"].sum())
        exposed = float(group["exposed_road_km"].sum())
        bridge_mask = _truthy_osm_flag(group["bridge"])
        tunnel_mask = _truthy_osm_flag(group["tunnel"])
        metadata.update(
            {
                "road_part_count": int(len(group)),
                "exposed_road_part_count": int((group["exposed_road_km"] > 0).sum()),
                "total_road_km": total,
                "exposed_road_km": exposed,
                "exposed_percent": percentage(exposed, total),
                "exposed_bridge_km": float(group.loc[bridge_mask, "exposed_road_km"].sum()),
                "exposed_tunnel_km": float(group.loc[tunnel_mask, "exposed_road_km"].sum()),
            }
        )
        rows.append(metadata)
    return pd.DataFrame(rows).sort_values(["threshold_m", "sort_order", "scenario_id"])


def _class_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    group_columns = [*SCENARIO_METADATA_COLUMNS, "road_class_std"]
    summary = (
        metrics.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            road_part_count=("road_part_id", "size"),
            exposed_road_part_count=("exposed_road_km", lambda values: int((values > 0).sum())),
            total_road_km=("total_road_km", "sum"),
            exposed_road_km=("exposed_road_km", "sum"),
        )
    )
    summary["exposed_percent"] = percentage(
        summary["exposed_road_km"], summary["total_road_km"]
    )
    return summary.sort_values(["threshold_m", "sort_order", "road_class_std"])


def _scenario_differences(
    overall: pd.DataFrame,
    by_class: pd.DataFrame,
) -> pd.DataFrame:
    """Make explicit pairwise differences within each configured comparison family."""

    common = [
        "scenario_id",
        "display_name",
        "comparison_family",
        "sort_order",
        "threshold_m",
        "total_road_km",
        "exposed_road_km",
        "exposed_percent",
    ]
    overall_for_diff = overall[common].copy()
    overall_for_diff["road_class_std"] = "Overall"
    class_for_diff = by_class[[*common, "road_class_std"]].copy()
    source = pd.concat([overall_for_diff, class_for_diff], ignore_index=True)

    output_columns = [
        "comparison_family",
        "threshold_m",
        "road_class_std",
        "from_scenario",
        "from_display_name",
        "to_scenario",
        "to_display_name",
        "change_exposed_km",
        "change_percentage_points",
        "relative_change_percent",
    ]
    rows: list[dict[str, object]] = []
    for (family, threshold, road_class), group in source.groupby(
        ["comparison_family", "threshold_m", "road_class_std"], dropna=False
    ):
        ordered = group.sort_values(["sort_order", "scenario_id"])
        for (_, first), (_, second) in combinations(ordered.iterrows(), 2):
            baseline_exposed = float(first["exposed_road_km"])
            change_km = float(second["exposed_road_km"] - baseline_exposed)
            relative = np.nan if baseline_exposed == 0 else change_km / baseline_exposed * 100.0
            rows.append(
                {
                    "comparison_family": family,
                    "threshold_m": threshold,
                    "road_class_std": road_class,
                    "from_scenario": first["scenario_id"],
                    "from_display_name": first["display_name"],
                    "to_scenario": second["scenario_id"],
                    "to_display_name": second["display_name"],
                    "change_exposed_km": change_km,
                    "change_percentage_points": float(
                        second["exposed_percent"] - first["exposed_percent"]
                    ),
                    "relative_change_percent": relative,
                }
            )
    return pd.DataFrame(rows, columns=output_columns)


def validate_results(
    roads: gpd.GeoDataFrame,
    road_metrics: pd.DataFrame,
    overall: pd.DataFrame,
    by_class: pd.DataFrame,
    settings: Settings,
) -> pd.DataFrame:
    """Run reconciliation checks and return a human-readable validation table."""

    checks: list[dict[str, object]] = []

    def add(name: str, passed: bool, value: object, message: str, severity: str = "ERROR"):
        checks.append(
            {
                "check_name": name,
                "status": "PASS" if passed else severity,
                "value": value,
                "message": message,
            }
        )

    target_crs = CRS.from_user_input(settings.analysis_crs)
    add(
        "measurement_crs",
        roads.crs is not None and CRS.from_user_input(roads.crs) == target_crs,
        str(roads.crs),
        f"Road length must be measured in {settings.analysis_crs}.",
    )
    add(
        "unique_road_part_id",
        bool(roads["road_part_id"].is_unique),
        int(roads["road_part_id"].nunique()),
        "Every prepared road part needs one unique identifier.",
    )
    add(
        "positive_total_length",
        bool((road_metrics["total_road_km"] > 0).all()),
        float(road_metrics["total_road_km"].min()),
        "Every analyzed road part must have positive length.",
    )
    length_overrun = road_metrics["exposed_road_km"] - road_metrics["total_road_km"]
    add(
        "exposed_not_longer_than_total",
        bool((length_overrun <= 1e-6).all()),
        float(length_overrun.max()),
        "Dissolved flood geometry should prevent duplicate exposed length.",
    )
    add(
        "percentage_range",
        bool(road_metrics["exposed_percent"].between(-1e-8, 100.000001).all()),
        f"{road_metrics['exposed_percent'].min():.6f} to {road_metrics['exposed_percent'].max():.6f}",
        "Exposure percentage must remain between 0 and 100.",
    )

    denominator_range = float(overall["total_road_km"].max() - overall["total_road_km"].min())
    add(
        "identical_denominator_across_scenarios",
        denominator_range <= 1e-8,
        denominator_range,
        "Every scenario must reuse the identical prepared road network.",
    )

    class_totals = (
        by_class.groupby(["scenario_id", "threshold_m"], as_index=False)[
            ["total_road_km", "exposed_road_km"]
        ]
        .sum()
        .merge(
            overall[["scenario_id", "threshold_m", "total_road_km", "exposed_road_km"]],
            on=["scenario_id", "threshold_m"],
            suffixes=("_class", "_overall"),
        )
    )
    reconciliation_error = max(
        float((class_totals["total_road_km_class"] - class_totals["total_road_km_overall"]).abs().max()),
        float((class_totals["exposed_road_km_class"] - class_totals["exposed_road_km_overall"]).abs().max()),
    )
    add(
        "class_totals_reconcile",
        reconciliation_error <= 1e-8,
        reconciliation_error,
        "Road-class totals must sum to overall totals.",
    )

    monotonic_ok = True
    maximum_increase = 0.0
    for _, group in overall.groupby("scenario_id"):
        ordered = group.sort_values("threshold_m")
        increases = ordered["exposed_road_km"].diff().fillna(0.0)
        maximum_increase = max(maximum_increase, float(increases.max()))
        monotonic_ok &= bool((increases <= 1e-8).all())
    add(
        "higher_depth_threshold_not_more_exposure",
        monotonic_ok,
        maximum_increase,
        "Exposed length must stay equal or decrease as the depth threshold rises.",
    )

    duplicate_count = int(roads["exact_duplicate_geometry"].sum())
    add(
        "exact_duplicate_road_geometry_review",
        duplicate_count == 0,
        duplicate_count,
        "Exact duplicate road lines are retained but should be visually reviewed.",
        severity="WARNING",
    )
    validation = pd.DataFrame(checks)
    output = settings.table_output_dir / "validation_report.csv"
    validation.to_csv(output, index=False)
    print_saved(output)

    failures = validation.loc[validation["status"].eq("ERROR")]
    if not failures.empty:
        names = ", ".join(failures["check_name"])
        raise ExposureAnalysisError(f"Critical validation check(s) failed: {names}")
    return validation


def calculate_all_exposure(
    roads: gpd.GeoDataFrame,
    inventory: pd.DataFrame,
    settings: Settings,
) -> dict[str, object]:
    """Run every scenario-threshold overlay and write tables/geospatial outputs."""

    invalidate_analysis_manifest(settings)
    if roads.crs is None:
        raise ExposureAnalysisError("Prepared roads have no CRS.")
    roads = roads.to_crs(settings.analysis_crs)
    if roads.empty:
        raise ExposureAnalysisError("Prepared road layer is empty.")
    if inventory.empty:
        raise ExposureAnalysisError("Hazard inventory is empty; run Step 02 first.")

    metrics_frames: list[pd.DataFrame] = []
    exposed_frames: list[gpd.GeoDataFrame] = []
    for _, row in inventory.sort_values(["threshold_m", "sort_order"]).iterrows():
        print(
            f"  Intersecting {row['scenario_id']} at depth > {float(row['threshold_m']):.2f} m"
        )
        metrics, exposed = analyze_one_extent(roads, row, settings)
        metrics_frames.append(metrics)
        if not exposed.empty:
            exposed_frames.append(exposed)

    road_metrics = pd.concat(metrics_frames, ignore_index=True)
    overall = _overall_summary(road_metrics)
    by_class = _class_summary(road_metrics)
    differences = _scenario_differences(overall, by_class)

    settings.table_output_dir.mkdir(parents=True, exist_ok=True)
    table_paths = {
        "road_metrics": settings.table_output_dir / "road_scenario_metrics.csv",
        "overall": settings.table_output_dir / "scenario_summary.csv",
        "by_class": settings.table_output_dir / "road_class_summary.csv",
        "differences": settings.table_output_dir / "scenario_differences.csv",
    }
    road_metrics.to_csv(table_paths["road_metrics"], index=False, float_format="%.8f")
    overall.to_csv(table_paths["overall"], index=False, float_format="%.8f")
    by_class.to_csv(table_paths["by_class"], index=False, float_format="%.8f")
    differences.to_csv(table_paths["differences"], index=False, float_format="%.8f")
    for path in table_paths.values():
        print_saved(path)

    settings.geospatial_output_dir.mkdir(parents=True, exist_ok=True)
    exposed_path = settings.geospatial_output_dir / "exposed_road_segments.gpkg"
    if exposed_frames:
        exposed_all = gpd.GeoDataFrame(
            pd.concat(exposed_frames, ignore_index=True),
            geometry="geometry",
            crs=settings.analysis_crs,
        )
        exposed_all.to_file(exposed_path, layer="exposed_segments", driver="GPKG")
        print_saved(exposed_path)
    else:
        if exposed_path.exists():
            exposed_path.unlink()
        exposed_all = roads.iloc[0:0].copy()

    validation = validate_results(roads, road_metrics, overall, by_class, settings)
    write_analysis_manifest(settings)
    return {
        "road_metrics": road_metrics,
        "overall": overall,
        "by_class": by_class,
        "differences": differences,
        "exposed_segments": exposed_all,
        "validation": validation,
    }
