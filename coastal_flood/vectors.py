"""Select Khulna District and prepare a measurable OSM road network."""

from __future__ import annotations

import json
from pathlib import Path
import re

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely import make_valid, normalize

from .common import cached_sha256, percentage, print_saved, utc_now_iso, write_json
from .settings import Settings


class VectorPreparationError(RuntimeError):
    """Raised when boundary or road data cannot be safely interpreted."""


def vector_manifest_path(settings: Settings) -> Path:
    return settings.processed_dir / "vector_preparation_manifest.json"


def invalidate_vector_manifest(settings: Settings) -> None:
    """Prevent a failed Step 01 rerun from leaving an older 'current' manifest."""

    vector_manifest_path(settings).unlink(missing_ok=True)


def _vector_config_snapshot(settings: Settings) -> dict[str, object]:
    return {
        "district_name": settings.district_name,
        "analysis_crs": settings.analysis_crs,
        "boundary_source_file": str(settings.boundary_source_file or ""),
        "roads_source_file": str(settings.roads_source_file or ""),
        "rhd_reference_file": str(settings.rhd_reference_file),
        "boundary_api_url": settings.boundary_api_url,
        "roads_zip_url": settings.roads_zip_url,
        "boundary_name_field": settings.boundary_name_field,
        "roads_layer": settings.roads_layer,
        "road_class_field": settings.road_class_field,
        "road_source_id_field": settings.road_source_id_field,
        "road_name_field": settings.road_name_field,
        "road_reference_field": settings.road_reference_field,
        "included_road_classes": list(settings.included_road_classes),
    }


def _source_components(path: Path) -> list[Path]:
    if path.suffix.casefold() != ".shp":
        return [path]
    return [
        candidate
        for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg")
        if (candidate := path.with_suffix(suffix)).exists()
    ]


def _file_fingerprint(path: Path, calculate_checksum: bool) -> dict[str, object]:
    if not path.exists():
        raise VectorPreparationError(f"A vector-provenance source no longer exists: {path}")
    stat = path.stat()
    result: dict[str, object] = {"path": str(path.resolve()), "size_bytes": stat.st_size}
    if calculate_checksum:
        result["sha256"] = cached_sha256(path)
    else:
        result["modified_time_ns"] = stat.st_mtime_ns
    return result


def write_vector_preparation_manifest(
    settings: Settings,
    boundary_source: Path,
    roads_source: Path,
) -> Path:
    """Fingerprint Step 01 inputs/config/outputs for stale-denominator detection."""

    source_paths = [*_source_components(boundary_source), *_source_components(roads_source)]
    if settings.rhd_reference_file.exists():
        source_paths.append(settings.rhd_reference_file)
    archive = settings.raw_roads_dir / "bangladesh-latest-free.shp.zip"
    if archive.exists() and archive.resolve() not in {path.resolve() for path in source_paths}:
        source_paths.append(archive)
    payload = {
        "created_utc": utc_now_iso(),
        "config": _vector_config_snapshot(settings),
        "source_files": [
            _file_fingerprint(path, settings.calculate_source_checksums) for path in source_paths
        ],
        "prepared_files": [
            _file_fingerprint(path, settings.calculate_source_checksums)
            for path in (
                settings.boundary_output,
                settings.roads_output,
                settings.processed_dir / "rhd_crosscheck.csv",
            )
        ],
    }
    path = vector_manifest_path(settings)
    write_json(path, payload)
    print_saved(path)
    return path


def validate_vector_preparation(settings: Settings) -> None:
    """Stop downstream work if Step 01 inputs or road-scope settings changed."""

    path = vector_manifest_path(settings)
    if not path.exists():
        raise VectorPreparationError(f"Vector preparation manifest is missing: {path}. Rerun Step 01.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as error:
        raise VectorPreparationError(f"Cannot read {path}; rerun Step 01: {error}") from error
    if payload.get("config") != _vector_config_snapshot(settings):
        raise VectorPreparationError(
            "Road/boundary configuration changed after Step 01. Rerun Step 01 before exposure analysis."
        )
    for category in ("source_files", "prepared_files"):
        for recorded in payload.get(category, []):
            source_path = Path(str(recorded.get("path", "")))
            current = _file_fingerprint(source_path, settings.calculate_source_checksums)
            if current != recorded:
                raise VectorPreparationError(
                    f"Vector provenance changed for {source_path}. Rerun Step 01."
                )


def _resolved_layer(path: Path, requested: str) -> str | None:
    """Resolve a layer only for multi-layer vector containers."""

    if requested and path.suffix.casefold() in {".gpkg", ".gdb"}:
        available = gpd.list_layers(path)["name"].astype(str).tolist()
        if requested in available:
            return requested
        elif len(available) == 1:
            print(
                f"  Configured layer {requested!r} was not found; using only layer {available[0]!r}."
            )
            return available[0]
        else:
            raise VectorPreparationError(
                f"Layer {requested!r} is not in {path}. Available layers: {available}"
            )
    return None


def _read_vector(path: Path, layer: str = "", bbox=None) -> gpd.GeoDataFrame:
    """Read a vector file and provide a clearer error for an incorrect layer name."""

    kwargs: dict[str, object] = {}
    if bbox is not None:
        kwargs["bbox"] = bbox
    resolved_layer = _resolved_layer(path, layer)
    if resolved_layer is not None:
        kwargs["layer"] = resolved_layer
    try:
        return gpd.read_file(path, **kwargs)
    except Exception as error:
        raise VectorPreparationError(f"Could not read vector data {path}: {error}") from error


def prepare_boundary(source: Path, settings: Settings) -> gpd.GeoDataFrame:
    """Select ADM2 Khulna by exact name, dissolve it, validate, and save it."""

    print(f"  Reading administrative boundaries: {source}")
    boundaries = _read_vector(source)
    if boundaries.empty:
        raise VectorPreparationError("The administrative boundary file contains no features.")
    if boundaries.crs is None:
        raise VectorPreparationError("The administrative boundary file has no CRS.")

    candidates = [
        settings.boundary_name_field,
        "shapeName",
        "NAME_2",
        "ADM2_EN",
        "district",
        "District",
        "name",
    ]
    name_field = next((field for field in candidates if field and field in boundaries.columns), None)
    if name_field is None:
        raise VectorPreparationError(
            "Could not find the district-name field. Columns are: "
            + ", ".join(str(column) for column in boundaries.columns)
        )

    names = boundaries[name_field].astype("string").str.strip().str.casefold()
    target = settings.district_name.strip().casefold()
    selected = boundaries.loc[names.eq(target), [name_field, boundaries.geometry.name]].copy()
    if selected.empty:
        examples = sorted(boundaries[name_field].dropna().astype(str).unique())[:30]
        raise VectorPreparationError(
            f"No exact {settings.district_name!r} match was found in {name_field!r}. "
            f"Example available names: {examples}"
        )

    selected.geometry = selected.geometry.map(make_valid)
    selected = selected.loc[~selected.geometry.is_empty & selected.geometry.notna()].copy()
    dissolved_geometry = make_valid(selected.geometry.union_all())
    if dissolved_geometry.is_empty or dissolved_geometry.geom_type not in {"Polygon", "MultiPolygon"}:
        raise VectorPreparationError(
            f"The dissolved district geometry is {dissolved_geometry.geom_type}, not polygonal."
        )

    district = gpd.GeoDataFrame(
        {
            "district": [settings.district_name],
            "source_name_field": [name_field],
            "source_feature_count": [len(selected)],
        },
        geometry=[dissolved_geometry],
        crs=selected.crs,
    ).to_crs("EPSG:4326")
    district.geometry = district.geometry.map(make_valid)

    settings.boundary_output.parent.mkdir(parents=True, exist_ok=True)
    district.to_file(settings.boundary_output, layer="khulna_boundary", driver="GPKG")
    print(f"  Selected {len(selected)} source feature(s) and dissolved them to one district.")
    print(f"  Storage CRS: {district.crs}")
    print_saved(settings.boundary_output)
    return district


ROAD_CLASS_GROUPS = {
    "motorway": "Major",
    "motorway_link": "Major",
    "trunk": "Major",
    "trunk_link": "Major",
    "primary": "Major",
    "primary_link": "Major",
    "secondary": "Secondary",
    "secondary_link": "Secondary",
    "tertiary": "Secondary",
    "tertiary_link": "Secondary",
    "unclassified": "Local",
    "residential": "Local",
    "living_street": "Local",
    "road": "Local",
    "service": "Access/track",
    "track": "Access/track",
    "track_grade1": "Access/track",
    "track_grade2": "Access/track",
    "track_grade3": "Access/track",
    "track_grade4": "Access/track",
    "track_grade5": "Access/track",
    "pedestrian": "Non-motorized",
    "footway": "Non-motorized",
    "cycleway": "Non-motorized",
    "path": "Non-motorized",
    "steps": "Non-motorized",
    "bridleway": "Non-motorized",
}


def _source_column(source: gpd.GeoDataFrame, preferred: str, alternatives: list[str]) -> str:
    for column in [preferred, *alternatives]:
        if column and column in source.columns:
            return column
    raise VectorPreparationError(
        f"Required road field {preferred!r} was not found. Available columns: "
        + ", ".join(str(column) for column in source.columns)
    )


def _optional_text(source: gpd.GeoDataFrame, field: str, alternatives: list[str]) -> pd.Series:
    selected = next((column for column in [field, *alternatives] if column in source.columns), None)
    if selected is None:
        return pd.Series(pd.NA, index=source.index, dtype="string")
    result = source[selected].astype("string").str.strip()
    return result.mask(result.eq(""), pd.NA)


def prepare_roads(source: Path, district: gpd.GeoDataFrame, settings: Settings) -> gpd.GeoDataFrame:
    """Filter, clip, classify, project, and measure the road centerlines."""

    print(f"  Reading roads within the district bounding box: {source}")
    # Transform the read filter to the source CRS before loading the road layer.
    resolved_layer = _resolved_layer(source, settings.roads_layer)
    try:
        source_info = pyogrio.read_info(source, layer=resolved_layer)
        source_crs = source_info.get("crs")
    except Exception as error:
        raise VectorPreparationError(f"Could not read road-layer metadata from {source}: {error}") from error
    if not source_crs:
        raise VectorPreparationError("The road layer has no CRS; do not assign one by guesswork.")
    bbox = tuple(district.to_crs(source_crs).total_bounds)
    roads = _read_vector(source, layer=settings.roads_layer, bbox=bbox)
    if roads.empty:
        raise VectorPreparationError("No roads were found inside the Khulna bounding box.")
    if roads.crs is None:
        raise VectorPreparationError("The road layer has no CRS; do not assign one by guesswork.")

    class_field = _source_column(roads, settings.road_class_field, ["fclass", "highway"])
    id_field = _source_column(roads, settings.road_source_id_field, ["osm_id", "osm_way_id", "id"])
    raw_class = roads[class_field].astype("string").str.strip().str.casefold()
    before_scope = len(roads)

    scope_audit = (
        raw_class.fillna("(missing)")
        .value_counts(dropna=False)
        .rename_axis("road_class_raw")
        .reset_index(name="feature_count_in_district_bbox")
    )
    scope_audit["included_in_analysis"] = scope_audit["road_class_raw"].isin(
        settings.included_road_classes
    )
    scope_audit["note"] = (
        "Counts use the district bounding box before exact clipping; final lengths use the exact boundary."
    )
    scope_path = settings.processed_dir / "road_scope_filter_bbox.csv"
    scope_audit.to_csv(scope_path, index=False)
    print_saved(scope_path)

    roads = roads.loc[raw_class.isin(settings.included_road_classes)].copy()
    roads["road_class_raw"] = raw_class.loc[roads.index]
    if roads.empty:
        raise VectorPreparationError(
            "No road features remain after applying roads.included_classes in the TOML file."
        )

    roads["source_id"] = roads[id_field].astype("string")
    roads["road_name"] = _optional_text(roads, settings.road_name_field, ["name"])
    roads["road_ref"] = _optional_text(roads, settings.road_reference_field, ["ref"])
    roads["bridge"] = _optional_text(roads, "bridge", [])
    roads["tunnel"] = _optional_text(roads, "tunnel", [])
    roads["oneway"] = _optional_text(roads, "oneway", [])
    roads["road_class_std"] = roads["road_class_raw"].map(ROAD_CLASS_GROUPS).fillna("Unknown")

    # Retain valid single-part line geometry.
    roads.geometry = roads.geometry.map(make_valid)
    roads = roads.loc[roads.geometry.notna() & ~roads.geometry.is_empty].explode(
        index_parts=True, ignore_index=True
    )
    roads = roads.loc[roads.geometry.geom_type.eq("LineString")].copy()
    if roads.empty:
        raise VectorPreparationError("No line geometry remains after cleaning the road layer.")

    boundary_in_road_crs = district.to_crs(roads.crs)
    roads = gpd.clip(roads, boundary_in_road_crs.geometry.iloc[0], keep_geom_type=True)
    roads = roads.loc[roads.geometry.notna() & ~roads.geometry.is_empty].explode(
        index_parts=False, ignore_index=True
    )
    roads = roads.loc[roads.geometry.geom_type.eq("LineString")].copy()

    roads = roads.to_crs(settings.analysis_crs)
    roads["length_km"] = roads.geometry.length / 1000.0
    roads = roads.loc[roads["length_km"] > 0].reset_index(drop=True)
    roads.insert(0, "road_part_id", [f"road_{number:08d}" for number in range(1, len(roads) + 1)])
    canonical_wkb = roads.geometry.map(normalize).to_wkb()
    roads["exact_duplicate_geometry"] = canonical_wkb.duplicated(keep=False)
    roads["normalized_route_ref"] = roads["road_ref"].map(normalize_route_reference)

    wanted = [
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
        roads.geometry.name,
    ]
    roads = roads[wanted]
    if not roads["road_part_id"].is_unique:
        raise VectorPreparationError("Internal error: road_part_id is not unique.")

    settings.roads_output.parent.mkdir(parents=True, exist_ok=True)
    roads.to_file(settings.roads_output, layer="khulna_roads", driver="GPKG")
    print(f"  Bounding-box roads read: {before_scope:,}")
    print(f"  Prepared road parts: {len(roads):,}")
    print(f"  Measurement CRS: {roads.crs}")
    print(f"  Total mapped road-centerline length: {roads['length_km'].sum():,.2f} km")
    print_saved(settings.roads_output)
    return roads


ROUTE_PATTERN = re.compile(r"\b([NRZ])\s*[- ]?\s*(\d{1,5}[A-Z]?)\b", flags=re.IGNORECASE)


def normalize_route_reference(value: object) -> str | None:
    """Normalize an RHD-style N/R/Z route reference such as 'N 7' to 'N7'."""

    if pd.isna(value):
        return None
    matches = ROUTE_PATTERN.findall(str(value).upper())
    return ";".join(dict.fromkeys(f"{letter}{number}" for letter, number in matches)) or None


def create_road_inventory(
    roads: gpd.GeoDataFrame,
    settings: Settings,
    source_path: Path,
) -> pd.DataFrame:
    """Save included-class and RHD-reference QA tables."""

    inventory = (
        roads.groupby(["road_class_std", "road_class_raw"], dropna=False)
        .agg(feature_count=("road_part_id", "size"), total_length_km=("length_km", "sum"))
        .reset_index()
        .sort_values(["road_class_std", "road_class_raw"])
    )
    inventory["included_in_analysis"] = True
    inventory["source_file"] = str(source_path)
    inventory_path = settings.processed_dir / "road_class_inventory.csv"
    inventory.to_csv(inventory_path, index=False, float_format="%.6f")
    print_saved(inventory_path)

    crosscheck_rhd(roads, settings)
    return inventory


def crosscheck_rhd(roads: gpd.GeoDataFrame, settings: Settings) -> pd.DataFrame:
    """Compare OSM route references with a user-verified RHD N/R/Z road list.

    RHD is a validation reference only; it is not merged into the OSM geometry.
    """

    if not settings.rhd_reference_file.exists():
        rhd = pd.DataFrame(columns=["rhd_road_number", "rhd_road_name"])
    else:
        rhd = pd.read_csv(settings.rhd_reference_file, dtype=str).fillna("")
    required = {"rhd_road_number", "rhd_road_name"}
    if not required.issubset(rhd.columns):
        raise VectorPreparationError(
            f"RHD reference file must contain columns {sorted(required)}: "
            f"{settings.rhd_reference_file}"
        )
    rhd["normalized_route_ref"] = rhd["rhd_road_number"].map(normalize_route_reference)
    invalid_rhd = rhd["rhd_road_number"].astype(str).str.strip().ne("") & rhd[
        "normalized_route_ref"
    ].isna()
    if invalid_rhd.any():
        rows = (rhd.index[invalid_rhd] + 2).tolist()
        values = rhd.loc[invalid_rhd, "rhd_road_number"].tolist()
        raise VectorPreparationError(
            f"Invalid RHD route reference(s) on CSV row(s) {rows}: {values}. "
            "Expected an N, R, or Z route such as N7, R771, or Z7041."
        )
    rhd = rhd.loc[rhd["normalized_route_ref"].notna()].copy()
    rhd["normalized_route_ref"] = rhd["normalized_route_ref"].str.split(";")
    rhd = rhd.explode("normalized_route_ref", ignore_index=True)

    osm_parts = roads.loc[roads["normalized_route_ref"].notna()].copy()
    osm_parts["normalized_route_ref"] = osm_parts["normalized_route_ref"].str.split(";")
    osm_parts = osm_parts.explode("normalized_route_ref", ignore_index=True)
    osm = (
        osm_parts
        .groupby("normalized_route_ref", as_index=False)
        .agg(
            osm_names=("road_name", lambda values: "; ".join(sorted(set(values.dropna())))),
            khulna_osm_length_km=("length_km", "sum"),
            osm_part_count=("road_part_id", "size"),
        )
    )
    if rhd.empty:
        result = osm.copy()
        result["rhd_road_number"] = pd.NA
        result["rhd_road_name"] = pd.NA
        result["crosscheck_status"] = "RHD reference table is empty - not checked"
    else:
        result = osm.merge(
            rhd[["normalized_route_ref", "rhd_road_number", "rhd_road_name"]],
            on="normalized_route_ref",
            how="outer",
            indicator=True,
        )
        result["crosscheck_status"] = result["_merge"].map(
            {
                "both": "route reference found in both; compare displayed names manually",
                "left_only": "OSM reference not found in supplied RHD table",
                "right_only": "supplied RHD reference not found in Khulna OSM extract",
            }
        )
        result = result.drop(columns="_merge")

    output = settings.processed_dir / "rhd_crosscheck.csv"
    result.to_csv(output, index=False, float_format="%.6f")
    print_saved(output)
    if rhd.empty:
        print(
            "  RHD note: the reference CSV has no verified rows yet. This does not stop "
            "the exposure calculation; it is recorded as 'not checked'."
        )
    return result


def road_scope_summary(roads: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return denominators used later in validation and reports."""

    by_class = (
        roads.groupby("road_class_std", dropna=False)
        .agg(road_part_count=("road_part_id", "size"), total_road_km=("length_km", "sum"))
        .reset_index()
    )
    by_class["share_of_network_percent"] = percentage(
        by_class["total_road_km"], roads["length_km"].sum()
    )
    return by_class
