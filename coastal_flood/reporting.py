"""Create consistent maps, charts, an Excel workbook, and a short Markdown report."""

from __future__ import annotations

import os
from pathlib import Path
import textwrap
import json

# Matplotlib reads MPLCONFIGDIR during import.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.plot import plotting_extent
from rasterio.vrt import WarpedVRT

from . import __author__
from .common import (
    cleanup_file_manifest,
    print_saved,
    threshold_slug,
    write_file_manifest,
)
from .hazards import (
    HazardPreparationError,
    validate_hazard_integrity,
    validate_hazard_inventory,
)
from .exposure import ExposureAnalysisError, validate_analysis_manifest
from .settings import Settings, load_scenarios
from .vectors import (
    VectorPreparationError,
    normalize_route_reference,
    validate_vector_preparation,
)


class ReportingError(RuntimeError):
    """Raised when expected analysis results are unavailable for reporting."""


CLASS_COLORS = {
    "Major": "#7f0000",
    "Secondary": "#d95f0e",
    "Local": "#2b8cbe",
    "Access/track": "#31a354",
    "Non-motorized": "#756bb1",
    "Unknown": "#636363",
}


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print_saved(path)


def _set_district_extent(ax: plt.Axes, district: gpd.GeoDataFrame) -> None:
    minimum_x, minimum_y, maximum_x, maximum_y = district.total_bounds
    margin_x = (maximum_x - minimum_x) * 0.03
    margin_y = (maximum_y - minimum_y) * 0.03
    ax.set_xlim(minimum_x - margin_x, maximum_x + margin_x)
    ax.set_ylim(minimum_y - margin_y, maximum_y + margin_y)
    ax.set_aspect("equal")


def _add_north_arrow(ax: plt.Axes) -> None:
    ax.annotate(
        "N",
        xy=(0.95, 0.96),
        xytext=(0.95, 0.84),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        arrowprops={"facecolor": "black", "width": 2.0, "headwidth": 8.0},
    )


def _nice_scale_length(width_m: float) -> float:
    desired_km = width_m / 1000.0 / 5.0
    choices = np.asarray([1, 2, 5, 10, 20, 25, 50, 100, 200], dtype=float)
    return float(choices[np.argmin(np.abs(choices - desired_km))])


def _add_scale_bar(ax: plt.Axes) -> None:
    minimum_x, maximum_x = ax.get_xlim()
    minimum_y, maximum_y = ax.get_ylim()
    length_km = _nice_scale_length(maximum_x - minimum_x)
    length_m = length_km * 1000.0
    start_x = minimum_x + (maximum_x - minimum_x) * 0.06
    y = minimum_y + (maximum_y - minimum_y) * 0.06
    ax.plot([start_x, start_x + length_m], [y, y], color="black", linewidth=3)
    ax.plot([start_x, start_x], [y - 300, y + 300], color="black", linewidth=1)
    ax.plot([start_x + length_m, start_x + length_m], [y - 300, y + 300], color="black", linewidth=1)
    ax.text(start_x + length_m / 2, y + 650, f"{length_km:g} km", ha="center", fontsize=8)


def plot_road_network(
    district: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    settings: Settings,
) -> Path:
    district = district.to_crs(settings.analysis_crs)
    roads = roads.to_crs(settings.analysis_crs)
    fig, ax = plt.subplots(figsize=(8.5, 9.5))
    district.plot(ax=ax, facecolor="#f7f7f7", edgecolor="black", linewidth=1.2)
    for road_class, group in roads.groupby("road_class_std"):
        group.plot(
            ax=ax,
            color=CLASS_COLORS.get(road_class, CLASS_COLORS["Unknown"]),
            linewidth=1.2 if road_class == "Major" else 0.65,
            label=road_class,
        )
    _set_district_extent(ax, district)
    _add_north_arrow(ax)
    _add_scale_bar(ax)
    ax.set_title(
        f"Prepared mapped road network - {settings.district_name} District", fontsize=13, pad=12
    )
    ax.set_xlabel(f"Easting (m), {settings.analysis_crs_name}")
    ax.set_ylabel(f"Northing (m), {settings.analysis_crs_name}")
    ax.legend(title="Road class", loc="upper left", frameon=True)
    ax.text(
        0.5,
        -0.09,
        "Road-line length; divided carriageways may be separate. © OpenStreetMap contributors / Geofabrik.",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
    )
    path = settings.figure_output_dir / "map_prepared_road_network.png"
    _save_figure(fig, path)
    return path


def _read_exposed_segments(settings: Settings) -> gpd.GeoDataFrame | None:
    path = settings.geospatial_output_dir / "exposed_road_segments.gpkg"
    if not path.exists():
        return None
    return gpd.read_file(path, layer="exposed_segments")


def plot_scenario_maps(
    district: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    overall: pd.DataFrame,
    inventory: pd.DataFrame,
    settings: Settings,
) -> list[Path]:
    """Plot all headline scenarios with the same extent and depth color range."""

    headline_inventory = inventory.loc[
        np.isclose(inventory["threshold_m"].astype(float), settings.headline_threshold_m)
    ].sort_values("sort_order")
    maximum_depth = max(float(headline_inventory["valid_max_depth_m"].max()), 0.1)
    district_utm = district.to_crs(settings.analysis_crs)
    roads_utm = roads.to_crs(settings.analysis_crs)
    exposed = _read_exposed_segments(settings)
    if exposed is not None:
        exposed = exposed.to_crs(settings.analysis_crs)

    output_paths: list[Path] = []
    for _, hazard in headline_inventory.iterrows():
        scenario_id = str(hazard["scenario_id"])
        summary = overall.loc[
            overall["scenario_id"].eq(scenario_id)
            & np.isclose(overall["threshold_m"].astype(float), settings.headline_threshold_m)
        ]
        if summary.empty:
            raise ReportingError(f"No headline scenario summary was found for {scenario_id}.")
        summary_row = summary.iloc[0]

        depth_path = Path(str(hazard["processed_depth_path"]))
        fig, ax = plt.subplots(figsize=(8.5, 9.5))
        with rasterio.open(depth_path) as source:
            with WarpedVRT(
                source,
                crs=settings.analysis_crs,
                # Nearest-neighbour display preserves the analyzed native-cell classes.
                resampling=Resampling.nearest,
                nodata=source.nodata,
            ) as display_raster:
                depth = display_raster.read(1, masked=True)
                depth = np.ma.masked_where(depth <= settings.headline_threshold_m, depth)
                raster_image = ax.imshow(
                    depth,
                    extent=plotting_extent(display_raster),
                    origin="upper",
                    cmap="Blues",
                    vmin=0,
                    vmax=maximum_depth,
                    interpolation="nearest",
                    alpha=0.85,
                )

        roads_utm.plot(ax=ax, color="#777777", linewidth=0.45, alpha=0.75, zorder=2)
        if exposed is not None:
            selected = exposed.loc[
                exposed["scenario_id"].astype(str).eq(scenario_id)
                & np.isclose(exposed["threshold_m"].astype(float), settings.headline_threshold_m)
            ]
            if not selected.empty:
                selected.plot(ax=ax, color="#d7191c", linewidth=1.8, zorder=3)
        district_utm.boundary.plot(ax=ax, color="black", linewidth=1.2, zorder=4)
        _set_district_extent(ax, district_utm)
        _add_north_arrow(ax)
        _add_scale_bar(ax)
        colorbar = fig.colorbar(raster_image, ax=ax, fraction=0.035, pad=0.02)
        colorbar.set_label("Modeled inundation depth (m)")
        wrapped_name = "\n".join(textwrap.wrap(str(summary_row["display_name"]), width=55))
        ax.set_title(
            f"{wrapped_name}\nExposed road: {summary_row['exposed_road_km']:.2f} km "
            f"({summary_row['exposed_percent']:.2f}%)",
            fontsize=12,
            pad=12,
        )
        ax.set_xlabel(f"Easting (m), {settings.analysis_crs_name}")
        ax.set_ylabel(f"Northing (m), {settings.analysis_crs_name}")
        ax.legend(
            handles=[
                Line2D([0], [0], color="#777777", lw=1, label="All analyzed roads"),
                Line2D([0], [0], color="#d7191c", lw=2, label="Exposed road segments"),
                Patch(
                    facecolor="#6baed6",
                    alpha=0.8,
                    label=f"Modeled flood depth > {settings.headline_threshold_m:g} m",
                ),
            ],
            loc="upper left",
            frameon=True,
        )
        ax.text(
            0.5,
            -0.10,
            "Screening-level exposure, not observed flooding or road closure. WRI Aqueduct Floods v2 (2020).",
            transform=ax.transAxes,
            ha="center",
            fontsize=8,
        )
        path = settings.figure_output_dir / f"map_exposure_{scenario_id}.png"
        _save_figure(fig, path)
        output_paths.append(path)
    return output_paths


def plot_scenario_comparison(overall: pd.DataFrame, settings: Settings) -> Path:
    headline = overall.loc[
        np.isclose(overall["threshold_m"].astype(float), settings.headline_threshold_m)
    ].sort_values("sort_order")
    labels = ["\n".join(textwrap.wrap(value, 25)) for value in headline["display_name"].astype(str)]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, headline["exposed_road_km"], color="#3182bd", edgecolor="black")
    ax.bar_label(bars, fmt="%.1f km", padding=3, fontsize=9)
    ax.set_ylabel("Exposed mapped road length (km)")
    ax.set_title(
        f"Road exposure by coastal flood scenario "
        f"(depth > {settings.headline_threshold_m:g} m)"
    )
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.text(
        0.5,
        -0.19,
        "All scenarios use the identical prepared road denominator.",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
    )
    path = settings.figure_output_dir / "chart_exposure_by_scenario.png"
    _save_figure(fig, path)
    return path


def plot_road_class_comparison(by_class: pd.DataFrame, settings: Settings) -> Path:
    headline = by_class.loc[
        np.isclose(by_class["threshold_m"].astype(float), settings.headline_threshold_m)
    ].copy()
    scenario_order = (
        headline[["scenario_id", "display_name", "sort_order"]]
        .drop_duplicates()
        .sort_values("sort_order")
    )
    class_order = [
        road_class
        for road_class in ["Major", "Secondary", "Local", "Access/track", "Unknown"]
        if road_class in set(headline["road_class_std"])
    ]
    pivot = headline.pivot(
        index="road_class_std", columns="scenario_id", values="exposed_road_km"
    ).reindex(class_order)
    pivot = pivot.reindex(columns=scenario_order["scenario_id"])
    display_names = dict(zip(scenario_order["scenario_id"], scenario_order["display_name"]))

    fig, ax = plt.subplots(figsize=(10, 6.5))
    pivot.rename(columns=display_names).plot(kind="bar", ax=ax, width=0.8)
    ax.set_xlabel("Standardized OSM road class")
    ax.set_ylabel("Exposed mapped road length (km)")
    ax.set_title(
        f"Road exposure by class and scenario (depth > {settings.headline_threshold_m:g} m)"
    )
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(title="Scenario", fontsize=8)
    path = settings.figure_output_dir / "chart_exposure_by_road_class.png"
    _save_figure(fig, path)
    return path


def plot_threshold_sensitivity(overall: pd.DataFrame, settings: Settings) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    for _, group in overall.sort_values(["sort_order", "threshold_m"]).groupby(
        ["scenario_id", "display_name"], sort=False
    ):
        ax.plot(
            group["threshold_m"],
            group["exposed_road_km"],
            marker="o",
            linewidth=1.8,
            label=group["display_name"].iloc[0],
        )
    ax.set_xlabel("Minimum modeled flood depth exceeded (m)")
    ax.set_ylabel("Exposed mapped road length (km)")
    ax.set_title("Sensitivity of exposure to the flood-depth threshold")
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.legend(fontsize=8)
    path = settings.figure_output_dir / "chart_depth_threshold_sensitivity.png"
    _save_figure(fig, path)
    return path


def export_geospatial_inputs(
    district: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    inventory: pd.DataFrame,
    settings: Settings,
) -> list[Path]:
    """Place prepared inputs and all extents in the deliverable output directory."""

    boundary_path = settings.geospatial_output_dir / "khulna_boundary.gpkg"
    roads_path = settings.geospatial_output_dir / "prepared_road_network.gpkg"
    district.to_file(boundary_path, layer="khulna_boundary", driver="GPKG")
    roads.to_file(roads_path, layer="prepared_roads", driver="GPKG")
    print_saved(boundary_path)
    print_saved(roads_path)

    extent_frames: list[gpd.GeoDataFrame] = []
    for _, row in inventory.iterrows():
        path_text = str(row.get("flood_extent_path", "")).strip()
        if not path_text:
            continue
        extent = gpd.read_file(path_text, layer="flood_extent").to_crs(settings.analysis_crs)
        extent["display_name"] = row["display_name"]
        extent["comparison_family"] = row["comparison_family"]
        extent_frames.append(extent)
    paths = [boundary_path, roads_path]
    if extent_frames:
        extents = gpd.GeoDataFrame(
            pd.concat(extent_frames, ignore_index=True),
            geometry="geometry",
            crs=settings.analysis_crs,
        )
        extent_path = settings.geospatial_output_dir / "flood_extents.gpkg"
        extents.to_file(extent_path, layer="flood_extents", driver="GPKG")
        print_saved(extent_path)
        paths.append(extent_path)
    else:
        extent_path = settings.geospatial_output_dir / "flood_extents.gpkg"
        if extent_path.exists():
            extent_path.unlink()
    return paths


def read_rhd_review(settings: Settings) -> tuple[pd.DataFrame, str]:
    """Load the Step 01 RHD audit and derive its completion status."""

    output_path = settings.processed_dir / "rhd_crosscheck.csv"
    reference_path = settings.rhd_reference_file
    if output_path.exists():
        review = pd.read_csv(output_path, dtype=str, keep_default_na=False)
    else:
        review = pd.DataFrame()
    if reference_path.exists():
        reference = pd.read_csv(reference_path, dtype=str, keep_default_na=False)
    else:
        reference = pd.DataFrame()
    verified_reference_count = 0
    if "rhd_road_number" in reference:
        verified_reference_count = int(
            reference["rhd_road_number"].map(normalize_route_reference).notna().sum()
        )

    if verified_reference_count == 0:
        status = (
            "NOT COMPLETED: data/reference/rhd_roads.csv has no verified route rows. "
            "Populate it from official RHD pages and rerun Step 01 before claiming an RHD cross-check."
        )
    else:
        match_count = 0
        if "crosscheck_status" in review:
            match_count = int(review["crosscheck_status"].str.startswith("route reference found").sum())
        status = (
            f"COMPLETED FOR SUPPLIED REFERENCES: {verified_reference_count} RHD reference row(s) "
            f"were supplied and {match_count} normalized route reference(s) were found in both sources. "
            "Displayed road names still require manual review."
        )
    return review, status


def build_source_inventory(inventory: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Assemble boundary, roads, and hazard fingerprints for final handoff."""

    rows: list[dict[str, object]] = []
    vector_manifest = settings.processed_dir / "vector_preparation_manifest.json"
    payload = json.loads(vector_manifest.read_text(encoding="utf-8"))
    for record in payload.get("source_files", []):
        path = Path(str(record["path"]))
        lowered = str(path).casefold()
        if path.suffix.casefold() == ".zip":
            role = "OpenStreetMap/Geofabrik road archive"
        elif "rhd" in path.name.casefold():
            role = "RHD manual reference table"
        elif "boundary" in lowered or "adm2" in lowered or "geoboundaries" in lowered:
            role = "Administrative boundary source"
        else:
            role = "Road vector source/component"
        download_sidecar = path.with_name(path.name + ".download.json")
        download = {}
        if download_sidecar.exists():
            try:
                download = json.loads(download_sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                download = {}
        rows.append(
            {
                "data_role": role,
                "scenario_id": "",
                "file": str(path),
                "size_bytes": record.get("size_bytes", ""),
                "sha256": record.get("sha256", ""),
                "source_url": download.get(
                    "url",
                    settings.roads_zip_url
                    if path.suffix.casefold() == ".zip"
                    else (settings.boundary_api_url if role == "Administrative boundary source" else ""),
                ),
                "downloaded_utc": download.get("downloaded_utc", ""),
                "data_version": "",
            }
        )

    hazard_columns = [
        "scenario_id",
        "source_raster_path",
        "source_size_bytes",
        "source_sha256",
        "source_url",
        "download_date",
        "data_version",
    ]
    hazards = inventory[hazard_columns].drop_duplicates("scenario_id")
    for hazard in hazards.itertuples(index=False):
        path = Path(str(hazard.source_raster_path))
        download_sidecar = path.with_name(path.name + ".download.json")
        downloaded_utc = str(hazard.download_date)
        if download_sidecar.exists():
            try:
                downloaded_utc = json.loads(download_sidecar.read_text(encoding="utf-8")).get(
                    "downloaded_utc", downloaded_utc
                )
            except (OSError, ValueError, TypeError):
                pass
        rows.append(
            {
                "data_role": "Coastal flood hazard raster",
                "scenario_id": hazard.scenario_id,
                "file": str(path),
                "size_bytes": hazard.source_size_bytes,
                "sha256": hazard.source_sha256,
                "source_url": hazard.source_url,
                "downloaded_utc": downloaded_utc,
                "data_version": hazard.data_version,
            }
        )
    return pd.DataFrame(rows).drop_duplicates(["data_role", "scenario_id", "file"])


def export_source_inventory(source_inventory: pd.DataFrame, settings: Settings) -> Path:
    path = settings.table_output_dir / "source_inventory.csv"
    source_inventory.to_csv(path, index=False)
    print_saved(path)
    return path


def export_excel_workbook(
    overall: pd.DataFrame,
    by_class: pd.DataFrame,
    differences: pd.DataFrame,
    inventory: pd.DataFrame,
    validation: pd.DataFrame,
    rhd_review: pd.DataFrame,
    rhd_status: str,
    source_inventory: pd.DataFrame,
    settings: Settings,
) -> Path:
    path = settings.table_output_dir / "khulna_flood_exposure_summary.xlsx"
    method = pd.DataFrame(
        {
            "item": [
                "Project",
                "Code author",
                "Study area",
                "Measurement CRS",
                "Headline exposure definition",
                "Road denominator",
                "RHD cross-check status",
                "Interpretation",
            ],
            "value": [
                settings.title,
                __author__,
                f"{settings.district_name} District (ADM2)",
                settings.analysis_crs,
                f"Road centerline inside cells with depth > {settings.headline_threshold_m} m",
                "Configured motor-vehicle OSM road classes; identical for every scenario",
                rhd_status,
                "Screening-level potential exposure, not observed inundation, damage, or closure",
            ],
        }
    )
    dictionary = pd.DataFrame(
        {
            "term": [
                "total_road_km",
                "exposed_road_km",
                "exposed_percent",
                "change_percentage_points",
                "threshold_m",
            ],
            "meaning": [
                f"Mapped road-line length within {settings.district_name} after class filtering",
                "Part of total road-line length inside the dissolved modeled flood extent",
                "100 × exposed_road_km / total_road_km",
                "Later exposure percent minus earlier exposure percent",
                "A cell is flooded only when modeled depth is strictly greater than this value",
            ],
        }
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        overall.to_excel(writer, sheet_name="Scenario summary", index=False)
        by_class.to_excel(writer, sheet_name="Road class summary", index=False)
        differences.to_excel(writer, sheet_name="Scenario differences", index=False)
        inventory.to_excel(writer, sheet_name="Hazard inventory", index=False)
        validation.to_excel(writer, sheet_name="Validation", index=False)
        rhd_review.to_excel(writer, sheet_name="RHD reference review", index=False)
        source_inventory.to_excel(writer, sheet_name="Source inventory", index=False)
        method.to_excel(writer, sheet_name="Method", index=False)
        dictionary.to_excel(writer, sheet_name="Data dictionary", index=False)

        writer.book.properties.creator = __author__
        writer.book.properties.title = settings.title
        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for column_cells in worksheet.columns:
                width = min(max(len(str(cell.value or "")) for cell in column_cells) + 2, 60)
                worksheet.column_dimensions[column_cells[0].column_letter].width = width
    print_saved(path)
    return path


def _markdown_table(frame: pd.DataFrame, columns: list[str], formats: dict[str, str]) -> str:
    headers = [column.replace("_", " ").title() for column in columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(formats.get(column, "{}").format(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_summary_report(overall: pd.DataFrame, rhd_status: str, settings: Settings) -> Path:
    headline = overall.loc[
        np.isclose(overall["threshold_m"].astype(float), settings.headline_threshold_m)
    ].sort_values("sort_order")
    table = _markdown_table(
        headline,
        ["display_name", "total_road_km", "exposed_road_km", "exposed_percent"],
        {
            "total_road_km": "{:.2f}",
            "exposed_road_km": "{:.2f}",
            "exposed_percent": "{:.2f}%",
        },
    )
    demo_warning = ""
    if "DEMONSTRATION" in settings.title.upper():
        demo_warning = (
            "> **DEMONSTRATION ONLY:** All boundaries, roads, and depths used for this "
            "report are synthetic. Do not cite these numerical results.\n\n"
        )
    text = f"""# {settings.title}

**Code by {__author__}.**

{demo_warning}## Headline results

Exposure is mapped road-line length located in a raster cell with modeled inundation
depth strictly greater than {settings.headline_threshold_m:.2f} m.

{table}

## Method in one paragraph

The ADM2 {settings.district_name} boundary was used to clip a configured motor-vehicle subset of
OpenStreetMap/Geofabrik roads. The identical prepared road network was reused for every
scenario. Each WRI depth raster was cropped in its native grid, valid depths were
converted to metres, cells above the selected threshold were polygonized and dissolved,
and intersecting road-line length was measured in {settings.analysis_crs_name}
({settings.analysis_crs}).

## RHD reference-review status

**{rhd_status}**

## Interpretation and limitations

- This is **screening-level hazard exposure**, not observed flooding, damage, failure,
  accessibility loss, or a prediction that a road will close.
- WRI Aqueduct Floods v2 is a global model at about 1 km resolution and does not
  represent local flood defenses adequately.
- Raster depth is ground-cell inundation depth, not surveyed road-surface or bridge-deck
  depth. Embankments, culverts, drainage, levees, and bridge elevations need local data.
- OpenStreetMap completeness and classifications vary. Divided carriageways may appear
  as separate lines, so results describe mapped road-line/carriageway length.
- When supplied, RHD checking compares normalized major-route references and displays
  names for manual review. RHD is not a complete local road network and is not used to
  manufacture missing OSM geometry.
- Coastal and riverine flood mechanisms are separate in the WRI product; this workflow
  does not model compound flooding.

## Attribution

- Road geometry: © OpenStreetMap contributors; extract by Geofabrik (ODbL 1.0).
- Flood hazard: WRI Aqueduct Floods Hazard Maps v2 (2020), CC BY 4.0.
- Boundary: geoBoundaries gbOpen BGD ADM2, with source metadata retained in `data/raw`.

See the CSV/Excel tables for full precision, depth-threshold sensitivity, road-class
breakdowns, pairwise scenario differences, validation checks, and source-file checksums.
"""
    path = settings.output_dir / "SUMMARY_REPORT.md"
    path.write_text(text, encoding="utf-8")
    print_saved(path)
    return path


def create_all_reports(settings: Settings) -> list[Path]:
    """Load prepared results and create every requested reporting deliverable."""

    required = {
        "scenario summary": settings.table_output_dir / "scenario_summary.csv",
        "road class summary": settings.table_output_dir / "road_class_summary.csv",
        "scenario differences": settings.table_output_dir / "scenario_differences.csv",
        "validation": settings.table_output_dir / "validation_report.csv",
        "hazard inventory": settings.hazard_inventory,
        "boundary": settings.boundary_output,
        "roads": settings.roads_output,
        "RHD reference review": settings.processed_dir / "rhd_crosscheck.csv",
    }
    missing = [f"{label}: {path}" for label, path in required.items() if not path.exists()]
    if missing:
        raise ReportingError("Missing input(s); finish Steps 01-03 first:\n  " + "\n  ".join(missing))

    overall = pd.read_csv(required["scenario summary"], keep_default_na=False)
    by_class = pd.read_csv(required["road class summary"], keep_default_na=False)
    differences = pd.read_csv(required["scenario differences"], keep_default_na=False)
    validation = pd.read_csv(required["validation"], keep_default_na=False)
    inventory = pd.read_csv(required["hazard inventory"], keep_default_na=False)
    district = gpd.read_file(required["boundary"], layer="khulna_boundary")
    roads = gpd.read_file(required["roads"], layer="khulna_roads")

    if (
        validation.empty
        or "status" not in validation
        or validation["status"].astype(str).str.upper().eq("ERROR").any()
    ):
        raise ReportingError(
            "The saved validation report contains an ERROR or is malformed. "
            "Fix/rerun Step 03 before creating polished deliverables."
        )
    scenarios = load_scenarios(settings)
    try:
        validate_hazard_inventory(inventory, scenarios, settings)
        validate_hazard_integrity(settings)
    except HazardPreparationError as error:
        raise ReportingError(str(error)) from error
    try:
        validate_vector_preparation(settings)
        validate_analysis_manifest(settings)
    except (VectorPreparationError, ExposureAnalysisError) as error:
        raise ReportingError(str(error)) from error

    inventory_keys = {
        (str(row.scenario_id), round(float(row.threshold_m), 10))
        for row in inventory.itertuples(index=False)
    }
    summary_keys = {
        (str(row.scenario_id), round(float(row.threshold_m), 10))
        for row in overall.itertuples(index=False)
    }
    if summary_keys != inventory_keys:
        raise ReportingError(
            "Scenario summary is stale relative to the hazard inventory. Rerun Step 03."
        )

    rhd_review, rhd_status = read_rhd_review(settings)
    source_inventory = build_source_inventory(inventory, settings)

    report_manifest = settings.output_dir / "generated_report_files_manifest.json"
    cleanup_file_manifest(report_manifest, settings.output_dir)
    headline_ids = inventory.loc[
        np.isclose(inventory["threshold_m"].astype(float), settings.headline_threshold_m),
        "scenario_id",
    ].astype(str)
    expected_report_files = [
        settings.geospatial_output_dir / "khulna_boundary.gpkg",
        settings.geospatial_output_dir / "prepared_road_network.gpkg",
        settings.geospatial_output_dir / "flood_extents.gpkg",
        settings.figure_output_dir / "map_prepared_road_network.png",
        settings.figure_output_dir / "chart_exposure_by_scenario.png",
        settings.figure_output_dir / "chart_exposure_by_road_class.png",
        settings.figure_output_dir / "chart_depth_threshold_sensitivity.png",
        settings.table_output_dir / "khulna_flood_exposure_summary.xlsx",
        settings.table_output_dir / "source_inventory.csv",
        settings.output_dir / "SUMMARY_REPORT.md",
        *[
            settings.figure_output_dir / f"map_exposure_{scenario_id}.png"
            for scenario_id in headline_ids
        ],
    ]
    # Register deliverables before plotting so failed runs can be cleaned.
    write_file_manifest(report_manifest, expected_report_files)

    outputs: list[Path] = []
    outputs.append(export_source_inventory(source_inventory, settings))
    outputs.extend(export_geospatial_inputs(district, roads, inventory, settings))
    outputs.append(plot_road_network(district, roads, settings))
    outputs.extend(plot_scenario_maps(district, roads, overall, inventory, settings))
    outputs.append(plot_scenario_comparison(overall, settings))
    outputs.append(plot_road_class_comparison(by_class, settings))
    outputs.append(plot_threshold_sensitivity(overall, settings))
    outputs.append(
        export_excel_workbook(
            overall,
            by_class,
            differences,
            inventory,
            validation,
            rhd_review,
            rhd_status,
            source_inventory,
            settings,
        )
    )
    outputs.append(write_summary_report(overall, rhd_status, settings))
    return outputs
