"""Read and validate project and flood-scenario configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
import tomllib

import pandas as pd
from pyproj import CRS


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigurationError(ValueError):
    """Raised when a configuration value is missing or unsafe to interpret."""


def _resolve_project_path(project_root: Path, value: str) -> Path:
    """Resolve one TOML path relative to the project root."""

    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _optional_project_path(project_root: Path, value: str) -> Path | None:
    return _resolve_project_path(project_root, value) if value.strip() else None


@dataclass(frozen=True)
class Settings:
    """All settings needed by the numbered workflow scripts."""

    project_root: Path
    config_path: Path
    title: str
    district_name: str
    analysis_crs: str
    headline_threshold_m: float
    sensitivity_thresholds_m: tuple[float, ...]

    boundary_source_file: Path | None
    roads_source_file: Path | None
    raw_boundary_dir: Path
    raw_roads_dir: Path
    raw_hazard_dir: Path
    processed_dir: Path
    scenario_catalog: Path
    rhd_reference_file: Path
    output_dir: Path

    boundary_api_url: str
    roads_zip_url: str
    boundary_name_field: str
    roads_layer: str

    road_class_field: str
    road_source_id_field: str
    road_name_field: str
    road_reference_field: str
    included_road_classes: tuple[str, ...]

    all_touched: bool
    calculate_source_checksums: bool
    depth_sanity_warning_m: float

    @property
    def thresholds_m(self) -> tuple[float, ...]:
        """Headline threshold followed by unique sensitivity thresholds."""

        values = (self.headline_threshold_m, *self.sensitivity_thresholds_m)
        return tuple(dict.fromkeys(float(value) for value in values))

    @property
    def analysis_crs_name(self) -> str:
        return CRS.from_user_input(self.analysis_crs).name

    @property
    def boundary_output(self) -> Path:
        return self.processed_dir / "khulna_boundary.gpkg"

    @property
    def roads_output(self) -> Path:
        return self.processed_dir / "khulna_roads.gpkg"

    @property
    def hazard_dir(self) -> Path:
        return self.processed_dir / "hazards"

    @property
    def hazard_inventory(self) -> Path:
        return self.hazard_dir / "hazard_inventory.csv"

    @property
    def geospatial_output_dir(self) -> Path:
        return self.output_dir / "geospatial"

    @property
    def table_output_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def figure_output_dir(self) -> Path:
        return self.output_dir / "figures"

    def create_directories(self) -> None:
        """Create only project-owned data and output directories."""

        for directory in (
            self.raw_boundary_dir,
            self.raw_roads_dir,
            self.raw_hazard_dir,
            self.processed_dir,
            self.hazard_dir,
            self.output_dir,
            self.geospatial_output_dir,
            self.table_output_dir,
            self.figure_output_dir,
            self.rhd_reference_file.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings(config_path: str | Path = "config/project.toml") -> Settings:
    """Load and validate the TOML configuration file."""

    supplied = Path(config_path)
    path = supplied.resolve() if supplied.is_absolute() else (PROJECT_ROOT / supplied).resolve()
    if not path.exists():
        raise ConfigurationError(f"Configuration file does not exist: {path}")

    with path.open("rb") as file:
        raw = tomllib.load(file)

    try:
        project = raw["project"]
        paths = raw["paths"]
        sources = raw["sources"]
        roads = raw["roads"]
        processing = raw["processing"]
    except KeyError as error:
        raise ConfigurationError(f"Missing TOML section: {error.args[0]}") from error

    analysis_crs = str(project["analysis_crs"]).strip()
    if not analysis_crs:
        raise ConfigurationError("project.analysis_crs must not be blank.")
    try:
        measurement_crs = CRS.from_user_input(analysis_crs)
    except Exception as error:
        raise ConfigurationError(f"project.analysis_crs is invalid: {analysis_crs!r}") from error
    metre_axes = measurement_crs.axis_info[:2]
    if not measurement_crs.is_projected or len(metre_axes) < 2 or any(
        abs(float(axis.unit_conversion_factor) - 1.0) > 1e-12 for axis in metre_axes
    ):
        raise ConfigurationError(
            "project.analysis_crs must be a projected CRS whose horizontal units are metres. "
            f"Received {analysis_crs!r}. Khulna's default is EPSG:32645."
        )

    headline = float(project["headline_depth_threshold_m"])
    sensitivity = tuple(float(value) for value in project["sensitivity_depth_thresholds_m"])
    all_thresholds = (headline, *sensitivity)
    if any(not math.isfinite(value) or value < 0 for value in all_thresholds):
        raise ConfigurationError("Flood-depth thresholds must be finite, non-negative numbers.")
    formatted_thresholds = [f"{value:.2f}" for value in dict.fromkeys(all_thresholds)]
    if len(formatted_thresholds) != len(set(formatted_thresholds)):
        raise ConfigurationError(
            "Flood-depth thresholds must be unique when written to two decimal places; "
            f"received {all_thresholds}."
        )

    included_classes = tuple(
        str(value).strip().lower() for value in roads["included_classes"] if str(value).strip()
    )
    if not included_classes:
        raise ConfigurationError("roads.included_classes must contain at least one road class.")

    settings = Settings(
        project_root=PROJECT_ROOT,
        config_path=path,
        title=str(project["title"]),
        district_name=str(project["district_name"]).strip(),
        analysis_crs=analysis_crs,
        headline_threshold_m=headline,
        sensitivity_thresholds_m=sensitivity,
        boundary_source_file=_optional_project_path(PROJECT_ROOT, str(paths["boundary_source_file"])),
        roads_source_file=_optional_project_path(PROJECT_ROOT, str(paths["roads_source_file"])),
        raw_boundary_dir=_resolve_project_path(PROJECT_ROOT, str(paths["raw_boundary_dir"])),
        raw_roads_dir=_resolve_project_path(PROJECT_ROOT, str(paths["raw_roads_dir"])),
        raw_hazard_dir=_resolve_project_path(PROJECT_ROOT, str(paths["raw_hazard_dir"])),
        processed_dir=_resolve_project_path(PROJECT_ROOT, str(paths["processed_dir"])),
        scenario_catalog=_resolve_project_path(PROJECT_ROOT, str(paths["scenario_catalog"])),
        rhd_reference_file=_resolve_project_path(PROJECT_ROOT, str(paths["rhd_reference_file"])),
        output_dir=_resolve_project_path(PROJECT_ROOT, str(paths["output_dir"])),
        boundary_api_url=str(sources["boundary_api_url"]).strip(),
        roads_zip_url=str(sources["roads_zip_url"]).strip(),
        boundary_name_field=str(sources["boundary_name_field"]).strip(),
        roads_layer=str(sources["roads_layer"]).strip(),
        road_class_field=str(roads["raw_class_field"]).strip(),
        road_source_id_field=str(roads["source_id_field"]).strip(),
        road_name_field=str(roads["name_field"]).strip(),
        road_reference_field=str(roads["reference_field"]).strip(),
        included_road_classes=included_classes,
        all_touched=bool(processing["all_touched"]),
        calculate_source_checksums=bool(processing.get("calculate_source_checksums", True)),
        depth_sanity_warning_m=float(processing["depth_sanity_warning_m"]),
    )
    settings.create_directories()
    return settings


REQUIRED_SCENARIO_COLUMNS = {
    "scenario_id",
    "display_name",
    "raster_file",
    "climate_scenario",
    "year",
    "return_period_years",
    "subsidence",
    "slr_percentile",
    "depth_unit",
    "source_url",
    "data_version",
    "download_date",
    "checksum_sha256",
    "comparison_family",
    "sort_order",
    "enabled",
}

# These columns may be blank for locally supplied datasets.
SCENARIO_COLUMNS_ALLOWING_BLANKS = {
    "source_url",
    "data_version",
    "download_date",
    "checksum_sha256",
}


WRI_COASTAL_FILENAME = re.compile(
    r"^inuncoast_(historical|rcp4p5|rcp8p5)_(nosub|wtsub)_"
    r"(hist|2030|2050|2080)_rp0*(\d+)_0(?:_perc_(05|50))?\.tif$",
    flags=re.IGNORECASE,
)


def _canonical_year(value: object) -> str:
    text = str(value).strip().casefold()
    return "historical" if text in {"hist", "historical", "baseline"} else text


def _validate_wri_filename_metadata(catalog: pd.DataFrame) -> None:
    """Reject catalog labels that contradict an official WRI coastal filename."""

    errors: list[str] = []
    for csv_index, row in catalog.iterrows():
        filename = Path(str(row["raster_file"])).name
        if not filename.casefold().startswith("inuncoast_"):
            continue  # Custom and synthetic rasters cannot be inferred from a WRI filename.
        match = WRI_COASTAL_FILENAME.fullmatch(filename)
        if match is None:
            errors.append(f"CSV row {csv_index + 2}: unrecognized WRI coastal filename {filename!r}")
            continue
        climate, subsidence, year, return_period, percentile = match.groups()
        expected = {
            "climate_scenario": climate.casefold(),
            "year": _canonical_year(year),
            "return_period_years": str(int(return_period)),
            "subsidence": subsidence.casefold(),
            "slr_percentile": "baseline" if climate.casefold() == "historical" else (percentile or "95").lstrip("0"),
            "depth_unit": "m",
        }
        actual = {
            "climate_scenario": str(row["climate_scenario"]).strip().casefold(),
            "year": _canonical_year(row["year"]),
            "return_period_years": str(int(row["return_period_years"])),
            "subsidence": str(row["subsidence"]).strip().casefold(),
            "slr_percentile": str(row["slr_percentile"]).strip().casefold().lstrip("0") or "0",
            "depth_unit": str(row["depth_unit"]).strip().casefold(),
        }
        for field, expected_value in expected.items():
            if actual[field] != expected_value:
                errors.append(
                    f"CSV row {csv_index + 2} ({row['scenario_id']}): {field}={actual[field]!r} "
                    f"contradicts {filename!r}, which encodes {expected_value!r}"
                )
        source_url = str(row.get("source_url", "")).strip()
        if source_url.casefold().endswith(".tif") and Path(source_url).name != filename:
            errors.append(
                f"CSV row {csv_index + 2} ({row['scenario_id']}): source_url filename does not "
                f"match raster_file {filename!r}"
            )
    if errors:
        raise ConfigurationError("Scenario filename/metadata validation failed:\n  " + "\n  ".join(errors))


def _validate_comparison_families(catalog: pd.DataFrame) -> None:
    """Ensure a comparison family does not silently mix key hazard assumptions."""

    errors: list[str] = []
    for family, group in catalog.groupby("comparison_family", dropna=False):
        return_periods = set(group["return_period_years"].astype(int))
        subsidence = set(group["subsidence"].astype(str).str.strip().str.casefold())
        future = group.loc[
            ~group["climate_scenario"].astype(str).str.strip().str.casefold().eq("historical")
        ]
        future_percentiles = set(
            future["slr_percentile"].astype(str).str.strip().str.casefold().str.lstrip("0")
        )
        if group["sort_order"].duplicated().any():
            duplicates = sorted(group.loc[group["sort_order"].duplicated(False), "sort_order"].unique())
            errors.append(f"comparison_family {family!r} repeats sort_order value(s) {duplicates}")
        if len(return_periods) > 1:
            errors.append(f"comparison_family {family!r} mixes return periods {sorted(return_periods)}")
        if len(subsidence) > 1:
            errors.append(f"comparison_family {family!r} mixes subsidence choices {sorted(subsidence)}")
        if len(future_percentiles) > 1:
            errors.append(
                f"comparison_family {family!r} mixes future SLR percentiles "
                f"{sorted(future_percentiles)}"
            )
    if errors:
        raise ConfigurationError(
            "Scientifically inconsistent comparison family/families:\n  " + "\n  ".join(errors)
        )


def _parse_enabled(value: object) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "yes", "y", "1"}:
        return True
    if normalized in {"false", "no", "n", "0", ""}:
        return False
    raise ConfigurationError(f"Cannot interpret enabled value {value!r}; use true or false.")


def load_scenarios(settings: Settings, enabled_only: bool = True) -> pd.DataFrame:
    """Read scenarios, validate metadata, and resolve every raster path."""

    if not settings.scenario_catalog.exists():
        raise ConfigurationError(f"Scenario catalog does not exist: {settings.scenario_catalog}")
    catalog = pd.read_csv(settings.scenario_catalog, dtype=str, keep_default_na=False)
    missing = sorted(REQUIRED_SCENARIO_COLUMNS.difference(catalog.columns))
    if missing:
        raise ConfigurationError(
            "Scenario catalog is missing column(s): " + ", ".join(missing)
        )

    catalog["enabled"] = catalog["enabled"].map(_parse_enabled)
    if enabled_only:
        catalog = catalog.loc[catalog["enabled"]].copy()
    if catalog.empty:
        raise ConfigurationError(
            f"No scenarios are enabled in {settings.scenario_catalog}. "
            "Add your WRI raster rows and set enabled=true. For a practice run, use "
            "python run_all.py --demo."
        )

    columns_requiring_values = REQUIRED_SCENARIO_COLUMNS.difference(
        {"enabled", *SCENARIO_COLUMNS_ALLOWING_BLANKS}
    )
    for column in columns_requiring_values:
        if catalog[column].astype(str).str.strip().eq("").any():
            rows = (catalog.index[catalog[column].astype(str).str.strip().eq("")] + 2).tolist()
            raise ConfigurationError(f"Column {column!r} is blank on CSV row(s) {rows}.")

    normalized_ids = catalog["scenario_id"].astype(str).str.casefold()
    if normalized_ids.duplicated().any():
        duplicates = catalog.loc[normalized_ids.duplicated(False), "scenario_id"].tolist()
        raise ConfigurationError(
            "Scenario IDs must be unique even when capitalization is ignored (Windows "
            f"filenames are case-insensitive). Conflicting IDs: {duplicates}"
        )

    safe_id = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    unsafe = [value for value in catalog["scenario_id"] if not safe_id.fullmatch(value)]
    if unsafe:
        raise ConfigurationError(
            f"Scenario IDs may contain only letters, numbers, underscore, and hyphen: {unsafe}"
        )

    unit_factors = {"m": 1.0, "metre": 1.0, "meter": 1.0, "cm": 0.01, "mm": 0.001}
    units = catalog["depth_unit"].str.strip().str.casefold()
    invalid_units = sorted(set(units).difference(unit_factors))
    if invalid_units:
        raise ConfigurationError(
            f"Unsupported depth_unit value(s) {invalid_units}; use m, cm, or mm."
        )
    catalog["depth_unit"] = units
    catalog["unit_to_m"] = units.map(unit_factors).astype(float)

    try:
        return_periods = pd.to_numeric(catalog["return_period_years"], errors="raise").astype(float)
        sort_order = pd.to_numeric(catalog["sort_order"], errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(
            "return_period_years and sort_order must be numeric in the scenario catalog."
        ) from error
    valid_return_periods = return_periods.map(
        lambda value: math.isfinite(value) and value > 0 and float(value).is_integer()
    )
    if not valid_return_periods.all():
        rows = (catalog.index[~valid_return_periods] + 2).tolist()
        raise ConfigurationError(
            f"return_period_years must be a positive whole number on CSV row(s) {rows}."
        )
    if not sort_order.map(math.isfinite).all():
        rows = (catalog.index[~sort_order.map(math.isfinite)] + 2).tolist()
        raise ConfigurationError(f"sort_order must be finite on CSV row(s) {rows}.")
    catalog["return_period_years"] = return_periods.astype(int)
    catalog["sort_order"] = sort_order

    def resolve_raster(value: str) -> str:
        supplied = Path(value)
        if supplied.is_absolute():
            return str(supplied.resolve())
        if supplied.parent == Path("."):
            return str((settings.raw_hazard_dir / supplied).resolve())
        return str((settings.project_root / supplied).resolve())

    catalog["raster_path"] = catalog["raster_file"].map(resolve_raster)
    if "nodata_override" not in catalog:
        catalog["nodata_override"] = ""

    def parse_optional_float(value: object) -> float | None:
        text = str(value).strip()
        if text == "":
            return None
        parsed = float(text)
        if not math.isfinite(parsed):
            raise ValueError
        return parsed

    try:
        catalog["nodata_override"] = catalog["nodata_override"].map(parse_optional_float)
    except ValueError as error:
        raise ConfigurationError("nodata_override must be blank or a finite numeric value.") from error

    _validate_wri_filename_metadata(catalog)
    _validate_comparison_families(catalog)
    return catalog.reset_index(drop=True)
