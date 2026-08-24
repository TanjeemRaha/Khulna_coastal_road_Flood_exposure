# Coastal flood exposure of roads in Khulna District

A reproducible Python workflow for identifying road segments that intersect modeled
coastal-flood cells in Khulna District, Bangladesh.

## Research objective

> Which parts of the road network in Khulna District are exposed to modeled coastal
> flooding, and how does that exposure change among flood scenarios?

The analysis reports total road length, exposed length and percentage, exposure by road
class and depth threshold, and differences between historical and future scenarios.

## Skills required

| Color | Skill | Level |
| --- | --- | --- |
| 🟢 | Python | Basic script execution, functions, and error reading |
| 🔵 | GIS | Basic vector, raster, clipping, and overlay concepts |
| 🟠 | Coordinate systems | Basic EPSG, projection, and metric-length concepts |
| 🟣 | GeoPandas and Pandas | Basic GeoDataFrame and table operations |
| 🟡 | Rasterio and Shapely | Introductory raster masking and geometry operations |
| 🔴 | Flood interpretation | Distinguish screening exposure from damage or failure |
| ⚪ | VS Code and PowerShell | Open the project and run terminal commands |

Libraries: **GeoPandas, Rasterio, Shapely, Pandas, NumPy, Matplotlib, Pyogrio,
OpenPyXL, and Requests**.

## Method

1. Select the exact ADM2 boundary of Khulna District.
2. Download and clip OpenStreetMap/Geofabrik roads.
3. Filter the configured motor-vehicle road classes.
4. Crop WRI Aqueduct Floods depth rasters to Khulna.
5. Convert depths to metres and dissolve flooded cells.
6. Intersect each flood extent with the same prepared road network.
7. Measure road length in WGS 84 / UTM zone 45N (`EPSG:32645`).
8. Export maps, charts, tables, GeoPackages, and validation results.

Headline exposure is mapped road-line length inside a cell with modeled depth strictly
greater than **0 m**. Sensitivity thresholds are **0.10, 0.30, 0.50, and 1.00 m**.

Configured 100-year scenarios:

- historical, no subsidence;
- 2050 RCP4.5, no subsidence, median sea-level rise;
- 2050 RCP8.5, no subsidence, median sea-level rise.

## Install and run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py --download-roads --download-hazards
```

Downloaded files are cached. Later runs use:

```powershell
.\.venv\Scripts\python.exe run_all.py
```

## Code layout

| File | Purpose |
| --- | --- |
| `01_download_and_clean.py` | Prepare the district boundary and road network |
| `02_prepare_flood_scenarios.py` | Prepare flood-depth rasters and extents |
| `03_calculate_exposure.py` | Calculate road-exposure statistics |
| `04_create_maps_and_tables.py` | Create maps, charts, Excel, and reports |
| `run_all.py` | Run the complete workflow |
| `coastal_flood/` | Reusable GIS, analysis, validation, and reporting functions |
| `config/project.toml` | Paths, CRS, thresholds, and road classes |
| `config/scenarios.csv` | Flood-scenario definitions |

## Data sources

| Dataset | Source |
| --- | --- |
| Khulna ADM2 boundary | [geoBoundaries](https://www.geoboundaries.org/api/current/gbOpen/BGD/ADM2/) |
| OpenStreetMap roads | [Geofabrik Bangladesh](https://download.geofabrik.de/asia/bangladesh.html) |
| Coastal-flood depth | [WRI Aqueduct Floods v2](https://aqueduct.wridata.org/AqueductFloods20/index.html) |
| Major-road reference | [Bangladesh RHD](https://www.rhd.gov.bd/OnlineRoadNetwork/Default.asp) |

RHD information is a manual route-reference check, not a road-geometry source. Add
verified routes to `data/reference/rhd_roads.csv` before reporting the review as complete.

## Outputs

- `outputs/SUMMARY_REPORT.md`
- `outputs/tables/`: CSV summaries, validation report, and Excel workbook
- `outputs/geospatial/`: prepared boundary, roads, flood extents, and exposed segments
- `outputs/figures/`: scenario maps and comparison charts

## Interpretation limits

- Results describe **mapped road-line or carriageway-line exposure**.
- Exposure does not prove road inundation, damage, closure, or failure.
- The global hazard grid does not resolve local drainage, embankments, bridges, road
  elevation, or flood defenses.
- OpenStreetMap completeness, classification, and extraction date affect results.
- Coastal and riverine compound flooding is not modeled.

Recommended wording: **X km of mapped road lines intersect cells with modeled coastal
inundation depth above Y m in scenario Z.**

## Validation

The workflow checks CRS, lengths, percentages, common denominators, class totals,
threshold behavior, file integrity, and stale intermediate results.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
