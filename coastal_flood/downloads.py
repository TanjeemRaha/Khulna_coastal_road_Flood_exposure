"""Download the reproducible boundary and the Geofabrik road archive."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import requests

from .common import cached_sha256, print_saved, utc_now_iso, write_json
from .settings import Settings


class DownloadError(RuntimeError):
    """Raised when an external source cannot be downloaded or interpreted."""


def download_file(url: str, destination: Path, force: bool = False) -> Path:
    """Stream a URL to disk, using a .part file until the download is complete."""

    if destination.exists() and not force:
        print(f"  Reusing existing download: {destination}")
        return destination
    if not url:
        raise DownloadError(f"No download URL is configured for {destination.name}.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"  Downloading: {url}")
    try:
        digest = hashlib.sha256()
        with requests.get(url, stream=True, timeout=(30, 300)) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            received = 0
            with partial.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    file.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    if total:
                        print(
                            f"\r  Progress: {received / 1_048_576:,.1f} / "
                            f"{total / 1_048_576:,.1f} MiB",
                            end="",
                        )
        if total:
            print()
        if total and received != total:
            raise DownloadError(
                f"Incomplete download for {url}: received {received} of {total} bytes."
            )
        partial.replace(destination)
    except DownloadError:
        if partial.exists():
            partial.unlink()
        raise
    except (requests.RequestException, OSError) as error:
        if partial.exists():
            partial.unlink()
        raise DownloadError(f"Could not download {url}: {error}") from error

    print_saved(destination)
    stat = destination.stat()
    write_json(
        destination.with_name(destination.name + ".download.json"),
        {
            "url": url,
            "destination": str(destination),
            "downloaded_utc": utc_now_iso(),
            "size_bytes": stat.st_size,
            "sha256": digest.hexdigest(),
        },
    )
    write_json(
        destination.with_name(destination.name + ".sha256.json"),
        {
            "file": str(destination),
            "size_bytes": stat.st_size,
            "modified_time_ns": stat.st_mtime_ns,
            "sha256": digest.hexdigest(),
            "calculated_utc": utc_now_iso(),
        },
    )
    return destination


def obtain_boundary_source(settings: Settings, force: bool = False) -> Path:
    """Return a configured local boundary, or download geoBoundaries ADM2."""

    if settings.boundary_source_file is not None:
        if not settings.boundary_source_file.exists():
            raise FileNotFoundError(
                f"Configured boundary_source_file does not exist: "
                f"{settings.boundary_source_file}"
            )
        print(f"  Using local boundary source: {settings.boundary_source_file}")
        return settings.boundary_source_file

    destination = settings.raw_boundary_dir / "geoboundaries_BGD_ADM2.geojson"
    metadata_path = settings.raw_boundary_dir / "geoboundaries_BGD_ADM2_metadata.json"
    if destination.exists() and not force:
        print(f"  Reusing boundary source: {destination}")
        return destination
    if not settings.boundary_api_url:
        raise DownloadError("A boundary source file or API URL is required.")

    print(f"  Reading boundary metadata: {settings.boundary_api_url}")
    try:
        response = requests.get(settings.boundary_api_url, timeout=(30, 120))
        response.raise_for_status()
        metadata = response.json()
    except (requests.RequestException, ValueError) as error:
        raise DownloadError(f"Could not read the geoBoundaries API: {error}") from error

    if isinstance(metadata, list):
        if len(metadata) != 1:
            raise DownloadError(
                f"Expected one geoBoundaries metadata object, received {len(metadata)}."
            )
        metadata = metadata[0]
    if not isinstance(metadata, dict):
        raise DownloadError("geoBoundaries returned an unexpected metadata structure.")

    data_url = metadata.get("gjDownloadURL") or metadata.get("simplifiedGeometryGeoJSON")
    if not data_url:
        available = ", ".join(sorted(str(key) for key in metadata))
        raise DownloadError(
            "geoBoundaries metadata does not contain a GeoJSON download URL. "
            f"Available fields: {available}"
        )

    download_file(str(data_url), destination, force=True)
    metadata_to_save = dict(metadata)
    metadata_to_save["api_url_used"] = settings.boundary_api_url
    metadata_to_save["downloaded_utc"] = utc_now_iso()
    write_json(metadata_path, metadata_to_save)
    print_saved(metadata_path)
    return destination


def obtain_roads_source(
    settings: Settings,
    allow_download: bool,
    force: bool = False,
) -> Path:
    """Return a local road layer or extract it from the Geofabrik ZIP."""

    if settings.roads_source_file is not None:
        if not settings.roads_source_file.exists():
            raise FileNotFoundError(
                f"Configured roads_source_file does not exist: {settings.roads_source_file}"
            )
        print(f"  Using local road source: {settings.roads_source_file}")
        return settings.roads_source_file

    archive = settings.raw_roads_dir / "bangladesh-latest-free.shp.zip"
    extracted = settings.raw_roads_dir / "extracted" / "gis_osm_roads_free_1.shp"
    if not archive.exists() or force:
        if not allow_download:
            raise DownloadError(
                "The Geofabrik road archive is not present. Run this step with "
                "--download-roads to download the Bangladesh-wide archive, or put "
                f"bangladesh-latest-free.shp.zip in {settings.raw_roads_dir}."
            )
        download_file(settings.roads_zip_url, archive, force=force)

    if settings.calculate_source_checksums:
        checksum = cached_sha256(archive)
        write_json(
            settings.raw_roads_dir / "road_archive_metadata.json",
            {
                "source_url": settings.roads_zip_url,
                "archive": str(archive),
                "size_bytes": archive.stat().st_size,
                "sha256": checksum,
                "license": "OpenStreetMap ODbL 1.0; extract by Geofabrik",
                "note": "The 'latest' extract changes; retain this archive for reproducibility.",
            },
        )

    if _geofabrik_extraction_is_complete(archive, extracted.parent) and not force:
        print(f"  Reusing archive-matched extracted road layer: {extracted}")
        return extracted
    return extract_geofabrik_roads(archive, extracted.parent, force=force)


def _geofabrik_extraction_is_complete(archive: Path, output_dir: Path) -> bool:
    """Confirm required shapefile parts and that they came from the current archive."""

    marker = output_dir / "extraction_complete.json"
    required = [output_dir / f"gis_osm_roads_free_1{suffix}" for suffix in (".shp", ".shx", ".dbf", ".prj")]
    if not archive.exists() or not marker.exists() or any(
        not path.exists() or path.stat().st_size == 0 for path in required
    ):
        return False
    try:
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        stat = archive.stat()
        return (
            str(Path(metadata.get("archive", "")).resolve()) == str(archive.resolve())
            and int(metadata.get("archive_size_bytes", -1)) == stat.st_size
            and int(metadata.get("archive_modified_time_ns", -1)) == stat.st_mtime_ns
        )
    except (OSError, ValueError, TypeError):
        return False


def extract_geofabrik_roads(archive: Path, output_dir: Path, force: bool = False) -> Path:
    """Safely extract only the road shapefile components from a Geofabrik ZIP."""

    expected_name = "gis_osm_roads_free_1.shp"
    output_shapefile = output_dir / expected_name
    if _geofabrik_extraction_is_complete(archive, output_dir) and not force:
        return output_shapefile

    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / "extraction_complete.json"
    # Clear the marker before replacing any shapefile component.
    marker.unlink(missing_ok=True)
    allowed_extensions = {".shp", ".shx", ".dbf", ".prj", ".cpg"}
    required_extensions = {".shp", ".shx", ".dbf", ".prj"}
    partial_paths: list[Path] = []
    staged_components: list[tuple[Path, Path]] = []
    try:
        with zipfile.ZipFile(archive) as zipped:
            shapefile_members = [
                member
                for member in zipped.namelist()
                if Path(member).name.casefold() == expected_name.casefold()
            ]
            if len(shapefile_members) != 1:
                raise DownloadError(
                    f"Could not uniquely locate {expected_name} inside {archive}."
                )
            source_stem = Path(shapefile_members[0]).with_suffix("")
            members = [
                member
                for member in zipped.namelist()
                if Path(member).with_suffix("") == source_stem
                and Path(member).suffix.casefold() in allowed_extensions
            ]
            available_extensions = {Path(member).suffix.casefold() for member in members}
            missing_extensions = sorted(required_extensions.difference(available_extensions))
            if missing_extensions:
                raise DownloadError(
                    f"Road layer in {archive} is missing required component(s): {missing_extensions}"
                )
            for member in members:
                # Drop archive directories to prevent path traversal.
                destination = output_dir / Path(member).name
                partial = destination.with_name(destination.name + ".part")
                partial_paths.append(partial)
                with zipped.open(member) as source, partial.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if partial.stat().st_size == 0:
                    raise DownloadError(f"Extracted component is unexpectedly empty: {member}")
                staged_components.append((partial, destination))

        # Stage every component before promotion; write the marker last.
        for partial, destination in staged_components:
            partial.replace(destination)

        present_extensions = {destination.suffix.casefold() for _, destination in staged_components}
        for extension in allowed_extensions.difference(present_extensions):
            (output_dir / f"gis_osm_roads_free_1{extension}").unlink(missing_ok=True)
    except DownloadError:
        for partial in partial_paths:
            partial.unlink(missing_ok=True)
        raise
    except (zipfile.BadZipFile, OSError) as error:
        for partial in partial_paths:
            partial.unlink(missing_ok=True)
        raise DownloadError(f"Could not extract road data from {archive}: {error}") from error

    required_paths = [output_dir / f"gis_osm_roads_free_1{suffix}" for suffix in required_extensions]
    if any(not path.exists() or path.stat().st_size == 0 for path in required_paths):
        raise DownloadError(f"Road extraction did not create a complete shapefile in {output_dir}.")
    archive_stat = archive.stat()
    write_json(
        marker,
        {
            "archive": str(archive.resolve()),
            "archive_size_bytes": archive_stat.st_size,
            "archive_modified_time_ns": archive_stat.st_mtime_ns,
            "completed_utc": utc_now_iso(),
            "required_components": [str(path.resolve()) for path in required_paths],
        },
    )
    print_saved(output_shapefile)
    return output_shapefile
