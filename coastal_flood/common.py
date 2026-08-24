"""Small helpers shared by the workflow scripts."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import pandas as pd


def print_heading(step: str, explanation: str) -> None:
    """Print a consistent stage heading."""

    line = "=" * 78
    print(f"\n{line}\n{step}\n{explanation}\n{line}")


def print_saved(path: Path) -> None:
    print(f"  Saved: {path}")


def threshold_slug(threshold_m: float) -> str:
    """Turn 0.30 m into a filename-safe label such as depth_0p30m."""

    return f"depth_{threshold_m:.2f}m".replace(".", "p")


def safe_layer_name(value: str) -> str:
    """Create a conservative GeoPackage layer name."""

    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")
    return cleaned[:60] or "layer"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file checksum without loading a large raster into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def cached_sha256(path: Path) -> str:
    """Hash a source once and reuse the hash while file size/timestamp are unchanged."""

    sidecar = path.with_name(path.name + ".sha256.json")
    stat = path.stat()
    if sidecar.exists():
        try:
            cached = json.loads(sidecar.read_text(encoding="utf-8"))
            if (
                int(cached.get("size_bytes", -1)) == stat.st_size
                and int(cached.get("modified_time_ns", -1)) == stat.st_mtime_ns
                and re.fullmatch(r"[0-9a-f]{64}", str(cached.get("sha256", "")))
            ):
                return str(cached["sha256"])
        except (OSError, ValueError, TypeError):
            pass

    checksum = sha256_file(path)
    write_json(
        sidecar,
        {
            "file": str(path),
            "size_bytes": stat.st_size,
            "modified_time_ns": stat.st_mtime_ns,
            "sha256": checksum,
            "calculated_utc": utc_now_iso(),
        },
    )
    return checksum


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False, default=str)
        file.write("\n")


def cleanup_file_manifest(manifest_path: Path, allowed_root: Path) -> None:
    """Delete only files explicitly recorded by a prior generated-output manifest."""

    if not manifest_path.exists():
        return
    root = allowed_root.resolve()
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = payload.get("generated_files", [])
    except (OSError, ValueError, TypeError) as error:
        raise RuntimeError(f"Cannot safely read generated-file manifest {manifest_path}: {error}") from error

    for value in recorded:
        path = Path(str(value)).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise RuntimeError(
                f"Refusing to remove manifest path outside {root}: {path}"
            ) from error
        if path.is_file():
            path.unlink()
    manifest_path.unlink(missing_ok=True)


def write_file_manifest(manifest_path: Path, generated_files: list[Path]) -> None:
    """Record exact generated files so a later rerun can remove stale deliverables."""

    write_json(
        manifest_path,
        {
            "created_utc": utc_now_iso(),
            "generated_files": [str(path.resolve()) for path in generated_files],
        },
    )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def percentage(numerator: pd.Series | float, denominator: pd.Series | float):
    """Calculate percentages while safely handling a zero denominator."""

    result = numerator / denominator * 100.0
    if isinstance(result, pd.Series):
        if isinstance(denominator, pd.Series):
            return result.where(denominator != 0, 0.0)
        return result if denominator != 0 else pd.Series(0.0, index=result.index)
    return 0.0 if denominator == 0 else result
