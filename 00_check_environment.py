"""Step 00: check Python and the required libraries before geospatial work starts."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import platform
import sys


# Keep the Matplotlib cache in the project directory.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))


REQUIRED_MODULES = {
    "numpy": "NumPy",
    "pandas": "Pandas",
    "shapely": "Shapely",
    "geopandas": "GeoPandas",
    "rasterio": "Rasterio",
    "pyogrio": "Pyogrio",
    "matplotlib": "Matplotlib",
    "requests": "Requests",
    "openpyxl": "OpenPyXL",
}


def main() -> int:
    print("=" * 78)
    print("STEP 00 - CHECK THE PYTHON ENVIRONMENT")
    print("This step changes no data. It reports whether the required tools are ready.")
    print("=" * 78)
    print(f"Python: {sys.version.split()[0]} ({platform.architecture()[0]})")
    print(f"Executable: {sys.executable}")
    print(f"Project folder: {Path(__file__).resolve().parent}")

    if sys.version_info < (3, 11):
        print("\nERROR: Python 3.11 or newer is required for TOML configuration files.")
        return 1

    missing: list[str] = []
    print("\nLibrary check:")
    for module_name, display_name in REQUIRED_MODULES.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"  [OK] {display_name:<12} {version}")
        except ImportError:
            missing.append(module_name)
            print(f"  [MISSING] {display_name}")

    if missing:
        print("\nSome libraries are missing. In the VS Code terminal, run:")
        print("  python -m venv .venv")
        print("  .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt")
        print("Then select .venv as the Python interpreter in VS Code and rerun this step.")
        return 1

    print("\nEnvironment check passed. Continue to Step 01 or run the practice workflow:")
    print("  .\\.venv\\Scripts\\python.exe run_all.py --demo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
