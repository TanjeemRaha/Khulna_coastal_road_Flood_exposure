"""Step 04: create maps, charts, Excel tables, and the summary report."""

from __future__ import annotations

import argparse
import sys

from coastal_flood.common import print_heading
from coastal_flood.reporting import ReportingError, create_all_reports
from coastal_flood.settings import ConfigurationError, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/project.toml")
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        print_heading(
            "STEP 04 - CREATE MAPS, GRAPHS, AND SUMMARY TABLES",
            "Builds consistent scenario maps, comparison charts, Excel sheets, and a concise report.",
        )
        outputs = create_all_reports(settings)
        print(f"\nStep 04 complete. Created or refreshed {len(outputs)} deliverables.")
        print(f"Open this folder first: {settings.output_dir}")
        return 0
    except (ConfigurationError, ReportingError, FileNotFoundError, ValueError) as error:
        print(f"\nERROR IN STEP 04: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(
            f"\nUNEXPECTED FILE/GIS ERROR IN STEP 04 ({type(error).__name__}): {error}\n"
            "Close the Excel workbook/GeoPackages, check free disk space, and rerun.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
