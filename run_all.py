"""Run the numbered analysis stages for demo or configured datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def run(command: list[str]) -> None:
    printable = " ".join(command)
    print(f"\n>>> {printable}\n", flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(
            f"\nWorkflow stopped because the command above returned code "
            f"{completed.returncode}. Read its plain-language ERROR message before rerunning."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use isolated synthetic inputs/outputs and make no external data downloads",
    )
    parser.add_argument("--config", default="config/project.toml")
    parser.add_argument(
        "--download-roads",
        action="store_true",
        help="Permit the Bangladesh Geofabrik ZIP download for a real run",
    )
    parser.add_argument(
        "--download-hazards",
        action="store_true",
        help="Permit downloads of the enabled global WRI raster files for a real run",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Refresh cached external files (ignored for demo generation)",
    )
    args = parser.parse_args()

    python = sys.executable
    config = "config/demo_project.toml" if args.demo else args.config
    run([python, "00_check_environment.py"])
    if args.demo:
        run([python, "00_create_demo_data.py", "--config", config])

    step_01 = [python, "01_download_and_clean.py", "--config", config]
    if args.download_roads and not args.demo:
        step_01.append("--download-roads")
    if args.force_download and not args.demo:
        step_01.append("--force-download")
    run(step_01)

    step_02 = [python, "02_prepare_flood_scenarios.py", "--config", config]
    if args.download_hazards and not args.demo:
        step_02.append("--download-missing")
    if args.force_download and not args.demo:
        step_02.append("--force-download")
    run(step_02)
    run([python, "03_calculate_exposure.py", "--config", config])
    run([python, "04_create_maps_and_tables.py", "--config", config])

    output = "outputs/demo" if args.demo else "outputs"
    print("\n" + "=" * 78)
    print("WORKFLOW COMPLETE")
    print(f"Open {ROOT / output}")
    if args.demo:
        print("Remember: demo numerical results are synthetic and cannot be cited.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
