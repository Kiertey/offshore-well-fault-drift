"""Rebuild the two data files from the original 3W dataset (not needed for normal use).

Usage:
    git clone https://github.com/petrobras/3W
    python prepare_data.py 3W/dataset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from well_monitor.config import DATA_DIR, SENSORS
from well_monitor.exceptions import RecordingFormatError, WellMonitorError

LARGEST_VALUE = 1e9  # larger readings are physically impossible and are removed


def read_recording(path: Path) -> pd.DataFrame:
    """Return one value per minute from an original file with one value per second."""
    table = pd.read_parquet(path, columns=["timestamp", *SENSORS, "class", "state"]).reset_index()
    table = table.drop(columns="index", errors="ignore").set_index("timestamp")
    minutes = table[[*SENSORS, "class"]].resample("1min").first()
    minutes[SENSORS] = minutes[SENSORS].astype("float64").where(minutes[SENSORS].abs() < LARGEST_VALUE)
    minutes["state"] = table["state"].resample("1min").last()
    minutes = minutes.astype("float32")
    name = path.stem
    return minutes.assign(file=f"{path.parent.name}/{name}",
                          well=name.split("_")[0] if name.startswith("WELL") else "SIM").reset_index()


def main() -> int:
    """Convert all real and simulated recordings."""
    parser = argparse.ArgumentParser(description="Rebuild the data files from the 3W dataset.")
    parser.add_argument("dataset", type=Path, help="folder 'dataset' of the 3W repository")
    dataset = parser.parse_args().dataset
    DATA_DIR.mkdir(exist_ok=True)
    try:
        for kind, pattern in (("real", "WELL"), ("simulated", "SIMULATED")):
            files = sorted(dataset.glob(f"[0-9]/{pattern}*.parquet"))
            if not files:
                raise RecordingFormatError(f"no {kind} recordings found in {dataset}")
            table = pd.concat(Parallel(n_jobs=-1)(delayed(read_recording)(file) for file in files),
                              ignore_index=True).astype({"file": "category", "well": "category"})
            table.to_parquet(DATA_DIR / f"{kind}_minutes.parquet", compression="zstd", compression_level=19)
            print(f"{kind}: {len(files)} recordings, {len(table):,} minutes")
    except WellMonitorError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
