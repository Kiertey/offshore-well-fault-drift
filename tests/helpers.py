"""Small artificial recordings with known answers."""

import numpy as np
import pandas as pd

from well_monitor.config import SENSORS


def make_recording(well: str = "WELL-00001", start: str = "2020-01-01", hours: int = 12, fault_from: int | None = None,
                   event: int = 4, level: float = 100.0, seed: int = 0) -> pd.DataFrame:
    """Return a recording with one value per minute. The fault doubles all values."""
    rng, count = np.random.default_rng(seed), hours * 60
    values = level + rng.normal(0, level / 100, (count, len(SENSORS)))
    label = np.zeros(count)
    if fault_from is not None:
        values[fault_from * 60:] *= 2
        label[fault_from * 60:] = event
    table = pd.DataFrame(values, columns=SENSORS)
    return table.assign(timestamp=pd.date_range(start, periods=count, freq="min"), state=0.0, well=well,
                        file=f"{event}/{well}_{start}", **{"class": label})


def make_wells(count: int = 6, prefix: str = "WELL-0000") -> pd.DataFrame:
    """Return one recording with a fault for each of several wells on different pressure levels."""
    return pd.concat([make_recording(f"{prefix}{number}", fault_from=8, level=50.0 * (number + 1), seed=number)
                      for number in range(count)], ignore_index=True)
