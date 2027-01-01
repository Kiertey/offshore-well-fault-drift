"""Describe one-hour windows of a recording without ever looking ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd

from well_monitor.config import LEARNING_WINDOWS, SENSORS, STEP_MIN, WINDOW_MIN

SMALLEST_SIZE = 1e-3  # avoids a division by zero for sensors that rest at zero


def describe_recording(recording: pd.DataFrame) -> pd.DataFrame | None:
    """Return one row of features per window, or None if the recording has no labelled window.

    Features named ``raw_`` are plain values. Features named ``rel_`` compare the last hour with
    everything that the same recording showed before that hour.
    """
    label = recording["class"].to_numpy()
    last = np.arange(WINDOW_MIN, len(recording) + 1, STEP_MIN) - 1
    last = last[~np.isnan(label[last])]
    if not len(last):
        return None
    values = recording[SENSORS].astype(float).reset_index(drop=True)
    half = WINDOW_MIN // 2

    def at_end(table: pd.DataFrame) -> np.ndarray:
        return table.iloc[last].to_numpy()

    hour = values.rolling(WINDOW_MIN, min_periods=half)
    level, spread = at_end(hour.mean()), at_end(hour.std())
    half_hour = values.rolling(half, min_periods=half // 2).mean()
    trend = at_end(half_hour - half_hour.shift(half))
    usual = at_end(values.expanding(half).median().shift(WINDOW_MIN))
    usual = np.where(np.isnan(usual), level, usual)
    noise = at_end(values.expanding(WINDOW_MIN).std().shift(WINDOW_MIN))
    size = np.maximum(at_end(values.abs().expanding(half).median()), SMALLEST_SIZE)
    unusual = np.where(np.isnan(noise), 0, (level - usual) / np.maximum(noise, SMALLEST_SIZE * size))

    parts = {"raw_level": level, "raw_spread": spread, "raw_trend": trend,
             "rel_level": (level - usual) / size, "rel_spread": spread / size,
             "rel_trend": trend / size, "rel_unusual": unusual}
    table = pd.DataFrame({f"{sensor}|{name}": part[:, i]
                          for name, part in parts.items() for i, sensor in enumerate(SENSORS)})
    relative = [column for column in table if "|rel_" in column]
    table[relative] = table[relative].clip(-10, 10)
    state = recording["state"].to_numpy()[last] if "state" in recording else np.nan
    # The dataset adds 100 to the event number while a fault is still developing.
    return table.assign(event=label[last].astype(int) % 100, end=recording["timestamp"].iloc[last].to_numpy(),
                        state=state, well=str(recording["well"].iloc[0]), file=str(recording["file"].iloc[0]))


def find_learning_period(windows: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Mark the first normal windows of each well, and the later windows that may be scored.

    At most half of the normal windows of a well are used for learning, so that some remain for the test.
    """
    ordered = windows.sort_values(["well", "end"])
    normal = ~ordered["fault"]
    number = normal.groupby(ordered["well"]).cumsum()
    total = normal.groupby(ordered["well"]).transform("sum")
    allowed = np.minimum(LEARNING_WINDOWS, np.maximum(1, total // 2))
    learn = (normal & (number <= allowed)).reindex(windows.index)
    finished = windows["end"].where(learn).groupby(windows["well"]).transform("max")
    return learn, windows["end"] > finished


def compare_with_own_normal(windows: pd.DataFrame, group: pd.Series, reference: pd.Series) -> pd.DataFrame:
    """Add features that compare each window with the reference windows of its own group.

    Features named ``own_`` give the difference relative to the size of the normal value,
    features named ``own_unusual_`` relative to its normal variation.
    """
    columns = [f"{sensor}|raw_{kind}" for kind in ("level", "spread") for sensor in SENSORS]
    windows = windows[[column for column in windows if "|own_" not in column]]
    normal = windows[columns].where(reference).groupby(group)
    centre = normal.transform("median")
    noise = normal.transform("std").fillna(0).to_numpy()
    size = np.maximum(centre.iloc[:, :len(SENSORS)].abs().to_numpy(), SMALLEST_SIZE)
    size = np.tile(size, 2)
    difference = (windows[columns] - centre).to_numpy()
    values = np.hstack([np.clip(difference / size, -10, 10),
                        np.clip(difference / np.maximum(noise, 2 * SMALLEST_SIZE * size), -50, 50)])
    names = [column.replace("raw", prefix) for prefix in ("own", "own_unusual") for column in columns]
    return pd.concat([windows, pd.DataFrame(values, columns=names, index=windows.index)], axis=1)
