"""How a detector ages after it has learned a well, and what learning again changes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from well_monitor.config import RELEARN_DAYS, RELEARN_WINDOWS
from well_monitor.features import compare_with_own_normal

AGE_LIMITS = [-1, 1, 7, 30, 90, 365, 1e5]
AGE_NAMES = ["1 day", "1 week", "1 month", "3 months", "1 year", "longer"]


def false_alarms_by_age(windows: pd.DataFrame, alarm: pd.Series) -> pd.DataFrame:
    """Return the share of false alarms by time since learning, for normal windows with an open well."""
    chosen = windows["scored"] & ~windows["fault"] & (windows["state"] == 0)
    age = pd.cut(windows["days"][chosen], AGE_LIMITS, labels=AGE_NAMES)
    table = pd.DataFrame({"alarm": alarm[chosen].astype(float), "well": windows["well"][chosen]})
    result = table.groupby(age, observed=True).agg(
        false_alarms=("alarm", "mean"), windows=("alarm", "size"), wells=("well", "nunique"))
    return result.rename_axis("age").reset_index()


def learn_again(windows: pd.DataFrame, days: int = RELEARN_DAYS, size: int = RELEARN_WINDOWS) -> pd.DataFrame:
    """Return the windows with the normal operation of every well learned again after some days.

    The windows used for learning are known to be normal. In practice, an operator must confirm this.
    """
    learn = pd.Series(False, index=windows.index)
    block = pd.Series(-1, index=windows.index)
    period, number = np.timedelta64(days, "D"), 0
    for _, well in windows.sort_values(["well", "end"]).groupby("well"):
        normal = well[~well["fault"]]
        used = normal[normal["learn"]]
        while len(used):
            finished = used["end"].iloc[-1]
            learn[used.index] = True
            block[well.index[well["end"] > finished]] = number
            block[used.index] = number
            number += 1
            later = normal[normal["end"] > finished + period]
            near = later[later["end"] <= later["end"].min() + period]
            used = near.iloc[:min(size, max(1, len(near) // 2))]
    return compare_with_own_normal(windows.assign(learn=learn, block=block), block, learn)
