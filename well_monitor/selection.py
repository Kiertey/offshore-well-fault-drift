"""Choose the method for each group of test wells by using only the other wells."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from well_monitor.detectors import BASIC_LIMIT, OwnNormal, RecentPast, alarm_limits
from well_monitor.evaluation import NewWells, rates, score

BASICS = {"recent past": (RecentPast, False), "recent past + simulated": (RecentPast, True),
          "own normal": (OwnNormal, False), "own normal + simulated": (OwnNormal, True)}
METHODS = [(name,) for name in BASICS] + [("recent past", "own normal"), ("recent past + simulated", "own normal"),
                                          ("recent past + simulated", "own normal + simulated")]


def _judge(name: str, real: pd.DataFrame, simulated: pd.DataFrame, train, test) -> pd.Series:
    """Return the probabilities of one basic method for the test windows."""
    kind, use_simulated = BASICS[name]
    windows = real.iloc[test]
    detector = kind(use_simulated).train(real.iloc[train], simulated)
    return pd.Series(detector.probability(windows), index=windows.index)


def _alarm(parts: dict[str, pd.Series], method: tuple[str, ...], own_limit: bool, windows: pd.DataFrame) -> pd.Series:
    """Return the alarms of a method that averages one or more basic methods."""
    probability = sum(parts[name] for name in method) / len(method)
    limit = alarm_limits(probability, windows["well"], windows["learn"]) if own_limit else BASIC_LIMIT
    return probability > limit


def fair_choice(real: pd.DataFrame, simulated: pd.DataFrame, jobs: int = -1) -> tuple[pd.DataFrame, float]:
    """Return the method chosen for every test group, and the score of these choices on the test wells."""
    outer, tasks = NewWells(1).splits(real), []
    for group, (train, test) in enumerate(outer):
        inner = NewWells(100 + group, folds=5).splits(real.iloc[train])
        for name in BASICS:
            tasks.append((group, "test", name, train, test))
            tasks += [(group, "choice", name, train[a], train[b]) for a, b in inner]
    found = Parallel(n_jobs=jobs)(delayed(_judge)(name, real, simulated, a, b) for _, _, name, a, b in tasks)
    parts: dict = {}
    for (group, purpose, name, _, _), values in zip(tasks, found):
        parts.setdefault((group, purpose), {}).setdefault(name, []).append(values)

    alarm, rows = pd.Series(False, index=real.index), []
    for group, (train, test) in enumerate(outer):
        choice = {name: pd.concat(values) for name, values in parts[group, "choice"].items()}
        final = {name: pd.concat(values) for name, values in parts[group, "test"].items()}
        known = real.iloc[train]
        tried = {(method, own): score(rates(_alarm(choice, method, own, known).reindex(known.index), known))
                 for method in METHODS for own in (False, True)}
        method, own = max(tried, key=tried.get)
        alarm.iloc[test] = _alarm(final, method, own, real.iloc[test]).to_numpy()
        rows.append({"test_group": group + 1, "method": " and ".join(method), "own_limit": own,
                     "score_on_training_wells": tried[method, own]})
    return pd.DataFrame(rows), score(rates(alarm, real))
