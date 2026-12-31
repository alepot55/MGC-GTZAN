"""A logistic regression on frozen embeddings, chosen without looking at the test songs.

The protocol, written before the first look at the test side:

1. A candidate is a set of encoders, one layer of each, and a strength of the regularisation.
2. Candidates are compared by artist-grouped cross-validation on the training and validation songs.
3. The winner is fitted once on the training songs alone, and once on training and validation songs,
   and each fit is scored once on the 290 test songs. The first is the one papers report.

It was run twice. `results/first-round` has four encoders. The two of NVIDIA were added after that test
had been read, because a paper gave them a higher score; the same three steps were then run again.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STRENGTHS = (1e-4, 1e-3, 1e-2, 1e-1)
FOLDS, REPEATS = 5, 3


def model(strength: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=2000))


def fit_predict(x: np.ndarray, y: np.ndarray, new: np.ndarray, strength: float) -> np.ndarray:
    """Probabilities for `new`. Both are (songs, windows, features): fit on windows, average over a song."""
    songs, parts, size = x.shape
    fitted = model(strength).fit(x.reshape(-1, size), np.repeat(y, parts))
    return fitted.predict_proba(new.reshape(-1, size)).reshape(len(new), new.shape[1], -1).mean(1)


def out_of_fold(x, y, groups, strength, folds=FOLDS, seeds=range(REPEATS)) -> np.ndarray:
    """(repeats, songs, genres): each song is scored by a model that never met its artist."""
    result = np.zeros((len(seeds), len(y), y.max() + 1))
    for row, seed in enumerate(seeds):
        cut = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for fit, held in cut.split(x, y, groups):
            result[row, held] = fit_predict(x[fit], y[fit], x[held], strength)
    return result


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float((p.argmax(-1) == y).mean())


def choose(data: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, log=print) -> dict:
    """Best layer and strength of each encoder, then the best set of encoders with those."""
    singles, scores = {}, {}
    for name, x in data.items():
        grid = [(layer, strength) for layer in range(x.shape[2]) for strength in STRENGTHS]
        found = Parallel(n_jobs=-1)(
            delayed(out_of_fold)(x[:, :, layer], y, groups, strength, seeds=range(1)) for layer, strength in grid
        )
        table = {candidate: accuracy(p, y) for candidate, p in zip(grid, found, strict=True)}
        layer, strength = max(table, key=table.get)
        p = out_of_fold(x[:, :, layer], y, groups, strength)
        singles[name] = {"layer": layer, "strength": strength, "p": p}
        scores[(name,)] = accuracy(p, y)
        log(f"{name}: layer {layer}, C {strength}, {scores[(name,)]:.4f} in cross-validation")
    for size in range(2, len(data) + 1):
        for names in combinations(data, size):
            scores[names] = accuracy(np.mean([singles[n]["p"] for n in names], 0), y)
            log(f"{' + '.join(names)}: {scores[names]:.4f}")
    best = max(scores, key=lambda names: (scores[names], -len(names)))
    return {
        "best": best,
        "scores": {" + ".join(names): score for names, score in scores.items()},
        "singles": {n: {"layer": s["layer"], "strength": s["strength"]} for n, s in singles.items()},
    }


def predict(data, y, fit, new, names, singles) -> np.ndarray:
    """The mean of the probabilities of each encoder of the set."""
    parts = []
    for name in names:
        x = data[name][:, :, singles[name]["layer"]]
        parts.append(fit_predict(x[fit], y[fit], x[new], singles[name]["strength"]))
    return np.mean(parts, 0)
