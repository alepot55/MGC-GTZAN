"""The benchmark, in the order it was run.

python -m mgc.bench embed AUDIO muq        # once per encoder: muq, mulan, mert, clap
python -m mgc.bench choose                 # training and validation songs only
python -m mgc.bench test                   # the 290 test songs, once
python -m mgc.bench everyone               # all 929 songs, each scored by a model that never met its artist
python -m mgc.bench leak OUT               # the network of 2025, from what `python -m mgc.leak` left in OUT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from . import cnn, data, encoders, probe, stats

DATA, SAVED, RESULTS = Path("data"), Path("embeddings"), Path("results")


def table() -> tuple[list[data.Clip], np.ndarray, np.ndarray]:
    data.fetch(DATA)
    clips = [clip for clip in data.clips(DATA) if clip.split]
    return clips, np.array([data.GENRES.index(c.genre) for c in clips]), np.array([c.group for c in clips])


def embeddings(clips: list[data.Clip]) -> dict[str, np.ndarray]:
    ids = [clip.id for clip in clips]
    return {
        name: encoders.read_embeddings(SAVED / f"{name}.npz", ids)
        for name in encoders.ENCODERS
        if (SAVED / f"{name}.npz").exists()
    }


def write(name: str, content: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(content, indent=1) + "\n")


def choose() -> None:
    clips, y, artist = table()
    seen = np.array([clip.split != "test" for clip in clips])
    x = {name: values[seen] for name, values in embeddings(clips).items()}
    choice = probe.choose(x, y[seen], artist[seen])
    choice["best"] = list(choice["best"])
    write("choice.json", choice)
    print("chosen:", " + ".join(choice["best"]))


def score(p: np.ndarray, y: np.ndarray, artist: np.ndarray) -> dict:
    right = p.argmax(1) == y
    low, high = stats.bootstrap(right, artist)
    return {"right": int(right.sum()), "songs": len(y), "accuracy": round(float(right.mean()), 4),
            "interval": [round(low, 4), round(high, 4)]}  # fmt: skip


def test() -> None:
    if (RESULTS / "test.json").exists():
        sys.exit("results/test.json is there: the test songs have been used. Delete it to run again.")
    choice = json.loads((RESULTS / "choice.json").read_text())
    clips, y, artist = table()
    x, side = embeddings(clips), np.array([clip.split for clip in clips])
    held = side == "test"
    best, singles = tuple(choice["best"]), choice["singles"]
    result, predictions = {}, {}
    for names in dict.fromkeys([best, *((name,) for name in singles)]):
        row = {}
        for label, fit in (("train", side == "train"), ("train + valid", ~held)):
            p = probe.predict(x, y, fit, held, names, singles)
            row[label] = score(p, y[held], artist[held])
            predictions[names, label] = p.argmax(1)
        result[" + ".join(names)] = row
        print(" + ".join(names), {k: v["accuracy"] for k, v in row.items()})
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (y[held], predictions[best, "train"]), 1)
    write("test.json", {"chosen": " + ".join(best), "models": result, "genres": data.GENRES,
                        "confusion of the chosen, fitted on train": confusion.tolist()})  # fmt: skip


def everyone() -> None:
    """Tighter numbers than 290 songs allow. Layers and strengths stay the chosen ones."""
    choice = json.loads((RESULTS / "choice.json").read_text())
    clips, y, artist = table()
    x, singles = embeddings(clips), choice["singles"]
    song = np.arange(len(y))
    result = {}
    for way, group in (("songs", song), ("artists", artist)):
        scored = Parallel(n_jobs=-1)(
            delayed(probe.out_of_fold)(x[n][:, :, s["layer"]], y, group, s["strength"]) for n, s in singles.items()
        )
        single = dict(zip(singles, scored, strict=True))
        for names in dict.fromkeys([tuple(choice["best"]), *((n,) for n in singles)]):
            p = np.mean([single[n] for n in names], 0)
            each = [float((q.argmax(1) == y).mean()) for q in p]
            right = (p.argmax(-1) == y).mean(0)
            low, high = stats.bootstrap(right, artist)
            row = {"accuracy": round(float(np.mean(each)), 4), "repeats": [round(e, 4) for e in each],
                   "interval": [round(low, 4), round(high, 4)]}  # fmt: skip
            result.setdefault(" + ".join(names), {})[way] = row
            print(way, " + ".join(names), row)
    write("everyone.json", {"songs": len(y), "artists": len(set(artist)), "models": result})


def leak(out: str) -> None:
    """The same network and the same pieces under three ways of splitting."""
    clips, y, artist = table()
    ids, result = [clip.id for clip in clips], {}
    for way in cnn.WAYS:
        found = [np.load(path) for path in sorted(Path(out).glob(f"cnn-{way}-*.npz"))]
        if not found:
            continue
        for saved in found:
            assert saved["ids"].tolist() == ids, "made with another list of clips"
        p = np.stack([saved["p"] for saved in found]).astype("float32")
        pieces, songs = p.argmax(-1) == y[:, None], p.mean(2).argmax(-1) == y
        row = {"seeds": len(p)}
        for name, right in (("pieces", pieces.mean(2)), ("songs", songs)):
            low, high = stats.bootstrap(right.mean(0), artist)
            row[name] = {"accuracy": round(float(right.mean()), 4), "interval": [round(low, 4), round(high, 4)],
                         "each seed": [round(float(r.mean()), 4) for r in right]}  # fmt: skip
        result[way] = row
        print(way, row)
    write("leak.json", result)


def main() -> None:
    command, *rest = sys.argv[1:] or [""]
    if command == "embed":
        audio, *names = rest
        for name in names or encoders.ENCODERS:
            encoders.embed(name, Path(audio), [clip.id for clip in table()[0]], SAVED / f"{name}.npz")
    elif command == "leak":
        leak(*rest)
    elif command in ("choose", "test", "everyone"):
        {"choose": choose, "test": test, "everyone": everyone}[command]()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
