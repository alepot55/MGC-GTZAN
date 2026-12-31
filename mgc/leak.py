"""`python -m mgc.leak AUDIO DATA OUT WAY SEED...`: the network of 2025 under one way of splitting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import cnn, data

EPOCHS = 15


def main() -> None:
    audio, folder, out, way, *seeds = sys.argv[1:]
    data.fetch(Path(folder))
    table = [clip for clip in data.clips(Path(folder)) if clip.split]
    ids = [clip.id for clip in table]
    y = np.array([data.GENRES.index(clip.genre) for clip in table])
    artist = np.array([clip.group for clip in table])
    x = cnn.spectrograms(Path(audio), ids)
    print(len(ids), "clips read", flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    for seed in map(int, seeds):
        p = cnn.compare(x, y, artist, way, seed, EPOCHS, Path(out))
        pieces = (p.argmax(-1) == y[:, None]).mean()
        songs = (p.mean(1).argmax(-1) == y).mean()
        print(f"RESULT {way} seed {seed}: pieces {pieces:.4f}, songs {songs:.4f}", flush=True)
        np.savez_compressed(Path(out) / f"cnn-{way}-{seed}.npz", ids=np.array(ids), p=p.astype("float16"))


if __name__ == "__main__":
    main()
