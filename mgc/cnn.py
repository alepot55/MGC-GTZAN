"""The network of 2025, trained from zero under three ways of splitting the same pieces.

Every clip is cut in ten pieces of 3 seconds. Only who sits together changes:

- `pieces`: pieces are shuffled, so a song is in training and in test. The cross-validation of 2025.
- `songs`: a song is on one side, its artist may be on both.
- `artists`: an artist is on one side.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

RATE, PIECES, BINS, FRAMES = 22_050, 10, 128, 128
WAYS = ("pieces", "songs", "artists")


def spectrograms(audio: Path, ids: list[str]) -> np.ndarray:
    """(clips, 10, 128, 128): log-Mel in decibels, 80 dB below the peak of the piece at most."""
    import librosa

    size, result = 3 * RATE, np.zeros((len(ids), PIECES, BINS, FRAMES), "float16")
    for row, clip in enumerate(ids):
        sound, _ = librosa.load(audio / clip.split(".")[0] / f"{clip}.wav", sr=RATE, duration=30)
        sound = librosa.util.fix_length(sound, size=PIECES * size)
        for piece in range(PIECES):
            mel = librosa.feature.melspectrogram(y=sound[piece * size : (piece + 1) * size], sr=RATE, n_mels=BINS)
            result[row, piece] = librosa.power_to_db(mel, ref=np.max)[:, :FRAMES]
    return result


def folds(way: str, y: np.ndarray, song: np.ndarray, artist: np.ndarray, seed: int, count: int = 5):
    """Splits of the pieces. `y`, `song` and `artist` have one entry per piece."""
    if way == "pieces":
        return list(StratifiedKFold(count, shuffle=True, random_state=seed).split(y, y))
    groups = {"songs": song, "artists": artist}[way]
    return list(StratifiedGroupKFold(count, shuffle=True, random_state=seed).split(y, y, groups))


def fast_bfloat16() -> bool:
    """bfloat16 pays only where the processor has it in hardware."""
    info = Path("/proc/cpuinfo")
    return info.exists() and "amx_bf16" in info.read_text()


def network(genres: int):
    """`build_unet` of notebooks/gtzan/01c_kfold_unet.ipynb, layer by layer. 103,722 weights."""
    from torch import nn

    def block(fed, size):
        return [nn.Conv2d(fed, size, 3, padding=1, bias=False), nn.BatchNorm2d(size), nn.PReLU(size)]

    return nn.Sequential(
        *block(1, 32), *block(32, 32), nn.MaxPool2d(2),
        *block(32, 64), nn.MaxPool2d(2),
        *block(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(0.5), nn.Linear(128, genres),
    )  # fmt: skip


def train(x: np.ndarray, y: np.ndarray, new: np.ndarray, seed: int, epochs: int, batch: int = 32) -> np.ndarray:
    """Probabilities for `new` after a fixed number of epochs: no score decides when to stop."""
    import torch

    torch.manual_seed(seed)
    half = fast_bfloat16()
    mean, scale = x.mean(dtype="float64"), x.std(dtype="float64")

    def ready(a):
        return ((torch.from_numpy(a.astype("float32")) - mean) / scale)[:, None].contiguous(
            memory_format=torch.channels_last
        )

    x, target, net = ready(x), torch.from_numpy(y), network(int(y.max()) + 1).to(memory_format=torch.channels_last)
    optimiser = torch.optim.Adam(net.parameters(), 1e-3)
    steps = epochs * (len(x) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=steps)
    for _ in range(epochs):
        net.train()
        order = torch.randperm(len(x))
        for i in range(len(x) // batch):
            pick = order[i * batch : (i + 1) * batch]
            with torch.autocast("cpu", torch.bfloat16, enabled=half):
                loss = torch.nn.functional.cross_entropy(net(x[pick]).float(), target[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    net.eval()
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=half):
        return torch.cat([net(part).float().softmax(1) for part in ready(new).split(256)]).numpy()


def compare(x, y, artist, way: str, seed: int, epochs: int, keep: Path | None = None, log=print) -> np.ndarray:
    """Out-of-fold probabilities (clips, 10, genres) for one way of splitting.

    With `keep`, each fold is saved there as it ends, and a second run starts from the ones it finds.
    """
    clips = len(x)
    pieces = x.reshape(-1, BINS, FRAMES)
    label, song = np.repeat(y, PIECES), np.repeat(np.arange(clips), PIECES)
    result = np.zeros((len(pieces), y.max() + 1), "float32")
    for number, (fit, held) in enumerate(folds(way, label, song, np.repeat(artist, PIECES), seed), 1):
        start, saved = time.time(), keep and keep / f"fold-{way}-{seed}-{number}.npy"
        if saved and saved.exists():
            result[held] = np.load(saved)
            continue
        result[held] = train(pieces[fit], label[fit], pieces[held], seed, epochs)
        if saved:
            np.save(saved, result[held])
        right = (result[held].argmax(1) == label[held]).mean()
        log(f"{way}, seed {seed}, fold {number}: {right:.4f} of the pieces, {time.time() - start:.0f} s", flush=True)
    return result.reshape(clips, PIECES, -1)
