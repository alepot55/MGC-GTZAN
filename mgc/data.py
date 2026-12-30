"""The clips of GTZAN, who plays in each, and which side of the split it is on.

The audio is not in this repository. The artist of every clip comes from Sturm's index (2012) and the
split from Kereliuk, Sturm and Larsen (2015): 443 clips to train on, 197 to choose with, 290 to test,
with repeated, distorted and mislabelled clips left out and no artist on two sides.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

GENRES = ("blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock")
# The one file of the usual download that no decoder opens.
CORRUPT = frozenset({"jazz.00054"})

SPLIT_URL = "https://raw.githubusercontent.com/jongpillee/music_dataset_split/master/GTZAN_split/{}_filtered.txt"
SOURCES = {
    "GTZANindex.txt": (
        "https://vbn.aau.dk/ws/portalfiles/portal/300255352/GTZANindex.txt",
        "7bc7140f082cccd72046ec7c6e9b9c211a7491f6e7ede38fddafc63058559833",
    ),
    "train_filtered.txt": (
        SPLIT_URL.format("train"),
        "2b04966cef1486f1a7767b74271533fa23e220388db804a1937835e1fc4fa3fa",
    ),
    "valid_filtered.txt": (
        SPLIT_URL.format("valid"),
        "f8fbee7c52397a0e0f3a91dc54fedecb2e27f5bdc9a9daeab8cb10d077e26956",
    ),
    "test_filtered.txt": (SPLIT_URL.format("test"), "09cafa6a89ce0a27f30ed250d56ecb4d03c22fffb5a693f96c7ae655ee02ac72"),
}


@dataclass(frozen=True)
class Clip:
    id: str  # "blues.00012"
    genre: str
    artist: str  # "" when nobody has named the artist
    split: str  # "train", "valid", "test", or "" for the 70 clips the split leaves out

    @property
    def group(self) -> str:
        """What must stay on one side: the artist, or all the unnamed clips of a genre together."""
        return self.artist.lower() or f"unknown {self.genre}"


def fetch(folder: Path) -> None:
    """Download the index and the split, and stop if a file is not the one used here."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        path = folder / name
        if not path.exists():
            # The archive in Aalborg refuses Python's default name.
            request = urllib.request.Request(url, headers={"User-Agent": "genre-benchmark/1.0"})
            with urllib.request.urlopen(request, timeout=60) as answer:
                path.write_bytes(answer.read())
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != digest:
            raise ValueError(f"{path} is not the file these results were made with ({found})")


def parse_index(text: str) -> dict[str, str]:
    artists = {}
    for line in text.splitlines():
        if not line.startswith("#") and ":::" in line:
            name, artist, *_ = (part.strip() for part in line.split(":::"))
            artists[name.removesuffix(".wav")] = artist
    return artists


def clips(folder: Path) -> list[Clip]:
    artists = parse_index((folder / "GTZANindex.txt").read_text(encoding="latin-1"))
    split = {}
    for side in ("train", "valid", "test"):
        for line in (folder / f"{side}_filtered.txt").read_text().split():
            split[Path(line).stem] = side
    return [
        Clip(name, name.split(".")[0], artist, split.get(name, ""))
        for name, artist in sorted(artists.items())
        if name not in CORRUPT
    ]


def shared_artists(table: list[Clip]) -> set[str]:
    """Named artists who are on more than one side of the split. It must be empty."""
    sides: dict[str, set[str]] = {}
    for clip in table:
        if clip.artist and clip.split:
            sides.setdefault(clip.artist.lower(), set()).add(clip.split)
    return {artist for artist, where in sides.items() if len(where) > 1}
