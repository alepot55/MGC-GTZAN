"""`python -m mgc.figure`: results/genres-light.svg and genres-dark.svg, from the files in results/."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path("results")
INK = {"light": ("#1f2328", "#656d76", "#d8dee4", "#0969da"), "dark": ("#e6edf3", "#8d96a0", "#30363d", "#58a6ff")}
WAYS = {
    "pieces": "pieces of a song on both sides",
    "songs": "songs kept whole",
    "artists": "artists kept apart",
}
NAMES = {"muq": "MuQ", "mulan": "MuQ-MuLan", "mert": "MERT", "clap": "CLAP",
         "flamingo": "Audio Flamingo 3", "music-flamingo": "Music Flamingo"}  # fmt: skip
LEFT, RIGHT, LOW, HIGH = 300, 700, 0.5, 1.0


def rows() -> list[tuple[str, float, float, float] | str]:
    """(label, accuracy, low, high), or a heading. The first part scores pieces, the second whole songs."""
    leak = json.loads((RESULTS / "leak.json").read_text())
    everyone = json.loads((RESULTS / "everyone.json").read_text())["models"]
    found: list = ["Network of 2025, 3 second pieces"]
    found += [(WAYS[w], leak[w]["pieces"]["accuracy"], *leak[w]["pieces"]["interval"]) for w in WAYS if w in leak]
    found.append("Pretrained models, whole clips, artists kept apart")
    ranked = sorted(everyone.items(), key=lambda item: -item[1]["artists"]["accuracy"])
    return found + [
        (" + ".join(NAMES[n] for n in name.split(" + ")), m["artists"]["accuracy"], *m["artists"]["interval"])
        for name, m in ranked
    ]


def draw(theme: str) -> str:
    ink, soft, line, mark = INK[theme]

    def place(value: float) -> float:
        return LEFT + (value - LOW) / (HIGH - LOW) * (RIGHT - LEFT)

    body, y = [], 14
    for row in rows():
        if isinstance(row, str):
            y += 34 if body else 22
            body.append(f'<text x="0" y="{y}" font-weight="600" fill="{ink}">{row}</text>')
        else:
            label, value, low, high = row
            y += 26
            body += [
                f'<text x="0" y="{y}" fill="{soft}">{label}</text>',
                f'<path d="M{place(low):.1f} {y - 4}H{place(high):.1f}" stroke="{mark}" stroke-width="2"/>',
                f'<circle cx="{place(value):.1f}" cy="{y - 4}" r="5" fill="{mark}"/>',
                f'<text x="{RIGHT + 14}" y="{y}" fill="{ink}">{value * 100:.1f}%</text>',
            ]
        y += 4
    axis = []
    for tenth in range(5, 11):
        x = place(tenth / 10)
        axis.append(f'<path d="M{x} 18V{y + 8}" stroke="{line}"/>')
        axis.append(f'<text x="{x}" y="{y + 26}" text-anchor="middle" fill="{soft}">{tenth * 10}%</text>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 770 {y + 34}" font-size="14" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">' + "".join(axis + body) + "</svg>\n"
    )


if __name__ == "__main__":
    for theme in INK:
        (RESULTS / f"genres-{theme}.svg").write_text(draw(theme))
