"""What frozen, pretrained encoders make of each clip.

Each clip is read as three windows of 10 seconds. A window gives one vector per layer, the mean over
its time steps. Nothing here is trained on GTZAN.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

WINDOWS, SECONDS = 3, 10
# name: (weights, sampling rate, licence of the weights)
ENCODERS = {
    "muq": ("OpenMuQ/MuQ-large-msd-iter", 24_000, "CC BY-NC 4.0"),
    "mulan": ("OpenMuQ/MuQ-MuLan-large", 24_000, "CC BY-NC 4.0"),
    "mert": ("m-a-p/MERT-v1-330M", 24_000, "CC BY-NC 4.0"),
    # Not laion/larger_clap_music: the statistics of its first normalisation were never saved, and it hears nothing.
    "clap": ("laion/larger_clap_music_and_speech", 48_000, "Apache 2.0"),
    # Only the audio encoder of these two, 2.4 GB of the 16.
    "flamingo": ("nvidia/audio-flamingo-3-hf", 16_000, "NVIDIA OneWay Noncommercial"),
    "music-flamingo": ("nvidia/music-flamingo-hf", 16_000, "NVIDIA OneWay Noncommercial"),
}


def windows(path: Path, rate: int):
    import soundfile
    import torch
    import torchaudio

    sound, found = soundfile.read(path, dtype="float32", always_2d=True)
    sound = torchaudio.functional.resample(torch.from_numpy(sound.mean(1)), found, rate)
    size = SECONDS * rate
    sound = torch.nn.functional.pad(sound, (0, max(0, WINDOWS * size - len(sound))))
    return sound[: WINDOWS * size].reshape(WINDOWS, size)


def part_of(weights: str, prefix: str) -> dict:
    """The tensors of a published model whose name starts with `prefix`, without downloading the rest."""
    import torch
    from huggingface_hub import HfFileSystem

    kinds, disk = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}, HfFileSystem()
    index, found = json.loads(disk.read_text(f"{weights}/model.safetensors.index.json"))["weight_map"], {}
    for name in sorted({file for key, file in index.items() if key.startswith(prefix)}):
        with disk.open(f"{weights}/{name}", block_size=2**26) as file:
            size = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(size))
            wanted = {k: v for k, v in header.items() if k.startswith(prefix)}
            for key, entry in sorted(wanted.items(), key=lambda item: item[1]["data_offsets"]):
                begin, end = entry["data_offsets"]
                file.seek(8 + size + begin)
                raw = torch.frombuffer(bytearray(file.read(end - begin)), dtype=kinds[entry["dtype"]])
                found[key.removeprefix(prefix)] = raw.reshape(entry["shape"])
    return found


def load(name: str) -> Callable:
    """A function from a batch of windows to an array (windows, layers, features)."""
    import torch

    weights, rate, _ = ENCODERS[name]
    if name == "muq":
        from muq import MuQ

        model = MuQ.from_pretrained(weights).eval()
        return lambda x: torch.stack([h.mean(1) for h in model(x, output_hidden_states=True).hidden_states], 1)
    if name == "mulan":
        from muq import MuQMuLan

        model = MuQMuLan.from_pretrained(weights).eval()
        return lambda x: model(wavs=x)[:, None]
    if name == "mert":
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        model = AutoModel.from_pretrained(weights, trust_remote_code=True).eval()
        prepare = Wav2Vec2FeatureExtractor.from_pretrained(weights)

        def read(x):
            ready = prepare(list(x.numpy()), sampling_rate=rate, return_tensors="pt")
            return torch.stack([h.mean(1) for h in model(**ready, output_hidden_states=True).hidden_states], 1)

        return read
    if name.endswith("flamingo"):
        from transformers import WhisperConfig, WhisperFeatureExtractor
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        config = WhisperConfig(
            d_model=1280, encoder_layers=32, encoder_attention_heads=20, encoder_ffn_dim=5120, num_mel_bins=128
        )
        model = WhisperEncoder(config)
        model.load_state_dict(part_of(weights, "audio_tower."))
        model = model.eval().to(torch.bfloat16)
        prepare = WhisperFeatureExtractor(feature_size=128)

        def listen(x):
            """The encoder takes 30 seconds at once: each window is a third of what it gives."""
            ready = prepare(x.reshape(-1).numpy(), sampling_rate=rate, return_tensors="pt").input_features
            states = model(ready.to(torch.bfloat16), output_hidden_states=True).hidden_states
            return torch.stack([h[0].float().reshape(WINDOWS, -1, h.shape[-1]).mean(1) for h in states], 1)

        return listen
    from transformers import ClapModel, ClapProcessor

    model, prepare = ClapModel.from_pretrained(weights).eval(), ClapProcessor.from_pretrained(weights)
    if not model.audio_model.audio_encoder.batch_norm.num_batches_tracked:
        raise ValueError(f"{weights} comes without the statistics of its first normalisation")
    return lambda x: model.get_audio_features(
        **prepare(audio=list(x.numpy()), sampling_rate=rate, return_tensors="pt")
    )[:, None]


def embed(name: str, audio: Path, ids: list[str], out: Path) -> None:
    import torch

    torch.set_grad_enabled(False)
    read, rate, start, rows = load(name), ENCODERS[name][1], time.time(), []
    for done, clip in enumerate(ids, 1):
        rows.append(read(windows(audio / clip.split(".")[0] / f"{clip}.wav", rate)).float().numpy())
        if done % 50 == 0:
            print(f"{name}: {done} of {len(ids)} clips, {time.time() - start:.0f} s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.array(ids), x=np.stack(rows).astype("float32"))


def read_embeddings(path: Path, ids: list[str]) -> np.ndarray:
    """(clips, windows, layers, features), in the order of `ids`."""
    with np.load(path) as saved:
        place = {str(name): row for row, name in enumerate(saved["ids"])}
        return saved["x"][[place[name] for name in ids]]
