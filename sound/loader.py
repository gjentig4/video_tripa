"""
Load WAV loop kits from the repo's `samples/` directory.

Layout — one directory per kit, one file per layer:

    samples/
    ├── baloe/
    │   ├── kick.wav   hat.wav    clap.wav   perc.wav     <- left hand
    │   └── bass.wav   synth.wav  vocal.wav               <- right hand
    └── <your_kit>/
        └── ...

Any subdirectory of `samples/` holding at least one recognized layer filename
becomes a selectable kit, so dropping in another pack needs no code changes —
only those seven names. Missing layers are simply unavailable and the finger
mapped to them does nothing (`vladi` ships without a synth loop, for example).

Raw commercial packs group by instrument and bury the kit name in the filename;
`tools/import_pack.py` converts that shape into the layout above.
"""

import os
import wave

import numpy as np

SAMPLE_RATE = 44100

SAMPLES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "samples",
)

# Layer order per hand — index, middle, ring, pinky
LEFT_LAYERS = ["kick", "hat", "clap", "perc"]
RIGHT_LAYERS = ["bass", "synth", "vocal"]
ALL_LAYERS = LEFT_LAYERS + RIGHT_LAYERS


def _load_wav_mono(path):
    """Load a 16/24/32-bit WAV and return (mono float32 array, sample rate)."""
    with wave.open(path, "r") as w:
        raw = w.readframes(w.getnframes())
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        rate = w.getframerate()

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        # 24-bit: pack each 3-byte sample into the high bytes of an int32,
        # which scales by 256 and is undone by the /2**31 below.
        n = len(raw) // 3
        buf = np.zeros((n, 4), dtype=np.uint8)
        buf[:, 1:] = np.frombuffer(raw[: n * 3], dtype=np.uint8).reshape(n, 3)
        data = buf.view(np.int32).ravel().astype(np.float32) / 2147483648.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    if channels == 2:
        n = len(data) - len(data) % 2
        data = (data[:n:2] + data[1:n:2]) * 0.5

    return data, rate


def discover_kits():
    """Find every kit under samples/.

    Returns a dict: {kit_name: {layer_name: filepath, ...}, ...}
    """
    if not os.path.isdir(SAMPLES_DIR):
        return {}

    kits = {}
    for entry in sorted(os.listdir(SAMPLES_DIR)):
        kit_dir = os.path.join(SAMPLES_DIR, entry)
        if not os.path.isdir(kit_dir):
            continue
        layers = {
            layer: os.path.join(kit_dir, f"{layer}.wav")
            for layer in ALL_LAYERS
            if os.path.isfile(os.path.join(kit_dir, f"{layer}.wav"))
        }
        if layers:
            kits[entry] = layers
    return kits


def load_kit(kit_layers):
    """Load all WAV files for a kit into memory.

    Args:
        kit_layers: {layer_name: filepath, ...}

    Returns:
        {layer_name: np.ndarray(float32), ...}
    """
    loaded = {}
    lengths = {}
    for layer, path in kit_layers.items():
        data, rate = _load_wav_mono(path)
        if rate != SAMPLE_RATE:
            # The output stream is fixed at SAMPLE_RATE, so a mismatched file
            # plays back at the wrong speed and pitch.
            print(f"  WARNING: {layer}.wav is {rate} Hz, expected {SAMPLE_RATE} Hz "
                  f"— it will play back off-speed")
        loaded[layer] = data
        lengths[layer] = len(data)

    # Layers are mixed against a single shared play position, so unequal
    # lengths drift out of phase instead of staying locked.
    if len(set(lengths.values())) > 1:
        odd = sorted(lengths.items(), key=lambda kv: kv[1])
        detail = ", ".join(f"{l}={n / SAMPLE_RATE:.3f}s" for l, n in odd)
        print(f"  NOTE: layer lengths differ ({detail}) — they will drift apart")

    return loaded
