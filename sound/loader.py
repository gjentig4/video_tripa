"""
Load WAV sample loops from the G-HOUSE2025 pack.

Discovers matching loop sets (kick, hat, clap, perc, bass, synth, vocal)
and loads them as numpy arrays ready for playback.
"""

import os
import re
import wave

import numpy as np

SAMPLE_RATE = 44100

PACK_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "wetransfer_untitled-transfer_2026-03-11_1347",
    "G-HOUSE2025",
    "Loops",
)

# Layer folders and their name patterns
LAYER_DIRS = {
    "kick":  "Drum_Loops/Kick_Loops",
    "hat":   "Drum_Loops/Hat_Loops",
    "clap":  "Drum_Loops/Clap_Loops",
    "perc":  "Perc_Loops",
    "bass":  "Bass_Loops",
    "synth": "Synth_Loops",
    "vocal": "Vocal_Chop_Loops",
}

# Layer order for left hand (drums) and right hand (melody)
LEFT_LAYERS = ["kick", "hat", "clap", "perc"]
RIGHT_LAYERS = ["bass", "synth", "vocal"]


def _load_wav_mono(path):
    """Load a WAV file (16-bit or 24-bit) and return a mono float32 array."""
    with wave.open(path, "r") as w:
        raw = w.readframes(w.getnframes())
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()

    if sampwidth == 2:
        # 16-bit
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        # 24-bit — pad each 3-byte sample to 4 bytes, then read as int32
        n_samples = len(raw) // 3
        padded = bytearray(n_samples * 4)
        for i in range(n_samples):
            offset = i * 3
            padded[i * 4 + 1] = raw[offset]
            padded[i * 4 + 2] = raw[offset + 1]
            padded[i * 4 + 3] = raw[offset + 2]
        data = np.frombuffer(bytes(padded), dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 4:
        # 32-bit int
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    if channels == 2:
        n = len(data) - len(data) % 2
        data = (data[:n:2] + data[1:n:2]) * 0.5

    return data


def _extract_descriptor(filename):
    """Extract the descriptor name from a loop filename."""
    stem = filename.replace(".wav", "")
    parts = stem.split("_")
    try:
        loop_idx = max(i for i, p in enumerate(parts) if p == "loop")
        desc = parts[loop_idx + 1:]
        # Strip key suffix (e.g. Cm, Eb, G)
        if desc and re.match(r"^[A-G][b#]?m?$", desc[-1]):
            desc = desc[:-1]
        return "_".join(desc)
    except ValueError:
        return None


def discover_kits():
    """Find all loop sets that have at least kick + hat + one melodic layer.

    Returns a dict: {kit_name: {layer_name: filepath, ...}, ...}
    """
    # Index all files by (layer, descriptor)
    index = {}  # descriptor -> {layer: filepath}

    for layer, subdir in LAYER_DIRS.items():
        folder = os.path.join(PACK_DIR, subdir)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".wav"):
                continue
            desc = _extract_descriptor(f)
            if not desc:
                continue
            if desc not in index:
                index[desc] = {}
            index[desc][layer] = os.path.join(folder, f)

    # Filter to kits with at least kick + hat + one melody layer
    kits = {}
    for desc, layers in index.items():
        has_drums = "kick" in layers and "hat" in layers
        has_melody = any(l in layers for l in RIGHT_LAYERS)
        if has_drums and has_melody:
            kits[desc] = layers

    # Pair kits that lack a vocal layer with available vocal chops
    vocal_pool = [
        desc for desc, layers in index.items()
        if "vocal" in layers and desc not in kits
    ]
    vi = 0
    for kit_name, layers in kits.items():
        if "vocal" not in layers and vocal_pool:
            donor = vocal_pool[vi % len(vocal_pool)]
            layers["vocal"] = index[donor]["vocal"]
            vi += 1

    return kits


def load_kit(kit_layers):
    """Load all WAV files for a kit into memory.

    Args:
        kit_layers: {layer_name: filepath, ...}

    Returns:
        {layer_name: np.ndarray(float32), ...}
    """
    loaded = {}
    for layer, path in kit_layers.items():
        loaded[layer] = _load_wav_mono(path)
    return loaded
