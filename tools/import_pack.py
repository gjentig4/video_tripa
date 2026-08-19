#!/usr/bin/env python3
"""
Import loops from a raw commercial sample pack into the repo's `samples/` layout.

The runtime loader (`sound/loader.py`) reads a deliberately dumb layout:

    samples/<kit_name>/<layer>.wav        layer in kick hat clap perc bass synth vocal

Raw packs don't ship that way — they group by instrument and encode the kit name
in the filename. This script does the translation once, so the runtime never has
to parse filenames:

    T_UHT6_127_kick_loop_baloe.wav   ->   samples/baloe/kick.wav

It also converts to 16-bit mono 44.1 kHz. That is lossless with respect to what
the engine actually uses, since `_load_wav_mono` downmixes to mono on load
anyway — it just avoids carrying 3x the bytes for channels that get summed and
bit depth that gets normalized to float32.

Usage:
    python tools/import_pack.py <pack_root> [--out samples] [--dry-run]

where <pack_root> contains a `Loops/` directory, e.g.
    python tools/import_pack.py "wetransfer_.../G-HOUSE2025"
"""

import argparse
import os
import re
import sys
import wave

import numpy as np

# Where each layer lives inside a raw pack, relative to <pack_root>/Loops
LAYER_DIRS = {
    "kick":  "Drum_Loops/Kick_Loops",
    "hat":   "Drum_Loops/Hat_Loops",
    "clap":  "Drum_Loops/Clap_Loops",
    "perc":  "Perc_Loops",
    "bass":  "Bass_Loops",
    "synth": "Synth_Loops",
    "vocal": "Vocal_Chop_Loops",
}

MELODIC = ("bass", "synth", "vocal")
KEY_SUFFIX = re.compile(r"^[A-G][b#]?m?$")


def load_wav_mono(path):
    """Decode a 16/24/32-bit WAV to a mono float32 array in [-1, 1]."""
    with wave.open(path, "r") as w:
        raw = w.readframes(w.getnframes())
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        rate = w.getframerate()

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        # 24-bit: pad each 3-byte sample into the high bytes of an int32
        n = len(raw) // 3
        buf = np.zeros((n, 4), dtype=np.uint8)
        arr = np.frombuffer(raw[: n * 3], dtype=np.uint8).reshape(n, 3)
        buf[:, 1:] = arr
        data = buf.view(np.int32).ravel().astype(np.float32) / 2147483648.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width {sampwidth} in {path}")

    if channels == 2:
        n = len(data) - len(data) % 2
        data = (data[:n:2] + data[1:n:2]) * 0.5

    return data, rate


def write_wav_mono16(path, data, rate):
    """Write a mono float array as a 16-bit PCM WAV."""
    clipped = np.clip(data, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def descriptor_of(filename):
    """'T_UHT6_127_kick_loop_baloe.wav' -> 'baloe'. Returns None if unparseable."""
    parts = filename[:-4].split("_") if filename.endswith(".wav") else filename.split("_")
    loop_idx = [i for i, p in enumerate(parts) if p == "loop"]
    if not loop_idx:
        return None
    desc = parts[max(loop_idx) + 1:]
    if desc and KEY_SUFFIX.match(desc[-1]):
        desc = desc[:-1]           # strip trailing musical key (Bm, G#, Eb)
    return "_".join(desc) or None


def index_pack(loops_root):
    """Build {descriptor: {layer: path}} for every parseable loop in the pack."""
    index = {}
    for layer, subdir in LAYER_DIRS.items():
        folder = os.path.join(loops_root, subdir)
        if not os.path.isdir(folder):
            continue
        for fn in sorted(os.listdir(folder)):
            if not fn.endswith(".wav"):
                continue
            desc = descriptor_of(fn)
            if desc:
                index.setdefault(desc, {})[layer] = os.path.join(folder, fn)
    return index


def build_kits(index):
    """Keep descriptors with kick+hat+a melodic layer; lend vocals to those lacking one.

    Returns (kits, borrowed) where borrowed maps kit_name -> donor descriptor.

    Iteration order is deliberately dict-insertion order, not sorted: this mirrors
    `sound/loader.py`'s original round-robin exactly, so the imported files are the
    same ones the app played before the rename. Sorting here would silently pair
    different vocal chops with different kits.
    """
    kits = {
        desc: dict(layers)
        for desc, layers in index.items()
        if "kick" in layers and "hat" in layers and any(m in layers for m in MELODIC)
    }

    pool = [d for d, l in index.items() if "vocal" in l and d not in kits]
    borrowed = {}
    vi = 0
    for name in kits:
        if "vocal" not in kits[name] and pool:
            donor = pool[vi % len(pool)]
            kits[name]["vocal"] = index[donor]["vocal"]
            borrowed[name] = donor
            vi += 1
    return kits, borrowed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack_root", help="pack directory containing Loops/")
    ap.add_argument("--out", default="samples", help="output directory (default: samples)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be written")
    args = ap.parse_args()

    loops_root = os.path.join(args.pack_root, "Loops")
    if not os.path.isdir(loops_root):
        sys.exit(f"no Loops/ directory under {args.pack_root}")

    kits, borrowed = build_kits(index_pack(loops_root))
    if not kits:
        sys.exit("no kits found — check the pack layout and filename convention")

    written = total = 0
    for name in sorted(kits):
        out_dir = os.path.join(args.out, name)
        if not args.dry_run:
            os.makedirs(out_dir, exist_ok=True)
        for layer in sorted(kits[name]):
            src = kits[name][layer]
            dst = os.path.join(out_dir, f"{layer}.wav")
            note = f"  (borrowed from {borrowed[name]})" if layer == "vocal" and name in borrowed else ""
            if args.dry_run:
                print(f"{dst} <- {os.path.basename(src)}{note}")
            else:
                data, rate = load_wav_mono(src)
                write_wav_mono16(dst, data, rate)
                total += os.path.getsize(dst)
            written += 1

    verb = "would write" if args.dry_run else "wrote"
    print(f"\n{verb} {written} files across {len(kits)} kits")
    if not args.dry_run:
        print(f"total {total / 1024 / 1024:.1f} MB in {args.out}/")
    if borrowed:
        print(f"{len(borrowed)} kits use a borrowed vocal loop (see README)")


if __name__ == "__main__":
    main()
