"""
Sample-based loop engine — Incredibox style.

Each finger controls a specific layer independently:

Left hand:                Right hand:
  index  → kick             index  → bass
  middle → hat              middle → synth
  ring   → clap             ring   → vocal
  pinky  → perc

All loops from the same kit are the same length and BPM,
so they sync perfectly when layered.
"""

import threading

import numpy as np
import sounddevice as sd

from .loader import discover_kits, load_kit, LEFT_LAYERS, RIGHT_LAYERS, SAMPLE_RATE

ALL_LAYERS = LEFT_LAYERS + RIGHT_LAYERS

# Per-layer volume levels — relative balance between layers
LAYER_GAIN = {
    "kick":  0.55,
    "hat":   0.30,
    "clap":  0.35,
    "perc":  0.28,
    "bass":  0.50,
    "synth": 0.35,
    "vocal": 0.30,
}
MASTER_GAIN = 0.85

# Finger → layer mapping: (tip_landmark, pip_landmark)
# Index, middle, ring, pinky
FINGER_JOINTS = [(8, 6), (12, 10), (16, 14), (20, 18)]


def _detect_fingers(landmarks):
    """Return list of 4 booleans: [index_up, middle_up, ring_up, pinky_up]."""
    if landmarks is None:
        return [False, False, False, False]
    return [landmarks[tip].y < landmarks[pip].y for tip, pip in FINGER_JOINTS]


class SoundEngine:
    def __init__(self):
        self.sr = SAMPLE_RATE

        # Discover and load kits
        print("Loading sample kits...")
        all_kits = discover_kits()
        self._kit_names = sorted(all_kits.keys())
        self._kit_data = {}
        self._kit_paths = all_kits
        self._kit_idx = 0

        if self._kit_names:
            name = self._kit_names[0]
            self._ensure_kit_loaded(name)
            print(f"  {len(self._kit_names)} kits available — arrows to switch")
        else:
            print("WARNING: No sample kits found!")

        # Playback state
        self._lock = threading.Lock()
        self._play_pos = 0
        self._loop_len = 0

        # Per-finger state: which layers are active
        # left_fingers[0]=kick, [1]=hat, [2]=clap, [3]=perc
        # right_fingers[0]=bass, [1]=synth, [2]=vocal
        self._left_fingers = [False, False, False, False]
        self._right_fingers = [False, False, False, False]

        self._stream = None
        self._enabled = True

        self._update_active_kit()

    # ── Kit management ───────────────────────────────────────────────────

    @property
    def kit_name(self):
        if not self._kit_names:
            return "none"
        return self._kit_names[self._kit_idx]

    @property
    def kit_count(self):
        return len(self._kit_names)

    def _ensure_kit_loaded(self, name):
        if name not in self._kit_data:
            print(f"Loading kit: {name}...")
            kit = load_kit(self._kit_paths[name])
            for layer_name, data in kit.items():
                kit[layer_name] = data * LAYER_GAIN.get(layer_name, 0.15)
            self._kit_data[name] = kit
            print(f"  Layers: {sorted(kit.keys())}")

    def _update_active_kit(self):
        if not self._kit_names:
            return
        name = self._kit_names[self._kit_idx]
        self._ensure_kit_loaded(name)
        kit = self._kit_data[name]

        with self._lock:
            first = next(iter(kit.values()))
            self._loop_len = len(first)
            if self._loop_len > 0:
                self._play_pos = self._play_pos % self._loop_len

    def switch_kit(self, delta):
        if not self._kit_names:
            return
        self._kit_idx = (self._kit_idx + delta) % len(self._kit_names)
        self._update_active_kit()
        return f"Kit: {self.kit_name}"

    # ── Public API ───────────────────────────────────────────────────────

    @property
    def enabled(self):
        return self._enabled

    @property
    def left_fingers(self):
        with self._lock:
            return list(self._left_fingers)

    @property
    def right_fingers(self):
        with self._lock:
            return list(self._right_fingers)

    def start(self):
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            blocksize=1024,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def toggle(self):
        self._enabled = not self._enabled
        if not self._enabled:
            with self._lock:
                self._left_fingers = [False] * 4
                self._right_fingers = [False] * 4
        return self._enabled

    def update_hands(self, left_landmarks, right_landmarks):
        if not self._enabled:
            return
        lf = _detect_fingers(left_landmarks)
        rf = _detect_fingers(right_landmarks)
        with self._lock:
            self._left_fingers = lf
            self._right_fingers = rf

    # ── Audio callback ───────────────────────────────────────────────────

    def _callback(self, outdata, frames, time_info, status):
        if not self._kit_names or self._loop_len == 0:
            outdata[:] = 0
            return

        name = self._kit_names[self._kit_idx]
        kit = self._kit_data.get(name)
        if kit is None:
            outdata[:] = 0
            return

        with self._lock:
            lf = self._left_fingers
            rf = self._right_fingers
            pos = self._play_pos
            loop_len = self._loop_len

        output = np.zeros(frames, dtype=np.float64)

        # Each finger toggles its specific layer
        for i, layer in enumerate(LEFT_LAYERS):
            if lf[i] and layer in kit:
                self._mix_layer(output, kit[layer], pos, frames)
        for i, layer in enumerate(RIGHT_LAYERS):
            if rf[i] and layer in kit:
                self._mix_layer(output, kit[layer], pos, frames)

        with self._lock:
            self._play_pos = (pos + frames) % loop_len

        outdata[:, 0] = np.tanh(output * MASTER_GAIN).astype(np.float32)

    @staticmethod
    def _mix_layer(output, layer_data, pos, frames):
        layer_len = len(layer_data)
        p = pos % layer_len
        remaining = frames
        out_offset = 0

        while remaining > 0:
            chunk = min(remaining, layer_len - p)
            output[out_offset:out_offset + chunk] += layer_data[p:p + chunk]
            p = (p + chunk) % layer_len
            out_offset += chunk
            remaining -= chunk
