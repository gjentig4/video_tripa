"""Synthesized drum hits and melodic notes — all generated with numpy."""

import numpy as np

SAMPLE_RATE = 44100


# ── Drums ────────────────────────────────────────────────────────────────────

def generate_kick(sr=SAMPLE_RATE):
    """Punchy kick — sine with pitch drop."""
    n = int(sr * 0.35)
    t = np.arange(n, dtype=np.float64) / sr
    freq = 150 * np.exp(-t * 25) + 35
    phase = np.cumsum(freq) / sr
    env = np.exp(-t * 10) * 0.85 + np.exp(-t * 60) * 0.15
    return (np.sin(2 * np.pi * phase) * env * 0.7).astype(np.float32)


def generate_snare(sr=SAMPLE_RATE):
    """Snare — pitched body + noise burst."""
    n = int(sr * 0.2)
    t = np.arange(n, dtype=np.float64) / sr
    body = np.sin(2 * np.pi * 180 * t) * np.exp(-t * 35)
    noise = np.random.default_rng(42).standard_normal(n) * np.exp(-t * 18)
    return ((body * 0.4 + noise * 0.5) * 0.55).astype(np.float32)


def generate_hihat(sr=SAMPLE_RATE):
    """Closed hi-hat — high-pass filtered noise."""
    n = int(sr * 0.07)
    t = np.arange(n, dtype=np.float64) / sr
    noise = np.random.default_rng(7).standard_normal(n)
    hp = np.diff(np.diff(noise, prepend=0), prepend=0)
    return (hp * np.exp(-t * 55) * 0.25).astype(np.float32)


def generate_perc(sr=SAMPLE_RATE):
    """Rimshot — click + pitched ring."""
    n = int(sr * 0.1)
    t = np.arange(n, dtype=np.float64) / sr
    click = np.sin(2 * np.pi * 1200 * t) * np.exp(-t * 80)
    body = np.sin(2 * np.pi * 400 * t) * np.exp(-t * 40)
    return ((click * 0.5 + body * 0.5) * 0.35).astype(np.float32)


# ── Melodic ──────────────────────────────────────────────────────────────────

def generate_bass_note(freq, duration=0.3, sr=SAMPLE_RATE):
    """Warm bass — sum of harmonics with rolloff."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    wave = (np.sin(2 * np.pi * freq * t) +
            0.5 * np.sin(2 * np.pi * 2 * freq * t) +
            0.2 * np.sin(2 * np.pi * 3 * freq * t))
    env = np.minimum(t * 40, 1.0) * np.exp(-t * 4)
    return (wave * env * 0.25).astype(np.float32)


def generate_lead_note(freq, duration=0.25, sr=SAMPLE_RATE):
    """Soft lead — sine with gentle 2nd harmonic."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    wave = np.sin(2 * np.pi * freq * t) + 0.2 * np.sin(2 * np.pi * 2 * freq * t)
    env = np.minimum(t * 60, 1.0) * np.exp(-t * 5)
    return (wave * env * 0.15).astype(np.float32)


def generate_pad_bar(freqs, total_samples, sr=SAMPLE_RATE):
    """Pad chord that lasts exactly total_samples (for clean looping)."""
    t = np.arange(total_samples, dtype=np.float64) / sr
    wave = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    dur = total_samples / sr
    env = np.minimum(t * 2, 1.0) * np.minimum((dur - t) * 4, 1.0)
    return (wave * env * 0.10).astype(np.float32)


def generate_arp_note(freq, duration=0.15, sr=SAMPLE_RATE):
    """Plucky arp — fast decay."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    wave = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 3 * freq * t)
    env = np.exp(-t * 14)
    return (wave * env * 0.12).astype(np.float32)
