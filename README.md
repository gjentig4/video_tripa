# video_tripa — Hand Data Art

Real-time webcam hand tracking turned into two things at once: **generative visuals** and a
**gesture-controlled loop sampler**. Hold up your hands, raise fingers, and each finger switches
a layer of a house track on or off — while your fingertips paint long-exposure light trails over
the camera feed.

Built on MediaPipe's `HandLandmarker`, OpenCV for rendering, and `sounddevice` for a
sample-accurate audio callback. No DAW, no game engine — ~700 lines of Python and numpy.

---

## What it does

The app runs one webcam loop that feeds two independent subsystems from the same 21-point
hand skeleton:

**Visuals** — three switchable styles rendered onto the (mirrored) camera frame:

| Key | Style | What you see |
| --- | --- | --- |
| `1` | `network` | Data-viz overlay: labelled nodes at all 21 landmarks, skeleton edges, and a Delaunay triangulation of the hand |
| `2` | `typography` | Camera feed replaced by a black canvas; a character is stamped at each landmark |
| `3` | `light` | Picasso-style long-exposure: fingertips leave soft glowing brush trails that fade over time (the default style) |

**Sound** — an Incredibox-style layered loop player. Every layer in a kit is the same length and
BPM, so they stay phase-locked no matter which combination is active:

| Hand | Finger | Layer |
| --- | --- | --- |
| Left | index | `kick` |
| Left | middle | `hat` |
| Left | ring | `clap` |
| Left | pinky | `perc` |
| Right | index | `bass` |
| Right | middle | `synth` |
| Right | ring | `vocal` |

Raise a finger, that layer comes in. Lower it, it drops out. Closed fist = silence.

---

## Requirements

- **Python 3.9+** (developed and tested on 3.9.6)
- A **webcam**
- Audio output
- macOS, Linux, or Windows — though the arrow-key handling is macOS-tuned (see
  [Known rough edges](#known-rough-edges))

On macOS you will be prompted for **camera** and **microphone/audio** permission the first time
you run it. If the window opens black, grant camera access to your terminal in
*System Settings → Privacy & Security → Camera*.

---

## Setup

### 1. Clone and install dependencies

```bash
git clone git@github.com:gjentig4/video_tripa.git
cd video_tripa

python3 -m venv venv
source venv/bin/activate          # fish: source venv/bin/activate.fish
pip install -r requirements.txt
```

### 2. Download the MediaPipe hand model

The 7.5 MB model is not committed. Fetch it into the repo root — `hand_data_art.py` resolves
`hand_landmarker.task` relative to its own directory:

```bash
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

### 3. Provide a sample pack

**The audio engine ships with no samples.** It reads WAV loops off disk, and the loops used in
development are commercial third-party packs that cannot be redistributed here. The app will
still start and render visuals without them — you will just see
`WARNING: No sample kits found!` and get silence.

`sound/loader.py` scans one hard-coded path:

```
wetransfer_untitled-transfer_2026-03-11_1347/G-HOUSE2025/Loops/
├── Drum_Loops/
│   ├── Kick_Loops/     → kick
│   ├── Hat_Loops/      → hat
│   └── Clap_Loops/     → clap
├── Perc_Loops/         → perc
├── Bass_Loops/         → bass
├── Synth_Loops/        → synth
└── Vocal_Chop_Loops/   → vocal
```

To use your own loops, either recreate that tree or edit `PACK_DIR` and `LAYER_DIRS` at the top
of `sound/loader.py`.

Filenames must follow the convention the pack uses, because the loader groups layers into kits
by parsing them:

```
T_UHT6_127_kick_loop_baloe.wav
        │              └── descriptor — this is the kit name
        └── BPM
```

The loader takes everything **after the last `_loop_` segment** as the descriptor, stripping a
trailing musical key if present (`_Bm`, `_G#`, `_Eb`). Files sharing a descriptor become one kit.
Supported WAV bit depths: **16, 24, and 32-bit** (stereo is downmixed to mono).

---

## Running

```bash
source venv/bin/activate
python hand_data_art.py
```

### Controls

| Key | Action |
| --- | --- |
| `1` `2` `3` | Switch visual style (network / typography / light) |
| `←` `→` or `[` `]` | Previous / next sample kit |
| `n` | Toggle sound on/off |
| `q` | Quit |

**Light painting only:**

| Key | Action |
| --- | --- |
| `s` | Cycle colour scheme (`warm` → `neon` → `ice` → `fire`) |
| `+` / `-` | Trail length — `longest` … `instant` (5 steps) |
| `c` | Clear the trail canvas |
| `t` `i` `m` `r` `p` | Toggle thumb / index / middle / ring / pinky trails |

**Typography only:**

| Key | Action |
| --- | --- |
| `s` | Cycle palette (`white` → `matrix` → `blue`) |

A three-line HUD at the bottom of the window shows the active style and its settings, the live
layer state (`kick (hat) clap (perc)` — parenthesised means off), and the current kit.

---

## How it works

### The frame loop

`main()` in `hand_data_art.py` drives everything:

1. Grab a frame from `cv2.VideoCapture(0)` and **horizontally flip it** so the view is a mirror.
2. Convert BGR → RGB and wrap it in an `mp.Image`.
3. Run `landmarker.detect_for_video(...)` in `RunningMode.VIDEO` with `num_hands=2`.
   The timestamp is advanced by a fixed **33 ms per frame** rather than a real clock — good
   enough for MediaPipe's temporal tracking, but it assumes roughly 30 fps.
4. Split the detections into left/right hands, feed them to the sound engine, and hand the pixel
   coordinates to the active visual style.
5. Draw the HUD, show the frame, poll for a keypress with `cv2.waitKeyEx(1)`.

Everything is torn down in a `finally` block, so `q`, a broken camera, or a `Ctrl-C` all release
the stream, the audio device, and the model cleanly.

### Handedness and the mirror flip

Because the frame is flipped for display, MediaPipe's labels are inverted relative to the user.
The code accounts for this explicitly:

```python
if label == "Right":   # user's left hand (mirrored)
    left_hand = hand_lms
else:                  # "Left" = user's right hand (mirrored)
    right_hand = hand_lms
```

So "left hand → drums" means *your* left hand, as you see it on screen.

### Detecting a raised finger

Deliberately crude and fast — a finger counts as raised when its tip landmark is **above** its
PIP joint in normalized image space (`y` grows downward):

```python
FINGER_JOINTS = [(8, 6), (12, 10), (16, 14), (20, 18)]   # index, middle, ring, pinky
return [landmarks[tip].y < landmarks[pip].y for tip, pip in FINGER_JOINTS]
```

No thumb, no angle maths, no hysteresis. It works well with your palm facing the camera and
degrades if you rotate your hand sideways.

### The audio engine

`sound/engine.py` opens a mono `sounddevice.OutputStream` at 44.1 kHz with a 1024-frame
blocksize, and does all mixing inside the callback:

- **One shared play position** (`_play_pos`) advances for every active layer, so layers are
  always in phase with each other and un-muting a layer drops it in mid-bar rather than
  restarting it — that is what makes it feel like a single track rather than independent loops.
- `_mix_layer` sums each active layer into a float64 buffer, wrapping with modulo against
  *that layer's own* length so a shorter or longer loop still tiles seamlessly.
- Per-layer gains (`LAYER_GAIN`) balance the mix — kick loudest at `0.55`, hats quietest at
  `0.30` — then `np.tanh(output * MASTER_GAIN)` soft-clips the sum. That means stacking all
  seven layers saturates gently instead of digitally clipping.
- Finger state is guarded by a `threading.Lock`, since the video thread writes it and the audio
  callback reads it.

Kits are **loaded lazily** and cached: only the first kit is read at startup, and the rest are
decoded on first use when you arrow onto them. Gains are baked into the sample arrays at load
time, so the callback does no per-layer multiplication.

### Kit assembly, and the vocal caveat

`discover_kits()` indexes every WAV by `(layer, descriptor)`, then keeps any descriptor that has
**kick + hat + at least one melodic layer**. Descriptors that only contributed a vocal chop
become a *donor pool*: kits missing a `vocal` layer get one round-robined in from that pool.

This is worth knowing because **donated vocals are not tempo- or key-matched**. Concretely, the
`baloe` kit resolves to:

```
kick   T_UHT6_127_kick_loop_baloe.wav              3.780 s
hat    T_UHT6_127_hat_loop_baloe.wav               3.780 s
clap   T_UHT6_127_clap_loop_baloe.wav              3.780 s
perc   T_UHT6_127_perc_loop_baloe.wav              3.780 s
bass   T_UHT6_127_synth_bass_loop_baloe_G#.wav     3.780 s
synth  T_UHT6_127_synth_loop_baloe_Bm.wav          3.780 s
vocal  T_UHT6_125_vocal_chop_loop_echodance_Gm.wav 3.840 s   ← donated
```

Six layers are 127 BPM / 2 bars; the borrowed vocal is 125 BPM and in a different key. Since
`_mix_layer` wraps each layer independently, that 60 ms difference accumulates and the vocal
slowly drifts out of phase with the rest. Raise the ring finger on your right hand and you will
hear it. Kits whose descriptor had its own vocal chop don't have this problem.

### Light painting internals

The most involved style, in `styles/light_painting.py`:

- A persistent `uint8` canvas the size of the frame survives across frames; each frame it is
  darkened by a fixed step (`cv2.subtract`), which produces the exponential-looking fade. The
  `+`/`-` keys pick the step from `FADE_STEPS = [2, 4, 8, 14, 25]` — smaller step, longer trail.
- Each tracked fingertip keeps a 50-point `deque` of positions. Raw webcam positions are jittery,
  so the trail is resampled through a **Catmull-Rom spline** (10 subdivisions per segment) before
  drawing.
- The brush is faked with **four stacked polyline passes**, outer to inner —
  `(8px, 8% brightness)`, `(5px, 15%)`, `(3px, 35%)`, `(1px, 85%)` — so a dim halo surrounds a
  bright core.
- Bloom is done at **half resolution** for speed: downscale, Gaussian blur, upscale, then
  composite as `frame//2 + canvas + glow//2` so the camera sits dimmed behind the trails.
- Trails are keyed by `(hand_index, finger_index)` and stale keys are pruned each frame when a
  hand leaves the frame or a finger is toggled off.

---

## Project layout

```
video_tripa/
├── hand_data_art.py          # entry point: capture loop, hand splitting, HUD, key handling
├── requirements.txt
├── hand_landmarker.task      # (not committed — see Setup)
├── styles/
│   ├── base.py               # Style ABC: draw / clear / on_key / hud_text
│   ├── network.py            # nodes + skeleton + Delaunay over the camera
│   ├── typography.py         # characters at landmarks on a solid background
│   └── light_painting.py     # long-exposure spline trails with bloom
└── sound/
    ├── engine.py             # SoundEngine: finger→layer mapping, mixing callback, kit switching
    ├── loader.py             # WAV decoding (16/24/32-bit), kit discovery from filenames
    ├── sounds.py             # unused — numpy-synthesized drums/notes from an earlier version
    └── scales.py             # unused — pentatonic frequency table from an earlier version
```

Adding a visual style means subclassing `Style`, implementing `draw(frame, all_hands_pts)`, and
registering it in the `styles` dict in `main()`.

`sounds.py` and `scales.py` are leftovers from a synthesis-based prototype that predates the
sampler. Nothing imports them; they are kept as reference.

---

## Known rough edges

These are real, reproducible, and left as-is rather than papered over:

- **`sounddevice` was missing from `requirements.txt`** until this commit, even though
  `sound/engine.py` imports it — a fresh install would crash on startup. Now listed.
- **Every keypress prints a debug line** (`[debug] raw_key=... key=...`) to stdout. Handy for
  finding arrow-key codes on a new platform, noisy otherwise. Remove the `print` at
  `hand_data_art.py:169` if it bothers you.
- **Arrow keys are matched against a hard-coded list of raw codes**
  (`63235`, `65363`, `3`, `83`, …) covering macOS and common Linux/Windows values. If arrows do
  nothing on your machine, read the debug line and add your code — or just use `[` and `]`,
  which always work.
- **The right pinky does nothing.** `_detect_fingers` returns four booleans per hand, but
  `RIGHT_LAYERS` only has three entries, so the fourth is read and discarded. The HUD reflects
  this with an empty fourth label.
- **`Style.draws_on_camera` is declared but never read.** `Typography` sets it to `False` and
  simply overwrites the frame itself, so the flag is currently documentation rather than
  behaviour.
- **The video timestamp is a fixed 33 ms increment**, not wall-clock. On a camera that delivers
  significantly less than 30 fps, MediaPipe's notion of time drifts from reality.
- **`SoundEngine.switch_kit` returns `None`** when no kits were found, so the caller's
  `if msg:` guard silently swallows it. Expected, but worth knowing when debugging a silent run.

---

## Licensing note on audio

The loop packs used during development (`G-HOUSE2025`, `FUNKHOUSE`, `UndergroundHouse`) are
commercial third-party sample libraries. They are **deliberately excluded** from this repository
via `.gitignore` and are not redistributed here. Bring your own loops — see
[Provide a sample pack](#3-provide-a-sample-pack) for the expected layout.
