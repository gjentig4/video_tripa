# video_tripa — Hand Data Art

Real-time webcam hand tracking turned into two things at once: **generative visuals** and a
**gesture-controlled loop sampler**. Hold up your hands, raise fingers, and each finger switches
a layer of a house track on or off — while your fingertips paint long-exposure light trails over
the camera feed.

Built on MediaPipe's `HandLandmarker`, OpenCV for rendering, and `sounddevice` for a
sample-accurate audio callback. No DAW, no game engine — roughly 900 lines of Python and numpy.

**Ten demo kits ship with the repo**, so audio works the moment you clone. They are there as a
showcase; see [Bring your own loops](#bring-your-own-loops) to swap in an open-source pack.

---

## What it does

The app runs one webcam loop that feeds two independent subsystems from the same 21-point
hand skeleton:

**Visuals** — three switchable styles rendered onto the (mirrored) camera frame:

| Key | Style | What you see |
| --- | --- | --- |
| `1` | `network` | Data-viz overlay: labelled nodes at all 21 landmarks, skeleton edges, and a Delaunay triangulation of the hand |
| `2` | `typography` | Camera feed replaced by a solid canvas; a character is stamped at each landmark |
| `3` | `light` | Picasso-style long-exposure: fingertips leave soft glowing brush trails that fade over time (the default style) |

**Sound** — an Incredibox-style layered loop player. Within a kit every layer is the same length
and BPM, so they stay phase-locked no matter which combination is active:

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

On macOS you will be prompted for **camera** permission the first time you run it. If the window
opens black, grant camera access to your terminal in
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

### 3. Run it

```bash
python hand_data_art.py
```

That's it — the demo kits are already in `samples/`.

---

## Controls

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

## The demo kits

Ten kits, 69 loops, 21.6 MB total, all 16-bit mono 44.1 kHz and about two bars long:

| Kit | Tempo | Layers | Kit | Tempo | Layers |
| --- | --- | --- | --- | --- | --- |
| `baloe` | ~127 BPM | 7 | `strand` | ~126 BPM | 7 |
| `hypo` | ~128 BPM | 7 | `streetwise` | ~129 BPM | 7 |
| `leaking` | ~127 BPM | 7 | `terrazza` | ~130 BPM | 7 |
| `masaman` | ~128 BPM | 7 | `vladi` | ~129 BPM | 6 — no `synth` |
| `pounder` | ~126 BPM | 7 | `wolfpack` | ~130 BPM | 7 |

`vladi` has no synth loop in the source pack, so the right middle finger does nothing on that
kit. Nothing breaks — missing layers are simply unavailable.

> **The vocal layer drifts on every kit.** The source pack's vocal chops are all 125 BPM, and no
> kit runs at 125, so all ten borrow a vocal at the wrong tempo *and* in an unrelated key. Since
> each layer wraps against its own length, the offset accumulates: 30 ms per loop on `pounder`
> and `strand`, up to 148 ms on `terrazza` and `wolfpack`. Raise your right ring finger and you
> will hear it slide. The loader prints a `NOTE: layer lengths differ` line at load time for
> exactly this reason. Fixing it properly means resampling the vocal to the kit's tempo — a
> ~1.6–4% speed change — which is not done here.

### Bring your own loops

The runtime layout is deliberately dumb — one directory per kit, one file per layer:

```
samples/
├── baloe/
│   ├── kick.wav   hat.wav    clap.wav   perc.wav      ← left hand
│   └── bass.wav   synth.wav  vocal.wav                ← right hand
└── your_kit/
    └── ...
```

Any subdirectory of `samples/` containing at least one of those seven filenames becomes a
selectable kit. **No code changes needed** — drop in a folder and it appears in the arrow-key
rotation. Constraints:

- **44.1 kHz**, or it plays back off-speed (the output stream is fixed at 44.1 kHz; the loader
  warns if a file disagrees).
- 16, 24, or 32-bit WAV. Stereo is downmixed to mono on load.
- **Keep every layer in a kit the same length**, or they drift apart as described above.

Good sources of freely licensed loops: [Freesound](https://freesound.org) (filter by CC0),
the [Legowelt sample archive](https://legowelt.org/samples/), and
[Free Music Archive](https://freemusicarchive.org).

### Importing a raw pack

Commercial packs group by instrument and bury the kit name in the filename. `tools/import_pack.py`
converts that shape into the layout above, resolving kits by filename and transcoding to 16-bit
mono:

```bash
python tools/import_pack.py path/to/PACK_NAME --dry-run   # preview the mapping
python tools/import_pack.py path/to/PACK_NAME             # write into samples/
```

It expects `<pack>/Loops/{Drum_Loops/{Kick,Hat,Clap}_Loops, Perc_Loops, Bass_Loops, Synth_Loops,
Vocal_Chop_Loops}` and filenames shaped like `T_UHT6_127_kick_loop_baloe.wav`, where the trailing
descriptor (`baloe`) becomes the kit name and a trailing musical key (`_Bm`, `_G#`, `_Eb`) is
stripped. Adjust `LAYER_DIRS` at the top of the script for a differently organised pack.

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

Deliberately crude and fast — a finger counts as raised when its tip landmark sits **above** its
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

- **One shared play position** (`_play_pos`) advances for every active layer, so layers stay in
  phase with each other and un-muting a layer drops it in mid-bar rather than restarting it —
  that is what makes it feel like a single track rather than independent loops.
- `_mix_layer` sums each active layer into a float64 buffer, wrapping with modulo against
  *that layer's own* length so a shorter or longer loop still tiles seamlessly. (This is also
  why unequal lengths drift rather than glitch.)
- Per-layer gains (`LAYER_GAIN`) balance the mix — kick loudest at `0.55`, hats quietest at
  `0.30` — then `np.tanh(output * MASTER_GAIN)` soft-clips the sum. Stacking all seven layers
  saturates gently instead of clipping digitally; measured peak with everything up is ~0.54.
- Finger state is guarded by a `threading.Lock`, since the video thread writes it and the audio
  callback reads it.

Kits are **loaded lazily** and cached: only the first kit is read at startup, and the rest are
decoded on first use when you arrow onto them. Gains are baked into the sample arrays at load
time, so the callback does no per-layer multiplication.

### Light painting internals

The most involved style, in `styles/light_painting.py`:

- A persistent `uint8` canvas the size of the frame survives across frames; each frame it is
  darkened by a fixed step (`cv2.subtract`), which produces the fade. The `+`/`-` keys pick the
  step from `FADE_STEPS = [2, 4, 8, 14, 25]` — smaller step, longer trail.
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
├── samples/                  # 10 demo kits, one directory each
│   └── <kit>/{kick,hat,clap,perc,bass,synth,vocal}.wav
├── styles/
│   ├── base.py               # Style ABC: draw / clear / on_key / hud_text
│   ├── network.py            # nodes + skeleton + Delaunay over the camera
│   ├── typography.py         # characters at landmarks on a solid background
│   └── light_painting.py     # long-exposure spline trails with bloom
├── sound/
│   ├── engine.py             # SoundEngine: finger→layer mapping, mixing callback, kit switching
│   ├── loader.py             # kit discovery from samples/, WAV decoding (16/24/32-bit)
│   ├── sounds.py             # unused — numpy-synthesized drums/notes from an earlier version
│   └── scales.py             # unused — pentatonic frequency table from an earlier version
└── tools/
    └── import_pack.py        # convert a raw instrument-grouped pack into samples/
```

Adding a visual style means subclassing `Style`, implementing `draw(frame, all_hands_pts)`, and
registering it in the `styles` dict in `main()`.

`sounds.py` and `scales.py` are leftovers from a synthesis-based prototype that predates the
sampler. Nothing imports them; they are kept as reference, and are the obvious starting point if
you want a fully synthesized, licence-free kit.

---

## Known rough edges

These are real, reproducible, and left as-is rather than papered over:

- **The vocal layer drifts on all ten kits** — see [The demo kits](#the-demo-kits).
- **`sounddevice` was missing from `requirements.txt`** in the original source, even though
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

## Audio credits and licensing

The code in this repository is the author's own. **The demo loops in `samples/` are not.** They
are excerpts from the commercial **G-HOUSE2025** sample pack, transcoded to 16-bit mono and
renamed to the layer scheme this app expects. They are included here purely so the project
demonstrates itself on a fresh clone, and they remain the property of their original publisher.

If you intend to fork, redistribute, or build on this project, **replace `samples/` with loops
you have the rights to** — see [Bring your own loops](#bring-your-own-loops). The layout is
designed so that is a drag-and-drop operation with no code changes.

The MediaPipe hand landmark model is distributed by Google under the
[Apache 2.0 licence](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE).
