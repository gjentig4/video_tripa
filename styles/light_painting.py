"""
Light Painting style — Picasso long-exposure effect.

Soft glowing brush trails composited over the live camera feed.
Catmull-Rom spline interpolation for smooth curves.
Multi-pass drawing (thick dim → thin bright) for feathered brush look.

Controls:
  s — cycle color scheme
  +/- — trail length (fade speed)
  c — clear canvas
  t/i/m/r/p — toggle thumb/index/middle/ring/pinky
"""

import cv2
import numpy as np
from collections import deque

from .base import Style

# Finger definitions: (landmark_index, name, toggle_key)
FINGERS = [
    (4,  "thumb",  ord("t")),
    (8,  "index",  ord("i")),
    (12, "middle", ord("m")),
    (16, "ring",   ord("r")),
    (20, "pinky",  ord("p")),
]

# Color schemes: each is a list of BGR colors for the 5 fingers
SCHEMES = {
    "warm": [
        (0, 180, 255),    # orange
        (0, 255, 255),    # yellow
        (0, 220, 255),    # amber
        (50, 200, 255),   # gold
        (0, 140, 255),    # deep orange
    ],
    "neon": [
        (255, 50, 50),    # blue
        (50, 255, 50),    # green
        (255, 50, 255),   # magenta
        (50, 255, 255),   # yellow
        (255, 150, 0),    # cyan-ish
    ],
    "ice": [
        (255, 200, 150),  # light blue
        (255, 255, 200),  # near white
        (255, 180, 120),  # steel blue
        (230, 220, 200),  # pale
        (255, 160, 100),  # blue
    ],
    "fire": [
        (0, 80, 255),     # red
        (0, 160, 255),    # orange-red
        (0, 220, 255),    # orange
        (0, 255, 255),    # yellow
        (0, 200, 255),    # amber
    ],
}
SCHEME_NAMES = list(SCHEMES.keys())

# Fade presets
FADE_STEPS = [2, 4, 8, 14, 25]
FADE_NAMES = ["longest", "long", "medium", "short", "instant"]
DEFAULT_FADE = 2

# Spline interpolation points between each pair of control points
SPLINE_SUBDIVISIONS = 10

# Brush layers: (thickness, brightness_fraction)
# Drawn outer→inner so the bright core sits on top of the dim halo
BRUSH_LAYERS = [
    (8,  0.08),
    (5,  0.15),
    (3,  0.35),
    (1,  0.85),
]


def _catmull_rom_spline(points, num_subdivisions=SPLINE_SUBDIVISIONS):
    """Generate a smooth curve through points using Catmull-Rom interpolation."""
    pts = np.array(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return pts.astype(np.int32)
    if n == 2:
        t = np.linspace(0, 1, num_subdivisions + 1).reshape(-1, 1)
        return (pts[0] + t * (pts[1] - pts[0])).astype(np.int32)

    result = []
    for i in range(n - 1):
        p0 = pts[max(i - 1, 0)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(i + 2, n - 1)]

        for t_idx in range(num_subdivisions):
            t = t_idx / num_subdivisions
            t2 = t * t
            t3 = t2 * t
            out = 0.5 * (
                (2 * p1) +
                (-p0 + p2) * t +
                (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            result.append(out)

    result.append(pts[-1].astype(np.float64))
    return np.array(result, dtype=np.int32)


def _draw_soft_polyline(canvas, pts_arr, color):
    """Draw a polyline with multiple passes for a soft feathered brush look."""
    for thickness, brightness in BRUSH_LAYERS:
        layer_color = tuple(int(c * brightness) for c in color)
        cv2.polylines(canvas, [pts_arr], False, layer_color, thickness, cv2.LINE_AA)


class LightPainting(Style):
    name = "light"
    draws_on_camera = True

    def __init__(self):
        self._scheme_idx = 0
        self._fade_idx = DEFAULT_FADE
        self._canvas = None
        self._trails = {}
        self._max_trail_len = 50
        # All fingers on by default
        self._finger_active = [True, True, True, True, True]

    @property
    def _colors(self):
        return SCHEMES[SCHEME_NAMES[self._scheme_idx]]

    def clear(self):
        if self._canvas is not None:
            self._canvas[:] = 0
        self._trails.clear()

    def _ensure_canvas(self, h, w):
        if self._canvas is None or self._canvas.shape[:2] != (h, w):
            self._canvas = np.zeros((h, w, 3), dtype=np.uint8)

    def draw(self, frame, all_hands_pts):
        h, w = frame.shape[:2]
        self._ensure_canvas(h, w)

        # Fade the persistent canvas
        fade = FADE_STEPS[self._fade_idx]
        cv2.subtract(self._canvas, fade, dst=self._canvas)

        colors = self._colors

        for hand_idx, pts in enumerate(all_hands_pts):
            for finger_idx, (lm_idx, _name, _key) in enumerate(FINGERS):
                if not self._finger_active[finger_idx]:
                    continue

                pos = (int(pts[lm_idx][0]), int(pts[lm_idx][1]))
                trail_key = (hand_idx, finger_idx)
                color = colors[finger_idx % len(colors)]

                if trail_key not in self._trails:
                    self._trails[trail_key] = deque(maxlen=self._max_trail_len)
                self._trails[trail_key].append(pos)

                trail = self._trails[trail_key]

                if len(trail) >= 3:
                    smooth = _catmull_rom_spline(list(trail))
                    _draw_soft_polyline(self._canvas, smooth, color)
                elif len(trail) == 2:
                    pts_arr = np.array(list(trail), dtype=np.int32)
                    _draw_soft_polyline(self._canvas, pts_arr, color)

        # Clean up stale trails
        active_keys = set()
        for hand_idx in range(len(all_hands_pts)):
            for finger_idx in range(len(FINGERS)):
                if self._finger_active[finger_idx]:
                    active_keys.add((hand_idx, finger_idx))
        for k in list(self._trails):
            if k not in active_keys:
                del self._trails[k]

        # Bloom at half res — subtle glow, not overwhelming
        small = cv2.resize(self._canvas, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        glow = cv2.GaussianBlur(small, (0, 0), sigmaX=6, sigmaY=6)
        glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)

        # Composite over dimmed camera
        frame[:] = cv2.add(frame // 2, cv2.add(self._canvas, glow // 2))

    def on_key(self, key):
        # Finger toggles
        for finger_idx, (_, name, toggle_key) in enumerate(FINGERS):
            if key == toggle_key:
                self._finger_active[finger_idx] = not self._finger_active[finger_idx]
                state = "ON" if self._finger_active[finger_idx] else "OFF"
                return f"{name}: {state}"

        if key == ord("s"):
            self._scheme_idx = (self._scheme_idx + 1) % len(SCHEME_NAMES)
            return f"light scheme: {SCHEME_NAMES[self._scheme_idx]}"
        elif key in (ord("+"), ord("=")):
            self._fade_idx = min(self._fade_idx + 1, len(FADE_STEPS) - 1)
            return f"trail fade: {FADE_NAMES[self._fade_idx]}"
        elif key in (ord("-"), ord("_")):
            self._fade_idx = max(self._fade_idx - 1, 0)
            return f"trail fade: {FADE_NAMES[self._fade_idx]}"
        elif key == ord("c"):
            self.clear()
            return "canvas cleared"
        return None

    def hud_text(self):
        scheme = SCHEME_NAMES[self._scheme_idx]
        fade = FADE_NAMES[self._fade_idx]
        fingers = "".join(
            name[0].upper() if active else name[0].lower()
            for (_, name, _), active in zip(FINGERS, self._finger_active)
        )
        return f"{scheme} | fade:{fade} | fingers:{fingers} | [s]color [+/-]fade [timrp]fingers [c]clear"
