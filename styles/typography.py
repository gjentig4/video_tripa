import cv2
import numpy as np
from scipy.spatial import Delaunay

from .base import Style

TYPO_CHARS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789@#$%&*<>{}[]")

PALETTES = {
    "white":  {"bg": (0, 0, 0),   "char": (255, 255, 255)},
    "matrix": {"bg": (0, 0, 0),   "char": (0, 255, 80)},
    "blue":   {"bg": (10, 10, 10), "char": (255, 200, 50)},
}
PALETTE_NAMES = list(PALETTES.keys())


def _draw_delaunay(frame, pts, color, thickness=1):
    if len(pts) < 3:
        return
    try:
        tri = Delaunay(pts)
    except Exception:
        return
    for simplex in tri.simplices:
        cv2.polylines(frame, [pts[simplex]], True, color, thickness, cv2.LINE_AA)


class Typography(Style):
    name = "typography"
    draws_on_camera = False

    def __init__(self):
        self._palette_idx = 0

    @property
    def _pal(self):
        return PALETTES[PALETTE_NAMES[self._palette_idx]]

    def draw(self, frame, all_hands_pts):
        frame[:] = self._pal["bg"]
        pal = self._pal

        for pts in all_hands_pts:
            dim = tuple(c // 4 for c in pal["char"])
            _draw_delaunay(frame, pts, dim)

            for idx, pt in enumerate(pts):
                ch = TYPO_CHARS[idx % len(TYPO_CHARS)]
                cv2.putText(
                    frame, ch, (pt[0] - 5, pt[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, pal["char"], 2, cv2.LINE_AA,
                )

    def on_key(self, key):
        if key == ord("s"):
            self._palette_idx = (self._palette_idx + 1) % len(PALETTE_NAMES)
            return f"typography palette: {PALETTE_NAMES[self._palette_idx]}"
        return None

    def hud_text(self):
        return f"palette: {PALETTE_NAMES[self._palette_idx]} [s]cycle"
