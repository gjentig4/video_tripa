import cv2
import numpy as np
from scipy.spatial import Delaunay

import mediapipe as mp

from .base import Style

HandLandmarksConnections = mp.tasks.vision.HandLandmarksConnections
CONNECTIONS = [(c.start, c.end) for c in HandLandmarksConnections.HAND_CONNECTIONS]
NODE_LABELS = [f"node_{i:02d}" for i in range(21)]

PALETTE = {
    "node": (0, 255, 255),
    "label": (200, 200, 200),
    "edge": (255, 180, 0),
    "tri": (80, 40, 0),
}


def _draw_delaunay(frame, pts, color, thickness=1):
    if len(pts) < 3:
        return
    try:
        tri = Delaunay(pts)
    except Exception:
        return
    for simplex in tri.simplices:
        cv2.polylines(frame, [pts[simplex]], True, color, thickness, cv2.LINE_AA)


class NetworkOverlay(Style):
    name = "network"
    draws_on_camera = True

    def draw(self, frame, all_hands_pts):
        for pts in all_hands_pts:
            _draw_delaunay(frame, pts, PALETTE["tri"])

            for i, j in CONNECTIONS:
                cv2.line(frame, tuple(pts[i]), tuple(pts[j]), PALETTE["edge"], 1, cv2.LINE_AA)

            for idx, pt in enumerate(pts):
                cv2.circle(frame, tuple(pt), 5, PALETTE["node"], -1, cv2.LINE_AA)
                cv2.putText(
                    frame, NODE_LABELS[idx], (pt[0] + 8, pt[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, PALETTE["label"], 1, cv2.LINE_AA,
                )
