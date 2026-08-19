import numpy as np


class Style:
    """Base class for visual styles."""

    name = "base"
    draws_on_camera = True  # if False, style provides its own background

    def draw(self, frame, all_hands_pts):
        """Draw onto frame given a list of hand point arrays (each Nx2 int)."""
        raise NotImplementedError

    def clear(self):
        """Reset any persistent state (trails, history, etc.)."""
        pass

    def on_key(self, key):
        """Handle style-specific keys. Return a status string or None."""
        return None

    def hud_text(self):
        """Extra HUD info for this style."""
        return ""
