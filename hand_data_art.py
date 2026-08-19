"""
Hand Data Art — real-time hand landmark visualization + sample-based beat engine.

Styles (press key to switch):
  1 — Network overlay (nodes, labels, Delaunay on webcam)
  2 — Typography (characters at landmarks)
  3 — Light painting (Picasso long-exposure glow trails)

Sound (Incredibox-style loop layering):
  Left hand fingers  → drum layers  (1=kick 2=+hat 3=+clap 4=+perc)
  Right hand fingers → melody layers (1=bass 2=+synth 3=+vocal)
  [ / ] — switch sample kit
  n — toggle sound on/off

Style-specific:
  s — cycle color scheme / palette
  +/- — adjust trail fade (light painting)
  c — clear trails / canvas
  t/i/m/r/p — toggle fingers (light painting)

  q — Quit
"""

import os

import cv2
import mediapipe as mp
import numpy as np

from styles import NetworkOverlay, Typography, LightPainting
from sound import SoundEngine

# ── MediaPipe setup ──────────────────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def landmarks_to_pixels(hand_landmarks, w, h):
    pts = []
    for lm in hand_landmarks:
        pts.append((int(lm.x * w), int(lm.y * h)))
    return np.array(pts, dtype=np.int32)


def _finger_status(fingers, labels):
    """Show which fingers/layers are active: kick:ON hat:-- clap:-- perc:ON"""
    return " ".join(
        f"{l}" if on else f"({l})"
        for on, l in zip(fingers, labels)
    )


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam")
        landmarker.close()
        return

    # Window at ~1/4 screen size
    cv2.namedWindow("Hand Data Art", cv2.WINDOW_NORMAL)
    cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cv2.resizeWindow("Hand Data Art", cap_w // 2, cap_h // 2)

    # Styles
    styles = {
        ord("1"): NetworkOverlay(),
        ord("2"): Typography(),
        ord("3"): LightPainting(),
    }
    style = styles[ord("3")]

    # Sound
    audio = SoundEngine()
    audio.start()

    print("\nHand Data Art + Sound")
    print("  1/2/3 — switch visual style")
    print("  Left hand fingers  → drums (kick, +hat, +clap, +perc)")
    print("  Right hand fingers → melody (bass, +synth, +vocal)")
    print("  [ / ] — switch kit | n — toggle sound | q — quit")

    frame_ts = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Detect hands
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = landmarker.detect_for_video(mp_image, timestamp_ms=frame_ts)
            frame_ts += 33

            # Separate left / right hands
            # Mirror flip: MediaPipe "Left" = user's right hand, "Right" = user's left
            all_hands = []
            left_hand = None
            right_hand = None

            if results.hand_landmarks and results.handedness:
                for hand_lms, handed in zip(results.hand_landmarks, results.handedness):
                    all_hands.append(landmarks_to_pixels(hand_lms, w, h))
                    label = handed[0].category_name
                    if label == "Right":   # user's left hand (mirrored)
                        left_hand = hand_lms
                    else:                  # "Left" = user's right hand (mirrored)
                        right_hand = hand_lms

            # Feed hands to sound engine
            audio.update_hands(left_hand, right_hand)

            # Draw visuals
            style.draw(frame, all_hands)

            # HUD line 1: style info
            extra = style.hud_text()
            line1 = f"{style.name}  |  {extra}" if extra else style.name
            cv2.putText(frame, line1, (10, h - 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)

            # HUD line 2: sound layers + kit
            if audio.enabled:
                L = _finger_status(audio.left_fingers, ["kick", "hat", "clap", "perc"])
                R = _finger_status(audio.right_fingers, ["bass", "synth", "vox", ""])
                snd = f"L:[{L}] R:[{R}] kit:{audio.kit_name}"
            else:
                snd = "sound:OFF"
            cv2.putText(frame, snd, (10, h - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)

            # HUD line 3: keys
            line3 = "[1-3]style [n]sound [arrows]kit [q]quit"
            cv2.putText(frame, line3, (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1, cv2.LINE_AA)

            cv2.imshow("Hand Data Art", frame)

            # Keys — use waitKeyEx for full key codes (arrow keys)
            raw_key = cv2.waitKeyEx(1)
            key = raw_key & 0xFF

            # Arrow key codes vary by platform; check both full and masked
            is_right = raw_key in (63235, 65363, 3, 83) or key == ord("]")
            is_left = raw_key in (63234, 65361, 2, 81) or key == ord("[")

            if raw_key != -1 and raw_key != 255:
                print(f"[debug] raw_key={raw_key} key={key}")

            if key == ord("q"):
                break
            elif is_right:
                msg = audio.switch_kit(1)
                if msg:
                    print(msg)
            elif is_left:
                msg = audio.switch_kit(-1)
                if msg:
                    print(msg)
            elif key in styles:
                style = styles[key]
                style.clear()
                print(f"Style: {style.name}")
            elif key == ord("n"):
                state = audio.toggle()
                print(f"Sound: {'ON' if state else 'OFF'}")
            elif raw_key != -1:
                msg = style.on_key(key)
                if msg:
                    print(msg)
    finally:
        audio.stop()
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
