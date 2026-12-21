"""Thin wrapper around MediaPipe Hands (legacy solutions API).

This is the only module that imports mediapipe. Everything downstream works with
the plain `HandFrame` dataclass below, so swapping the detector out later does
not touch the classifier or the dispatcher.
"""

from __future__ import annotations

from dataclasses import dataclass

import mediapipe as mp
import numpy as np

import config

# Landmark indices, named so the rest of the codebase never uses bare integers.
WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

NUM_LANDMARKS = 21

HAND_CONNECTIONS: frozenset[tuple[int, int]] = frozenset(
    mp.solutions.hands.HAND_CONNECTIONS
)
"""Pairs of landmark indices forming the hand skeleton. Re-exported here so that
overlay.py can draw the skeleton without importing mediapipe itself."""


@dataclass(frozen=True)
class HandFrame:
    """One detected hand.

    Attributes:
        landmarks: (21, 3) array of normalized coordinates. x and y are in
            [0, 1] relative to the image; y grows downward. z is depth relative
            to the wrist and is not used by the classifier.
        handedness: "Left" or "Right", already corrected for mirroring.
        score: MediaPipe's confidence in the handedness call.
    """

    landmarks: np.ndarray
    handedness: str
    score: float


class HandDetector:
    """Detects a single hand and returns its landmarks."""

    def __init__(self) -> None:
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=config.STATIC_IMAGE_MODE,
            max_num_hands=config.MAX_NUM_HANDS,
            model_complexity=config.MODEL_COMPLEXITY,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

    def detect(self, frame_rgb: np.ndarray) -> HandFrame | None:
        """Run hand detection on one RGB frame.

        Args:
            frame_rgb: RGB image. If the frame was mirrored for display, it must
                already be mirrored here too, so that landmark coordinates line
                up with what the user sees.

        Returns:
            The detected hand, or None if no hand was found.
        """
        # Marking the array read-only lets MediaPipe skip an internal copy.
        frame_rgb.flags.writeable = False
        result = self._hands.process(frame_rgb)
        frame_rgb.flags.writeable = True

        if not result.multi_hand_landmarks:
            return None

        landmark_list = result.multi_hand_landmarks[0]
        points = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmark_list.landmark],
            dtype=np.float32,
        )

        handedness, score = self._read_handedness(result)
        return HandFrame(landmarks=points, handedness=handedness, score=score)

    @staticmethod
    def _read_handedness(result) -> tuple[str, float]:
        """Extract the left/right label, undoing the mirror flip if needed.

        MediaPipe assumes it is looking at an unmirrored image. We feed it the
        mirrored frame (so the preview reads like a mirror and the landmarks
        match what the user sees), which means its Left/Right label comes back
        inverted. Swap it here so callers always get the user's real hand.
        """
        if not result.multi_handedness:
            return "Unknown", 0.0

        classification = result.multi_handedness[0].classification[0]
        label = classification.label

        if config.MIRROR_PREVIEW:
            label = {"Left": "Right", "Right": "Left"}.get(label, label)

        return label, float(classification.score)

    def close(self) -> None:
        """Release the underlying MediaPipe graph."""
        self._hands.close()

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
