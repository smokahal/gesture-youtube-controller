"""Turns 21 hand landmarks into a gesture label using plain geometry.

This module is the one intended to be swapped for a machine-learning version
later. It depends only on `HandFrame` from hand_detector and thresholds from
config, and nothing downstream reads anything from it except `GestureResult`.

Why not the textbook `tip.y < pip.y` rule
-----------------------------------------
Comparing y coordinates only works while the hand is upright. Tilt it ninety
degrees and every finger reads as curled, because "above" stopped meaning
"extended". The rules here compare *distances to a reference point* instead,
which does not care how the hand is rotated, where it sits in frame, or how far
away it is:

    a digit is extended when its tip is further from the reference point
    than its own middle joint is

For the four fingers the reference is the wrist: curling a finger folds the tip
back toward the palm, so the tip ends up nearer the wrist than the knuckle is.
The thumb needs a different reference because it folds sideways across the palm
rather than curling toward the wrist, so it uses the base of the pinky. An
extended thumb swings away from that corner of the hand; a folded one crosses
toward it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import config
from hand_detector import (
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_IP,
    THUMB_TIP,
    WRIST,
    HandFrame,
)

FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

# (tip, middle joint, reference point) for each digit, in FINGER_NAMES order.
# The thumb measures against the base of the pinky; the rest against the wrist.
DIGIT_SPECS: tuple[tuple[int, int, int], ...] = (
    (THUMB_TIP, THUMB_IP, PINKY_MCP),
    (INDEX_TIP, INDEX_PIP, WRIST),
    (MIDDLE_TIP, MIDDLE_PIP, WRIST),
    (RING_TIP, RING_PIP, WRIST),
    (PINKY_TIP, PINKY_PIP, WRIST),
)


@dataclass(frozen=True)
class GestureResult:
    """The classifier's verdict for one frame.

    Attributes:
        label: The recognised gesture, or Gesture.UNKNOWN.
        fingers: Extended/curled for (thumb, index, middle, ring, pinky).
        hand_scale: Wrist-to-middle-knuckle distance, the unit every threshold
            in this module is expressed in.
        hand_present: Whether a hand was detected at all. Distinct from an
            UNKNOWN label, which means a hand *was* seen in an unrecognised
            pose -- the state machine treats the two differently.
        motion: Mean per-landmark movement since the previous frame, in
            hand-scale units, or None when there is no previous frame to
            compare against.
    """

    label: config.Gesture
    fingers: tuple[bool, ...] = field(default=(False,) * 5)
    hand_scale: float = 0.0
    hand_present: bool = False
    motion: float | None = None

    def describe_fingers(self) -> str:
        """Return a compact readout like "thumb index" listing extended digits."""
        up = [name for name, is_up in zip(FINGER_NAMES, self.fingers) if is_up]
        return " ".join(up) if up else "none"


def _distance(points: np.ndarray, a: int, b: int) -> float:
    """Euclidean distance between two landmarks, in normalized image units."""
    return float(np.linalg.norm(points[a, :2] - points[b, :2]))


def hand_scale(points: np.ndarray) -> float:
    """Return the wrist-to-middle-knuckle length.

    Every other threshold is divided by this, which is what makes the classifier
    behave the same whether the hand is close to the camera or far from it.
    """
    return max(_distance(points, WRIST, MIDDLE_MCP), config.MIN_HAND_SCALE)


class GestureClassifier:
    """Classifies static hand poses.

    Holds one piece of state: the latched extended/curled flag per digit, which
    implements the hysteresis that stops the label flickering. Call `reset()`
    whenever the hand disappears, so a new hand starts from a clean slate.
    """

    def __init__(self) -> None:
        self._extended: list[bool] = [False] * len(DIGIT_SPECS)
        self._previous: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the latched finger states and the previous frame."""
        self._extended = [False] * len(DIGIT_SPECS)
        self._previous = None

    def classify(self, hand: HandFrame | None) -> GestureResult:
        """Classify one frame.

        Args:
            hand: The detected hand, or None if no hand is in view.

        Returns:
            The gesture, the per-finger states, and the hand scale.
        """
        if hand is None:
            self.reset()
            return GestureResult(config.Gesture.UNKNOWN)

        points = hand.landmarks
        scale = hand_scale(points)
        motion = self._motion_since_last_frame(points, scale)
        fingers = self._update_fingers(points)
        label = self._label_for(points, fingers, scale)
        self._previous = points

        return GestureResult(
            label=label,
            fingers=fingers,
            hand_scale=scale,
            hand_present=True,
            motion=motion,
        )

    def _motion_since_last_frame(
        self, points: np.ndarray, scale: float
    ) -> float | None:
        """Return mean landmark movement since the last frame, in hand-scale units.

        Dividing by the hand scale keeps the number comparable whether the hand
        is near the camera or far from it, so one threshold works at any
        distance. Returns None on the first frame of a hand, which the state
        machine reads as "not yet known to be still".
        """
        if self._previous is None:
            return None

        displacement = np.linalg.norm(points[:, :2] - self._previous[:, :2], axis=1)
        return float(displacement.mean()) / scale

    def _update_fingers(self, points: np.ndarray) -> tuple[bool, ...]:
        """Update and return the latched extended/curled flag for each digit.

        The ratio is above 1 when the tip is further from the reference than the
        middle joint. Rather than testing against 1 exactly, the ratio must
        clear a dead band in whichever direction it is heading -- otherwise a
        digit resting on the boundary toggles every frame.
        """
        for index, (tip, joint, reference) in enumerate(DIGIT_SPECS):
            joint_distance = max(
                _distance(points, joint, reference), config.MIN_HAND_SCALE
            )
            ratio = _distance(points, tip, reference) / joint_distance

            if ratio > 1.0 + config.EXTENSION_HYSTERESIS:
                self._extended[index] = True
            elif ratio < 1.0 - config.EXTENSION_HYSTERESIS:
                self._extended[index] = False
            # Inside the dead band the previous state stands.

        return tuple(self._extended)

    def _label_for(
        self,
        points: np.ndarray,
        fingers: tuple[bool, ...],
        scale: float,
    ) -> config.Gesture:
        """Map a finger pattern to a gesture.

        Only a handful of the 32 possible patterns mean anything. Everything
        else is UNKNOWN on purpose: a half-formed pose should do nothing rather
        than be rounded to the nearest command.
        """
        thumb, index, middle, ring, pinky = fingers
        others_curled = not any((index, middle, ring, pinky))

        if all(fingers):
            return config.Gesture.OPEN_PALM

        if not thumb and others_curled:
            return config.Gesture.FIST

        if thumb and others_curled:
            return self._thumb_direction(points, scale)

        if index and middle and not ring and not pinky:
            # Thumb position is not part of the pose; ignoring it makes peace
            # work whether the thumb is tucked or resting out.
            return config.Gesture.PEACE

        if index and not any((middle, ring, pinky)):
            return self._index_pose(points, thumb)

        return config.Gesture.UNKNOWN

    @staticmethod
    def _thumb_direction(points: np.ndarray, scale: float) -> config.Gesture:
        """Split a thumb-only pose into thumbs-up, thumbs-down, or a plain fist.

        The thumb tip is compared against the other four fingertips rather than
        against the wrist. A closed fist sits entirely above the wrist, so a
        wrist reference reports "thumb is above the wrist" for an ordinary fist
        whose thumb happens to rest alongside the curled fingers -- which is the
        single most common misread of this gesture set. Against the fingertips
        the distinction is clean: a deliberate thumbs-up clears the fist, a
        resting thumb is level with it.

        Falling back to FIST rather than UNKNOWN is deliberate. Four curled
        fingers is what makes a fist; where the thumb happens to sit is
        incidental, so an ambiguous thumb should not stop mute from working.

        Using y here is legitimate in a way it is not for finger extension: the
        question is which way is up *in the world*, and gravity does not rotate
        with the hand.
        """
        tips_y = points[[INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP], 1]
        thumb_y = points[THUMB_TIP, 1]

        # y grows downward, so the highest fingertip has the smallest y.
        clearance_above = (float(tips_y.min()) - float(thumb_y)) / scale
        clearance_below = (float(thumb_y) - float(tips_y.max())) / scale

        if clearance_above > config.THUMB_CLEARANCE:
            return config.Gesture.THUMBS_UP
        if clearance_below > config.THUMB_CLEARANCE:
            return config.Gesture.THUMBS_DOWN
        return config.Gesture.FIST

    @staticmethod
    def _index_pose(points: np.ndarray, thumb: bool) -> config.Gesture:
        """Resolve a pose with only the index finger extended.

        With the thumb out and the index upright this is an L. Everything else
        -- index alone, or an index lying sideways -- means nothing.

        Requiring the index to be *upright* matters. People stick their thumb
        out while pointing, so accepting any thumb-plus-index shape made a
        sideways point register as an L and fire a seek command by accident.

        Direction comes from the finger's own vector (knuckle to tip), so this
        is still a static pose; nothing here looks at movement between frames.
        """
        if not thumb:
            return config.Gesture.UNKNOWN

        vector = points[INDEX_TIP, :2] - points[INDEX_MCP, :2]
        length = float(np.linalg.norm(vector))
        if length < config.MIN_HAND_SCALE:
            return config.Gesture.UNKNOWN

        horizontal = float(vector[0]) / length
        vertical = float(vector[1]) / length

        # y grows downward, so an upright finger has a negative vertical part.
        upright = abs(horizontal) <= config.POINT_DEADZONE and vertical < 0.0
        return config.Gesture.L_SHAPE if upright else config.Gesture.UNKNOWN
