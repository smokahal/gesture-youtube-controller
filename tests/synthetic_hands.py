"""Builds fake 21-landmark hands so the classifier can be tested without a camera.

Coordinates follow MediaPipe's convention: normalized to [0, 1], y growing
downward. The template below is an upright hand with the palm facing the camera;
`build()` folds whichever digits should be curled and can rotate the whole hand
about the wrist.
"""

from __future__ import annotations

import numpy as np

# Landmark positions for an upright hand with every digit extended.
_EXTENDED: dict[int, tuple[float, float]] = {
    0: (0.50, 0.90),                                        # wrist
    1: (0.44, 0.84), 2: (0.38, 0.78), 3: (0.33, 0.72), 4: (0.28, 0.66),   # thumb
    5: (0.42, 0.58), 6: (0.41, 0.47), 7: (0.40, 0.39), 8: (0.39, 0.32),   # index
    9: (0.50, 0.56), 10: (0.50, 0.44), 11: (0.50, 0.36), 12: (0.50, 0.29),  # middle
    13: (0.58, 0.58), 14: (0.58, 0.46), 15: (0.59, 0.38), 16: (0.60, 0.32),  # ring
    17: (0.66, 0.62), 18: (0.66, 0.52), 19: (0.68, 0.46), 20: (0.69, 0.41),  # pinky
}

# Where the moving joints sit when a digit is folded. The thumb crosses the palm;
# the fingers fold their tips back down toward their own knuckles.
_CURLED: dict[int, tuple[float, float]] = {
    3: (0.42, 0.74), 4: (0.48, 0.72),                       # thumb
    6: (0.42, 0.48), 7: (0.43, 0.54), 8: (0.42, 0.58),      # index
    10: (0.50, 0.46), 11: (0.51, 0.52), 12: (0.50, 0.56),   # middle
    14: (0.58, 0.48), 15: (0.57, 0.54), 16: (0.58, 0.58),   # ring
    18: (0.66, 0.53), 19: (0.65, 0.58), 20: (0.66, 0.62),   # pinky
}

# Which landmarks each digit owns, in (thumb, index, middle, ring, pinky) order.
_DIGIT_LANDMARKS: tuple[tuple[int, ...], ...] = (
    (3, 4),
    (6, 7, 8),
    (10, 11, 12),
    (14, 15, 16),
    (18, 19, 20),
)

WRIST_XY = _EXTENDED[0]


def build(
    fingers: tuple[bool, bool, bool, bool, bool],
    rotation_degrees: float = 0.0,
    scale: float = 1.0,
    overrides: dict[int, tuple[float, float]] | None = None,
) -> np.ndarray:
    """Return a (21, 3) landmark array for the requested pose.

    Args:
        fingers: Which digits are extended, as (thumb, index, middle, ring, pinky).
        rotation_degrees: Rotation about the wrist. Positive values turn the hand
            clockwise on screen, since y grows downward.
        scale: Multiplier about the wrist, simulating distance from the camera.
        overrides: Landmark positions to force after folding, for poses the
            extended/curled templates alone cannot express.

    Returns:
        A (21, 3) float32 array. The z column is zero; the classifier ignores it.
    """
    points = {index: np.array(xy, dtype=np.float64) for index, xy in _EXTENDED.items()}

    for digit, is_extended in enumerate(fingers):
        if not is_extended:
            for landmark in _DIGIT_LANDMARKS[digit]:
                points[landmark] = np.array(_CURLED[landmark], dtype=np.float64)

    for landmark, xy in (overrides or {}).items():
        points[landmark] = np.array(xy, dtype=np.float64)

    array = np.stack([points[i] for i in range(21)])

    wrist = np.array(WRIST_XY, dtype=np.float64)
    array = (array - wrist) * scale

    if rotation_degrees:
        theta = np.radians(rotation_degrees)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        array = array @ rotation.T

    array = array + wrist
    return np.hstack([array, np.zeros((21, 1))]).astype(np.float32)


OPEN_PALM = (True, True, True, True, True)
FIST = (False, False, False, False, False)
THUMB_ONLY = (True, False, False, False, False)
INDEX_ONLY = (False, True, False, False, False)
PEACE = (False, True, True, False, False)
L_SHAPE = (True, True, False, False, False)


# A deliberate thumbs-up: fist closed, thumb raised clear above the folded
# fingertips. The default extended-thumb template is a relaxed, splayed thumb
# (right for an open palm) and sits *below* the folded fingertips, so it cannot
# stand in for this pose.
_THUMB_RAISED: dict[int, tuple[float, float]] = {
    1: (0.45, 0.78), 2: (0.41, 0.62), 3: (0.38, 0.52), 4: (0.36, 0.42),
}

# The real-world false positive: a closed fist whose thumb rests alongside the
# curled fingers. The thumb is straight enough to read as extended, but its tip
# is level with the fingertips rather than clear of them.
_THUMB_ALONGSIDE: dict[int, tuple[float, float]] = {
    1: (0.44, 0.84), 2: (0.42, 0.78), 3: (0.40, 0.70), 4: (0.36, 0.62),
}


def build_thumbs_up(rotation_degrees: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """Return a genuine thumbs-up: closed fist, thumb raised clear of it."""
    return build(FIST, rotation_degrees, scale, overrides=_THUMB_RAISED)


def build_fist_thumb_alongside(
    rotation_degrees: float = 0.0, scale: float = 1.0
) -> np.ndarray:
    """Return a fist whose thumb rests alongside the curled fingers.

    This is the pose that used to be misreported as thumbs-up.
    """
    return build(FIST, rotation_degrees, scale, overrides=_THUMB_ALONGSIDE)


def build_blend(
    progress: tuple[float, float, float, float, float],
    rotation_degrees: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """Return a hand with each digit part-way between curled and extended.

    Args:
        progress: Per-digit position from 0.0 (fully curled) to 1.0 (fully
            extended), in (thumb, index, middle, ring, pinky) order.
        rotation_degrees: Rotation about the wrist.
        scale: Multiplier about the wrist.

    Returns:
        A (21, 3) float32 landmark array.

    Interpolating rather than switching between discrete poses matters for
    testing transitions: discrete poses would hold perfectly still between
    switches, reporting zero motion and letting the stillness gate pass when a
    real hand would be moving.
    """
    points = {index: np.array(xy, dtype=np.float64) for index, xy in _EXTENDED.items()}

    for digit, amount in enumerate(progress):
        amount = min(1.0, max(0.0, amount))
        for landmark in _DIGIT_LANDMARKS[digit]:
            curled = np.array(_CURLED[landmark], dtype=np.float64)
            extended = np.array(_EXTENDED[landmark], dtype=np.float64)
            points[landmark] = curled + (extended - curled) * amount

    array = np.stack([points[i] for i in range(21)])
    wrist = np.array(WRIST_XY, dtype=np.float64)
    array = (array - wrist) * scale

    if rotation_degrees:
        theta = np.radians(rotation_degrees)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        array = array @ rotation.T

    return np.hstack([array + wrist, np.zeros((21, 1))]).astype(np.float32)


def fist_to_palm(
    duration: float = 0.8,
    fps: float = 30.0,
    stagger: float = 0.18,
) -> list[tuple[float, np.ndarray]]:
    """Generate a fist opening into a palm, one finger slightly after the next.

    This is the sequence the state machine has to survive. Opening the fingers
    in a staggered order means the hand genuinely passes through an index-only
    pose and then an index-plus-middle pose -- the shapes that mean "forward"
    and, previously, "back".

    Args:
        duration: Seconds the whole movement takes.
        fps: Frames per second to sample at.
        stagger: Delay between each finger starting to open, as a fraction of
            the total duration.

    Returns:
        (timestamp, landmarks) pairs.
    """
    frames: list[tuple[float, np.ndarray]] = []
    count = max(2, int(duration * fps))
    # Thumb last: it is the slowest digit to open in a real hand.
    order = (4, 0, 1, 2, 3)  # thumb, index, middle, ring, pinky -> start offsets

    for step in range(count):
        fraction = step / (count - 1)
        progress = []
        for digit in range(5):
            start = order[digit] * stagger
            span = max(1e-6, 1.0 - start)
            progress.append((fraction - start) / span)
        frames.append((step / fps, build_blend(tuple(progress))))

    return frames
