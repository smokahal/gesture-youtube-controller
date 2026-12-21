"""Drawing helpers for the preview window.

Purely presentational -- nothing here influences detection or classification.
"""

from __future__ import annotations

import cv2
import numpy as np

import config
from command_dispatcher import CommandDispatcher
from gesture_classifier import GestureResult
from hand_detector import HAND_CONNECTIONS, HandFrame


def to_pixels(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalized landmark coordinates to integer pixel coordinates.

    Args:
        landmarks: (21, 3) array of normalized coordinates.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        (21, 2) integer array of (x, y) pixel positions.
    """
    scaled = landmarks[:, :2] * np.array([width, height], dtype=np.float32)
    return scaled.astype(np.int32)


def draw_hand(frame: np.ndarray, hand: HandFrame) -> None:
    """Draw the hand skeleton and its 21 landmarks onto the frame in place."""
    height, width = frame.shape[:2]
    points = to_pixels(hand.landmarks, width, height)

    for start, end in HAND_CONNECTIONS:
        cv2.line(
            frame,
            tuple(points[start]),
            tuple(points[end]),
            config.COLOR_CONNECTION,
            config.CONNECTION_THICKNESS,
            lineType=cv2.LINE_AA,
        )

    for x, y in points:
        cv2.circle(
            frame,
            (int(x), int(y)),
            config.LANDMARK_RADIUS,
            config.COLOR_LANDMARK,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )


def draw_text_lines(
    frame: np.ndarray,
    lines: list[tuple[str, tuple[int, int, int]]],
) -> None:
    """Draw a stack of coloured text lines in the top-left corner, in place.

    Args:
        frame: Image to draw on.
        lines: (text, BGR colour) pairs, rendered top to bottom.
    """
    y = config.TEXT_MARGIN + config.TEXT_LINE_HEIGHT
    for text, color in lines:
        cv2.putText(
            frame,
            text,
            (config.TEXT_MARGIN, y),
            config.FONT,
            config.FONT_SCALE,
            color,
            config.FONT_THICKNESS,
            lineType=cv2.LINE_AA,
        )
        y += config.TEXT_LINE_HEIGHT


def draw_bar(
    frame: np.ndarray,
    top_left: tuple[int, int],
    fraction: float,
    color: tuple[int, int, int],
) -> None:
    """Draw a horizontal progress bar filled to `fraction` (0.0 to 1.0)."""
    x, y = top_left
    width, height = config.BAR_WIDTH, config.BAR_HEIGHT
    cv2.rectangle(frame, (x, y), (x + width, y + height), config.COLOR_BAR_BG, -1)

    filled = int(width * min(1.0, max(0.0, fraction)))
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + height), color, -1)


def draw_legend(
    frame: np.ndarray,
    active: config.Gesture | None = None,
) -> None:
    """Draw the gesture reference in the bottom-left corner, in place.

    Args:
        frame: Image to draw on.
        active: Gesture to highlight, if one is currently recognised.

    The list is built from GESTURE_ACTIONS rather than written out, so adding a
    gesture updates the on-screen help automatically.
    """
    height = frame.shape[0]
    entries = list(config.GESTURE_ACTIONS.items())
    top = (
        height
        - config.LEGEND_BOTTOM_MARGIN
        - config.LEGEND_LINE_HEIGHT * len(entries)
    )

    for row, (gesture, action) in enumerate(entries):
        y = top + config.LEGEND_LINE_HEIGHT * (row + 1)
        highlighted = gesture is active
        color = config.COLOR_GESTURE if highlighted else config.COLOR_TEXT_DIM

        for text, x_offset in (
            (gesture.value, 0),
            (action.name, config.LEGEND_ACTION_COLUMN),
        ):
            cv2.putText(
                frame,
                text,
                (config.TEXT_MARGIN + x_offset, y),
                config.FONT,
                config.LEGEND_FONT_SCALE,
                color,
                config.FONT_THICKNESS,
                lineType=cv2.LINE_AA,
            )


def render(
    frame: np.ndarray,
    hand: HandFrame | None,
    gesture: GestureResult | None,
    fps: float,
    dispatcher: CommandDispatcher | None = None,
) -> np.ndarray:
    """Draw the full overlay for one frame.

    Args:
        frame: BGR frame, already mirrored if mirroring is enabled.
        hand: The detected hand, or None.
        gesture: The classifier verdict, or None if classification is disabled.
        fps: Current smoothed frames per second.
        dispatcher: State machine, used to show whether the hand is being held
            still enough for the pose to count.

    Returns:
        The same frame, annotated in place and returned for convenience.
    """
    if hand is not None:
        draw_hand(frame, hand)
        status = f"Hand: {hand.handedness} ({hand.score:.2f})"
        status_color = config.COLOR_TEXT
    else:
        status = "Hand: none"
        status_color = config.COLOR_TEXT_DIM

    lines = [
        (f"FPS: {fps:5.1f}", config.COLOR_TEXT),
        (status, status_color),
    ]

    if gesture is not None:
        recognised = gesture.label is not config.Gesture.UNKNOWN
        lines.append(
            (
                f"Gesture: {gesture.label.value}",
                config.COLOR_GESTURE if recognised else config.COLOR_TEXT_DIM,
            )
        )
        lines.append(
            (f"Fingers: {gesture.describe_fingers()}", config.COLOR_TEXT_DIM)
        )

        if gesture.hand_present and gesture.motion is not None:
            still = gesture.motion <= config.MOTION_MAX
            lines.append((
                f"Motion: {gesture.motion:.3f} ({'still' if still else 'moving'})",
                config.COLOR_TEXT_DIM if still else config.COLOR_WARN,
            ))

        action = config.GESTURE_ACTIONS.get(gesture.label)
        if action is not None:
            lines.append((f"Would send: {action.name}", config.COLOR_GESTURE))

    bar: tuple[str, float, tuple[int, int, int]] | None = None

    if dispatcher is not None:
        if dispatcher.cooldown_fraction > 0.0:
            bar = ("Cooldown", dispatcher.cooldown_fraction, config.COLOR_WARN)
        elif gesture is not None and gesture.label in config.GESTURE_ACTIONS:
            bar = ("Holding", dispatcher.progress_fraction, config.COLOR_GESTURE)

        recent = dispatcher.last_action
        if (
            recent is not None
            and dispatcher.seconds_since_last_action
            < config.LAST_COMMAND_FADE_SECONDS
        ):
            lines.append((f"Sent: {recent.name}", config.COLOR_GESTURE))

    if config.SHOW_LEGEND:
        draw_legend(frame, gesture.label if gesture is not None else None)

    lines.append(("q or Esc to quit", config.COLOR_TEXT_DIM))

    # The bar's label goes last so the bar itself can sit below every line
    # without covering one of them.
    if bar is not None:
        lines.append((bar[0], config.COLOR_TEXT_DIM))

    draw_text_lines(frame, lines)

    if bar is not None:
        baseline = config.TEXT_MARGIN + config.TEXT_LINE_HEIGHT * len(lines)
        draw_bar(
            frame,
            (config.TEXT_MARGIN, baseline + config.BAR_GAP),
            bar[1],
            bar[2],
        )

    return frame
