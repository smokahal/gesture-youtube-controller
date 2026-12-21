"""Tests for the debouncing state machine.

These are the tests that would otherwise have to be done by waving at a webcam
and counting what happens. Driving the classifier and dispatcher from generated
landmark sequences makes the awkward cases -- a slow fist-to-palm transition, a
pose held for three seconds -- repeatable.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import config
import synthetic_hands as sh
from command_dispatcher import CommandDispatcher
from gesture_classifier import GestureClassifier
from hand_detector import HandFrame

FPS = 30.0
SEEK_COMMANDS = {"forward 10s", "back 10s"}


def feed(frames):
    """Run (timestamp, landmarks-or-None) frames through the full pipeline.

    Returns:
        The list of command names that fired, in order.
    """
    fired: list[str] = []
    classifier = GestureClassifier()
    dispatcher = CommandDispatcher(lambda action: fired.append(action.name))

    previous = frames[0][0]
    for timestamp, points in frames:
        dt = max(0.0, timestamp - previous)
        previous = timestamp
        hand = None if points is None else HandFrame(points, "Right", 1.0)
        dispatcher.update(classifier.classify(hand), dt)

    return fired


def hold(points, seconds, start=0.0, jitter=0.0015, seed=0):
    """Return frames holding one pose, with a little tracking noise.

    Real landmarks are never perfectly still, so a test that holds a pose
    *exactly* still would be easier to pass than reality.
    """
    rng = np.random.default_rng(seed)
    count = max(1, int(seconds * FPS))
    return [
        (start + i / FPS, (points + rng.normal(0, jitter, points.shape)).astype(np.float32))
        for i in range(count)
    ]


def absent(seconds, start=0.0):
    """Return frames with no hand detected."""
    return [(start + i / FPS, None) for i in range(max(1, int(seconds * FPS)))]


def rotate(frames, degrees):
    """Rotate every frame's landmarks about the wrist."""
    theta = np.radians(degrees)
    matrix = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    rotated = []
    for timestamp, points in frames:
        wrist = points[0, :2].copy()
        xy = (points[:, :2] - wrist) @ matrix.T + wrist
        rotated.append(
            (timestamp, np.hstack([xy, np.zeros((21, 1))]).astype(np.float32))
        )
    return rotated


def shift(frames, offset):
    """Move a frame list forward in time."""
    return [(t + offset, p) for t, p in frames]


# --- the transition problem --------------------------------------------------


def test_transition_passes_through_the_peace_pose():
    """Guard the guard: the transition must really contain the risky pose.

    Peace is index-plus-middle, which is exactly a shape the hand makes on its
    way from a fist to an open palm. If the generated movement never produced
    it, the test below would pass for the wrong reason.
    """
    classifier = GestureClassifier()
    labels = {
        classifier.classify(HandFrame(points, "Right", 1.0)).label
        for _, points in sh.fist_to_palm(0.8, FPS)
    }
    assert config.Gesture.PEACE in labels


def test_fist_to_palm_never_produces_an_l_shape():
    """The L shape must not appear while a fist opens into a palm.

    That is why it was chosen over a second pointing pose: the thumb is the
    last digit to open, so thumb-plus-index alone never occurs on the way.
    """
    classifier = GestureClassifier()
    labels = {
        classifier.classify(HandFrame(points, "Right", 1.0)).label
        for _, points in sh.fist_to_palm(0.8, FPS)
    }
    assert config.Gesture.L_SHAPE not in labels


def test_held_pose_fires_exactly_once():
    """Holding a pose for three seconds must produce a single command."""
    fired = feed(hold(sh.build(sh.OPEN_PALM), seconds=3.0))
    assert fired == ["play / pause"]


def test_moving_hand_never_fires():
    """A hand swept across the frame is not holding a pose."""
    base = sh.build(sh.OPEN_PALM)
    frames = []
    for i in range(90):
        drift = np.zeros_like(base)
        drift[:, 0] = 0.02 * i  # well above the stillness threshold
        frames.append((i / FPS, (base + drift).astype(np.float32)))
    assert feed(frames) == []


# --- re-arm and absence ------------------------------------------------------


def test_repeating_a_gesture_requires_something_else_first():
    """The same pose held continuously cannot fire twice."""
    palm = sh.build(sh.OPEN_PALM)
    fired = feed(hold(palm, 2.0) + shift(hold(palm, 2.0, seed=1), 2.0))
    assert fired == ["play / pause"]


def test_a_different_gesture_re_arms_the_previous_one():
    """Palm, fist, palm gives three commands."""
    palm = sh.build(sh.OPEN_PALM)
    fist = sh.build(sh.FIST)
    frames = (
        hold(palm, 1.5)
        + shift(hold(fist, 1.5, seed=1), 1.5)
        + shift(hold(palm, 1.5, seed=2), 3.0)
    )
    assert feed(frames) == ["play / pause", "mute", "play / pause"]


def test_dropping_the_hand_re_arms_the_same_gesture():
    """Drop your hand and raise it again to repeat a command."""
    palm = sh.build(sh.OPEN_PALM)
    frames = (
        hold(palm, 1.5)
        + shift(absent(0.6), 1.5)
        + shift(hold(palm, 1.5, seed=1), 2.1)
    )
    assert feed(frames) == ["play / pause", "play / pause"]


def test_a_brief_absence_does_not_re_arm():
    """A single dropped frame is a tracking glitch, not a deliberate reset."""
    palm = sh.build(sh.OPEN_PALM)
    frames = (
        hold(palm, 1.5)
        + shift(absent(0.05), 1.5)
        + shift(hold(palm, 1.5, seed=1), 1.55)
    )
    assert feed(frames) == ["play / pause"]


def test_repeatable_gesture_fires_more_than_once_while_held():
    """Volume steps repeat while held, unlike play/pause."""
    fired = feed(hold(sh.build_thumbs_up(), seconds=3.0))
    assert fired.count("volume up") > 1


def test_cooldown_spaces_repeat_commands_out():
    """Even a repeatable gesture is limited by its cooldown."""
    seconds = 3.0
    fired = feed(hold(sh.build_thumbs_up(), seconds=seconds))
    ceiling = seconds / config.REPEAT_COOLDOWN_SECONDS + 1
    assert len(fired) <= ceiling


# --- recording round trip ----------------------------------------------------


def test_recorded_session_replays_identically(tmp_path):
    """A recording must reproduce the exact commands of the live run."""
    import main

    frames = hold(sh.build(sh.OPEN_PALM), 1.5) + shift(absent(0.6), 1.5)
    live = feed(frames)

    path = tmp_path / "session.jsonl"
    with main.SessionRecorder(str(path)) as recorder:
        for timestamp, points in frames:
            hand = None if points is None else HandFrame(points, "Right", 1.0)
            recorder.write(timestamp, hand)

    loaded = main.load_session(str(path))
    assert len(loaded) == len(frames)

    replayed = feed(
        [(t, None if h is None else h.landmarks) for t, h in loaded]
    )
    assert replayed == live


def test_recording_survives_frames_with_no_hand(tmp_path):
    """Absent frames must round-trip as None, not as a zeroed hand."""
    import main

    path = tmp_path / "gap.jsonl"
    with main.SessionRecorder(str(path)) as recorder:
        recorder.write(0.0, None)
        recorder.write(0.1, HandFrame(sh.build(sh.FIST), "Left", 0.9))

    loaded = main.load_session(str(path))
    assert loaded[0][1] is None
    assert loaded[1][1] is not None
    assert loaded[1][1].handedness == "Left"
    assert loaded[1][1].landmarks.shape == (21, 3)


def test_recording_is_valid_json_lines(tmp_path):
    """Every line must parse on its own, so the file can be streamed."""
    import main

    path = tmp_path / "lines.jsonl"
    with main.SessionRecorder(str(path)) as recorder:
        recorder.write(0.0, HandFrame(sh.build(sh.OPEN_PALM), "Right", 1.0))
        recorder.write(0.033, None)

    for line in path.read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) == {"t", "hand"}


# --- what the overlay reads --------------------------------------------------


def test_last_action_starts_empty():
    """Nothing has fired yet, so there is nothing to show."""
    dispatcher = CommandDispatcher(lambda action: None)
    assert dispatcher.last_action is None


def test_last_action_is_recorded_and_ages():
    """After firing, the overlay can show what was sent and how long ago."""
    classifier = GestureClassifier()
    dispatcher = CommandDispatcher(lambda action: None)

    for timestamp, points in hold(sh.build(sh.OPEN_PALM), 1.0):
        dispatcher.update(
            classifier.classify(HandFrame(points, "Right", 1.0)), 1 / FPS
        )

    assert dispatcher.last_action is not None
    assert dispatcher.last_action.name == "play / pause"
    assert dispatcher.seconds_since_last_action > 0.0


def test_reset_clears_the_last_action():
    """A full reset should leave nothing on screen."""
    classifier = GestureClassifier()
    dispatcher = CommandDispatcher(lambda action: None)
    for _, points in hold(sh.build(sh.OPEN_PALM), 1.0):
        dispatcher.update(
            classifier.classify(HandFrame(points, "Right", 1.0)), 1 / FPS
        )

    dispatcher.reset()
    assert dispatcher.last_action is None
    assert dispatcher.seconds_since_last_action == 0.0


def test_progress_and_cooldown_stay_within_range():
    """Both fractions drive a progress bar, so they must never leave 0..1."""
    classifier = GestureClassifier()
    dispatcher = CommandDispatcher(lambda action: None)

    frames = hold(sh.build(sh.OPEN_PALM), 2.0) + shift(absent(1.0), 2.0)
    for _, points in frames:
        hand = None if points is None else HandFrame(points, "Right", 1.0)
        dispatcher.update(classifier.classify(hand), 1 / FPS)
        assert 0.0 <= dispatcher.progress_fraction <= 1.0
        assert 0.0 <= dispatcher.cooldown_fraction <= 1.0
