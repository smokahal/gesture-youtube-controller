"""Tests for the rule-based gesture classifier.

These run entirely on synthetic landmarks, so they need no camera and no hand.
The important ones are the invariance tests: they are what justify using
distance ratios instead of the usual `tip.y < pip.y` rule.
"""

from __future__ import annotations

import pytest

import synthetic_hands as sh
from config import Gesture
from gesture_classifier import GestureClassifier
from hand_detector import HandFrame

ROTATIONS = list(range(0, 360, 15))
SCALES = [0.4, 0.7, 1.0, 1.5, 2.2]

POSES = [
    ("open palm", sh.OPEN_PALM),
    ("fist", sh.FIST),
    ("thumb only", sh.THUMB_ONLY),
    ("index only", sh.INDEX_ONLY),
    ("peace", sh.PEACE),
    ("L shape", sh.L_SHAPE),
]


def classify(fingers, rotation=0.0, scale=1.0):
    """Classify a synthetic pose with a fresh classifier."""
    hand = HandFrame(
        landmarks=sh.build(fingers, rotation, scale),
        handedness="Right",
        score=1.0,
    )
    return GestureClassifier().classify(hand)


@pytest.mark.parametrize("name,fingers", POSES)
def test_finger_states_are_detected(name, fingers):
    """Each digit's extended/curled state is read correctly."""
    assert classify(fingers).fingers == fingers


@pytest.mark.parametrize("name,fingers", POSES)
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_finger_states_survive_rotation(name, fingers, rotation):
    """Rotating the hand must not change which fingers are considered extended.

    This is the property the y-coordinate rule does not have: at 90 degrees it
    reports every finger as curled.
    """
    assert classify(fingers, rotation=rotation).fingers == fingers


@pytest.mark.parametrize("name,fingers", POSES)
@pytest.mark.parametrize("scale", SCALES)
def test_finger_states_survive_scale(name, fingers, scale):
    """Moving nearer to or further from the camera must not change the result."""
    assert classify(fingers, scale=scale).fingers == fingers


def test_open_palm_and_fist_are_rotation_invariant():
    """Poses with no directional meaning keep their label at every angle."""
    for rotation in ROTATIONS:
        assert classify(sh.OPEN_PALM, rotation).label is Gesture.OPEN_PALM
        assert classify(sh.FIST, rotation).label is Gesture.FIST


def test_peace_is_recognised():
    """Index and middle extended is the peace sign."""
    assert classify(sh.PEACE).label is Gesture.PEACE


@pytest.mark.parametrize("rotation", [0, 20, 40, 320, 340])
def test_peace_survives_a_tilted_hand(rotation):
    """Peace has no directional meaning, so a tilted hand still counts."""
    assert classify(sh.PEACE, rotation).label is Gesture.PEACE


def test_l_shape_is_recognised():
    """Thumb and index extended, index upright, is an L."""
    assert classify(sh.L_SHAPE).label is Gesture.L_SHAPE


def test_pointing_with_the_thumb_out_is_not_an_l_shape():
    """Regression: reported from live use.

    People stick their thumb out while pointing, so thumb-plus-index alone was
    matching an L and firing a seek command whenever the user pointed sideways.
    The L needs the index finger upright.
    """
    assert classify(sh.L_SHAPE, 270).label is Gesture.UNKNOWN
    assert classify(sh.L_SHAPE, 90).label is Gesture.UNKNOWN


def test_index_up_without_a_thumb_is_not_an_l_shape():
    """The thumb is what makes it an L."""
    assert classify(sh.INDEX_ONLY, 0).label is Gesture.UNKNOWN


def test_a_lone_index_finger_means_nothing():
    """Pointing was dropped as a gesture; only L and peace seek."""
    for rotation in (0, 90, 180, 270):
        assert classify(sh.INDEX_ONLY, rotation).label is Gesture.UNKNOWN


def test_unmapped_patterns_are_unknown():
    """Patterns with no command must not be rounded to the nearest gesture."""
    assert classify((False, False, False, True, True)).label is Gesture.UNKNOWN
    assert classify((False, True, True, True, False)).label is Gesture.UNKNOWN
    assert classify((False, True, False, False, True)).label is Gesture.UNKNOWN


def test_no_hand_returns_unknown_and_resets():
    """A missing hand yields UNKNOWN and clears the latched finger states."""
    classifier = GestureClassifier()
    hand = HandFrame(landmarks=sh.build(sh.OPEN_PALM), handedness="Right", score=1.0)

    assert classifier.classify(hand).label is Gesture.OPEN_PALM

    result = classifier.classify(None)
    assert result.label is Gesture.UNKNOWN
    assert result.fingers == (False,) * 5


def test_hysteresis_holds_state_inside_the_dead_band():
    """A digit sitting on the boundary keeps its previous state.

    Built by blending an extended and a curled index finger until the distance
    ratio lands inside the dead band, then checking the answer depends on which
    state the classifier was already in.
    """
    extended = sh.build(sh.OPEN_PALM)
    curled = sh.build(sh.FIST)
    midpoint = (extended + curled) / 2.0
    borderline = HandFrame(landmarks=midpoint, handedness="Right", score=1.0)

    from_open = GestureClassifier()
    from_open.classify(HandFrame(extended, "Right", 1.0))
    settled_open = from_open.classify(borderline).fingers

    from_fist = GestureClassifier()
    from_fist.classify(HandFrame(curled, "Right", 1.0))
    settled_fist = from_fist.classify(borderline).fingers

    # At least one digit must resolve differently depending on history --
    # otherwise the dead band is doing nothing.
    assert settled_open != settled_fist


def test_every_gesture_except_unknown_has_an_action():
    """The gesture enum and the action map must not drift apart."""
    import config

    mapped = set(config.GESTURE_ACTIONS)
    all_gestures = set(Gesture) - {Gesture.UNKNOWN}
    assert mapped == all_gestures
