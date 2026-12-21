"""Single source of truth for every tunable value in the project.

No other module may contain a magic number. If you want to change how the app
behaves, change it here.
"""

from dataclasses import dataclass
from enum import Enum

import cv2

# --- Camera ------------------------------------------------------------------

CAMERA_INDEX: int = 0
"""Default webcam index. Override with --camera N. Use --list-cameras to find it;
index 0 is not always the RGB camera (laptops often expose an IR camera too)."""

FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
"""640x480 is plenty for hand tracking and much faster than 1080p, which would
put the FPS target out of reach."""

CAPTURE_BACKEND: int = cv2.CAP_MSMF
"""Media Foundation.

The common advice is to force cv2.CAP_DSHOW on Windows. Measured on this
machine, that advice is wrong: DirectShow's auto-exposure settles on a ~100 ms
exposure and pins capture at 9.9 fps, at *every* resolution. Media Foundation
delivers 30 fps and also opens faster (0.45 s vs 0.66 s to first frame).

If you move this project to another machine and capture is slow, re-measure
before changing this -- the right backend is camera-specific.
"""

CAPTURE_FPS: int = 30

CAPTURE_BUFFER_SIZE: int = 1
"""Keep only the newest frame, so the app reacts to the hand's current position
rather than a queued one. Best effort: Media Foundation ignores this property."""

FRAME_WAIT_TIMEOUT: float = 5.0
"""Seconds the main loop waits for a new frame before declaring the camera dead."""

THREAD_JOIN_TIMEOUT: float = 1.0
"""Seconds to wait for the capture thread to finish on shutdown."""

BLACK_FRAME_MEAN: float = 8.0
BLACK_FRAME_MAX: int = 20
"""A frame darker than this is almost certainly a covered lens rather than a
dim room -- a dim room still has bright pixels somewhere. Warning the user about
this turns a confusing silent failure ("no landmarks ever appear") into an
obvious one."""

MIRROR_PREVIEW: bool = True
"""Flip the frame horizontally so the preview behaves like a mirror. See the
handedness note in hand_detector.py -- this flag also affects the reported
left/right label."""

CAMERA_PROBE_LIMIT: int = 6
"""How many indices --list-cameras tries."""

# --- MediaPipe ---------------------------------------------------------------

MAX_NUM_HANDS: int = 1
STATIC_IMAGE_MODE: bool = False
"""False enables tracking between frames, which is both faster and steadier
than re-detecting from scratch every frame."""

MODEL_COMPLEXITY: int = 0
"""0 = the lite model. Roughly twice as fast as 1 and accurate enough for
distinguishing five well-separated static poses."""

MIN_DETECTION_CONFIDENCE: float = 0.7
MIN_TRACKING_CONFIDENCE: float = 0.5

# --- Overlay -----------------------------------------------------------------

WINDOW_NAME: str = "Gesture YouTube Controller"
QUIT_KEYS: tuple[str, ...] = ("q", "\x1b")  # q or Esc

FPS_SMOOTHING: float = 0.9
"""Weight of the previous FPS estimate in the rolling average. Higher is
steadier but slower to react."""

LANDMARK_RADIUS: int = 4
CONNECTION_THICKNESS: int = 2

COLOR_LANDMARK: tuple[int, int, int] = (0, 220, 255)   # BGR amber
COLOR_CONNECTION: tuple[int, int, int] = (0, 140, 200)
COLOR_TEXT: tuple[int, int, int] = (240, 240, 240)
COLOR_TEXT_DIM: tuple[int, int, int] = (150, 150, 150)
COLOR_GESTURE: tuple[int, int, int] = (120, 255, 120)  # BGR green
COLOR_WARN: tuple[int, int, int] = (80, 180, 255)  # BGR amber
COLOR_BAR_BG: tuple[int, int, int] = (60, 60, 60)

BAR_WIDTH: int = 180
BAR_HEIGHT: int = 10
BAR_GAP: int = 6
"""Progress bar showing how close the current pose is to firing, or how much
cooldown is left. Seeing the bar fill is what makes the hold-still requirement
obvious instead of feeling like the app is ignoring you."""

SHOW_LEGEND: bool = True
LEGEND_FONT_SCALE: float = 0.42
LEGEND_LINE_HEIGHT: int = 17
LEGEND_BOTTOM_MARGIN: int = 14
LEGEND_ACTION_COLUMN: int = 105
"""Small always-visible list of the gestures and what they do, drawn in the
bottom-left corner. Nobody remembers six poses from a README while waving at a
webcam, and the current gesture is highlighted so it doubles as feedback."""

LAST_COMMAND_FADE_SECONDS: float = 3.0
"""How long the most recent command stays on screen."""

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE: float = 0.6
FONT_THICKNESS: int = 1
TEXT_MARGIN: int = 10
TEXT_LINE_HEIGHT: int = 24

# --- Gestures ----------------------------------------------------------------


class Gesture(str, Enum):
    """Every pose the classifier can report.

    Lives here rather than in gesture_classifier.py so that config can map
    gestures to actions without importing the classifier (which imports config).
    """

    OPEN_PALM = "open palm"
    FIST = "fist"
    L_SHAPE = "L shape"
    PEACE = "peace"
    THUMBS_UP = "thumbs up"
    THUMBS_DOWN = "thumbs down"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Action:
    """What a confirmed gesture does.

    Attributes:
        name: Human-readable label, printed in dry-run and shown in the overlay.
        key: Key passed to pyautogui.press().
        repeatable: If True the gesture may fire again while still held, exempt
            from the re-arm rule. Volume steps are the natural case for this.
    """

    name: str
    key: str
    repeatable: bool = False


GESTURE_ACTIONS: dict[Gesture, Action] = {
    Gesture.OPEN_PALM: Action("play / pause", "k"),
    Gesture.FIST: Action("mute", "m"),
    Gesture.L_SHAPE: Action("forward 10s", "l"),
    Gesture.PEACE: Action("back 10s", "j"),
    Gesture.THUMBS_UP: Action("volume up", "volumeup", repeatable=True),
    Gesture.THUMBS_DOWN: Action("volume down", "volumedown", repeatable=True),
}
"""The whole gesture->command mapping. Adding a gesture means: one Gesture
member, one rule in gesture_classifier.py, and one entry here.

To swap the two seek directions, exchange the "l" and "j" keys on the L_SHAPE
and PEACE lines above. Nothing else needs to change.

Peace is worth watching: index-plus-middle is a shape the hand genuinely passes
through when a fist opens into a palm, so it is the one mapped gesture that can
occur accidentally. The stillness gate in command_dispatcher.py is what keeps
it from firing mid-transition, and tests/test_state_machine.py checks that at
several hand speeds.

Volume uses the OS media keys rather than YouTube's up/down arrows on purpose.
YouTube only treats the arrows as volume when the *player element* has focus;
with focus anywhere else on the page they scroll instead. Activating the browser
window does not focus the player, so the arrows would be unreliable. The media
keys work regardless of focus -- the trade-off is that they move system volume
rather than YouTube's own slider.
"""

# --- Classifier thresholds ---------------------------------------------------

EXTENSION_HYSTERESIS: float = 0.06
"""Dead band around the extended/curled boundary, as a fraction of the distance
ratio. A finger must pass 1 + this to count as extended and fall below 1 - this
to count as curled; in between it keeps its previous state. Without this the
label flickers when a finger sits right on the boundary."""

THUMB_CLEARANCE: float = 0.30
"""How far clear of the other fingertips the thumb tip must sit before a
thumb-only pose reads as thumbs-up or thumbs-down, in hand-scale units.

The obvious reference point is the wrist, but it does not work: a closed fist
sits entirely above the wrist, so a fist with the thumb resting alongside the
curled fingers passes an "is the thumb above the wrist" test and is reported as
thumbs-up. Measuring against the other fingertips separates the two properly --
a real thumbs-up clears the fist, a resting thumb is level with it."""

POINT_DEADZONE: float = 0.55
"""How horizontal the index finger must be to count as pointing left or right.
This is |cos| of the angle from horizontal, so 0.55 is roughly within 57 degrees.
An index finger pointing straight up is UNKNOWN rather than a coin flip."""

MIN_HAND_SCALE: float = 1e-6
"""Guard against dividing by zero if MediaPipe returns a degenerate hand."""

# --- State machine -----------------------------------------------------------

STABILITY_SECONDS: float = 0.25
"""How long a gesture must be held, still, before it counts as intentional.

Expressed in seconds rather than frames on purpose. A frame count means
different things at different frame rates -- five frames is 167 ms at 30 fps but
500 ms at 10 fps -- so the app would behave differently on a slower machine or
in poor light, where the camera drops its frame rate."""

MOTION_MAX: float = 0.025
"""Largest mean per-landmark movement between frames, in hand-scale units, that
still counts as holding a pose.

This is the part that actually solves the transition problem. Moving from a fist
to an open palm passes through one, two, three and four extended fingers, and at
a slow enough hand speed those intermediate poses can be held longer than the
stability window -- so a time gate alone would fire "back 10s" mid-transition.
A hand in transit is moving fast, so requiring stillness rules the intermediate
poses out directly rather than trying to out-wait them.

Measured against a simulated 0.8 s fist-to-palm opening: anything from about
0.010 upward keeps a genuinely held pose firing, while values below that are
so strict that ordinary hand tremor blocks commands entirely. 0.025 sits in
the middle. Tune from a real recording rather than by guessing -- run with
--record, then --replay that file while trying different values."""

COOLDOWN_SECONDS: float = 1.2
"""Quiet period after firing, during which no gesture is considered."""

REPEAT_COOLDOWN_SECONDS: float = 0.6
"""Shorter cooldown for repeatable actions. Stepping the volume several times is
the normal way to use it, so it should not need a full pause between steps."""

ABSENCE_SECONDS: float = 0.33
"""How long the hand must be gone before all state resets to neutral. This is
the primary way to repeat a command: drop your hand, raise it again."""

# --- Sending keystrokes ------------------------------------------------------

BROWSER_TITLE_MARKERS: tuple[str, ...] = (
    "Google Chrome",
    "Microsoft Edge",
    "Mozilla Firefox",
)
"""Window titles that identify a browser, matched case-insensitively.

These match the browser's own suffix rather than the word "YouTube" on purpose.
Searching for "YouTube" would match this app's own preview window, which is
called "Gesture YouTube Controller", and the terminal running it, whose title
contains the gesture-youtube-controller folder name. Focusing either of those
instead of the browser would send every keystroke into the void."""

PREFERRED_TITLE: str = "YouTube"
"""Among the browser windows found, prefer one already showing YouTube."""

ACTIVATE_SETTLE_SECONDS: float = 0.12
"""Pause between focusing the browser and sending the key. Activation is
asynchronous, so pressing immediately can deliver the key to the old window."""

PYAUTOGUI_PAUSE: float = 0.0
"""pyautogui sleeps this long after every call. We do our own timing."""

PYAUTOGUI_FAILSAFE: bool = True
"""Keep pyautogui's escape hatch: slamming the mouse into a screen corner
aborts. We only press keys, but leaving the safety on costs nothing."""

WARNING_REPEAT_SECONDS: float = 5.0
"""Minimum gap between repeats of the same warning, so a missing browser does
not flood the console once per gesture."""
