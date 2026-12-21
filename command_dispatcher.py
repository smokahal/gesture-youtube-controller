"""Decides when a recognised gesture should actually fire a command.

The classifier answers "what pose is this?" once per frame. That is not enough
to drive playback: a pose held for two seconds is thirty-odd identical answers,
and firing on each would make the video strobe. This module turns that stream of
per-frame answers into discrete, intentional commands.

Four rules do the work:

1. Stability -- the pose must persist for STABILITY_SECONDS before it counts.
2. Stillness -- the hand must be still while that timer runs. This is what stops
   the intermediate poses in a fist-to-palm transition from firing: the hand is
   moving fast as it passes through them.
3. Cooldown -- after firing, ignore everything for a moment.
4. Re-arm -- a gesture cannot fire twice in a row while held. Something else
   must happen first: a different pose, or the hand leaving the frame.

Where the landmarks are
-----------------------
This module never sees a landmark. It reads only the label, whether a hand is
present, and how much the hand moved -- all of which arrive on GestureResult.
That keeps the classifier swappable for a machine-learning version without
touching anything here.
"""

from __future__ import annotations

import sys
import time
from typing import Callable

import config
from gesture_classifier import GestureResult

Sink = Callable[[config.Action], None]
"""What to do with a confirmed command. Phase 3 prints it; Phase 4 presses a key.
Passing this in rather than hard-coding it keeps the state machine testable
without a keyboard or a browser."""


class CommandDispatcher:
    """Turns a stream of per-frame gestures into discrete commands."""

    def __init__(self, sink: Sink) -> None:
        """Create a dispatcher.

        Args:
            sink: Called with the Action each time a command is confirmed.
        """
        self._sink = sink
        self._candidate: config.Gesture | None = None
        self._stable_seconds = 0.0
        self._cooldown_remaining = 0.0
        self._cooldown_total = 0.0
        self._absent_seconds = 0.0
        self._last_fired: config.Gesture | None = None
        self._last_action: config.Action | None = None
        self._since_last_action = 0.0

    def reset(self) -> None:
        """Return to neutral, as if no hand had ever been seen."""
        self._candidate = None
        self._stable_seconds = 0.0
        self._cooldown_remaining = 0.0
        self._cooldown_total = 0.0
        self._absent_seconds = 0.0
        self._last_fired = None
        self._last_action = None
        self._since_last_action = 0.0

    @property
    def last_action(self) -> config.Action | None:
        """The most recent command sent, or None if nothing has fired yet."""
        return self._last_action

    @property
    def seconds_since_last_action(self) -> float:
        """How long ago the most recent command was sent."""
        return self._since_last_action

    @property
    def cooldown_fraction(self) -> float:
        """How much of the current cooldown remains, from 1.0 down to 0.0."""
        if self._cooldown_total <= 0.0:
            return 0.0
        return max(0.0, self._cooldown_remaining / self._cooldown_total)

    @property
    def progress_fraction(self) -> float:
        """How close the current pose is to being confirmed, from 0.0 to 1.0."""
        if config.STABILITY_SECONDS <= 0.0:
            return 1.0
        return min(1.0, self._stable_seconds / config.STABILITY_SECONDS)

    def update(self, result: GestureResult, dt: float) -> config.Action | None:
        """Advance the state machine by one frame.

        Args:
            result: The classifier's verdict for this frame.
            dt: Seconds since the previous frame.

        Returns:
            The Action that fired, or None. The sink has already been called.
        """
        self._cooldown_remaining = max(0.0, self._cooldown_remaining - dt)
        if self._last_action is not None:
            self._since_last_action += dt

        if not result.hand_present:
            return self._handle_absence(dt)

        self._absent_seconds = 0.0
        self._track_candidate(result, dt)

        if self.progress_fraction < 1.0:
            return None

        # The pose is confirmed. Seeing any confirmed pose other than the one
        # that last fired re-arms it -- that is the "something else happened"
        # the re-arm rule asks for, and an unrecognised pose counts.
        if result.label is not self._last_fired:
            self._last_fired = None

        action = config.GESTURE_ACTIONS.get(result.label)
        if action is None:
            return None
        if self._cooldown_remaining > 0.0:
            return None
        if self._last_fired is result.label and not action.repeatable:
            return None

        return self._fire(result.label, action)

    def _handle_absence(self, dt: float) -> None:
        """Track how long the hand has been gone and reset once it is long enough.

        Dropping the hand and raising it again is the intended way to repeat a
        command, so this reset is a feature rather than mere housekeeping.
        """
        self._absent_seconds += dt
        self._candidate = None
        self._stable_seconds = 0.0

        if self._absent_seconds >= config.ABSENCE_SECONDS:
            self._last_fired = None

        return None

    def _track_candidate(self, result: GestureResult, dt: float) -> None:
        """Accumulate how long the current pose has been held still.

        A changed label restarts the timer, and so does movement: the timer
        measures how long the hand has been holding *this* pose *steadily*, not
        merely how long it has been since something changed.
        """
        if result.label is not self._candidate:
            self._candidate = result.label
            self._stable_seconds = 0.0
            return

        moving = result.motion is None or result.motion > config.MOTION_MAX
        if moving:
            self._stable_seconds = 0.0
        else:
            self._stable_seconds += dt

    def _fire(self, label: config.Gesture, action: config.Action) -> config.Action:
        """Emit a command and start the cooldown."""
        self._last_fired = label
        self._stable_seconds = 0.0
        self._cooldown_total = (
            config.REPEAT_COOLDOWN_SECONDS
            if action.repeatable
            else config.COOLDOWN_SECONDS
        )
        self._cooldown_remaining = self._cooldown_total
        self._last_action = action
        self._since_last_action = 0.0

        self._sink(action)
        return action


def print_sink(action: config.Action) -> None:
    """Sink that prints the command instead of sending it. Used by --dry-run."""
    print(f"COMMAND: {action.name}  (key: {action.key})", flush=True)


class KeyboardSink:
    """Focuses the browser, then sends the gesture's key.

    Focus is the whole problem here. The preview window is an ordinary window
    and will happily take the keyboard, at which point every shortcut goes to
    OpenCV and YouTube does nothing -- which looks exactly like a broken
    classifier. So each command re-finds the browser and raises it first.

    Nothing in here is allowed to crash the app. A missing browser, a window
    that refuses to come forward, a locked desktop: all of them log and skip.
    Losing one command is a nuisance; losing the whole session is not.
    """

    def __init__(self) -> None:
        # Imported lazily: pyautogui inspects the display at import time, which
        # is needless work for --dry-run and for the tests.
        import pyautogui
        import pygetwindow

        self._pyautogui = pyautogui
        self._pygetwindow = pygetwindow
        pyautogui.PAUSE = config.PYAUTOGUI_PAUSE
        pyautogui.FAILSAFE = config.PYAUTOGUI_FAILSAFE

        self._last_warning: dict[str, float] = {}

    def __call__(self, action: config.Action) -> None:
        """Send one command to the browser."""
        window = self.find_browser_window()
        if window is None:
            self._warn(
                "no-browser",
                "No browser window found. Open YouTube in Chrome, Edge or "
                "Firefox -- skipping this command.",
            )
            return

        if not self._focus(window):
            self._warn(
                "no-focus",
                f"Could not bring '{self._title(window)}' to the front. "
                f"Click the browser once, then try again.",
            )
            return

        try:
            self._pyautogui.press(action.key)
        except Exception as error:  # pragma: no cover - depends on the desktop
            self._warn("press-failed", f"Could not send '{action.key}': {error}")
            return

        print(f"SENT: {action.name}  (key: {action.key})", flush=True)

    def find_browser_window(self):
        """Return the best browser window to send keys to, or None.

        Prefers a window already showing YouTube, so that having other browser
        windows open does not send playback keys to the wrong one.
        """
        try:
            windows = self._pygetwindow.getAllWindows()
        except Exception:  # pragma: no cover - depends on the desktop
            return None

        candidates = [
            window
            for window in windows
            if self._is_browser(self._title(window))
        ]
        if not candidates:
            return None

        preferred = [
            window
            for window in candidates
            if config.PREFERRED_TITLE.lower() in self._title(window).lower()
        ]
        return (preferred or candidates)[0]

    @staticmethod
    def _title(window) -> str:
        """Return a window's title, or an empty string if it has none."""
        return getattr(window, "title", "") or ""

    @staticmethod
    def _is_browser(title: str) -> bool:
        """Return True if a window title identifies a browser window."""
        lowered = title.lower()
        return any(
            marker.lower() in lowered for marker in config.BROWSER_TITLE_MARKERS
        )

    def _focus(self, window) -> bool:
        """Bring a window to the front, tolerating Windows' quirks.

        pygetwindow's activate() raises a PyGetWindowException on Windows even
        when the window did come forward, so the exception is swallowed and the
        result checked directly instead. A minimized window has to be restored
        first or activation cannot work at all.
        """
        try:
            if getattr(window, "isMinimized", False):
                window.restore()
        except Exception:  # pragma: no cover - depends on the desktop
            pass

        try:
            window.activate()
        except Exception:
            # Reported failure does not mean actual failure here.
            pass

        time.sleep(config.ACTIVATE_SETTLE_SECONDS)

        try:
            return bool(window.isActive)
        except Exception:  # pragma: no cover - depends on the desktop
            # If we cannot tell, assume it worked rather than dropping the key.
            return True

    def _warn(self, key: str, message: str) -> None:
        """Print a warning, but not more than once every few seconds."""
        now = time.monotonic()
        if now - self._last_warning.get(key, -config.WARNING_REPEAT_SECONDS) < (
            config.WARNING_REPEAT_SECONDS
        ):
            return
        self._last_warning[key] = now
        print(f"WARNING: {message}", file=sys.stderr, flush=True)
