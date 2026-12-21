"""Tests for browser focusing and keystroke sending.

Driven with fake windows rather than the real desktop, so the failure modes --
no browser, a window that will not come forward, activate() throwing -- can be
tested without needing to arrange them for real.
"""

from __future__ import annotations

import pytest

import config
from command_dispatcher import KeyboardSink


class FakeWindow:
    """Stands in for a pygetwindow window handle."""

    def __init__(self, title, active=False, minimized=False, activate_raises=False,
                 activation_works=True):
        self.title = title
        self.isActive = active
        self.isMinimized = minimized
        self._activate_raises = activate_raises
        self._activation_works = activation_works
        self.restored = False

    def restore(self):
        self.isMinimized = False
        self.restored = True

    def activate(self):
        if self._activation_works:
            self.isActive = True
        if self._activate_raises:
            raise Exception("Error code from Windows: 0")


class FakePyAutoGui:
    PAUSE = 0.0
    FAILSAFE = True

    def __init__(self, fails=False):
        self.pressed = []
        self._fails = fails

    def press(self, key):
        if self._fails:
            raise Exception("no keyboard")
        self.pressed.append(key)


def make_sink(windows, press_fails=False, monkeypatch=None):
    """Build a KeyboardSink wired to fake windows and a fake keyboard."""
    sink = KeyboardSink()
    sink._pyautogui = FakePyAutoGui(fails=press_fails)
    sink._pygetwindow = type("FakeGw", (), {"getAllWindows": staticmethod(lambda: windows)})
    # No real waiting in tests.
    monkeypatch.setattr(config, "ACTIVATE_SETTLE_SECONDS", 0.0)
    return sink


PLAY = config.GESTURE_ACTIONS[config.Gesture.OPEN_PALM]


# --- picking the right window ------------------------------------------------


def test_finds_a_browser_window(monkeypatch):
    chrome = FakeWindow("Some Video - YouTube - Google Chrome")
    sink = make_sink([FakeWindow("Notepad"), chrome], monkeypatch=monkeypatch)
    assert sink.find_browser_window() is chrome


def test_prefers_the_window_showing_youtube(monkeypatch):
    gmail = FakeWindow("Inbox - Gmail - Google Chrome")
    youtube = FakeWindow("Some Video - YouTube - Google Chrome")
    sink = make_sink([gmail, youtube], monkeypatch=monkeypatch)
    assert sink.find_browser_window() is youtube


def test_ignores_our_own_preview_window(monkeypatch):
    """The preview window is literally called "Gesture YouTube Controller".

    Matching on the word YouTube would focus this app instead of the browser and
    every keystroke would land in OpenCV.
    """
    sink = make_sink([FakeWindow(config.WINDOW_NAME)], monkeypatch=monkeypatch)
    assert sink.find_browser_window() is None


def test_ignores_a_terminal_showing_the_project_path(monkeypatch):
    """The project folder is named gesture-youtube-controller."""
    terminal = FakeWindow(r"C:\projects\gesture-youtube-controller - powershell")
    sink = make_sink([terminal], monkeypatch=monkeypatch)
    assert sink.find_browser_window() is None


@pytest.mark.parametrize(
    "title",
    [
        "Video - Google Chrome",
        "Video - Microsoft Edge",
        "Video - Mozilla Firefox",
        "video - google chrome",
    ],
)
def test_recognises_each_supported_browser(title, monkeypatch):
    sink = make_sink([FakeWindow(title)], monkeypatch=monkeypatch)
    assert sink.find_browser_window() is not None


def test_tolerates_windows_with_no_title(monkeypatch):
    sink = make_sink([FakeWindow(None), FakeWindow("")], monkeypatch=monkeypatch)
    assert sink.find_browser_window() is None


# --- sending the key ---------------------------------------------------------


def test_sends_the_key_once_focused(monkeypatch):
    sink = make_sink([FakeWindow("V - YouTube - Google Chrome")], monkeypatch=monkeypatch)
    sink(PLAY)
    assert sink._pyautogui.pressed == [PLAY.key]


def test_restores_a_minimized_window_before_activating(monkeypatch):
    window = FakeWindow("V - YouTube - Google Chrome", minimized=True)
    sink = make_sink([window], monkeypatch=monkeypatch)
    sink(PLAY)
    assert window.restored
    assert sink._pyautogui.pressed == [PLAY.key]


def test_activate_raising_does_not_stop_the_key(monkeypatch):
    """pygetwindow raises on Windows even when the window did come forward.

    Trusting the exception would mean dropping nearly every command.
    """
    window = FakeWindow("V - YouTube - Google Chrome", activate_raises=True)
    sink = make_sink([window], monkeypatch=monkeypatch)
    sink(PLAY)
    assert sink._pyautogui.pressed == [PLAY.key]


def test_no_browser_warns_and_does_not_crash(monkeypatch, capsys):
    sink = make_sink([FakeWindow("Notepad")], monkeypatch=monkeypatch)
    sink(PLAY)
    assert sink._pyautogui.pressed == []
    assert "No browser window found" in capsys.readouterr().err


def test_unfocusable_window_warns_and_skips(monkeypatch, capsys):
    window = FakeWindow("V - YouTube - Google Chrome", activation_works=False)
    sink = make_sink([window], monkeypatch=monkeypatch)
    sink(PLAY)
    assert sink._pyautogui.pressed == []
    assert "front" in capsys.readouterr().err


def test_a_failing_keypress_is_reported_not_raised(monkeypatch, capsys):
    sink = make_sink(
        [FakeWindow("V - YouTube - Google Chrome")],
        press_fails=True,
        monkeypatch=monkeypatch,
    )
    sink(PLAY)  # must not raise
    assert "Could not send" in capsys.readouterr().err


def test_warnings_are_throttled(monkeypatch, capsys):
    """A missing browser must not print once per gesture."""
    sink = make_sink([FakeWindow("Notepad")], monkeypatch=monkeypatch)
    for _ in range(10):
        sink(PLAY)
    assert capsys.readouterr().err.count("No browser window found") == 1


def test_a_broken_window_manager_is_survivable(monkeypatch):
    """If enumerating windows throws, skip the command rather than crash."""
    def explode():
        raise OSError("window manager unavailable")

    sink = make_sink([], monkeypatch=monkeypatch)
    sink._pygetwindow = type("Gw", (), {"getAllWindows": staticmethod(explode)})
    sink(PLAY)  # must not raise
    assert sink._pyautogui.pressed == []
