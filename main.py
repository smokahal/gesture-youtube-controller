"""Hand Gesture YouTube Controller -- entry point.

Pipeline: capture -> detect -> classify -> debounce -> dispatch.
Use --dry-run to print commands instead of sending real keystrokes.

Usage:
    python main.py                  # preview with landmarks
    python main.py --list-cameras   # find the right camera index
    python main.py --camera 1       # use a specific camera
    python main.py --dry-run        # never press real keys
    python main.py --no-overlay     # headless, no preview window
    python main.py --record s.jsonl # save landmarks while running
    python main.py --replay s.jsonl # re-run a saved session, no camera
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import command_dispatcher
import config
import overlay
from command_dispatcher import CommandDispatcher, KeyboardSink
from gesture_classifier import GestureClassifier
from hand_detector import HandDetector, HandFrame


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or read."""


class FrameGrabber:
    """Reads frames on a background thread so inference never waits on the camera.

    Capturing and detecting in one loop runs them back to back: the loop blocks
    ~33 ms for the next camera frame, then spends ~17 ms on detection, giving
    ~20 fps even though the camera can do 30 and detection can do 60. Reading on
    a separate thread overlaps the two, so the pipeline runs at camera rate.

    It also gives us the "newest frame only" behaviour that CAP_PROP_BUFFERSIZE
    is supposed to provide but Media Foundation ignores: the grabber keeps a
    single slot and overwrites it, so a slow consumer skips stale frames instead
    of falling behind.
    """

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture
        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._sequence = 0
        self._error: str | None = None
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "FrameGrabber":
        """Begin reading frames in the background."""
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stopped:
            ok, frame = self._capture.read()
            with self._condition:
                if not ok or frame is None:
                    self._error = "Lost the camera feed (was it unplugged?)."
                    self._condition.notify_all()
                    return
                self._frame = frame
                self._sequence += 1
                self._condition.notify_all()

    def read(self, last_sequence: int) -> tuple[np.ndarray, int]:
        """Wait for a frame newer than `last_sequence` and return it.

        Blocking until the frame is genuinely new matters: handing the same
        frame to the detector twice would waste inference and, in later phases,
        register as zero hand motion.

        Args:
            last_sequence: Sequence number of the frame previously consumed.
                Pass 0 on the first call.

        Returns:
            The mirrored frame and its sequence number.

        Raises:
            CameraError: If the camera stopped delivering frames.
        """
        with self._condition:
            got = self._condition.wait_for(
                lambda: self._error is not None or self._sequence > last_sequence,
                timeout=config.FRAME_WAIT_TIMEOUT,
            )
            if self._error is not None:
                raise CameraError(self._error)
            if not got or self._frame is None:
                raise CameraError(
                    f"No camera frame for {config.FRAME_WAIT_TIMEOUT:.0f}s -- "
                    f"the camera stopped responding."
                )
            frame, sequence = self._frame, self._sequence

        if config.MIRROR_PREVIEW:
            # Mirror once, here. Everything downstream -- landmarks,
            # classification, the preview -- then shares one coordinate system
            # that matches what the user sees. hand_detector corrects the
            # handedness label for this flip.
            frame = cv2.flip(frame, 1)
        else:
            frame = frame.copy()

        return frame, sequence

    def stop(self) -> None:
        """Stop the background thread."""
        self._stopped = True
        self._thread.join(timeout=config.THREAD_JOIN_TIMEOUT)

    def __enter__(self) -> "FrameGrabber":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Control YouTube playback with static hand gestures.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=config.CAMERA_INDEX,
        metavar="N",
        help=f"camera index (default: {config.CAMERA_INDEX})",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="probe available camera indices and exit",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="do not open the preview window",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print commands instead of pressing keys",
    )
    parser.add_argument(
        "--record",
        metavar="FILE",
        help="write detected landmarks to FILE (JSON Lines) while running",
    )
    parser.add_argument(
        "--replay",
        metavar="FILE",
        help="re-run a recorded session from FILE instead of the camera",
    )
    return parser.parse_args(argv)


def open_camera(index: int) -> cv2.VideoCapture:
    """Open a webcam and configure it for low-latency capture.

    Args:
        index: Camera index to open.

    Returns:
        An opened VideoCapture positioned on a valid first frame.

    Raises:
        CameraError: If the camera cannot be opened or produces no frames.
    """
    capture = cv2.VideoCapture(index, config.CAPTURE_BACKEND)
    if not capture.isOpened():
        capture.release()
        raise CameraError(
            f"Could not open camera {index}.\n"
            f"  - Run 'python main.py --list-cameras' to see which indices work.\n"
            f"  - Close any other app using the webcam (Teams, Zoom, Camera).\n"
            f"  - Check Windows camera privacy settings."
        )

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    capture.set(cv2.CAP_PROP_FPS, config.CAPTURE_FPS)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, config.CAPTURE_BUFFER_SIZE)

    ok, frame = capture.read()
    if not ok or frame is None:
        capture.release()
        raise CameraError(
            f"Camera {index} opened but returned no frames. "
            f"It may be an IR or virtual camera -- try another index."
        )

    warn_if_blocked(frame)
    return capture


def warn_if_blocked(frame: np.ndarray) -> None:
    """Warn if the frame looks like a covered lens rather than a dim room.

    Detection silently fails on a black frame, which is easy to mistake for a
    broken classifier. A dim room still contains bright pixels; a covered lens
    is uniformly near-zero.
    """
    if frame.mean() < config.BLACK_FRAME_MEAN and frame.max() < config.BLACK_FRAME_MAX:
        print(
            "WARNING: the camera is returning an almost completely black image.\n"
            "  The lens is probably covered -- check for a privacy shutter or\n"
            "  sticker over the webcam. No hand can be detected like this.",
            file=sys.stderr,
        )


def list_cameras() -> None:
    """Probe camera indices and print which ones deliver frames."""
    print(f"Probing camera indices 0..{config.CAMERA_PROBE_LIMIT - 1}\n")
    found = False

    for index in range(config.CAMERA_PROBE_LIMIT):
        capture = cv2.VideoCapture(index, config.CAPTURE_BACKEND)
        if not capture.isOpened():
            capture.release()
            continue

        ok, frame = capture.read()
        if ok and frame is not None:
            height, width = frame.shape[:2]
            # An IR camera produces a near-grey image: its colour channels barely
            # differ. Worth flagging, because MediaPipe handles them poorly.
            channel_spread = float(
                np.mean(np.abs(frame[:, :, 0].astype(np.int16) - frame[:, :, 2]))
            )
            hint = "  <-- likely IR/grayscale" if channel_spread < 1.0 else ""
            print(f"  [{index}] {width}x{height}{hint}")
            found = True
        capture.release()

    if not found:
        print("  no working cameras found")
    else:
        print("\nUse the index you want with:  python main.py --camera N")


def smooth_fps(previous: float, dt: float) -> float:
    """Blend a new frame time into the rolling FPS estimate."""
    if dt <= 0.0:
        return previous
    instant = 1.0 / dt
    if previous <= 0.0:
        return instant
    weight = config.FPS_SMOOTHING
    return previous * weight + instant * (1.0 - weight)


def should_quit() -> bool:
    """Return True if the user pressed a quit key in the preview window."""
    key = cv2.waitKey(1) & 0xFF
    return chr(key) in config.QUIT_KEYS if key != 255 else False


class ShutdownRequest:
    """Turns Ctrl+C into an orderly exit.

    Once the browser is focused the preview window no longer has the keyboard,
    so `q` never reaches cv2.waitKey and Ctrl+C in the terminal becomes the only
    way out. Handling the signal rather than letting KeyboardInterrupt fire
    wherever it lands means the capture thread and the camera are released
    properly instead of at an arbitrary point mid-frame.
    """

    def __init__(self) -> None:
        self._requested = False
        self._previous = signal.getsignal(signal.SIGINT)

    def __enter__(self) -> "ShutdownRequest":
        signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, *exc_info: object) -> None:
        signal.signal(signal.SIGINT, self._previous)

    def _handle(self, signum: int, frame: object) -> None:
        print(chr(10) + "Stopping...", flush=True)
        self._requested = True

    @property
    def requested(self) -> bool:
        """True once the user has asked to stop."""
        return self._requested


def make_sink(dry_run: bool):
    """Choose what a confirmed command does.

    Args:
        dry_run: If True, print the command instead of sending a keystroke.

    Returns:
        A callable suitable for CommandDispatcher.
    """
    if dry_run:
        return command_dispatcher.print_sink

    try:
        return KeyboardSink()
    except Exception as error:
        print(
            f"WARNING: keyboard control unavailable ({error}). "
            f"Falling back to printing commands.",
            file=sys.stderr,
        )
        return command_dispatcher.print_sink


class SessionRecorder:
    """Writes one JSON line per frame so a session can be replayed exactly.

    Recording the *landmarks* rather than the video keeps files tiny and makes
    replay deterministic: the same input always produces the same commands, so
    a tricky case like a slow fist-to-palm transition becomes a repeatable test
    instead of something you have to reproduce by waving at the camera.
    """

    def __init__(self, path: str) -> None:
        self._file = open(path, "w", encoding="utf-8")
        self._frames = 0

    def write(self, timestamp: float, hand: HandFrame | None) -> None:
        """Append one frame."""
        payload: dict[str, object] = {"t": round(timestamp, 6)}
        if hand is None:
            payload["hand"] = None
        else:
            payload["hand"] = {
                "landmarks": [[round(float(v), 6) for v in point]
                              for point in hand.landmarks],
                "handedness": hand.handedness,
                "score": round(hand.score, 4),
            }
        self._file.write(json.dumps(payload) + "\n")
        self._frames += 1

    def close(self) -> None:
        """Flush and close the file."""
        self._file.close()
        print(f"Recorded {self._frames} frames.", flush=True)

    def __enter__(self) -> "SessionRecorder":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def load_session(path: str) -> list[tuple[float, HandFrame | None]]:
    """Read a recorded session.

    Args:
        path: Path to a JSON Lines file written by --record.

    Returns:
        (timestamp, hand) pairs in recorded order.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    frames: list[tuple[float, HandFrame | None]] = []

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        payload = record.get("hand")
        if payload is None:
            frames.append((float(record["t"]), None))
            continue
        frames.append((
            float(record["t"]),
            HandFrame(
                landmarks=np.array(payload["landmarks"], dtype=np.float32),
                handedness=payload.get("handedness", "Unknown"),
                score=float(payload.get("score", 0.0)),
            ),
        ))

    return frames


def replay(args: argparse.Namespace) -> int:
    """Re-run a recorded session through the classifier and state machine.

    No camera and no wall clock: the timing comes from the recorded timestamps,
    so the result is identical every run.

    Returns:
        A process exit code.
    """
    try:
        frames = load_session(args.replay)
    except FileNotFoundError:
        print(f"ERROR: no such recording: {args.replay}", file=sys.stderr)
        return 1

    if not frames:
        print(f"ERROR: {args.replay} contains no frames.", file=sys.stderr)
        return 1

    classifier = GestureClassifier()
    # Replay always prints. Re-sending keys while reviewing a recording would
    # control whatever happens to be on screen now, which is never wanted.
    dispatcher = CommandDispatcher(command_dispatcher.print_sink)

    duration = frames[-1][0] - frames[0][0]
    print(f"Replaying {len(frames)} frames ({duration:.1f}s) from {args.replay}", flush=True)

    previous_time = frames[0][0]
    for timestamp, hand in frames:
        dt = max(0.0, timestamp - previous_time)
        previous_time = timestamp
        dispatcher.update(classifier.classify(hand), dt)

    print("Replay complete.", flush=True)
    return 0


def run(args: argparse.Namespace) -> int:
    """Run the capture loop until the user quits.

    Returns:
        A process exit code.
    """
    try:
        capture = open_camera(args.camera)
    except CameraError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("DRY RUN: no keys will be pressed.", flush=True)
    else:
        print(
            "Sending real keystrokes. Open YouTube in Chrome, Edge or Firefox.",
            flush=True,
        )
    # flush=True throughout: stdout is block-buffered when piped to a file, and a
    # long-running loop would otherwise show the user nothing.
    print(
        "Running. Press q or Esc in the preview window to quit (Ctrl+C also works).",
        flush=True,
    )

    fps = 0.0
    last_time = time.perf_counter()
    sequence = 0
    exit_code = 0
    recorder: SessionRecorder | None = None

    try:
        classifier = GestureClassifier()
        dispatcher = CommandDispatcher(make_sink(args.dry_run))
        recorder = SessionRecorder(args.record) if args.record else None
        started = time.perf_counter()

        with (
            ShutdownRequest() as shutdown,
            FrameGrabber(capture) as grabber,
            HandDetector() as detector,
        ):
            while not shutdown.requested:
                frame, sequence = grabber.read(sequence)

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hand: HandFrame | None = detector.detect(frame_rgb)
                gesture = classifier.classify(hand)

                now = time.perf_counter()
                dt = now - last_time
                fps = smooth_fps(fps, dt)
                last_time = now

                dispatcher.update(gesture, dt)
                if recorder is not None:
                    recorder.write(now - started, hand)

                if not args.no_overlay:
                    overlay.render(frame, hand, gesture, fps, dispatcher)
                    cv2.imshow(config.WINDOW_NAME, frame)
                    if should_quit():
                        break
                    # The window was closed with the X button.
                    if cv2.getWindowProperty(
                        config.WINDOW_NAME, cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break
    except CameraError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        exit_code = 1
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if recorder is not None:
            recorder.close()
        capture.release()
        cv2.destroyAllWindows()

    return exit_code


def main(argv: list[str] | None = None) -> int:
    """Program entry point."""
    args = parse_args(argv)

    if args.list_cameras:
        list_cameras()
        return 0

    if args.replay:
        return replay(args)

    return run(args)


if __name__ == "__main__":
    sys.exit(main())
