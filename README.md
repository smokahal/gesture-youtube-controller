# Hand Gesture YouTube Controller

Control YouTube playback with hand gestures, using nothing but a laptop webcam.
The webcam feed is passed to MediaPipe, which returns 21 hand landmarks; simple
geometry turns those into a gesture, and a state machine decides when a gesture
is deliberate enough to send a keyboard shortcut to the browser.

No model training, no dataset, no extra hardware.

---

## Gestures

| Pose | Action | Key sent |
|---|---|---|
| Open palm | play / pause | `k` |
| Fist | mute | `m` |
| L shape (thumb + index up) | forward 10s | `l` |
| Peace (index + middle) | back 10s | `j` |
| Thumbs up | volume up | media key |
| Thumbs down | volume down | media key |

Pointing is not a gesture. It was tried and dropped: people stick their thumb
out while pointing, which made a sideways point indistinguishable from an L.

**Peace is the one pose that can fire by accident.** Index-plus-middle is a
shape your hand genuinely makes while opening a fist into a palm, so the
stillness gate is what keeps it from seeking mid-transition. Measured: safe for
openings up to about 2.5 seconds, and a real hand opens in roughly 0.3 s. Open
your hand in slow motion over three seconds or more and it will register as a
deliberate peace sign -- at that point it is genuinely indistinguishable from
one. `tests/test_state_machine.py` pins both the safe range and that boundary.

To swap the two seek directions, exchange the `l` and `j` keys in
`GESTURE_ACTIONS` in `config.py`. Nothing else changes.

Anything else is `unknown` and does nothing. Of the 32 possible finger patterns
only six mean something, and a half-formed pose is deliberately ignored rather
than rounded to the nearest command.

---

## Setup

Requires **Python 3.11 or 3.12** on Windows.

```bash
py -3.12 -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

Check the install — this is the one that catches the most common failure:

```bash
python -c "import mediapipe as mp; print(mp.__version__); print(mp.solutions.hands)"
```

It must print `0.10.21` and a class. See [Why mediapipe is pinned](#why-mediapipe-is-pinned).

---

## Usage

Open a YouTube video in Chrome, Edge or Firefox, then:

```bash
python main.py
```

Hold a pose still for about a quarter second. The overlay shows a progress bar
filling; when it completes, the command fires and a cooldown bar counts down.

The bottom-left corner lists every gesture and what it does, with the one you
are currently making highlighted. It is generated from `GESTURE_ACTIONS`, so it
stays correct if you change the mapping. Set `SHOW_LEGEND = False` in
`config.py` to hide it.

### Trying it safely first

```bash
python main.py --dry-run
```

Runs the whole pipeline but prints `COMMAND: play / pause` instead of pressing
anything. Use this to check your gestures register before letting it touch a
real browser.

### All options

| Flag | Effect |
|---|---|
| `--dry-run` | Print commands instead of sending keystrokes |
| `--camera N` | Use camera index N (default 0) |
| `--list-cameras` | Show which camera indices work |
| `--no-overlay` | Run without the preview window |
| `--record FILE` | Save landmarks to FILE while running |
| `--replay FILE` | Re-run a saved recording, no camera needed |

### Quitting

Press `q` or `Esc` in the preview window, or **Ctrl+C in the terminal**.

Ctrl+C is usually the one you want: once the app focuses the browser to send a
key, the preview window no longer has the keyboard, so `q` will not reach it.

---

## How it works

```
webcam ─→ hand_detector ─→ gesture_classifier ─→ command_dispatcher ─→ browser
          21 landmarks      pose label            when to fire         keystroke
```

| File | Responsibility |
|---|---|
| `main.py` | Capture loop, CLI, recording and replay |
| `hand_detector.py` | MediaPipe wrapper; the only file that imports mediapipe |
| `gesture_classifier.py` | Landmarks to a gesture label |
| `command_dispatcher.py` | Debouncing, browser focus, keystrokes |
| `overlay.py` | Preview drawing |
| `config.py` | Every threshold, timing and the gesture map |

`config.py` holds all the numbers; no other file contains a magic constant.
Adding a gesture means one enum member, one rule, and one dict entry.

### Deciding which fingers are extended

The textbook rule is `tip.y < pip.y` — a finger is up if its tip is above its
middle knuckle. That only works while the hand is upright. Tilt it ninety
degrees and every finger reads as curled, because "above" stopped meaning
"extended".

This project compares **distances to a reference point** instead:

> a digit is extended when its tip is further from the reference point than its
> own middle joint is

Curling a finger folds the tip back toward the palm, so it ends up nearer the
wrist than the knuckle. That holds at any rotation, anywhere in frame, at any
distance from the camera.

The thumb uses the **base of the pinky** as its reference rather than the wrist,
because the thumb folds sideways across the palm instead of curling toward the
wrist. Same rule, different reference point.

All distances are divided by a **hand scale** (wrist to middle knuckle), so
thresholds behave the same whether your hand is near the camera or far from it.

### Deciding when to act

Running the classifier every frame is not enough. A pose held for two seconds is
sixty identical answers, and acting on each would make the video strobe. Four
rules turn that stream into discrete commands:

1. **Stability** — the pose must persist for `STABILITY_SECONDS` (0.25s).
2. **Stillness** — the hand must be still while that timer runs.
3. **Cooldown** — after firing, ignore everything briefly.
4. **Re-arm** — a gesture cannot fire twice in a row while held. Drop your hand
   and raise it again, or make a different gesture.

Rule 2 is what solves the hardest case. Opening a fist into a palm passes
through one, two, three and four extended fingers — so the hand briefly *is*
"point" on the way to "open palm". A slow hand can hold that shape longer than
the stability window, so waiting alone does not help. But a hand in transit is
**moving**, and requiring stillness rules the intermediate poses out directly.

### Repeating a command

Drop your hand out of frame and raise it again. That is the intended way, and it
is why the absence reset exists.

Volume up and down are marked `repeatable` in `config.py`, so they fire
repeatedly while held — stepping the volume several times is the normal way to
use them.

---

## Tuning

Guessing at thresholds by waving at the camera is slow and unrepeatable. Record
a real session instead, then replay it while changing values:

```bash
python main.py --dry-run --record session.jsonl
```

```bash
python main.py --replay session.jsonl
```

Replay is deterministic — it uses the recorded timestamps and needs no camera —
so the same file always produces the same commands. Change a threshold in
`config.py`, replay, and compare.

The values most worth tuning, all in `config.py`:

| Constant | Raise it if… | Lower it if… |
|---|---|---|
| `MOTION_MAX` | commands never fire (hand tremor blocks them) | commands fire while your hand is moving |
| `STABILITY_SECONDS` | commands fire accidentally | it feels sluggish |
| `EXTENSION_HYSTERESIS` | the finger readout flickers | fingers feel unresponsive |
| `THUMB_CLEARANCE` | a fist is misread as thumbs-up | a real thumbs-up is not recognised |
| `POINT_DEADZONE` | the L fires when you meant to point | the L shape is not detected |

---

## Testing

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest tests/ -q
```

229 tests, none of which need a camera or a hand. They run on synthetic
landmarks, which makes the awkward cases repeatable — in particular the
fist-to-palm transition, verified at four different hand speeds.

`tests/synthetic_hands.py` builds fake hands at any rotation and scale. That is
what proves the rotation-invariance claim above rather than just asserting it.

---

## Troubleshooting

**"the camera is returning an almost completely black image"**
The lens is covered. Check for a privacy shutter or sticker on the webcam.

**No landmarks appear, but the image looks fine**
Wrong camera. Run `python main.py --list-cameras` — laptops often expose an
infrared camera as well, and MediaPipe handles its washed-out output badly.

**"No browser window found"**
Open YouTube in Chrome, Edge or Firefox. The app matches the browser's own
window-title suffix, so a browser must actually be running.

**Gestures register but YouTube does nothing**
Something else has keyboard focus. Click the video once. If it persists, check
the terminal — the app prints `SENT: …` for every key it delivers.

**Volume changes the system volume, not YouTube's slider**
That is intentional. YouTube's up/down arrows only control volume when the
*player element* has focus; anywhere else on the page they scroll instead.
Focusing the browser window does not focus the player, so arrows would be
unreliable. The OS media keys always work.

**Frame rate is low**
`config.CAPTURE_BACKEND` is set to Media Foundation. On this project's
development machine DirectShow ran at 9.9 fps because its auto-exposure chose a
100 ms exposure, while Media Foundation ran at 30 fps. On other hardware the
opposite can be true — measure before changing it.

---

## Why mediapipe is pinned

`requirements.txt` pins `mediapipe==0.10.21`. Do not "upgrade" it.

MediaPipe **removed** the legacy solutions API in version 0.10.31. Newer
versions install perfectly and then fail at runtime with:

```
AttributeError: module 'mediapipe' has no attribute 'solutions'
```

0.10.21 is the last release that still ships `mediapipe/python/solutions/hands.py`.
It provides a cp312 wheel, so it works on Python 3.12 — the Python version was
never the problem, the mediapipe version is. It also pins `numpy<2` and
`protobuf<5` itself, which resolves the other common install conflict.

`requirements.txt` lists `opencv-contrib-python` and not `opencv-python`,
because mediapipe depends on the contrib build already and installing both puts
two packages providing `cv2` on disk, where they shadow each other.

---

## Limitations

- One hand at a time (`max_num_hands=1`)
- Static poses only — no swipes or motion gestures
- Needs reasonable lighting; a dark room forces the camera into long exposures,
  which lowers the frame rate
- Volume controls system volume rather than YouTube's own slider
