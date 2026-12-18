#!/usr/bin/env python3
"""
Air-Gesture Media & Video Controller
====================================

Control media playback with hand gestures in front of your laptop webcam.
Everything runs locally: OpenCV grabs frames, MediaPipe Hands finds 21 hand
landmarks, and key presses go out through Windows SendInput (pyautogui on macOS/Linux).

Gestures (while ACTIVE):
    Index finger (either hand) moves up / down -> volume up / down (smooth steps)
    Open hand swipes up / down                 -> volume up / down (3 steps)
    Hand swipes right (pointing or open hand)  -> seek forward  (right arrow)
    Hand swipes left  (pointing or open hand)  -> seek backward (left arrow)
    Open palm (either hand), hold 0.6 s        -> play / pause
    Closed fist (either hand), hold 1.0 s      -> toggle ACTIVE <-> LOCKED
    Pinch (thumb + index tips touch), move up / down -> screen brightness up / down
                                                  (like a knob; let go to stop)

Run:
    python main.py               # preview window with HUD
    python main.py --headless    # no window, runs in the background
    python main.py --dry-run     # detect gestures but never press keys
    python main.py --test-brightness   # no camera: dim the screen and restore it

Seeking uses the arrow keys, which (unlike the volume and play/pause media
keys) only reach the window that has keyboard focus. On Windows the controller
finds your video window (YouTube, Netflix, your browser or player) and brings it
to the front before each seek, so the preview window can't swallow the keys.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import shutil
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Optional, Sequence, Tuple

# Quiet MediaPipe / TFLite native logging (must be set before import).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

import contextlib

mp = None  # imported lazily by HandTracker (inside quiet_native_stderr)


@contextlib.contextmanager
def quiet_native_stderr(enabled: bool = True):
    """Hide C++ log spam (glog/TFLite) printed while MediaPipe loads.

    Python exceptions are unaffected; they are raised, not printed.
    """
    if not enabled:
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class Config:
    # --- Cooldowns (seconds) ------------------------------------------------
    volume_cooldown: float = 0.15      # between smooth volume steps
    seek_cooldown: float = 0.8         # between horizontal skips
    playpause_cooldown: float = 0.8    # between play/pause toggles
    lock_cooldown: float = 1.2         # between lock/unlock toggles

    # --- Hold durations (seconds) ------------------------------------------
    palm_hold_time: float = 0.6
    fist_hold_time: float = 1.0

    # --- Motion analysis ----------------------------------------------------
    # Rolling buffer of palm-centre positions (per hand) used to measure motion.
    motion_window: float = 0.30        # seconds of history to compare
    min_samples: int = 3               # need this many frames before judging (works down to ~10 FPS)
    # Distances below are in "frame heights" (x is aspect-corrected), measured
    # across the motion window.
    volume_threshold: float = 0.07     # vertical travel that counts as a move (pointing)
    palm_volume_threshold: float = 0.16  # vertical travel for an open-hand volume swipe
    palm_volume_steps: int = 3         # volume steps per open-hand swipe (2% each on Windows)
    swipe_threshold: float = 0.15      # horizontal travel that counts as a swipe
    axis_dominance: float = 1.5        # |major axis| must beat |minor| by this (volume)
    seek_axis_dominance: float = 1.3   # same, for swipes (a sideways swipe arcs a little)
    return_block: float = 1.5          # ignore the opposite swipe this long after a seek
                                       # (that's just your hand moving back into place)
    steady_threshold: float = 0.045    # max travel for a "held still" pose
    post_swipe_quiet: float = 0.35     # ignore volume right after a swipe
    lost_grace: float = 0.25           # keep motion history through brief tracking dropouts
    point_grace: float = 0.30          # a hand pointing this recently still counts as pointing

    # --- Seek ---------------------------------------------------------------
    seek_presses: int = 1              # key presses per swipe (YouTube arrows: 5 s each, Netflix/Prime: 10 s)
    seek_hand: str = "any"             # "any", "right" or "left": which hand may swipe to seek

    # --- Volume step size ---------------------------------------------------
    max_volume_steps: int = 3          # key presses per trigger on fast moves

    # --- Pinch -> brightness ------------------------------------------------
    # Thumb-tip to index-tip distance, as a fraction of hand size (wrist to
    # middle knuckle). Two thresholds so a pinch doesn't flicker on and off.
    # v5 used 0.30 / 0.45 alone, but an open hand with the thumb resting next
    # to the index finger measures about 0.4, so a hand could get stuck as a
    # "pinch" and block every other gesture. v6 also requires the thumb tip
    # to be at the index *tip* (much closer to it than to the index middle
    # joint), which a relaxed open hand never is.
    pinch_on: float = 0.25             # closer than this starts a pinch
    pinch_off: float = 0.35            # farther than this ends it
    pinch_tip_on: float = 0.60         # thumb-tip->index-tip / thumb-tip->index-middle-joint
    pinch_tip_off: float = 0.90
    pinch_arm_time: float = 0.15       # pinch must last this long before it does anything
    post_pinch_quiet: float = 0.5      # ignore swipes / volume this long after letting go
    pinch_smoothing: float = 0.35      # 0..1, higher = follows the hand faster (less smooth)


# MediaPipe's 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                    # palm base
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

Landmarks = Sequence[Tuple[float, float]]  # 21 normalized (x, y) pairs


# --------------------------------------------------------------------------- #
# Hand tracking (MediaPipe) - supports both the legacy and the Tasks API
# --------------------------------------------------------------------------- #

class HandTracker:
    """Finds up to two hands. process() returns [("Left"|"Right", 21 landmarks), ...].

    The label is the user's real hand. MediaPipe assumes a mirrored (selfie)
    image, which is what main() feeds it after cv2.flip(frame, 1). If your
    camera driver already mirrors the picture, use --camera-mirrored (main()
    then skips the flip).
    """

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH,
                 detection_conf: float = 0.6, tracking_conf: float = 0.5, verbose: bool = False,
                 swap_hands: bool = False):
        global mp
        if mp is None:
            try:
                with quiet_native_stderr(not verbose):
                    import mediapipe as _mp
            except ImportError as exc:
                raise RuntimeError("mediapipe is not installed: pip install -r requirements.txt") from exc
            mp = _mp

        self._legacy = None
        self._landmarker = None
        self._last_ts_ms = -1
        self._verbose = verbose
        self._frames = 0
        self._swap = swap_hands

        legacy_hands = getattr(getattr(mp, "solutions", None), "hands", None)
        if legacy_hands is not None:
            # mediapipe < 0.10.30 ships the classic "solutions" API with a
            # bundled model, so nothing has to be downloaded.
            self._legacy = legacy_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=detection_conf,
                min_tracking_confidence=tracking_conf,
            )
            self.backend = "mediapipe.solutions.hands"
            return

        # Newer mediapipe: the Tasks API, which needs a .task model file.
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        ensure_model(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=detection_conf,
            min_hand_presence_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        with quiet_native_stderr(not verbose):
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        self.backend = "mediapipe.tasks HandLandmarker"

    def process(self, frame_bgr: np.ndarray) -> List[Tuple[str, List[Tuple[float, float]]]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self._legacy is not None:
            rgb.flags.writeable = False
            res = self._legacy.process(rgb)
            if not res.multi_hand_landmarks:
                return []
            found = [(hd.classification[0].label, [(lm.x, lm.y) for lm in hl.landmark])
                     for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness)]
            return self._label(found)

        # VIDEO mode needs strictly increasing timestamps.
        ts_ms = int(time.monotonic() * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        self._frames += 1
        # The graph logs a harmless warning on its first frames; hide just those.
        with quiet_native_stderr(not self._verbose and self._frames <= 5):
            res = self._landmarker.detect_for_video(image, ts_ms)
        if not res.hand_landmarks:
            return []
        found = [(hd[0].category_name, [(lm.x, lm.y) for lm in hl])
                 for hl, hd in zip(res.hand_landmarks, res.handedness)]
        return self._label(found)

    def _label(self, found):
        if self._swap:
            found = [("Right" if lab == "Left" else "Left", lm) for lab, lm in found]
        # Two hands occasionally get the same label. In the mirrored view your
        # left hand is on the left of the screen, so fall back to position.
        if len(found) == 2 and found[0][0] == found[1][0]:
            a, b = sorted(found, key=lambda h: h[1][WRIST][0])
            found = [("Left", a[1]), ("Right", b[1])]
        return found

    def close(self) -> None:
        if self._legacy is not None:
            self._legacy.close()
        if self._landmarker is not None:
            with quiet_native_stderr(not self._verbose):
                self._landmarker.close()


def ensure_model(path: Path) -> None:
    """Download the hand-landmark model once (about 7.8 MB) if it is missing."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[setup] Downloading hand landmark model to {path} ...", flush=True)
    tmp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the MediaPipe hand model ({exc}).\n"
            f"Download it manually from:\n  {MODEL_URL}\nand save it as:\n  {path}"
        ) from exc
    print("[setup] Model ready.", flush=True)


# --------------------------------------------------------------------------- #
# Hand pose helpers
# --------------------------------------------------------------------------- #

def _dist(a: Tuple[float, float], b: Tuple[float, float], aspect: float) -> float:
    return math.hypot((a[0] - b[0]) * aspect, a[1] - b[1])


def finger_states(lm: Landmarks, aspect: float) -> List[bool]:
    """[thumb, index, middle, ring, pinky] -> True if extended.

    Uses distances rather than raw y comparisons so it works when the hand is
    tilted. A finger is extended when its tip is clearly farther from the wrist
    than its middle (PIP) joint.
    """
    wrist = lm[WRIST]
    fingers = []
    for tip, pip in ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
                     (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)):
        fingers.append(_dist(lm[tip], wrist, aspect) > _dist(lm[pip], wrist, aspect) * 1.12)

    # Thumb: extended when its tip sticks out away from the palm, measured
    # against the pinky knuckle (folded thumbs sit across the palm).
    thumb = (_dist(lm[THUMB_TIP], lm[PINKY_MCP], aspect)
             > _dist(lm[THUMB_MCP], lm[PINKY_MCP], aspect) * 1.25)
    return [thumb] + fingers


def classify_pose(lm: Landmarks, aspect: float) -> str:
    """Returns 'palm', 'fist', 'point' (index finger only) or 'other'."""
    states = finger_states(lm, aspect)
    if all(states):
        return "palm"
    if not any(states[1:]):  # four fingers curled; thumb position varies in a fist
        return "fist"
    if states[1] and not any(states[2:]):  # index out, middle/ring/pinky curled
        return "point"
    return "other"


def pinch_tip_ratio(lm: Landmarks, aspect: float) -> float:
    """Thumb tip's distance to the index TIP divided by its distance to the
    index middle joint (PIP). Well under 1 only when the thumb is really
    touching the fingertip; about 1.3 or more when the thumb rests beside the
    index finger of an open hand."""
    return _dist(lm[THUMB_TIP], lm[INDEX_TIP], aspect) / max(1e-6, _dist(lm[THUMB_TIP], lm[INDEX_PIP], aspect))


def pinch_ratio(lm: Landmarks, aspect: float) -> float:
    """Thumb-tip to index-tip distance divided by hand size (wrist to middle
    knuckle), so it doesn't depend on how far the hand is from the camera.
    About 0.1-0.25 when the tips touch, 0.8+ for an open hand.

    Returns a large number when the index finger is curled into the palm: in a
    fist the thumb can rest close to the index tip, and a fist must never be
    taken for a pinch (it locks the controller).
    """
    size = _dist(lm[WRIST], lm[MIDDLE_MCP], aspect)
    if size < 1e-6:
        return 99.0
    index_reach = _dist(lm[INDEX_TIP], lm[WRIST], aspect) / max(1e-6, _dist(lm[INDEX_MCP], lm[WRIST], aspect))
    if index_reach < 1.15:          # index tip folded back to the knuckles = fist
        return 99.0
    return _dist(lm[THUMB_TIP], lm[INDEX_TIP], aspect) / size


def palm_center(lm: Landmarks) -> Tuple[float, float]:
    idx = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
    return (sum(lm[i][0] for i in idx) / len(idx), sum(lm[i][1] for i in idx) / len(idx))


# --------------------------------------------------------------------------- #
# Gesture engine (pure logic, time-injectable so it can be unit-tested)
# --------------------------------------------------------------------------- #

ACTIVE, LOCKED = "ACTIVE", "LOCKED"
LEFT, RIGHT = "Left", "Right"
Hands = Sequence[Tuple[str, Landmarks]]  # [("Left"|"Right", landmarks), ...]


class HandState:
    """Motion history and hold timer for one hand (left or right)."""

    def __init__(self):
        self.history: Deque[Tuple[float, float, float]] = deque()  # (t, x, y) of palm centre
        self.last_seen_t = -1e9
        self.last_point_t = -1e9    # last time this hand was in the pointing pose
        self.pose = "none"
        self.hold_pose: Optional[str] = None
        self.hold_start = 0.0
        self.hold_latched = False   # a hold fired; wait for the pose to change
        self.hold_progress = 0.0    # 0..1 for the HUD ring
        self.motion = (0.0, 0.0)    # last (dx, dy) over the window
        self.pinching = False       # thumb + index tips together (with hysteresis)
        self.pinch_start = 0.0
        self.pinch_ratio = 99.0
        self.last_pinch_t = -1e9    # last time this hand was pinching

    def reset_hold(self) -> None:
        self.hold_pose = None
        self.hold_latched = False
        self.hold_progress = 0.0

    def latch_hold(self) -> None:
        # After a motion gesture the pose must change before a hold can fire.
        self.hold_pose = self.pose
        self.hold_latched = True
        self.hold_progress = 0.0


class GestureEngine:
    """Turns tracked hands into actions.

    ACTIVE:
      index finger (either hand) up / down  -> volume up / down
      hand swiped right (not a fist)        -> seek forward
      hand swiped left  (not a fist)        -> seek backward
      open palm (either hand) held still    -> play / pause
      pinch (thumb + index) moved up / down -> brightness up / down (knob)
    Always:
      fist (either hand) held still         -> lock / unlock
    """

    def __init__(self, cfg: Config, start_locked: bool = False):
        self.cfg = cfg
        self.state = LOCKED if start_locked else ACTIVE
        self.hands = {LEFT: HandState(), RIGHT: HandState()}
        self.last_fired = {"volume": -1e9, "seek": -1e9, "playpause": -1e9, "lock": -1e9}
        self.last_swipe_t = -1e9
        self.last_swipe_dir = 0         # +1 forward, -1 back
        # Brightness knob: which hand is turning it, where the pinch started
        # and how far the hand has moved since (frame heights, + = up).
        self.pinch_hand: Optional[str] = None
        self.pinch_anchor_y = 0.0
        self.pinch_y = 0.0
        self.pinch_offset: Optional[float] = None   # None = not turning the knob

    # -- helpers -------------------------------------------------------------
    def _ready(self, key: str, cooldown: float, now: float) -> bool:
        return now - self.last_fired[key] >= cooldown

    def _fire(self, key: str, now: float) -> None:
        self.last_fired[key] = now

    def toggle_lock(self, now: float) -> str:
        self.state = ACTIVE if self.state == LOCKED else LOCKED
        self._fire("lock", now)
        for st in self.hands.values():
            st.history.clear()
        return "UNLOCKED" if self.state == ACTIVE else "LOCKED"

    # -- main entry point ----------------------------------------------------
    def update(self, hands: Hands, now: float, aspect: float = 16 / 9) -> List[str]:
        """Feed one frame's hands. Returns the list of actions to perform.

        Actions: 'volume_up', 'volume_down', 'seek_forward', 'seek_backward',
        'playpause', 'lock', 'unlock', 'brightness_start', 'brightness_end'.
        While the brightness knob is held, self.pinch_offset is how far the
        pinching hand has moved up (+) or down (-) since the pinch started.
        """
        seen = {}
        for label, lm in hands or ():
            if label in self.hands and label not in seen:
                seen[label] = lm
        actions: List[str] = []
        for label, st in self.hands.items():
            actions += self._update_hand(label, st, seen.get(label), now, aspect)
        actions += self._update_knob(seen, now)
        return actions

    def _end_knob(self) -> List[str]:
        if self.pinch_hand is None:
            return []
        self.pinch_hand = None
        self.pinch_offset = None
        return ["brightness_end"]

    def _update_knob(self, seen, now: float) -> List[str]:
        """Pinch and move up / down = brightness, one hand at a time."""
        cfg = self.cfg
        if self.pinch_hand is not None:
            st = self.hands[self.pinch_hand]
            if self.state == LOCKED or not st.pinching:
                return self._end_knob()
            lm = seen.get(self.pinch_hand)
            if lm is not None:
                y = palm_center(lm)[1]
                a = cfg.pinch_smoothing
                self.pinch_y = self.pinch_y * (1 - a) + y * a     # smooth out jitter
                self.pinch_offset = self.pinch_anchor_y - self.pinch_y   # up = positive
            return []
        if self.state == LOCKED:
            return []
        for label, st in self.hands.items():
            lm = seen.get(label)
            if lm is not None and st.pinching and now - st.pinch_start >= cfg.pinch_arm_time:
                self.pinch_hand = label
                self.pinch_anchor_y = self.pinch_y = palm_center(lm)[1]
                self.pinch_offset = 0.0
                return ["brightness_start"]
        return []

    def _update_hand(self, label: str, st: HandState, lm: Optional[Landmarks],
                     now: float, aspect: float) -> List[str]:
        cfg = self.cfg
        actions: List[str] = []

        if lm is None:
            # Fast swipes blur the hand and tracking can drop for a frame or
            # two, so only forget the motion history after a real absence.
            st.pose = "none"
            st.reset_hold()
            st.motion = (0.0, 0.0)
            if now - st.last_seen_t > cfg.lost_grace:
                st.history.clear()
                st.pinching = False     # hand gone: let go of the knob
            return actions

        st.last_seen_t = now
        st.pose = classify_pose(lm, aspect)
        # Pinch beats every other pose: while thumb and index touch, the hand
        # can't seek, change volume, play/pause or lock.
        st.pinch_ratio = pinch_ratio(lm, aspect)
        tip = pinch_tip_ratio(lm, aspect)
        was_pinching = st.pinching
        if st.pinching:
            st.pinching = st.pinch_ratio < cfg.pinch_off and tip < cfg.pinch_tip_off
        else:
            st.pinching = st.pinch_ratio < cfg.pinch_on and tip < cfg.pinch_tip_on
            if st.pinching:
                st.pinch_start = now
        if st.pinching:
            st.pose = "pinch"
            st.last_pinch_t = now
        elif was_pinching:
            # Just let go: opening the fingers and moving away must not count
            # as a swipe, so start the motion history afresh.
            st.history.clear()
        if st.pose == "point":
            st.last_point_t = now

        # Rolling buffer of palm-centre positions. The palm centre (wrist and
        # knuckles) moves with the pointing finger but doesn't jump when the
        # fingers open or close, so changing pose never looks like a swipe.
        cx, cy = palm_center(lm)
        st.history.append((now, cx, cy))
        while st.history and now - st.history[0][0] > cfg.motion_window:
            st.history.popleft()

        dx = dy = 0.0
        enough = len(st.history) >= cfg.min_samples
        if enough:
            _, x0, y0 = st.history[0]
            dx = (cx - x0) * aspect   # aspect-correct so x and y are comparable
            dy = cy - y0              # +dy means the hand moved DOWN the frame
        st.motion = (dx, dy)
        steady = enough and math.hypot(dx, dy) < cfg.steady_threshold

        # ---- Holds: fist (lock toggle, always) and open palm (play/pause) --
        recent_pinch = st.pose == "pinch" or now - st.last_pinch_t < cfg.post_pinch_quiet
        if st.pose in ("fist", "palm"):
            if st.hold_pose != st.pose or not steady or recent_pinch:
                if st.hold_pose != st.pose:
                    st.hold_latched = False
                st.hold_pose = st.pose
                st.hold_start = now
                st.hold_progress = 0.0
            elif not st.hold_latched:
                need = cfg.fist_hold_time if st.pose == "fist" else cfg.palm_hold_time
                held = now - st.hold_start
                st.hold_progress = min(1.0, held / need)
                if held >= need:
                    if st.pose == "fist" and self._ready("lock", cfg.lock_cooldown, now):
                        actions.append("unlock" if self.state == LOCKED else "lock")
                        self.toggle_lock(now)
                        st.hold_latched = True
                    elif (st.pose == "palm" and self.state == ACTIVE
                          and self._ready("playpause", cfg.playpause_cooldown, now)):
                        actions.append("playpause")
                        self._fire("playpause", now)
                        st.hold_latched = True
        else:
            st.reset_hold()

        if self.state == LOCKED or not enough:
            return actions
        if recent_pinch:
            st.history.clear()          # hand settling after the pinch: not a swipe
            return actions

        # ---- Motion gestures. A frame or two of blur can misread the pose
        # mid-swipe, so a hand that was pointing a moment ago still counts.
        pointing = st.pose == "point" or (
            st.pose in ("other", "none") and now - st.last_point_t <= cfg.point_grace)
        adx, ady = abs(dx), abs(dy)

        # Horizontal swipe -> seek. Swipe right = forward, swipe left = back,
        # with a pointing finger OR an open hand (anything but a fist). Right
        # after a seek, the swipe the other way is ignored for a moment: that
        # is just the hand moving back to where it started.
        hand_ok = cfg.seek_hand == "any" or label.lower() == cfg.seek_hand.lower()
        if (hand_ok and st.pose != "fist"
                and adx > ady * cfg.seek_axis_dominance and adx >= cfg.swipe_threshold):
            direction = 1 if dx > 0 else -1
            is_return = (direction == -self.last_swipe_dir
                         and now - self.last_swipe_t < cfg.return_block)
            if not is_return and self._ready("seek", cfg.seek_cooldown, now):
                action = "seek_forward" if direction > 0 else "seek_backward"
                actions.extend([action] * max(1, cfg.seek_presses))
                self._fire("seek", now)
                self.last_swipe_t = now
                self.last_swipe_dir = direction
                st.history.clear()      # don't let the same motion fire twice
                st.latch_hold()
            return actions

        # Vertical move -> volume. Pointing finger: smooth steps while it
        # moves. Open hand: a clear, bigger swipe up / down gives a few steps
        # (bigger so that just raising your palm to pause doesn't do it).
        open_hand = st.pose in ("palm", "other") and not pointing
        if not (pointing or open_hand):
            return actions
        need = cfg.volume_threshold if pointing else cfg.palm_volume_threshold
        if (ady > adx * cfg.axis_dominance and ady >= need
                and now - self.last_swipe_t >= cfg.post_swipe_quiet
                and self._ready("volume", cfg.volume_cooldown, now)):
            if pointing:
                steps = max(1, min(cfg.max_volume_steps, int(ady / cfg.volume_threshold)))
            else:
                steps = cfg.palm_volume_steps
                st.history.clear()      # one swipe = one change
            # Raising the hand decreases y -> volume up.
            actions.extend(["volume_up" if dy < 0 else "volume_down"] * steps)
            self._fire("volume", now)
            st.latch_hold()

        return actions


# --------------------------------------------------------------------------- #
# OS-level key presses
# --------------------------------------------------------------------------- #

ACTION_KEYS = {
    "volume_up": "volumeup",
    "volume_down": "volumedown",
    "seek_forward": "right",
    "seek_backward": "left",
    "playpause": "playpause",
}
SEEK_ACTIONS = ("seek_forward", "seek_backward")
# --seek-keys jl: YouTube's J / L shortcuts (10 s, work anywhere on the page).
SEEK_KEYS_JL = {"seek_forward": "l", "seek_backward": "j"}


class WindowsKeys:
    """Sends keys on Windows with SendInput (no pyautogui needed) and keeps the
    seek keys going to your player instead of this program's windows.

    Media keys (volume, play/pause) work wherever focus is, but arrow keys only
    reach the window in front. When the camera window (or the console that
    start.bat opened) is in front, arrow presses land there and the video never
    sees them. So this remembers the last *other* window you used (your browser
    or player) and brings it to the front before each seek.
    """

    TERMINAL_CLASSES = {"ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS",
                        "PseudoConsoleWindow"}
    VK = {"left": 0x25, "right": 0x27, "j": 0x4A, "l": 0x4C,
          "volumeup": 0xAF, "volumedown": 0xAE, "playpause": 0xB3}
    EXTENDED = {"left", "right", "volumeup", "volumedown", "playpause"}

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ct = ctypes
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        u, k = self.user32, self.kernel32
        HWND, DWORD, BOOL, UINT = wintypes.HWND, wintypes.DWORD, wintypes.BOOL, wintypes.UINT
        u.GetForegroundWindow.restype = HWND
        u.GetWindowThreadProcessId.argtypes = [HWND, ctypes.POINTER(DWORD)]
        u.GetWindowThreadProcessId.restype = DWORD
        u.GetClassNameW.argtypes = [HWND, wintypes.LPWSTR, ctypes.c_int]
        u.GetWindowTextW.argtypes = [HWND, wintypes.LPWSTR, ctypes.c_int]
        for name in ("SetForegroundWindow", "IsWindow", "IsWindowVisible", "IsIconic",
                     "BringWindowToTop"):
            getattr(u, name).argtypes = [HWND]
            getattr(u, name).restype = BOOL
        u.ShowWindow.argtypes = [HWND, ctypes.c_int]
        u.AttachThreadInput.argtypes = [DWORD, DWORD, BOOL]
        u.MapVirtualKeyW.argtypes = [UINT, UINT]
        u.MapVirtualKeyW.restype = UINT
        k.GetConsoleWindow.restype = HWND
        k.OpenProcess.argtypes = [DWORD, BOOL, DWORD]
        k.OpenProcess.restype = wintypes.HANDLE
        k.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, DWORD, wintypes.LPWSTR,
                                                 ctypes.POINTER(DWORD)]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.GetCurrentThreadId.restype = DWORD

        ULONG_PTR = ctypes.c_size_t

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", DWORD),
                        ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]

        class MOUSEINPUT(ctypes.Structure):   # only here so the union has the right size
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", DWORD),
                        ("dwFlags", DWORD), ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]

        class _U(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", DWORD), ("u", _U)]

        self.KEYBDINPUT, self.INPUT = KEYBDINPUT, INPUT
        u.SendInput.argtypes = [UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        u.SendInput.restype = UINT

        self.pid = os.getpid()
        self.console = k.GetConsoleWindow()
        self.target = None          # last foreground window that isn't ours
        self.target_title = ""

    # -- window helpers --------------------------------------------------------
    def _pid_of(self, hwnd) -> int:
        from ctypes import wintypes
        pid = wintypes.DWORD(0)
        self.user32.GetWindowThreadProcessId(hwnd, self.ct.byref(pid))
        return pid.value

    def _class_of(self, hwnd) -> str:
        buf = self.ct.create_unicode_buffer(256)
        self.user32.GetClassNameW(hwnd, buf, 256)
        return buf.value

    def _title_of(self, hwnd) -> str:
        buf = self.ct.create_unicode_buffer(256)
        self.user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value

    def _is_ours(self, hwnd) -> bool:
        if not hwnd:
            return True
        if hwnd == self.console or self._pid_of(hwnd) == self.pid:
            return True
        # Any terminal window (e.g. the one start.bat runs in) is never the player.
        return self._class_of(hwnd) in self.TERMINAL_CLASSES

    def foreground_title(self) -> str:
        hwnd = self.user32.GetForegroundWindow()
        return (self._title_of(hwnd) or self._class_of(hwnd)) if hwnd else "(none)"

    # -- finding the player -----------------------------------------------------
    PLAYER_EXES = {"chrome.exe", "opera.exe", "opera_gx.exe", "msedge.exe", "firefox.exe",
                   "brave.exe", "vivaldi.exe", "vlc.exe", "mpc-hc64.exe", "mpc-hc.exe",
                   "mpc-be64.exe", "potplayermini64.exe", "wmplayer.exe", "netflix.exe",
                   "applicationframehost.exe", "video.ui.exe", "microsoft.media.player.exe"}
    MEDIA_WORDS = ("youtube", "netflix", "prime video", "disney+", "twitch", "hulu",
                   "vlc", "media player", "hotstar", "crunchyroll")

    def _exe_of(self, hwnd) -> str:
        pid = self._pid_of(hwnd)
        if not pid:
            return ""
        k = self.kernel32
        h = k.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ""
        try:
            from ctypes import wintypes
            buf = self.ct.create_unicode_buffer(520)
            size = wintypes.DWORD(520)
            if k.QueryFullProcessImageNameW(h, 0, buf, self.ct.byref(size)):
                return os.path.basename(buf.value).lower()
            return ""
        finally:
            k.CloseHandle(h)

    def _score(self, hwnd) -> int:
        """How likely a window is to be the video: 0 = not a candidate."""
        u = self.user32
        if not u.IsWindowVisible(hwnd) or self._is_ours(hwnd):
            return 0
        title = self._title_of(hwnd)
        if not title:
            return 0
        t = title.lower()
        score = 1
        if self._exe_of(hwnd) in self.PLAYER_EXES:
            score += 2
        if any(w in t for w in self.MEDIA_WORDS):
            score += 4
        if hwnd == self.target:
            score += 1          # the last window you actually used wins ties
        return score

    def find_player(self):
        """Best window to send seek keys to, searched top to bottom (Z-order)."""
        found = []
        WNDENUMPROC = self.ct.WINFUNCTYPE(self.ct.c_bool, self.ct.c_void_p, self.ct.c_void_p)

        def cb(hwnd, _):
            sc = self._score(hwnd)
            if sc:
                found.append((sc, -len(found), hwnd))
            return True

        self.user32.EnumWindows(WNDENUMPROC(cb), 0)
        if not found:
            return None
        return max(found)[2]

    def poll(self) -> Optional[str]:
        """Call often. Remembers the last window you used; returns the title of
        the window seeks would go to when it changes."""
        u = self.user32
        hwnd = u.GetForegroundWindow()
        if hwnd and not self._is_ours(hwnd):
            self.target = hwnd
        now = time.monotonic()
        if now - getattr(self, "_last_scan", -1e9) < 0.5:
            return None
        self._last_scan = now
        best = self.find_player()
        title = (self._title_of(best) if best else "") or "(no window found - open your video)"
        if title != self.target_title:
            self.target_title = title
            return title
        return None

    def focus_target(self) -> bool:
        """Make sure the video window is in front before a seek key is sent."""
        u = self.user32
        fg = u.GetForegroundWindow()
        if not self._is_ours(fg):
            return True             # you're in the browser / player already
        t = self.find_player()
        if not t:
            return False
        if u.IsIconic(t):
            u.ShowWindow(t, 9)      # SW_RESTORE
        if self._bring_to_front(t, fg):
            return True
        # Windows refuses focus changes from a process that hasn't had input
        # lately. A blank key event (VK 0, ignored by apps) counts as input.
        self._send_vk(0, 0, 0)
        if self._bring_to_front(t, fg):
            return True
        # Last resort: minimise and restore, which Windows always lets through.
        u.ShowWindow(t, 6)          # SW_MINIMIZE
        u.ShowWindow(t, 9)          # SW_RESTORE
        time.sleep(0.15)
        return u.GetForegroundWindow() == t

    def _bring_to_front(self, t, fg) -> bool:
        u = self.user32
        me = self.kernel32.GetCurrentThreadId()
        fg_thread = u.GetWindowThreadProcessId(fg, None) if fg else 0
        attached = bool(fg_thread and fg_thread != me and u.AttachThreadInput(me, fg_thread, True))
        try:
            u.BringWindowToTop(t)
            u.SetForegroundWindow(t)
        finally:
            if attached:
                u.AttachThreadInput(me, fg_thread, False)
        for _ in range(10):         # up to ~0.1 s for the switch to happen
            if u.GetForegroundWindow() == t:
                time.sleep(0.05)    # let the page take keyboard focus
                return True
            time.sleep(0.01)
        return False

    # -- keys -------------------------------------------------------------------
    def _send_vk(self, vk: int, scan: int, flags: int) -> bool:
        down = self.INPUT(type=1)                           # INPUT_KEYBOARD
        down.u.ki = self.KEYBDINPUT(vk, scan, flags, 0, 0)
        up = self.INPUT(type=1)
        up.u.ki = self.KEYBDINPUT(vk, scan, flags | 0x0002, 0, 0)   # KEYEVENTF_KEYUP
        arr = (self.INPUT * 2)(down, up)
        return self.user32.SendInput(2, arr, self.ct.sizeof(self.INPUT)) == 2

    def press(self, key: str) -> bool:
        vk = self.VK[key]
        flags = 0x0001 if key in self.EXTENDED else 0      # KEYEVENTF_EXTENDEDKEY
        return self._send_vk(vk, self.user32.MapVirtualKeyW(vk, 0), flags)


ACTION_LABELS = {
    "volume_up": "VOLUME UP",
    "volume_down": "VOLUME DOWN",
    "seek_forward": "SEEK FORWARD >>",
    "seek_backward": "<< SEEK BACK",
    "playpause": "PLAY / PAUSE",
    "lock": "LOCKED",
    "unlock": "UNLOCKED",
}


class KeySender:
    """Presses keys. Windows: SendInput via WindowsKeys. macOS / Linux: pyautogui.
    Falls back to logging only (dry-run) if nothing can send keys."""

    def __init__(self, dry_run: bool = False, seek_keys: str = "arrows"):
        self.dry_run = dry_run
        self.pag = None
        self._mac_media = None
        self.seek_keys = seek_keys
        self.win: Optional[WindowsKeys] = None
        self._warned_focus = False
        self.backend = "none"
        if platform.system() == "Windows":
            try:
                self.win = WindowsKeys()
                self.backend = "Windows SendInput"
            except Exception as exc:
                print(f"[warn] Windows key sender unavailable ({exc}); trying pyautogui.", flush=True)
        if dry_run or self.win is not None:
            return
        # pyautogui imports `mouseinfo`, which calls sys.exit() on Linux when
        # tkinter is missing. We only press keys and never need it, so if it
        # aborts, mark it unavailable; pyautogui handles that ImportError fine.
        try:
            import mouseinfo  # noqa: F401
        except (Exception, SystemExit):
            sys.modules["mouseinfo"] = None
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)  # old escape in pyautogui's X11 code
                import pyautogui
        except (Exception, SystemExit) as exc:
            hint = ""
            if platform.system() == "Linux":
                hint = " On Linux, pyautogui needs an X11 session (DISPLAY set)."
            print(f"[warn] pyautogui unavailable ({exc or 'import aborted'}); running in "
                  f"dry-run mode (gestures are shown but no keys are pressed).{hint}", flush=True)
            self.dry_run = True
            return
        pyautogui.PAUSE = 0          # default 0.1 s sleep after every call would stall video
        pyautogui.FAILSAFE = False   # we never move the mouse; don't abort on corner position
        self.pag = pyautogui
        self.backend = "pyautogui"
        if platform.system() == "Linux":
            self._patch_linux_media_keys()
        elif platform.system() == "Darwin":
            self._setup_mac_media_keys()

    def _setup_mac_media_keys(self) -> None:
        """On macOS, pyautogui has no 'playpause' key and sends volume as a plain
        key code that recent macOS ignores. Send real media-key events instead
        (the same NX_KEYTYPE events the keyboard's media keys produce)."""
        try:
            from pyautogui import _pyautogui_osx as osx
            if hasattr(osx, "_specialKeyEvent"):
                self._mac_media = {
                    "volumeup": "KEYTYPE_SOUND_UP",
                    "volumedown": "KEYTYPE_SOUND_DOWN",
                    "playpause": "KEYTYPE_PLAY",
                }
                self._osx = osx
        except Exception as exc:
            print(f"[warn] macOS media keys unavailable ({exc}); using pyautogui defaults.", flush=True)

    def _patch_linux_media_keys(self) -> None:
        """pyautogui's X11 backend has no keycodes for media keys; add XF86 ones."""
        try:
            import Xlib.XK
            from pyautogui import _pyautogui_x11 as x11
            Xlib.XK.load_keysym_group("xf86")
            for name, keysym in (("volumeup", "XF86_AudioRaiseVolume"),
                                 ("volumedown", "XF86_AudioLowerVolume"),
                                 ("volumemute", "XF86_AudioMute"),
                                 ("playpause", "XF86_AudioPlay")):
                code = x11._display.keysym_to_keycode(Xlib.XK.string_to_keysym(keysym))
                if code:
                    x11.keyboardMapping[name] = code
        except Exception as exc:
            print(f"[warn] Could not map Linux media keys ({exc}).", flush=True)

    @property
    def live(self) -> bool:
        return not self.dry_run and (self.win is not None or self.pag is not None)

    def poll_focus(self) -> Optional[str]:
        if self.win is None:
            return None
        try:
            return self.win.poll()
        except Exception:
            return None

    def send(self, action: str) -> str:
        """Press the key for an action. Returns a short note for the log."""
        key = ACTION_KEYS.get(action)
        if key is None:
            return ""
        if action in SEEK_ACTIONS and self.seek_keys == "jl":
            key = SEEK_KEYS_JL[action]
        if not self.live:
            return "(dry-run, no key sent)"
        try:
            if self.win is not None:
                note = ""
                if action in SEEK_ACTIONS:
                    if not self.win.focus_target() and not self._warned_focus:
                        self._warned_focus = True
                        print("[warn] Couldn't bring your video window to the front. Click the "
                              "video once, then swipe again. (This warning shows once.)", flush=True)
                    note = f"-> {key.upper()} key to: {self.win.foreground_title()}"
                ok = self.win.press(key)
                return note if ok else f"(Windows blocked the key press: {key})"
            if self._mac_media and key in self._mac_media:
                self._osx._specialKeyEvent(self._mac_media[key], "down")
                self._osx._specialKeyEvent(self._mac_media[key], "up")
            else:
                self.pag.press(key)
        except Exception as exc:
            print(f"[warn] key press '{key}' failed: {exc}", flush=True)
            return "(key press failed)"
        return ""


# --------------------------------------------------------------------------- #
# Screen brightness
# --------------------------------------------------------------------------- #

class Brightness:
    """Changes screen brightness in a background thread, so slow monitors
    never stall the camera. Uses the screen_brightness_control package
    (Windows: WMI for laptop screens, DDC/CI for external monitors).

    If brightness can't be changed (package missing, desktop monitor without
    DDC/CI, remote desktop...), it prints one message and the pinch gesture
    just shows "n/a"; everything else keeps working.
    """

    def __init__(self, dry_run: bool = False, minimum: int = 5):
        import threading
        self.dry_run = dry_run
        self.minimum = max(0, min(100, minimum))
        self.level: Optional[int] = None    # last level we know of, 0..100
        self.status = "starting"            # "starting", "ok" or "n/a"
        self.error = ""
        self.displays: List[int] = []
        self._sbc = None
        self._target: Optional[int] = None
        self._cv = threading.Condition()
        self._stop = False
        self._warned = False
        self._thread = threading.Thread(target=self._run, name="brightness", daemon=True)
        self._thread.start()

    # -- public -----------------------------------------------------------------
    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def wait_ready(self, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        while self.status == "starting" and time.monotonic() < end:
            time.sleep(0.05)
        return self.ok

    def request(self, level: float) -> int:
        """Ask for a new level (0..100). Returns the clamped level. Only the
        latest request is applied, so fast hand moves never queue up."""
        level = int(round(max(self.minimum, min(100, level))))
        with self._cv:
            self._target = level
            self._cv.notify()
        return level

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()

    # -- worker -------------------------------------------------------------------
    def _fail(self, msg: str) -> None:
        self.status, self.error = "n/a", msg
        if not self._warned:
            self._warned = True
            print(f"[warn] Screen brightness can't be changed: {msg}\n"
                  "       Laptop screens normally work. External monitors need DDC/CI "
                  "switched on in the monitor's own menu, and some don't support it at all.\n"
                  "       All the other gestures keep working.", flush=True)

    def _init(self) -> None:
        try:
            if platform.system() == "Windows":
                try:
                    import pythoncom    # WMI needs COM set up in this thread
                    pythoncom.CoInitialize()
                except Exception:
                    pass
            import screen_brightness_control as sbc
        except Exception as exc:
            self._fail(f"the screen-brightness-control package isn't installed ({exc}). "
                       "Run start.bat again to install it.")
            return
        self._sbc = sbc
        try:
            levels = sbc.get_brightness()
        except Exception as exc:
            self._fail(f"no display reported its brightness ({str(exc).strip()[:200]})")
            return
        self.displays = [i for i, v in enumerate(levels or []) if v is not None]
        if not self.displays:
            self._fail("no display reported its brightness")
            return
        self.level = int(levels[self.displays[0]])
        self.status = "ok"
        names = ""
        try:
            allm = sbc.list_monitors()
            names = ", ".join(allm[i] for i in self.displays if i < len(allm))
        except Exception:
            pass
        print(f"[info] Brightness: {self.level}% ({len(self.displays)} display(s) can be "
              f"dimmed{': ' + names if names else ''}).", flush=True)

    def _apply(self, level: int) -> None:
        if self.dry_run:
            self.level = level
            return
        done = 0
        last_err = ""
        for i in self.displays:
            try:
                res = self._sbc.set_brightness(level, display=i, no_return=False)
                if res and any(v is not None for v in res):
                    done += 1
            except Exception as exc:
                last_err = str(exc).strip()[:200]
        if done:
            self.level = level
        else:
            self._fail(f"setting it was refused ({last_err or 'no display accepted the change'})")

    def _run(self) -> None:
        self._init()
        while True:
            with self._cv:
                while self._target is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                target, self._target = self._target, None
            if self.ok and target != self.level:
                self._apply(target)


# --------------------------------------------------------------------------- #
# HUD overlay
# --------------------------------------------------------------------------- #

GREEN = (80, 220, 100)
RED = (60, 60, 230)
WHITE = (245, 245, 245)
GREY = (160, 160, 160)
CYAN = (230, 200, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text_box(img, text, org, scale, color, thickness=2, pad=8, bg=(20, 20, 20), alpha=0.6):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    x0, y0, x1, y1 = x - pad, y - th - pad, x + tw + pad, y + base + pad
    x0, y0 = max(0, x0), max(0, y0)
    roi = img[y0:y1, x0:x1]
    if roi.size:
        overlay = np.full_like(roi, bg)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
    return tw, th


POSE_NAMES = {"palm": "OPEN PALM", "fist": "FIST", "point": "POINTING", "other": "HAND",
              "pinch": "PINCH", "none": "-"}
YELLOW = (60, 220, 250)


def draw_brightness(frame, bright: Optional["Brightness"], shown: Optional[int], turning: bool) -> None:
    """Vertical brightness bar on the right edge; bright yellow while pinching."""
    h, w = frame.shape[:2]
    x0, x1 = w - 46, w - 22
    y0, y1 = 70, min(h - 60, 330)
    color = YELLOW if turning else GREY
    _text_box(frame, "BRIGHT", (w - 84, y0 - 12), 0.45, color, 1, pad=4)
    if bright is None or not bright.ok:
        msg = "..." if bright is not None and bright.status == "starting" else "n/a"
        _text_box(frame, msg, (x0 - 4, y0 + 24), 0.5, GREY, 1, pad=4)
        return
    level = shown if shown is not None else (bright.level or 0)
    roi = frame[y0:y1, x0:x1]
    if roi.size:
        cv2.addWeighted(np.full_like(roi, (20, 20, 20)), 0.6, roi, 0.4, 0, dst=roi)
    fill_top = int(y1 - (y1 - y0) * level / 100)
    cv2.rectangle(frame, (x0 + 3, fill_top), (x1 - 3, y1 - 3), color, -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1)
    _text_box(frame, f"{level}%", (w - 70, y1 + 26), 0.55, color, 2 if turning else 1, pad=4)


def draw_hud(frame, hands: Hands, engine: GestureEngine, fps: float,
             banner: str, banner_age: float, banner_time: float = 1.2,
             seek_target: str = "", keys_live: bool = True,
             bright: Optional["Brightness"] = None, bright_shown: Optional[int] = None) -> None:
    h, w = frame.shape[:2]
    active = engine.state == ACTIVE
    state_color = GREEN if active else RED

    # Hand skeletons, each labelled L / R
    for label, lm in hands or ():
        st = engine.hands.get(label)
        pts = [(int(x * w), int(y * h)) for x, y in lm]
        pointing = st is not None and st.pose == "point"
        bone = (CYAN if pointing else state_color) if active else GREY
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], bone, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            r = 7 if (i == INDEX_TIP and pointing) else (5 if i in (4, 8, 12, 16, 20) else 3)
            cv2.circle(frame, p, r, WHITE, -1, cv2.LINE_AA)
        if st is not None and st.pose == "pinch":
            pinch_col = YELLOW if engine.pinch_hand == label else WHITE
            cv2.line(frame, pts[THUMB_TIP], pts[INDEX_TIP], pinch_col, 3, cv2.LINE_AA)
            mx = (pts[THUMB_TIP][0] + pts[INDEX_TIP][0]) // 2
            my = (pts[THUMB_TIP][1] + pts[INDEX_TIP][1]) // 2
            cv2.circle(frame, (mx, my), 10, pinch_col, 2, cv2.LINE_AA)
        wx, wy = pts[WRIST]
        _text_box(frame, "R" if label == RIGHT else "L", (wx - 8, min(h - 40, wy + 34)), 0.7, WHITE)

        # Hold progress ring around the palm centre
        if st is not None and st.hold_progress > 0 and not st.hold_latched:
            cx, cy = palm_center(lm)
            c = (int(cx * w), int(cy * h))
            ring_color = CYAN if st.hold_pose == "palm" else RED
            cv2.ellipse(frame, c, (38, 38), -90, 0, 360 * st.hold_progress,
                        ring_color, 5, cv2.LINE_AA)

    # State pill (top-left)
    cv2.circle(frame, (24, 30), 9, state_color, -1, cv2.LINE_AA)
    _text_box(frame, engine.state, (42, 40), 0.85, state_color)

    # FPS (top-right)
    fps_text = f"{fps:4.1f} FPS"
    (tw, _), _ = cv2.getTextSize(fps_text, FONT, 0.6, 2)
    _text_box(frame, fps_text, (w - tw - 16, 34), 0.6, WHITE)

    # Brightness bar (right edge)
    draw_brightness(frame, bright, bright_shown, engine.pinch_hand is not None)

    # Pose readout per hand
    left, right = engine.hands[LEFT].pose, engine.hands[RIGHT].pose
    readout = f"L: {POSE_NAMES[left]}   R: {POSE_NAMES[right]}"
    _text_box(frame, readout, (16, 80), 0.55,
              GREY if left == right == "none" else WHITE, 1)
    if not keys_live:
        _text_box(frame, "KEYS OFF (dry-run) - see console", (16, 144), 0.6, RED)
    if seek_target:
        t = seek_target if len(seek_target) <= 48 else seek_target[:45] + "..."
        _text_box(frame, f"Seek goes to: {t}", (16, 112), 0.5, GREY, 1)

    # Last action banner (fades out)
    if banner and banner_age < banner_time:
        alpha = 1.0 if banner_age < banner_time * 0.6 else max(0.0, (banner_time - banner_age) / (banner_time * 0.4))
        scale = 1.3
        (tw, th), _ = cv2.getTextSize(banner, FONT, scale, 3)
        x, y = (w - tw) // 2, h - 70
        layer = frame.copy()
        color = (RED if banner == "LOCKED" else GREEN if banner == "UNLOCKED"
                 else YELLOW if banner.startswith("BRIGHTNESS") else WHITE)
        _text_box(layer, banner, (x, y), scale, color, thickness=3, pad=14, alpha=0.7)
        cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, dst=frame)

    # Help line
    hint = ("finger up/down: volume | swipe: seek | palm hold: play/pause | "
            "fist hold: lock | pinch + up/down: brightness"
            if active else "LOCKED - hold a closed fist for 1 s to unlock (or press l) | q: quit")
    cv2.putText(frame, hint, (12, h - 14), FONT, 0.42, GREY, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def open_camera(source: str, width: int, height: int) -> cv2.VideoCapture:
    if source.isdigit():
        index = int(source)
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(source)  # a video file, handy for testing
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Air-gesture media & video controller (local webcam).")
    p.add_argument("--headless", action="store_true",
                   help="run without a preview window (stop with Ctrl+C)")
    p.add_argument("--dry-run", action="store_true",
                   help="detect and log gestures but don't press any keys")
    p.add_argument("--camera", default="0",
                   help="webcam index (default 0) or a path to a video file")
    p.add_argument("--width", type=int, default=960, help="capture width (default 960)")
    p.add_argument("--height", type=int, default=540, help="capture height (default 540)")
    p.add_argument("--start-locked", action="store_true", help="start in the LOCKED state")
    p.add_argument("--camera-mirrored", "--swap-hands", dest="camera_mirrored", action="store_true",
                   help="use this if your camera already mirrors the picture: swiping right "
                        "shows '<< SEEK BACK' or your hands are labelled the wrong way round")
    p.add_argument("--seek-keys", choices=("arrows", "jl"), default="arrows",
                   help="keys sent to seek: arrows (default; YouTube 5 s, Netflix/Prime 10 s) "
                        "or jl (YouTube's J/L, 10 s)")
    p.add_argument("--test-keys", action="store_true",
                   help="no camera: press volume up, volume down and seek forward once each, "
                        "to check that key presses reach Windows and your video")
    p.add_argument("--seek-hand", choices=("any", "right", "left"), default="any",
                   help="which hand may swipe to seek (default: any)")
    p.add_argument("--test-brightness", action="store_true",
                   help="no camera: dim the screen a little, then put it back, to check that "
                        "brightness control works on this PC")
    p.add_argument("--no-brightness", action="store_true",
                   help="turn the pinch brightness gesture off")
    p.add_argument("--brightness-speed", type=float, default=150.0,
                   help="brightness change for a hand move of one full camera-picture height, "
                        "in percent (default 150: about half the picture = 75%%)")
    p.add_argument("--brightness-min", type=int, default=5,
                   help="never dim below this percent (default 5, so the screen can't go black)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH,
                   help="path to hand_landmarker.task (downloaded automatically if missing)")
    p.add_argument("--verbose", action="store_true", help="show MediaPipe's native log output")
    p.add_argument("--max-frames", type=int, default=0, help=argparse.SUPPRESS)  # for testing

    c = Config()
    g = p.add_argument_group("tuning")
    g.add_argument("--volume-cooldown", type=float, default=c.volume_cooldown)
    g.add_argument("--seek-cooldown", type=float, default=c.seek_cooldown)
    g.add_argument("--seek-presses", type=int, default=c.seek_presses,
                   help="arrow-key presses per swipe (default 1: 5 s on YouTube, 10 s on Netflix/Prime; "
                        "use 2 for 10 s on YouTube)")
    g.add_argument("--playpause-cooldown", type=float, default=c.playpause_cooldown)
    g.add_argument("--lock-cooldown", type=float, default=c.lock_cooldown)
    g.add_argument("--palm-hold", type=float, default=c.palm_hold_time, help="seconds (default 0.6)")
    g.add_argument("--fist-hold", type=float, default=c.fist_hold_time, help="seconds (default 1.0)")
    g.add_argument("--volume-threshold", type=float, default=c.volume_threshold,
                   help="vertical travel (fraction of frame height) per motion window")
    g.add_argument("--swipe-threshold", type=float, default=c.swipe_threshold,
                   help="horizontal travel (fraction of frame height) per motion window")
    g.add_argument("--pinch-threshold", type=float, default=c.pinch_on,
                   help="how close thumb and index tips must be to count as a pinch, as a "
                        "fraction of hand size (default 0.25; higher = easier)")
    return p.parse_args(argv)


def test_keys(args) -> int:
    keys = KeySender(dry_run=args.dry_run, seek_keys=args.seek_keys)
    print(f"[test] Key sender: {keys.backend if keys.live else 'NONE (dry-run)'}", flush=True)
    if keys.win is not None:
        best = keys.win.find_player()
        print(f"[test] Seek keys would go to: "
              f"{keys.win._title_of(best) if best else '(no window found)'}", flush=True)
    for i in range(5, 0, -1):
        print(f"[test] Starting in {i}... (open your video now)", flush=True)
        time.sleep(1)
    for action, wait in (("volume_up", 1.5), ("volume_down", 1.5), ("seek_forward", 0)):
        note = keys.send(action)
        print(f"[test] {ACTION_LABELS[action]}  {note}".rstrip(), flush=True)
        time.sleep(wait)
    print("[test] Done. Did the volume go up then down, and did the video skip forward?",
          flush=True)
    return 0


def test_brightness(args) -> int:
    print("[test] Checking screen brightness control...", flush=True)
    bright = Brightness(dry_run=args.dry_run, minimum=args.brightness_min)
    if not bright.wait_ready(15) or bright.level is None:
        print("[test] FAILED: brightness can't be changed on this PC (see the message above).",
              flush=True)
        bright.close()
        return 1
    start = bright.level
    test = start - 30 if start >= 40 else start + 30
    for label, level in ((f"Changing to {test}%", test), (f"Back to {start}%", start)):
        print(f"[test] {label}...", flush=True)
        bright.request(level)
        time.sleep(2.0)
        print(f"[test]   now: {bright.level}%  ({bright.status})", flush=True)
    ok = bright.ok
    bright.close()
    print("[test] Done. Did the screen get " + ("darker" if test < start else "brighter")
          + " for 2 seconds and then go back?" if ok else "[test] FAILED (see above).", flush=True)
    return 0 if ok else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = Config(
        volume_cooldown=args.volume_cooldown,
        seek_cooldown=args.seek_cooldown,
        seek_presses=args.seek_presses,
        playpause_cooldown=args.playpause_cooldown,
        lock_cooldown=args.lock_cooldown,
        palm_hold_time=args.palm_hold,
        fist_hold_time=args.fist_hold,
        volume_threshold=args.volume_threshold,
        swipe_threshold=args.swipe_threshold,
        seek_hand=args.seek_hand,
        pinch_on=args.pinch_threshold,
        pinch_off=args.pinch_threshold + 0.10,
    )

    if args.test_keys:
        return test_keys(args)
    if args.test_brightness:
        return test_brightness(args)

    # A window needs a display; fall back to headless when there is none.
    headless = args.headless
    if (not headless and platform.system() == "Linux"
            and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
        print("[warn] No display found; running headless.", flush=True)
        headless = True

    try:
        tracker = HandTracker(args.model, verbose=args.verbose)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        if "libEGL" in str(exc) or "libGLES" in str(exc):
            print("[hint] Install the OpenGL/EGL runtime: sudo apt install libegl1 libgles2 libgl1",
                  file=sys.stderr)
        return 1

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        print(f"[error] Could not open camera '{args.camera}'. Check that no other app is using it "
              "and that this terminal has camera permission (see README).", file=sys.stderr)
        tracker.close()
        return 1

    keys = KeySender(dry_run=args.dry_run, seek_keys=args.seek_keys)
    bright = None if args.no_brightness else Brightness(dry_run=args.dry_run,
                                                        minimum=args.brightness_min)
    bright_base = 0                  # brightness when the current pinch started
    bright_shown: Optional[int] = None
    seek_target = ""
    engine = GestureEngine(cfg, start_locked=args.start_locked)
    window = "Air-Gesture Controller"

    mode = f"keys via {keys.backend}" if keys.live else "DRY-RUN: NO KEYS WILL BE PRESSED"
    print(f"[info] Tracking with {tracker.backend}; {mode}; "
          f"{'headless' if headless else 'press q or Esc in the window to quit'}.", flush=True)
    print(f"[info] State: {engine.state}", flush=True)

    banner, banner_t = "", -1e9
    fps, last_t = 0.0, time.perf_counter()
    frames, misses = 0, 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                misses += 1
                if not args.camera.isdigit() or misses > 30:
                    break  # end of file, or the camera went away
                time.sleep(0.01)
                continue
            misses = 0
            frames += 1

            if not args.camera_mirrored:
                frame = cv2.flip(frame, 1)  # mirror so left/right feel natural
            h, w = frame.shape[:2]
            now = time.monotonic()

            new_target = keys.poll_focus()
            if new_target:
                seek_target = new_target
                print(f"[info] Seek keys will go to: {seek_target}", flush=True)

            hands = tracker.process(frame)
            for action in engine.update(hands, now, aspect=w / h):
                if action in ("brightness_start", "brightness_end"):
                    if bright is None:
                        continue
                    if action == "brightness_start":
                        print(f"[{time.strftime('%H:%M:%S')}] PINCH ({engine.pinch_hand} hand) "
                              "- brightness knob grabbed; open your fingers to let go", flush=True)
                        if not bright.ok:
                            banner, banner_t = "BRIGHTNESS N/A", now
                            continue
                        bright_base = bright.level or 0
                        bright_shown = bright_base
                    else:
                        if bright.ok and bright_shown is not None:
                            print(f"[{time.strftime('%H:%M:%S')}] BRIGHTNESS {bright_shown}%",
                                  flush=True)
                        bright_shown = None
                    continue
                note = keys.send(action)
                label = ACTION_LABELS[action]
                if label != banner or now - banner_t > 0.3 or note:
                    print(f"[{time.strftime('%H:%M:%S')}] {label}  {note}".rstrip(), flush=True)
                banner, banner_t = label, now

            # Brightness knob: follow the pinching hand up / down.
            if bright is not None and bright.ok and engine.pinch_offset is not None:
                want = bright.request(bright_base + engine.pinch_offset * args.brightness_speed)
                if want != bright_shown:
                    bright_shown = want
                    banner, banner_t = f"BRIGHTNESS {want}%", now

            t = time.perf_counter()
            dt = t - last_t
            last_t = t
            if dt > 0:
                fps = (1.0 / dt) if fps == 0 else fps * 0.9 + (1.0 / dt) * 0.1

            if not headless:
                draw_hud(frame, hands, engine, fps, banner, now - banner_t,
                         seek_target=seek_target, keys_live=keys.live,
                         bright=bright, bright_shown=bright_shown)
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("l"):  # keyboard lock toggle, handy while testing
                    label = engine.toggle_lock(now)
                    banner, banner_t = label, now
                    print(f"[{time.strftime('%H:%M:%S')}] {label} (keyboard)", flush=True)
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break  # window closed with the X button

            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        tracker.close()
        if bright is not None:
            bright.close()
        if not headless:
            cv2.destroyAllWindows()
        print(f"[info] Stopped after {frames} frames.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
