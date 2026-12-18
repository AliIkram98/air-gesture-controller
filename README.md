# ✋ Air-Gesture Media Controller

**Control YouTube, Netflix, VLC and any video player with hand gestures — no touch, no extra hardware, just your webcam.**

Play, pause, seek, change volume and even adjust screen brightness by moving your hand in the air. Hand tracking runs fully on your own PC in real time using Google's MediaPipe, so nothing is uploaded anywhere.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows)
![License](https://img.shields.io/badge/License-MIT-yellow)

<p align="center">
  <img src="docs/demo.gif" alt="Demo: controlling a YouTube video with hand gestures" width="720">
  <br><em>Demo GIF coming soon (add yours as <code>docs/demo.gif</code>).</em>
</p>

---

## ✨ Features

- 🎬 **Works with any player** – YouTube, Netflix, Prime Video, VLC, Spotify and more, in any browser (Chrome, Edge, Opera, Firefox, Brave).
- ⚡ **Real-time hand tracking** – 21 hand landmarks per frame with MediaPipe, on an ordinary laptop webcam.
- 🔒 **Private and offline** – all processing happens locally; no cloud, no account.
- 🎯 **Smart window targeting** – automatically finds your video window so seek keys land in the right place.
- 🔆 **Pinch-to-dim** – grab an invisible "knob" with thumb and index finger to change screen brightness.
- 🛡️ **Lock gesture** – hold a fist to pause gesture control so normal hand movements don't trigger anything.
- 🖥️ **On-screen HUD** – live camera preview showing detected gestures, lock state and brightness.
- 🚀 **One-click start** – `start.bat` sets everything up on first run.

## 🖐️ Gestures

| Gesture | Action |
|---|---|
| ✋ **Open palm** (5 fingers), hold ~0.6 s | ⏯️ Play / Pause |
| 👋 **Swipe up / down** with an open hand | 🔊 Volume up / down |
| ☝️ Point your index finger and move it **up / down** | 🔉 Volume up / down (smooth) |
| 👉 **Swipe right** | ⏩ Seek forward (5–10 s) |
| 👈 **Swipe left** | ⏪ Seek back (5–10 s) |
| ✊ **Closed fist**, hold ~1 s | 🔒 Lock / unlock the controller |
| 🤏 **Pinch** (thumb + index tips) and move **up / down** | 🔆 Screen brightness up / down |

## 🚀 Quick start (Windows)

1. Install **Python 3.10 or newer** from [python.org](https://www.python.org/downloads/) and tick **"Add python.exe to PATH"** during setup.
2. Download this project: click the green **Code** button above → **Download ZIP**, then unzip it.
3. Double-click **`start.bat`**. The first run installs the packages (a few minutes).
4. Open a video, **click on it once**, and start using gestures. Press `q` in the camera window to quit.

### Manual install (any OS)

```bash
git clone https://github.com/<your-username>/air-gesture-controller.git
cd air-gesture-controller
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

> Fully tested on Windows 10/11. macOS and Linux use `pyautogui` for key presses and are experimental.

## 🛠️ Tech stack

| Part | Technology |
|---|---|
| Language | Python 3.10+ |
| Hand tracking | [MediaPipe](https://developers.google.com/mediapipe) Hand Landmarker (Tasks API, 21 landmarks per hand) |
| Camera + HUD | OpenCV |
| Gesture logic | NumPy, custom finger-state and swipe-velocity detection with hysteresis and cooldowns |
| Key input | Windows `SendInput` via `ctypes` (media keys + arrow keys), `pyautogui` on macOS/Linux |
| Window targeting | Win32 `EnumWindows` / `SetForegroundWindow` via `ctypes` |
| Brightness | [screen-brightness-control](https://pypi.org/project/screen-brightness-control/) |

## ⚙️ How it works

1. **Capture** – OpenCV reads frames from the webcam and mirrors them so movement feels natural.
2. **Detect** – MediaPipe's Hand Landmarker finds up to two hands and returns 21 3D points each.
3. **Classify** – the controller works out which fingers are extended, the hand's pose (open palm, fist, pointing, pinch) and how fast it is moving.
4. **Decide** – hold timers, swipe thresholds and cooldowns turn noisy per-frame poses into clean, single actions (one swipe = one seek).
5. **Act** – volume and play/pause are sent as system media keys, which every player understands. Seeking uses the arrow keys, so the controller first brings your video window to the front.

## 🎛️ Options

Run `start.bat --option` from a terminal, or add the option after `main.py`.

| Option | What it does |
|---|---|
| `--camera-mirrored` | For webcams that already mirror the picture (or double-click `start-mirrored-camera.bat`). |
| `--seek-keys jl` | Use YouTube's J / L keys (10 s jumps) instead of the arrows. |
| `--seek-presses 2` | Press the seek key twice per swipe. |
| `--seek-hand right` | Only your right hand seeks (`left` / `any`). |
| `--swipe-threshold 0.12` | Easier swipes (default 0.15). |
| `--pinch-threshold 0.4` | Easier pinches (default 0.25). |
| `--brightness-speed 100` | Slower brightness knob (default 150). |
| `--no-brightness` | Turn the pinch brightness gesture off. |
| `--dry-run` | Show gestures but press no keys. |
| `--headless` | No camera window (stop with Ctrl+C). |
| `--camera 1` | Use a different webcam. |
| `--test-keys` | No camera: checks that volume and seek keys work (or `test-keys.bat`). |
| `--test-brightness` | No camera: checks that brightness can be changed (or `test-brightness.bat`). |

Run `python main.py --help` for the full list.

## 🧰 Troubleshooting

| Problem | Fix |
|---|---|
| "Python 3 was not found" | Reinstall Python and tick **Add python.exe to PATH**, then restart your PC. |
| Nothing happens at all | Run `test-keys.bat`, open your video within 5 seconds and watch. If volume doesn't change, your keyboard media keys may be blocked by other software. |
| Banner says "SEEK FORWARD" but the video doesn't move | Click on the video once so the player (not the search box) has focus. Keep the browser window open, not minimised. |
| Swiping right seeks **back** | Your webcam already mirrors the image: use `start-mirrored-camera.bat`. |
| Swipes aren't detected | Swipe faster and wider (about a third of the camera view), keep it sideways, and check the HUD doesn't say **LOCKED**. |
| Brightness bar shows **n/a** | Laptop screens work; external monitors need **DDC/CI** turned on in the monitor's menu. Run `test-brightness.bat` to check. |
| Brightness jumps back by itself | Turn off "Change brightness automatically" in Windows Settings → System → Display. |
| Camera doesn't open | Close other apps using the webcam (Zoom, Teams, Camera) or try `--camera 1`. |
| Package install fails | Check your internet connection and run `start.bat` again. |

Keyboard shortcuts in the camera window: `q` quits, `l` locks / unlocks.

## 📁 Project structure

```
air-gesture-controller/
├── main.py                     # The controller (detection, gestures, key output, HUD)
├── requirements.txt            # Python dependencies
├── start.bat                   # One-click setup + launch on Windows
├── start-mirrored-camera.bat   # Launch for webcams that mirror the image
├── test-keys.bat               # Check that key presses reach your video
├── test-brightness.bat         # Check that brightness can be changed
├── models/
│   └── hand_landmarker.task    # MediaPipe hand-tracking model
└── docs/
    └── demo.gif                # Demo recording (add yours)
```

## 🗺️ Roadmap

- [ ] Custom gesture mapping from a config file
- [ ] System tray icon with start / stop
- [ ] Packaged `.exe` installer (no Python needed)
- [ ] Better macOS and Linux support

## 🙏 Credits

- Hand tracking by [Google MediaPipe](https://github.com/google-ai-edge/mediapipe). The `hand_landmarker.task` model is provided by Google under the Apache 2.0 license.
- Built with Python, OpenCV and NumPy.

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

⭐ If you like this project, give it a star! Feedback and ideas are welcome in the Issues tab.
