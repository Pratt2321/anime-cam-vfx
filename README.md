# Gesture VFX for OBS Virtual Camera

A modular real-time Python VFX pipeline using **OpenCV**, **MediaPipe Tasks** (`HandLandmarker` + `ImageSegmenter`), **scikit-learn**, and **pyvirtualcam**. It reads your webcam, classifies custom hand gestures from normalized 3D hand landmarks, runs a debounced trigger state machine, and outputs clean composited VFX frames to **OBS Virtual Camera** (with a separate local preview HUD).

## Demo

| Gojo — Domain Expansion | Itachi — Genjutsu (Crows) |
| :---: | :---: |
| ![Gojo Infinite Void VFX](assets/demo_gojo.png) | ![Itachi Crow Genjutsu VFX](assets/demo_itachi.png) |

| Naruto — Shadow Clone Jutsu | Netero — 100-Type Guanyin |
| :---: | :---: |
| ![Naruto Shadow Clone VFX](assets/demo_naruto.png) | ![Netero Bodhisattva VFX](assets/demo_netero.png) |

## Features

- **`collect_gestures.py`**: Records labeled, translation/scale-invariant normalized hand landmarks into CSV via hotkeys (`g`=gojo, `i`=itachi, `s`=naruto 2-hand cross seal, `t`=netero 2-hand heart seal, `n`=neutral, `r`=pause, `q`=quit). Two-hand pair vectors (`data/gestures_pair.csv`, 130 features including overlap & cross-angle perpendicularity) are saved automatically alongside `data/gestures.csv`.
- **`train.py`**: Evaluates via stratified cross-validation and saves a lightweight scikit-learn classifier bundle (`StandardScaler` + calibrated RBF `SVC` by default; `logreg` and `mlp` also supported), bundling both the single-hand classifier and (when recorded) the two-hand pair classifier (`naruto` / `netero`).
- **`main.py`**: Real-time pipeline with:
  - State machine featuring **0.4s hold debounce**, **cooldown** (1.0s default), **confidence threshold**, stackable effect re-triggering, and **manual reset key (`r`)**.
  - Clean empty-background capture hotkey (`b`) for realistic silhouette vanishing.
  - **`gojo` effect**: Segmented swirling cosmic Domain Expansion vortex behind your silhouette with radial expansion animation, streaming warp stars, and cyan/indigo rim glow.
  - **`itachi` effect**: Organic noise-driven silhouette fade-out into your captured empty room background with outward-flying procedural flapping crow particles and feathers.
  - **`naruto` effect**: Stackable Shadow Clone Jutsu (`Kage Bunshin`) — hold the two-hand cross seal once to summon a live mirrored clone with an anime smoke-puff burst (2 of you), and repeat after cooldown to summon another (up to 6 clones / 7 of you on screen!).
  - **`netero` effect**: 100-Type Guanyin Bodhisattva — hold both hands in a heart seal (`🫶`) to summon a colossal glowing golden multi-armed Bodhisattva, sacred rotating mandala halo, divine sunbeams, and a pulsing pink energy heart behind/around you.
  - Clean **OBS Virtual Camera** output (preview HUD and hand landmarks are never sent to the virtual camera).

## Project Layout

```text
teamseffects/
├── collect_gestures.py        # Webcam landmark collector
├── train.py                   # Classifier training & evaluation
├── main.py                    # Real-time VFX compositor & OBS Virtual Cam output
├── vfx/
│   ├── config.py              # Paths, model URLs, labels, state machine & VFX configs
│   ├── models_downloader.py   # Auto-downloads official MediaPipe Tasks models
│   ├── landmarks.py           # Isotropic 3D normalization & CSV helpers
│   ├── vision.py              # HandLandmarker + ImageSegmenter (VIDEO mode) wrappers
│   ├── classifier.py          # scikit-learn pipeline builder, save/load, best-hand selection
│   ├── state_machine.py       # 0.4s hold debounce, cooldown, grace window, manual reset
│   ├── camera.py              # Webcam capture helper
│   ├── virtual_cam.py         # pyvirtualcam OBS wrapper
│   ├── hud.py                 # Local preview-only HUD overlays
│   └── effects/
│       ├── base.py            # EffectContext, BaseEffect, MaskSmoother
│       ├── gojo.py            # Swirling domain-expansion background behind person
│       ├── itachi.py          # Silhouette fade-out + procedural crow particles
│       ├── naruto.py          # Stackable shadow clones + anime smoke bursts
│       └── netero.py          # Golden 100-Type Guanyin Bodhisattva + mandala
├── assets/                    # Background artwork & README demo preview images
│   ├── gojo_bg.jpg            # Gojo Infinite Void background image
│   ├── netero_bg.jpg          # Netero 100-Type Guanyin background image
│   └── demo_*.png             # README demo preview images (gojo, itachi, naruto, netero)
├── models/                    # Auto-downloaded MediaPipe model files (gitignored)
├── data/                      # Recorded gesture CSV datasets (gitignored)
├── artifacts/                 # Saved classifier joblib bundles (gitignored)
└── tests/                     # Unit and MediaPipe integration tests
```

## Setup (macOS Apple Silicon / Python 3.12)

> MediaPipe prebuilt wheels target Python 3.10–3.12. This repo includes a `.venv` created with Python 3.12 via `uv`.

```bash
# If creating a fresh environment:
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or with standard `python3.12`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The two MediaPipe Tasks models (`hand_landmarker.task` and `selfie_segmenter_landscape.tflite`) are already downloaded under `models/`, and will auto-download automatically if missing.

### OBS Virtual Camera Setup

1. Install **OBS Studio** (`https://obsproject.com/`).
2. Open OBS once so its macOS virtual camera extension is registered, and start/enable **Virtual Camera** if prompted (then stop OBS sending its own scene if you want `pyvirtualcam` to own the stream, or follow OBS's macOS virtual camera prompt).
3. In Teams / Zoom / Meet, select **OBS Virtual Camera** as your camera.

If OBS Virtual Camera is unavailable when you launch `main.py`, it prints a warning and gracefully continues in preview-only mode (or pass `--no-virtualcam`).

## Usage

### 1. Collect Hand Gestures

```bash
.venv/bin/python collect_gestures.py
```

Hotkeys:
- `g` — Toggle recording **`gojo`** samples (press again to stop)
- `i` — Toggle recording **`itachi`** samples (press again to stop)
- `s` — Toggle recording **`naruto`** samples (**2-hand cross seal**, keep both hands visible)
- `t` — Toggle recording **`netero`** samples (**2-hand heart seal**, keep both hands visible)
- `n` — Toggle recording **`neutral`** samples (record some 1-hand **and** some 2-hand resting poses so `naruto` / `netero` have clean negative examples!)
- `r` — Pause active recording safely (pass `--allow-clear` if you want double-tap `r` to wipe CSVs)
- `q` / `ESC` — Quit and print sample counts

Aim for ~100–250 samples per class with slight distance, tilt, and angle variation. Pass `--single-shot` if you prefer recording one sample per keypress.

### 2. Train the Classifier

```bash
.venv/bin/python train.py --data data/gestures.csv --output artifacts/gesture_classifier.joblib
```

Optional model choices: `--model svm` (default, lightweight RBF SVM with probabilities), `--model logreg`, or `--model mlp`.

### 3. Run Real-Time VFX

```bash
.venv/bin/python main.py
```

Hotkeys (local preview window):
- `b` — Step out of frame and press `b` to capture a clean empty background for the `itachi` fade-out
- `r` — Immediately reset the active effect back to the normal webcam feed
- `l` — Toggle hand skeleton overlay in the preview window
- `q` / `ESC` — Quit

Useful flags:
- `--hold 0.4` — Hold duration debounce in seconds
- `--cooldown 1.0` — Cooldown window after an effect triggers
- `--min-confidence 0.65` — Minimum classifier probability to accept a gesture
- `--neutral-resets` — Optional mode where holding `neutral` resets the active effect
- `--background-image path/to/bg.png` — Preload a clean background image for `itachi`
- `--procedural-bg` — Switch `gojo` and `netero` back to their procedural backup VFX instead of `assets/gojo_bg.jpg` and `assets/netero_bg.jpg`
- `--no-virtualcam` — Run local preview only without opening OBS Virtual Camera
- `--headless` — Disable the preview window when streaming strictly to virtual camera

## Running Tests

```bash
.venv/bin/pytest -v
```
