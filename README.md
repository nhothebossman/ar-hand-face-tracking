# AR Hand & Face Tracking

Real-time augmented-reality effects using your webcam — neon fingertip trails, face mesh, gesture detection, pinch-to-draw, and a two-hand energy ball.

<!-- Record a demo with R and drop the GIF here -->
<!-- ![Demo GIF](assets/demo.gif) -->

---

## Features

- **Neon trails** — each fingertip leaves a glowing, fading polyline. Color flares toward white on fast movement.
- **Face mesh** — MediaPipe tesselation overlay in subtle cyan.
- **Gesture detection** — rule-based (no ML model), recognises: Open Palm, Fist, Point, Peace, Pinch, YVL.
  - **Fist** clears all trails.
  - **YVL** (palm-facing, thumb + index + middle out) pops up an image overlay.
- **Pinch-to-draw** (`P`) — persistent canvas; pinch to draw, open palm to lift pen, `C` to erase.
- **Two-hand energy ball** — face both palms toward the camera; a glowing orb forms between them that grows as your hands come closer.
- **Mode switching** — `1/2/3` for Trails / Face Mesh / Combined.
- **Recording** — `R` writes MP4 to `recordings/`; `S` saves a PNG screenshot to `screenshots/`.
- **EMA smoothing** — exponential moving average on landmark positions kills tracking jitter.
- **Vignette** — cinematic radial darkening at frame edges.

---

## Setup

**Requires Python 3.12.** MediaPipe 0.10.21 (last release with the legacy `solutions` API) does not have Python 3.13/3.14 wheels.

```bash
# Install dependencies
pip install -r requirements.txt

# Run
py -3.12 main.py
```

---

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `1` | Trails only (hide face mesh) |
| `2` | Face mesh only (hide trails) |
| `3` | Combined — trails + face mesh (default) |
| `C` | Clear trails + paint canvas |
| `↑` / `↓` | Increase / decrease trail duration |
| `K` | Toggle hand skeleton (cvzone landmarks) |
| `I` | Index-only trail mode |
| `P` | Toggle pinch-to-draw paint mode |
| `E` | Toggle two-hand energy ball |
| `H` | Toggle on-screen controls overlay |
| `R` | Start / stop MP4 recording |
| `S` | Save PNG screenshot |
| `Q` | Quit |

---

## Tech Stack

| Library | Role |
|---------|------|
| `mediapipe 0.10.21` | Hand landmark detection + Face Mesh |
| `cvzone 1.6.1` | HandDetector wrapper (easier landmark API) |
| `opencv-python 4.11` | Webcam capture, drawing, I/O |
| `numpy 1.26` | Canvas compositing, vignette mask |

---

## Project Structure

```
ar-hand-face/
├── main.py               # Capture loop + HUD + key handling
├── gesture_engine.py     # Rule-based gesture classifier
├── effects/
│   ├── trails.py         # Neon fingertip trails + EMA smoothing
│   ├── paint.py          # Persistent pinch-to-draw canvas
│   └── energy_ball.py    # Two-hand orb effect
├── utils/
│   └── draw.py           # Vignette, translucent panel helpers
├── assets/
│   └── yvl.jpg           # YVL gesture overlay image
├── recordings/           # MP4 recordings (auto-created)
├── screenshots/          # PNG screenshots (auto-created)
└── requirements.txt
```
