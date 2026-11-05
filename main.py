"""AR hand & face tracking app entrypoint.

Keyboard shortcuts:
    1 / 2 / 3   Trails / Face mesh / Combined (default 3)
    C           Clear all trail history
    Up / Down   Increase / decrease trail duration
    H           Toggle on-screen controls overlay
    K           Toggle hand skeleton (cvzone landmarks)
    I           Toggle index-only trail (hide thumb/middle/ring/pinky trails)
    R           Toggle MP4 recording (writes to recordings/)
    S           Save screenshot PNG (writes to screenshots/)
    Q           Quit
"""

import datetime
import os
import time

import cv2
import mediapipe as mp
from cvzone.HandTrackingModule import HandDetector

from effects.energy_ball import render_energy_ball
from effects.hud import IronManHUD
from effects.paint import PaintCanvas
from effects.trails import TrailRenderer
from gesture_engine import detect_gesture, is_palm_facing
from utils.draw import (
    apply_vignette,
    draw_translucent_panel,
    make_vignette_mask,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YVL_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "yvl.jpg")
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")

YVL_OVERLAY_HEIGHT = 280

# Visual modes (selected via number keys).
MODE_PLAIN = 0  # default: camera + hand skeleton only, no effects
MODE_TRAILS = 1
MODE_FACE = 2
MODE_COMBINED = 3
MODE_NAMES = {
    MODE_PLAIN: "Plain",
    MODE_TRAILS: "Trails",
    MODE_FACE: "Face Mesh",
    MODE_COMBINED: "Combined",
}

# Arrow-key raw codes returned by cv2.waitKeyEx on Windows.
KEY_UP = 2490368
KEY_DOWN = 2621440
TRAIL_LEN_STEP = 5

# Controls panel: lines shown in the H-toggleable overlay.
CONTROL_LINES = [
    "Controls:",
    "0/1/2/3  Plain / Trails / Face / Combined",
    "C      Clear trails + canvas",
    "Up/Dn  Trail length",
    "K      Hand skeleton",
    "I      Index-only trail",
    "P      Paint mode (pinch to draw)",
    "E      Energy ball toggle",
    "T      Iron Man HUD toggle",
    "H      Hide this help",
    "R      Record video",
    "S      Screenshot",
    "Q      Quit",
]

RECORD_FPS = 30.0


def _timestamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def _draw_controls_overlay(frame) -> None:
    """Translucent controls panel in the top-left (below the FPS line)."""
    padding = 8
    line_h = 20
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1

    widths = [
        cv2.getTextSize(line, font, scale, thickness)[0][0]
        for line in CONTROL_LINES
    ]
    panel_w = max(widths) + padding * 2
    panel_h = len(CONTROL_LINES) * line_h + padding * 2

    x0, y0 = 10, 45  # below the FPS readout
    x1, y1 = x0 + panel_w, y0 + panel_h

    draw_translucent_panel(frame, (x0, y0), (x1, y1), alpha=0.55)

    for i, line in enumerate(CONTROL_LINES):
        cv2.putText(
            frame,
            line,
            (x0 + padding, y0 + padding + line_h * (i + 1) - 5),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def main() -> None:
    # DirectShow: the default MSMF backend can hang for a long time on open (Windows).
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hand_detector = HandDetector(detectionCon=0.7, maxHands=2, modelComplexity=0)
    trail_renderer = TrailRenderer(max_hands=2)
    paint_canvas = PaintCanvas(max_hands=2)
    energy_ball_on = True
    hud = IronManHUD()

    # Preload YVL overlay image (aspect-preserving resize).
    yvl_overlay = cv2.imread(YVL_IMAGE_PATH, cv2.IMREAD_COLOR)
    if yvl_overlay is not None:
        oh_src, ow_src = yvl_overlay.shape[:2]
        scale = YVL_OVERLAY_HEIGHT / oh_src
        yvl_overlay = cv2.resize(
            yvl_overlay, (int(ow_src * scale), YVL_OVERLAY_HEIGHT)
        )

    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    mode = MODE_PLAIN
    show_controls = True
    show_hand_skeleton = True
    # Index-only is exposed on TrailRenderer; this variable mirrors it for
    # display purposes only.

    vignette_mask = None
    video_writer = None

    prev_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # mirror view

            # Build vignette mask lazily so it matches the real frame size.
            if vignette_mask is None:
                h, w = frame.shape[:2]
                vignette_mask = make_vignette_mask(w, h, strength=0.4)

            # Hands — skeleton drawing is toggleable with K.
            hands, frame = hand_detector.findHands(
                frame, draw=show_hand_skeleton
            )

            # Classify gestures per hand. A fist on any hand clears trails.
            gestures = [detect_gesture(h) for h in hands]
            if "Fist" in gestures:
                trail_renderer.clear()

            plain = mode == MODE_PLAIN

            # Always update trail history so it stays fresh across mode
            # switches; only render it in trail-visible modes.
            trail_renderer.update(hands)
            if mode in (MODE_TRAILS, MODE_COMBINED):
                frame = trail_renderer.render(frame)

            # Persistent paint canvas — update then blend.
            paint_canvas.update(frame, hands)
            frame = paint_canvas.render(frame)

            # Two-hand energy ball.
            if energy_ball_on and not plain:
                frame = render_energy_ball(frame, hands, is_palm_facing)

            # Face mesh — always run so the HUD can use landmarks even when
            # the mesh tesselation is hidden (mode 1 / trails-only).
            face_landmarks_all = None
            if not plain:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                face_results = face_mesh.process(rgb)
                rgb.flags.writeable = True
                face_landmarks_all = face_results.multi_face_landmarks

            if mode in (MODE_FACE, MODE_COMBINED):
                if face_landmarks_all:
                    for face_landmarks in face_landmarks_all:
                        mp_drawing.draw_landmarks(
                            image=frame,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_drawing.DrawingSpec(
                                color=(0, 200, 200),
                                thickness=1,
                                circle_radius=1,
                            ),
                        )

            # Cinematic vignette before any HUD text so text stays readable.
            if not plain:
                frame = apply_vignette(frame, vignette_mask)

            # FPS
            now = time.time()
            dt = now - prev_time
            prev_time = now
            fps = 1.0 / dt if dt > 0 else 0.0
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Mode HUD (top-right). Two lines: mode + trail length.
            index_suffix = " [idx]" if trail_renderer.index_only else ""
            paint_suffix = " [paint]" if paint_canvas.enabled else ""
            mode_label = f"Mode {mode}: {MODE_NAMES[mode]}{index_suffix}{paint_suffix}"
            trail_label = f"Trail: {trail_renderer.trail_len}"
            fw = frame.shape[1]
            for i, text in enumerate((mode_label, trail_label)):
                (tw, _), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
                )
                cv2.putText(
                    frame,
                    text,
                    (fw - tw - 10, 25 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # Controls overlay (toggleable with H, default on).
            if show_controls:
                _draw_controls_overlay(frame)

            # YVL gesture triggers a side-panel image overlay.
            if yvl_overlay is not None and "YVL" in gestures and not plain:
                fh, fw = frame.shape[:2]
                oh, ow = yvl_overlay.shape[:2]
                x0 = fw - ow - 20
                y0 = (fh - oh) // 2
                if x0 >= 0 and y0 >= 0 and x0 + ow <= fw and y0 + oh <= fh:
                    frame[y0:y0 + oh, x0:x0 + ow] = yvl_overlay
                    cv2.rectangle(
                        frame,
                        (x0 - 2, y0 - 2),
                        (x0 + ow + 1, y0 + oh + 1),
                        (0, 255, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        "YVL",
                        (x0 + 6, y0 + oh + 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            # Iron Man HUD overlay (rendered after vignette, before text).
            if not plain:
                frame = hud.render(frame, face_landmarks_all, fps=fps)

            # Gesture HUD: one line per detected hand, anchored bottom-left.
            h_frame = frame.shape[0]
            for i, name in enumerate(gestures):
                if not name:
                    continue
                label = f"Hand {i + 1}: {name}"
                y = h_frame - 15 - i * 28
                cv2.putText(
                    frame,
                    label,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Recording indicator (pulsing red dot + "REC" bottom-right).
            if video_writer is not None:
                pulse_on = int(time.time() * 2) % 2 == 0
                if pulse_on:
                    fh, fw = frame.shape[:2]
                    cv2.circle(frame, (fw - 60, fh - 25), 8, (0, 0, 255), -1)
                    cv2.putText(
                        frame,
                        "REC",
                        (fw - 45, fh - 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                video_writer.write(frame)

            cv2.imshow("AR Hand & Face", frame)

            raw_key = cv2.waitKeyEx(1)
            ascii_key = raw_key & 0xFF if raw_key != -1 else -1

            if ascii_key == ord("q"):
                break
            elif ascii_key == ord("0"):
                mode = MODE_PLAIN
            elif ascii_key == ord("1"):
                mode = MODE_TRAILS
            elif ascii_key == ord("2"):
                mode = MODE_FACE
            elif ascii_key == ord("3"):
                mode = MODE_COMBINED
            elif ascii_key == ord("c"):
                trail_renderer.clear()
                paint_canvas.clear()
            elif ascii_key == ord("h"):
                show_controls = not show_controls
            elif ascii_key == ord("k"):
                show_hand_skeleton = not show_hand_skeleton
            elif ascii_key == ord("i"):
                trail_renderer.toggle_index_only()
            elif ascii_key == ord("p"):
                paint_canvas.toggle()
            elif ascii_key == ord("e"):
                energy_ball_on = not energy_ball_on
            elif ascii_key == ord("t"):
                hud.toggle()
            elif ascii_key == ord("s"):
                os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
                path = os.path.join(
                    SCREENSHOTS_DIR, f"ar_{_timestamp()}.png"
                )
                cv2.imwrite(path, frame)
                print(f"[screenshot] saved {path}")
            elif ascii_key == ord("r"):
                if video_writer is None:
                    os.makedirs(RECORDINGS_DIR, exist_ok=True)
                    path = os.path.join(
                        RECORDINGS_DIR, f"ar_{_timestamp()}.mp4"
                    )
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    h, w = frame.shape[:2]
                    video_writer = cv2.VideoWriter(
                        path, fourcc, RECORD_FPS, (w, h)
                    )
                    print(f"[record] start {path}")
                else:
                    video_writer.release()
                    video_writer = None
                    print("[record] stop")
            elif raw_key == KEY_UP:
                trail_renderer.adjust_trail_length(TRAIL_LEN_STEP)
            elif raw_key == KEY_DOWN:
                trail_renderer.adjust_trail_length(-TRAIL_LEN_STEP)
    finally:
        if video_writer is not None:
            video_writer.release()
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
