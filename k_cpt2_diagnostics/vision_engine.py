import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


NOSE_TIP = 1
CHIN = 152
LEFT_EYE_CORNER = 33
RIGHT_EYE_CORNER = 263
LEFT_MOUTH = 61
RIGHT_MOUTH = 291


def _resolve_default_model_path() -> Path:
    here = Path(__file__).resolve().parent
    local = here / "face_landmarker.task"
    parent = here.parent / "face_landmarker.task"
    if local.exists():
        return local
    return parent


def _build_landmarker(model_path: Path):
    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=False,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def _estimate_head_pose(face_landmarks, frame_w: int, frame_h: int):
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),  # Nose tip
            (0.0, -330.0, -65.0),  # Chin
            (-225.0, 170.0, -135.0),  # Left eye corner
            (225.0, 170.0, -135.0),  # Right eye corner
            (-150.0, -150.0, -125.0),  # Left mouth corner
            (150.0, -150.0, -125.0),  # Right mouth corner
        ],
        dtype=np.float64,
    )
    image_points = np.array(
        [
            (face_landmarks[NOSE_TIP].x * frame_w, face_landmarks[NOSE_TIP].y * frame_h),
            (face_landmarks[CHIN].x * frame_w, face_landmarks[CHIN].y * frame_h),
            (face_landmarks[LEFT_EYE_CORNER].x * frame_w, face_landmarks[LEFT_EYE_CORNER].y * frame_h),
            (face_landmarks[RIGHT_EYE_CORNER].x * frame_w, face_landmarks[RIGHT_EYE_CORNER].y * frame_h),
            (face_landmarks[LEFT_MOUTH].x * frame_w, face_landmarks[LEFT_MOUTH].y * frame_h),
            (face_landmarks[RIGHT_MOUTH].x * frame_w, face_landmarks[RIGHT_MOUTH].y * frame_h),
        ],
        dtype=np.float64,
    )

    focal_length = frame_w
    center = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array(
        [
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, _translation = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return np.nan, np.nan, np.nan

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        y = np.arctan2(-rotation_matrix[2, 0], sy)
        z = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        x = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        y = np.arctan2(-rotation_matrix[2, 0], sy)
        z = 0
    return float(np.degrees(x)), float(np.degrees(y)), float(np.degrees(z))


def run_vision_engine(stop_event, log_path: str | Path = "vision_log.csv", model_path: str | Path | None = None) -> None:
    log_path = Path(log_path)
    model_path = Path(model_path) if model_path else _resolve_default_model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"FaceLandmarker model not found at {model_path}. Place face_landmarker.task in this folder or repo root."
        )

    landmarker = _build_landmarker(model_path)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam (cv2.VideoCapture(0)).")

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp_ns", "Pitch", "Yaw", "Roll", "Motion_Score"])

        prev_roi_gray = None
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                continue

            frame_h, frame_w = frame.shape[:2]
            timestamp_ns = time.time_ns()
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            detection = landmarker.detect_for_video(mp_image, timestamp_ns // 1_000_000)

            pitch, yaw, roll = np.nan, np.nan, np.nan
            if detection.face_landmarks:
                pitch, yaw, roll = _estimate_head_pose(detection.face_landmarks[0], frame_w, frame_h)

            roi_top = frame_h // 2
            roi = frame[roi_top:frame_h, 0:frame_w]
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            motion_score = 0
            if prev_roi_gray is not None:
                diff = cv2.absdiff(prev_roi_gray, roi_gray)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                motion_score = int(cv2.countNonZero(thresh))
            prev_roi_gray = roi_gray

            writer.writerow([timestamp_ns, pitch, yaw, roll, motion_score])
            f.flush()

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    from multiprocessing import Event

    evt = Event()
    run_vision_engine(evt)
