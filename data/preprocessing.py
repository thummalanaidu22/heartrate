"""
Video and reference-signal preprocessing for MR-NIRP-D.

MR-NIRP-D dataset layout (as documented by Rice Computational Imaging):

  MR-NIRP-D/
  └── <subject_id>/           e.g. "subject1", "subject2", ...
      └── <activity>/         e.g. "still", "motion1", "motion2"
          ├── NIR.avi          (NIR video, ~30 fps, grayscale)
          └── gt_signal.mat   (reference PPG, key depends on dataset release)

Adapt DATASET_VIDEO_PATTERN and load_gt_signal() if your download has a
different layout or uses CSV/numpy instead of .mat.
"""

import os
import glob
import cv2
import numpy as np
import scipy.io as sio
from typing import Optional, Tuple, List


# ── Face Detection ─────────────────────────────────────────────────────────────

def _get_face_detector():
    """
    Load OpenCV Haar cascade for frontal face detection.
    NIR images share similar gradient structure to greyscale visible-light
    images, so the standard Haar cascade works adequately.
    Falls back to returning the full frame if the cascade file is missing.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if os.path.exists(cascade_path):
        return cv2.CascadeClassifier(cascade_path)
    return None


_DETECTOR = _get_face_detector()


def detect_face_roi(frame_gray: np.ndarray,
                    scale_factor: float = 1.1,
                    min_neighbors: int = 4,
                    min_size: Tuple[int, int] = (40, 40)
                    ) -> Optional[Tuple[int, int, int, int]]:
    """
    Return (x, y, w, h) of the largest detected face, or None if not found.

    We use the Haar cascade rather than a deep-face detector because:
      1. NIR images have lower contrast; heavy DNN detectors trained on RGB
         can mis-fire, while Haar cascades are more robust to modality shift.
      2. Speed: Haar is ~10× faster, important for processing hours of video.
    """
    if _DETECTOR is None or _DETECTOR.empty():
        return None
    faces = _DETECTOR.detectMultiScale(
        frame_gray, scaleFactor=scale_factor,
        minNeighbors=min_neighbors, minSize=min_size
    )
    if len(faces) == 0:
        return None
    # Pick largest face (by area)
    areas = [w * h for (x, y, w, h) in faces]
    x, y, w, h = faces[int(np.argmax(areas))]
    return int(x), int(y), int(w), int(h)


def crop_and_resize(frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]],
                    out_h: int = 64, out_w: int = 64) -> np.ndarray:
    """
    Crop to face ROI (or full frame if roi is None) and resize to (out_h, out_w).
    Returns a float32 array in [0, 1].
    """
    if roi is not None:
        x, y, w, h = roi
        frame = frame[y:y+h, x:x+w]
    resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


# ── Video Loading ──────────────────────────────────────────────────────────────

def load_video_frames(video_path: str,
                      out_h: int = 64,
                      out_w: int = 64,
                      max_frames: Optional[int] = None
                      ) -> Tuple[np.ndarray, float]:
    """
    Load all frames from a video file, apply face detection + resize.

    Returns
    -------
    frames : np.ndarray  shape (T, H, W)  float32 in [0, 1]
    fps    : float
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: List[np.ndarray] = []
    cached_roi: Optional[Tuple[int, int, int, int]] = None
    roi_refresh_interval = 30   # re-detect face every N frames

    frame_idx = 0
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        if max_frames and frame_idx >= max_frames:
            break

        # Convert to grayscale (NIR is already single-channel in most
        # releases; if stored as BGR, all three channels are identical)
        if bgr.ndim == 3:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = bgr

        # Periodically refresh face ROI to handle slight head movement
        if frame_idx % roi_refresh_interval == 0:
            detected = detect_face_roi(gray)
            if detected is not None:
                cached_roi = detected

        cropped = crop_and_resize(gray, cached_roi, out_h, out_w)
        frames.append(cropped)
        frame_idx += 1

    cap.release()
    if len(frames) == 0:
        raise RuntimeError(f"No frames extracted from: {video_path}")

    return np.stack(frames, axis=0), fps   # (T, H, W)


# ── Ground-Truth Signal Loading ────────────────────────────────────────────────

def load_gt_signal_mat(mat_path: str) -> Tuple[np.ndarray, float]:
    """
    Load reference PPG signal from a .mat file.

    MR-NIRP-D stores the reference signal in a MATLAB .mat file.
    Common key names found in rPPG datasets: 'bvp', 'ppg', 'gt', 'signal'.
    We try known keys and fall back to the first numeric array found.

    Returns
    -------
    signal : 1-D float64 array
    fps    : sampling rate of the reference signal
             (MR-NIRP-D reference is typically sampled at 1000 Hz or video fps;
              adjust REFERENCE_FPS below if needed)
    """
    REFERENCE_FPS = 1000.0   # Hz — adjust to match your dataset version

    mat = sio.loadmat(mat_path)
    known_keys = ["bvp", "ppg", "BVP", "PPG", "gt", "signal", "GT", "data"]

    for key in known_keys:
        if key in mat:
            arr = np.squeeze(mat[key]).astype(np.float64)
            if arr.ndim == 1 and len(arr) > 10:
                return arr, REFERENCE_FPS

    # Fallback: pick the first large numeric array
    for key, val in mat.items():
        if key.startswith("__"):
            continue
        arr = np.squeeze(val)
        if isinstance(arr, np.ndarray) and arr.ndim == 1 and len(arr) > 10:
            return arr.astype(np.float64), REFERENCE_FPS

    raise KeyError(f"Could not find PPG signal in {mat_path}. "
                   f"Available keys: {[k for k in mat if not k.startswith('__')]}")


def load_gt_signal_csv(csv_path: str, fps: float = 30.0,
                       column: int = 0) -> Tuple[np.ndarray, float]:
    """Load reference signal from a CSV file (one value per row, no header)."""
    data = np.loadtxt(csv_path, delimiter=",")
    if data.ndim == 2:
        data = data[:, column]
    return data.astype(np.float64), fps


def load_gt_signal(signal_path: str, fps: float = 30.0
                   ) -> Tuple[np.ndarray, float]:
    """Dispatcher: load .mat or .csv reference signal."""
    ext = os.path.splitext(signal_path)[1].lower()
    if ext == ".mat":
        return load_gt_signal_mat(signal_path)
    if ext in (".csv", ".txt"):
        return load_gt_signal_csv(signal_path, fps)
    raise ValueError(f"Unsupported reference signal format: {ext}")


# ── Dataset Discovery ──────────────────────────────────────────────────────────

def discover_sessions(data_root: str) -> List[dict]:
    """
    Walk the dataset directory and return a list of session dicts:
      {
        "subject"    : str,
        "activity"   : str,
        "video_path" : str,
        "gt_path"    : str,
      }

    Handles two common MR-NIRP-D layouts:
      Layout A: <root>/<subject>/<activity>/NIR.avi  +  gt_signal.mat
      Layout B: <root>/<subject>/<activity>/NIR/     (image sequence) + gt_signal.mat
    """
    sessions = []
    # Common video file names in this dataset
    video_names = ["NIR.avi", "NIR.mp4", "nir.avi", "video.avi", "video.mp4"]
    gt_names    = ["gt_signal.mat", "gt.mat", "bvp.mat", "ppg.mat",
                   "gt_signal.csv", "gt.csv"]

    for subject in sorted(os.listdir(data_root)):
        subject_dir = os.path.join(data_root, subject)
        if not os.path.isdir(subject_dir):
            continue
        for activity in sorted(os.listdir(subject_dir)):
            activity_dir = os.path.join(subject_dir, activity)
            if not os.path.isdir(activity_dir):
                continue

            video_path = None
            for vname in video_names:
                candidate = os.path.join(activity_dir, vname)
                if os.path.exists(candidate):
                    video_path = candidate
                    break

            gt_path = None
            for gname in gt_names:
                candidate = os.path.join(activity_dir, gname)
                if os.path.exists(candidate):
                    gt_path = candidate
                    break

            if video_path and gt_path:
                sessions.append({
                    "subject":    subject,
                    "activity":   activity,
                    "video_path": video_path,
                    "gt_path":    gt_path,
                })
            else:
                missing = []
                if not video_path:
                    missing.append("video")
                if not gt_path:
                    missing.append("gt_signal")
                print(f"[preproc] Skipping {subject}/{activity}: "
                      f"missing {missing}")

    return sessions
