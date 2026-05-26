"""
Dataset exploration utility — run this first to verify that your
MR-NIRP-D download is correctly organised and understood by the pipeline.

Usage
-----
  python explore_dataset.py [--data_root PATH]

Outputs:
  - Session inventory table
  - Per-session video stats (duration, FPS, resolution)
  - Per-session GT signal stats (length, estimated BPM)
  - results/dataset_bpm_histogram.png
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from data.preprocessing import discover_sessions, load_video_frames, load_gt_signal
from utils.signal_processing import prepare_gt_bpm
import cv2


def parse_args():
    p = argparse.ArgumentParser(description="Explore MR-NIRP-D dataset")
    p.add_argument("--data_root", default=config.DATA_ROOT)
    return p.parse_args()


def probe_video(path: str) -> dict:
    """Return basic stats about a video file without decoding all frames."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {}
    fps        = cap.get(cv2.CAP_PROP_FPS)
    n_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = n_frames / fps if fps > 0 else 0
    cap.release()
    return {
        "fps": fps, "frames": n_frames,
        "width": width, "height": height,
        "duration_s": duration_s,
    }


def main():
    args = parse_args()
    sessions = discover_sessions(args.data_root)

    if not sessions:
        print(f"[explore] No sessions found in {args.data_root}.")
        print("  Check that DATA_ROOT in config.py points to the MR-NIRP-D folder.")
        print("  Expected layout:")
        print("    <DATA_ROOT>/<subject>/<activity>/NIR.avi")
        print("    <DATA_ROOT>/<subject>/<activity>/gt_signal.mat")
        return

    print(f"\n{'─'*72}")
    print(f" MR-NIRP-D Dataset Exploration")
    print(f" Data root: {args.data_root}")
    print(f" Sessions found: {len(sessions)}")
    print(f"{'─'*72}\n")

    subjects   = sorted({s["subject"]  for s in sessions})
    activities = sorted({s["activity"] for s in sessions})
    print(f"Subjects:   {subjects}")
    print(f"Activities: {activities}\n")

    # Detailed per-session stats
    bpm_list = []
    print(f"{'Subject':<12} {'Activity':<12} {'FPS':>6} "
          f"{'Frames':>8} {'Dur(s)':>8} {'GT BPM':>8}")
    print(f"{'─'*72}")

    for sess in sessions:
        vstats = probe_video(sess["video_path"])
        try:
            gt_sig, gt_fps = load_gt_signal(sess["gt_path"],
                                            vstats.get("fps", config.VIDEO_FPS))
            bpm = prepare_gt_bpm(gt_sig, gt_fps)
            bpm_list.append(bpm)
            bpm_str = f"{bpm:.1f}"
        except Exception as e:
            bpm_str = f"ERR: {e}"

        print(f"{sess['subject']:<12} {sess['activity']:<12} "
              f"{vstats.get('fps', 0):>6.1f} "
              f"{vstats.get('frames', 0):>8} "
              f"{vstats.get('duration_s', 0):>8.1f} "
              f"{bpm_str:>8}")

    if bpm_list:
        arr = np.array(bpm_list)
        print(f"\n{'─'*72}")
        print(f"BPM statistics across all sessions:")
        print(f"  Mean  = {arr.mean():.2f} BPM")
        print(f"  Std   = {arr.std():.2f} BPM")
        print(f"  Min   = {arr.min():.2f} BPM")
        print(f"  Max   = {arr.max():.2f} BPM")

        # Save histogram
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(arr, bins=15, edgecolor="k", color="steelblue", alpha=0.8)
        ax.set_xlabel("Ground-Truth BPM")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Ground-Truth Heart Rates (MR-NIRP-D)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out = os.path.join(config.RESULTS_DIR, "dataset_bpm_histogram.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"\n[explore] Saved BPM histogram → {out}")


if __name__ == "__main__":
    main()
