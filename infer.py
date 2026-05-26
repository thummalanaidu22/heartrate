"""
Inference script — estimate HR (BPM) from a single NIR video file.

Usage
-----
  python infer.py --video path/to/NIR.avi --checkpoint checkpoints/best_model.pt

The script processes the video in overlapping clips, predicts an rPPG signal
per clip, converts to BPM via FFT, and reports a final BPM (median over clips).
"""

import os
import argparse
import numpy as np
import torch

import config
from data.preprocessing import load_video_frames
from models.physnet import PhysNet
from utils.signal_processing import bpm_from_fft, z_normalise


def parse_args():
    p = argparse.ArgumentParser(description="HR inference from NIR video")
    p.add_argument("--video",      required=True, help="Path to NIR video file")
    p.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    p.add_argument("--fps",        type=float, default=config.VIDEO_FPS,
                   help="Override video FPS (if auto-detection is wrong)")
    p.add_argument("--stride",     type=int, default=config.CLIP_FRAMES // 2,
                   help="Sliding-window stride in frames")
    return p.parse_args()


def infer_video(video_path: str, model: PhysNet, device,
                fps: float, stride: int) -> float:
    """
    Slide a window over the full video, predict BPM per clip, return median.

    Median aggregation is more robust than mean: a single mis-predicted clip
    (e.g., due to a blink or large head motion) will not skew the final BPM.
    """
    frames, vid_fps = load_video_frames(
        video_path,
        out_h=config.FRAME_H,
        out_w=config.FRAME_W
    )
    fps = fps or vid_fps
    T   = len(frames)
    L   = config.CLIP_FRAMES

    if T < L:
        raise RuntimeError(
            f"Video too short: {T} frames < clip length {L}. "
            "Reduce CLIP_FRAMES in config.py or provide a longer video."
        )

    bpm_list = []
    for start in range(0, T - L + 1, stride):
        clip = frames[start:start + L]           # (T, H, W)
        clip_t = torch.from_numpy(clip).unsqueeze(0).unsqueeze(0)  # (1,1,T,H,W)
        clip_t = clip_t.to(device)

        with torch.no_grad():
            rppg = model(clip_t).cpu().numpy()[0]   # (T,)

        bpm = bpm_from_fft(rppg, fps,
                           min_bpm=config.HR_MIN_BPM,
                           max_bpm=config.HR_MAX_BPM)
        bpm_list.append(bpm)
        print(f"  Clip [{start}:{start+L}]  →  {bpm:.1f} BPM")

    final_bpm = float(np.median(bpm_list))
    print(f"\nMedian BPM across {len(bpm_list)} clips: {final_bpm:.1f}")
    return final_bpm


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else
                          "cpu")

    model = PhysNet(in_channels=config.IN_CHANNELS).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    bpm = infer_video(args.video, model, device,
                      fps=args.fps, stride=args.stride)
    print(f"\nEstimated Heart Rate: {bpm:.1f} BPM")


if __name__ == "__main__":
    main()
