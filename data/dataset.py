"""
PyTorch Dataset for MR-NIRP-D NIR rPPG data.

Each sample is a fixed-length clip of NIR video frames paired with:
  - A normalised rPPG reference signal (same length as the clip)
  - A ground-truth BPM scalar derived from the reference signal

The dataset uses a sliding window over each session video, with a configurable
stride to control overlap between clips.
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from data.preprocessing import (
    load_video_frames, load_gt_signal, discover_sessions
)
from utils.signal_processing import (
    bandpass_filter, detrend_signal, z_normalise, bpm_from_fft
)
import config


# ── Cache helpers ──────────────────────────────────────────────────────────────

def _cache_path(video_path: str, cache_dir: str = ".cache") -> str:
    """Derive a .npz cache filename from the video path."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = video_path.replace(os.sep, "_").replace(":", "").strip("._")
    return os.path.join(cache_dir, tag + ".npz")


def load_or_cache_frames(video_path: str,
                          out_h: int, out_w: int,
                          cache: bool = True
                          ):
    """
    Load frames from video, using a .npz cache to avoid re-decoding on
    subsequent runs (decoding a full video per epoch is prohibitively slow).
    Returns (frames: np.ndarray[T,H,W], fps: float).
    """
    cpath = _cache_path(video_path)
    if cache and os.path.exists(cpath):
        data = np.load(cpath)
        return data["frames"], float(data["fps"])

    frames, fps = load_video_frames(video_path, out_h=out_h, out_w=out_w)
    if cache:
        np.savez_compressed(cpath, frames=frames, fps=np.array(fps))
    return frames, fps


# ── Dataset ────────────────────────────────────────────────────────────────────

class NIRHeartRateDataset(Dataset):
    """
    Sliding-window dataset over all MR-NIRP-D sessions.

    Parameters
    ----------
    sessions   : list of session dicts (from discover_sessions)
    clip_len   : number of frames per clip
    stride     : sliding-window step; defaults to clip_len // 2 (50% overlap)
    augment    : whether to apply temporal jitter augmentation
    cache      : cache decoded frames to disk to speed up subsequent epochs
    """

    def __init__(self,
                 sessions: list,
                 clip_len: int = config.CLIP_FRAMES,
                 out_h: int = config.FRAME_H,
                 out_w: int = config.FRAME_W,
                 stride: int = None,
                 augment: bool = False,
                 cache: bool = True):

        self.clip_len = clip_len
        self.out_h    = out_h
        self.out_w    = out_w
        self.stride   = stride or clip_len // 2
        self.augment  = augment

        self.clips = []   # list of (frames_array, gt_signal, gt_fps, video_fps, start_frame)
        self._build_clips(sessions, cache)

    # ── Internal builders ──────────────────────────────────────────────────

    def _preprocess_gt(self, gt_sig: np.ndarray, gt_fps: float,
                        start_sec: float, end_sec: float
                        ) -> tuple:
        """
        Slice, detrend, bandpass-filter the GT signal for a clip window.
        Returns (filtered_signal_resampled, bpm).
        """
        start_idx = int(start_sec * gt_fps)
        end_idx   = int(end_sec   * gt_fps)
        segment   = gt_sig[start_idx:end_idx]

        if len(segment) < 8:
            return np.zeros(self.clip_len, dtype=np.float32), 0.0

        seg = detrend_signal(segment.astype(np.float64))
        seg = bandpass_filter(seg, gt_fps,
                              low_hz=config.HR_LOW_HZ,
                              high_hz=config.HR_HIGH_HZ)
        bpm = bpm_from_fft(seg, gt_fps,
                           min_bpm=config.HR_MIN_BPM,
                           max_bpm=config.HR_MAX_BPM)

        # Resample GT signal to clip_len so loss computation is frame-aligned.
        # Linear interpolation is fine — the signal is smooth after bandpass.
        if len(seg) != self.clip_len:
            x_orig = np.linspace(0, 1, len(seg))
            x_new  = np.linspace(0, 1, self.clip_len)
            seg    = np.interp(x_new, x_orig, seg)

        seg = z_normalise(seg).astype(np.float32)
        return seg, float(bpm)

    def _build_clips(self, sessions: list, cache: bool) -> None:
        for sess in sessions:
            try:
                frames, vid_fps = load_or_cache_frames(
                    sess["video_path"], self.out_h, self.out_w, cache=cache
                )
                gt_sig, gt_fps = load_gt_signal(sess["gt_path"], vid_fps)
            except Exception as e:
                print(f"[dataset] Skipping {sess['subject']}/{sess['activity']}: {e}")
                continue

            T = len(frames)
            for start in range(0, T - self.clip_len + 1, self.stride):
                end = start + self.clip_len
                start_sec = start / vid_fps
                end_sec   = end   / vid_fps

                gt_seg, bpm = self._preprocess_gt(gt_sig, gt_fps,
                                                   start_sec, end_sec)
                if bpm < config.HR_MIN_BPM or bpm > config.HR_MAX_BPM:
                    continue   # discard implausible GT

                self.clips.append({
                    "frames":   frames[start:end],   # (T, H, W) float32
                    "gt_sig":   gt_seg,              # (T,)      float32
                    "gt_bpm":   bpm,                 # scalar
                    "subject":  sess["subject"],
                    "activity": sess["activity"],
                })

        print(f"[dataset] Built {len(self.clips)} clips from "
              f"{len(sessions)} sessions.")

    # ── PyTorch interface ──────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        clip  = self.clips[idx]
        frames = clip["frames"].copy()   # (T, H, W)

        # ── Augmentation (training only) ──────────────────────────────────
        if self.augment:
            # Horizontal flip with 50% probability
            # (left-right symmetry holds for faces; no semantic meaning broken)
            if random.random() < 0.5:
                frames = frames[:, :, ::-1].copy()

            # Mild brightness jitter: multiply by U[0.9, 1.1]
            frames = (frames * random.uniform(0.9, 1.1)).clip(0, 1)

        # Shape: (1, T, H, W) — channel-first, 1 for grayscale NIR
        frames_tensor = torch.from_numpy(frames).unsqueeze(0)   # (1,T,H,W)

        return {
            "frames":   frames_tensor,                           # (1,T,H,W)
            "gt_sig":   torch.tensor(clip["gt_sig"]),            # (T,)
            "gt_bpm":   torch.tensor(clip["gt_bpm"],
                                     dtype=torch.float32),       # scalar
            "subject":  clip["subject"],
            "activity": clip["activity"],
        }


# ── Split helpers ──────────────────────────────────────────────────────────────

def split_dataset(sessions: list,
                  train_r: float = config.TRAIN_RATIO,
                  val_r:   float = config.VAL_RATIO,
                  seed:    int   = config.SEED,
                  ) -> tuple:
    """
    Split sessions into train / val / test using a subject-aware strategy.

    Preferred: leave-one-subject-out (LOSO) is the gold standard for rPPG.
    Here we use a simpler random 70/15/15 session split.
    For rigorous evaluation, replace with a LOSO loop.

    Returns three lists of session dicts.
    """
    rng = random.Random(seed)
    shuffled = sessions.copy()
    rng.shuffle(shuffled)

    n      = len(shuffled)
    n_tr   = max(1, int(n * train_r))
    n_val  = max(1, int(n * val_r))

    train  = shuffled[:n_tr]
    val    = shuffled[n_tr:n_tr + n_val]
    test   = shuffled[n_tr + n_val:]
    return train, val, test


def make_loaders(data_root: str,
                 batch_size: int = config.BATCH_SIZE,
                 num_workers: int = 4,
                 clip_len: int = config.CLIP_FRAMES,
                 cache: bool = True,
                 ) -> tuple:
    """
    Convenience function: discover sessions → split → build DataLoaders.
    Returns (train_loader, val_loader, test_loader).
    """
    sessions = discover_sessions(data_root)
    if not sessions:
        raise RuntimeError(
            f"No sessions found in {data_root}. "
            "Verify DATA_ROOT in config.py and dataset layout in preprocessing.py."
        )

    train_sess, val_sess, test_sess = split_dataset(sessions)
    print(f"[dataset] Sessions — train:{len(train_sess)} "
          f"val:{len(val_sess)} test:{len(test_sess)}")

    train_ds = NIRHeartRateDataset(train_sess, clip_len=clip_len,
                                    augment=True,  cache=cache)
    val_ds   = NIRHeartRateDataset(val_sess,   clip_len=clip_len,
                                    augment=False, cache=cache)
    test_ds  = NIRHeartRateDataset(test_sess,  clip_len=clip_len,
                                    augment=False, cache=cache)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=1,
                              shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
