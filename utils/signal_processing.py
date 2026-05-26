"""
Signal processing utilities:
  - Bandpass filtering
  - FFT-based BPM extraction
  - Ground-truth PPG → BPM
  - Signal normalisation
"""

import numpy as np
from scipy import signal as scipy_signal
from scipy.fft import fft, fftfreq


# ── Filtering ──────────────────────────────────────────────────────────────────

def bandpass_filter(sig: np.ndarray, fps: float,
                    low_hz: float = 0.75, high_hz: float = 4.0,
                    order: int = 4) -> np.ndarray:
    """4th-order Butterworth bandpass covering the HR frequency range."""
    nyq = fps / 2.0
    if low_hz >= nyq or high_hz >= nyq:
        raise ValueError(f"Filter cutoffs must be < Nyquist ({nyq} Hz).")
    b, a = scipy_signal.butter(order, [low_hz / nyq, high_hz / nyq], btype="band")
    return scipy_signal.filtfilt(b, a, sig)


def detrend_signal(sig: np.ndarray) -> np.ndarray:
    """Remove linear trend (slow drift) from a signal."""
    return scipy_signal.detrend(sig)


# ── BPM Extraction ─────────────────────────────────────────────────────────────

def bpm_from_fft(sig: np.ndarray, fps: float,
                 min_bpm: float = 45.0, max_bpm: float = 240.0) -> float:
    """
    Estimate HR in BPM from a 1-D physiological signal using FFT.

    Steps
    -----
    1. Zero-pad signal to next power-of-2 for efficiency.
    2. Compute magnitude spectrum.
    3. Restrict to [min_bpm/60, max_bpm/60] Hz.
    4. Return the frequency with highest magnitude, converted to BPM.
    """
    n = len(sig)
    # zero-pad to next power-of-2
    nfft = 1 << (n - 1).bit_length()
    freqs = fftfreq(nfft, d=1.0 / fps)
    spectrum = np.abs(fft(sig, n=nfft))

    min_hz = min_bpm / 60.0
    max_hz = max_bpm / 60.0
    mask = (freqs >= min_hz) & (freqs <= max_hz)
    if not np.any(mask):
        return 0.0

    dominant_freq = freqs[mask][np.argmax(spectrum[mask])]
    return float(dominant_freq * 60.0)


def power_spectrum(sig: np.ndarray, fps: float):
    """Return (frequencies_hz, power) for positive frequencies only."""
    n = len(sig)
    nfft = 1 << (n - 1).bit_length()
    freqs = fftfreq(nfft, d=1.0 / fps)
    power = np.abs(fft(sig, n=nfft)) ** 2
    pos = freqs > 0
    return freqs[pos], power[pos]


# ── Ground-Truth Preparation ───────────────────────────────────────────────────

def prepare_gt_bpm(gt_signal: np.ndarray, fps: float,
                   min_bpm: float = 45.0, max_bpm: float = 240.0,
                   filter_first: bool = True) -> float:
    """
    Convert a raw reference PPG waveform to a BPM scalar.

    Pipeline
    --------
    raw signal
      → detrend (remove slow drift)
      → bandpass  0.75 – 4.0 Hz  (45 – 240 BPM)
      → FFT dominant-frequency  →  BPM

    Parameters
    ----------
    gt_signal : raw contact-sensor / reference PPG array
    fps       : sampling rate of the reference signal (may differ from video fps)
    """
    sig = detrend_signal(gt_signal.astype(np.float64))
    if filter_first:
        sig = bandpass_filter(sig, fps, low_hz=min_bpm / 60.0,
                              high_hz=max_bpm / 60.0)
    return bpm_from_fft(sig, fps, min_bpm=min_bpm, max_bpm=max_bpm)


def prepare_gt_signal_windowed(gt_signal: np.ndarray, gt_fps: float,
                                clip_start_sec: float, clip_end_sec: float,
                                min_bpm: float = 45.0,
                                max_bpm: float = 240.0) -> float:
    """
    Extract ground-truth BPM for a specific video-clip time window.

    Parameters
    ----------
    gt_signal      : full-length reference PPG array
    gt_fps         : sampling rate of the reference signal
    clip_start_sec : start time (seconds) of the video clip
    clip_end_sec   : end time (seconds) of the video clip
    """
    start_idx = int(clip_start_sec * gt_fps)
    end_idx   = int(clip_end_sec   * gt_fps)
    segment = gt_signal[start_idx:end_idx]
    if len(segment) < 8:
        return 0.0
    return prepare_gt_bpm(segment, gt_fps, min_bpm=min_bpm, max_bpm=max_bpm)


# ── Normalisation ──────────────────────────────────────────────────────────────

def z_normalise(sig: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (sig - sig.mean()) / (sig.std() + eps)
