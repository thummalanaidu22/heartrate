"""
Loss functions for rPPG training.

Two complementary losses are combined:

1. Negative Pearson Correlation Loss (time domain)
   -------------------------------------------------
   Maximises the linear correlation between the predicted and ground-truth
   rPPG waveform.  This is the standard loss for rPPG because:
     - The absolute amplitude of the rPPG signal is uninformative; only the
       temporal shape matters for BPM extraction.
     - MSE penalises amplitude mismatches; Pearson loss is amplitude-invariant.
   Reference: Chen & McDuff, "DeepPhys" (ECCV 2018).

2. Frequency-domain Power Loss (spectral)
   ----------------------------------------
   Encourages the model to concentrate signal power at the true HR frequency.
   Works by computing the FFT of both signals, then applying MSE on the
   normalised power spectrum in the physiological HR band (0.75 – 4 Hz).
   Complements the time-domain loss, especially early in training when
   the model has not yet learned the correct period.

Combined: L = L_pearson + λ * L_freq
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import config


# ── Time-domain loss ───────────────────────────────────────────────────────────

class NegativePearsonLoss(nn.Module):
    """
    L_pearson = 1 - r(pred, gt)

    where r is the Pearson correlation coefficient.
    Range: [0, 2]; 0 is perfect correlation.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        pred : (B, T)
        gt   : (B, T)
        """
        pred_mean = pred.mean(dim=1, keepdim=True)
        gt_mean   = gt.mean(  dim=1, keepdim=True)

        pred_c = pred - pred_mean
        gt_c   = gt   - gt_mean

        cov    = (pred_c * gt_c).mean(dim=1)
        pred_s = pred_c.std(dim=1) + self.eps
        gt_s   = gt_c.std(  dim=1) + self.eps

        r = cov / (pred_s * gt_s)
        return (1.0 - r).mean()


# ── Frequency-domain loss ──────────────────────────────────────────────────────

class FrequencyDomainLoss(nn.Module):
    """
    Penalises spectral differences between predicted and GT rPPG signals
    within the physiological HR band.

    Steps
    -----
    1. Compute DFT of both signals (real-valued → rfft).
    2. Compute power spectra.
    3. Normalise power in the HR band to sum to 1 (soft-max over frequency bins).
    4. KL-divergence between normalised GT and predicted power distributions.

    Using KL over MSE encourages relative spectral shape matching, not just
    absolute amplitude — consistent with the Pearson philosophy.
    """

    def __init__(self, fps: float = config.VIDEO_FPS,
                 low_hz: float  = config.HR_LOW_HZ,
                 high_hz: float = config.HR_HIGH_HZ,
                 eps: float = 1e-8):
        super().__init__()
        self.fps     = fps
        self.low_hz  = low_hz
        self.high_hz = high_hz
        self.eps     = eps

    def _hr_band_mask(self, T: int, device) -> torch.Tensor:
        """Return a boolean mask over rfft frequency bins for the HR band."""
        freqs = torch.fft.rfftfreq(T, d=1.0 / self.fps).to(device)
        return (freqs >= self.low_hz) & (freqs <= self.high_hz)

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        pred : (B, T)
        gt   : (B, T)
        """
        B, T = pred.shape
        mask = self._hr_band_mask(T, pred.device)   # (F,)

        # Power spectrum (magnitude squared of rfft)
        pred_psd = torch.fft.rfft(pred, dim=1).abs().pow(2)[:, mask]  # (B, F_hr)
        gt_psd   = torch.fft.rfft(gt,   dim=1).abs().pow(2)[:, mask]  # (B, F_hr)

        # Soft normalise to probability distributions
        pred_prob = F.softmax(pred_psd, dim=1) + self.eps
        gt_prob   = F.softmax(gt_psd,   dim=1) + self.eps

        # KL(gt || pred)
        kl = (gt_prob * (gt_prob.log() - pred_prob.log())).sum(dim=1)
        return kl.mean()


# ── Combined loss ──────────────────────────────────────────────────────────────

class RPPGLoss(nn.Module):
    """
    Combined loss: L = L_pearson + λ_freq * L_freq

    λ_freq is set small early in training (warm-up) to avoid the spectral
    loss pulling the optimiser before the waveform shape has converged.
    """

    def __init__(self,
                 lambda_freq: float = config.LAMBDA_FREQ,
                 fps: float         = config.VIDEO_FPS):
        super().__init__()
        self.pearson    = NegativePearsonLoss()
        self.freq       = FrequencyDomainLoss(fps=fps)
        self.lambda_freq = lambda_freq

    def forward(self, pred: torch.Tensor, gt: torch.Tensor,
                epoch: int = 0) -> dict:
        """
        Returns a dict with individual loss terms and the total.

        Parameters
        ----------
        pred  : (B, T) predicted rPPG
        gt    : (B, T) ground-truth rPPG
        epoch : current epoch (used for linear warm-up of λ_freq)
        """
        # Linear warm-up: ramp λ_freq from 0 → target over 5 epochs
        warmup_epochs = 5
        lam = self.lambda_freq * min(1.0, epoch / max(warmup_epochs, 1))

        l_pearson = self.pearson(pred, gt)
        l_freq    = self.freq(pred, gt)
        total     = l_pearson + lam * l_freq

        return {
            "total":   total,
            "pearson": l_pearson.detach(),
            "freq":    l_freq.detach(),
        }
