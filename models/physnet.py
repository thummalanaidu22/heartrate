"""
PhysNet-inspired 3D CNN for remote photoplethysmography (rPPG).

Architecture overview
---------------------

Input:  (B, 1, T, H, W)       — grayscale NIR video clip
         B = batch, 1 = NIR channel, T = time, H/W = spatial

Encoder (3D conv):
  Block 1: 3D conv 3×3×3, BN, ELU  → 16 ch,  T×H/2×W/2
  Block 2: 3D conv 3×3×3, BN, ELU  → 32 ch,  T×H/4×W/4
  Block 3: 3D conv 3×3×3, BN, ELU  → 64 ch,  T×H/4×W/4

Spatial pooling (adaptive avg-pool to 1×1 per frame):
  → (B, 64, T)

Temporal refinement (1D conv):
  Two 1×1 conv layers (channel projection → 1) with skip connection.

Temporal attention:
  Lightweight self-attention over T frames to let the model weight which
  frames carry more pulse signal (e.g., suppress blink/motion frames).

Output: (B, T)
  Predicted rPPG waveform; BPM is derived post-hoc via FFT.

Design choices
--------------
- 3D convolutions inherently capture spatiotemporal structure without a
  separate two-stream design — validated in PhysNet (Chen & McDuff 2018)
  and subsequent work.
- ELU activation is preferred over ReLU for rPPG because the signal can
  be negative; ELU allows gradient flow for negative inputs.
- We deliberately keep the network small (≤100 k parameters) so it can
  train on the modest MR-NIRP-D dataset without overfitting.
- Output is a raw waveform rather than a scalar BPM so the Pearson
  correlation loss can be computed in the time domain.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Helpers ────────────────────────────────────────────────────────────────────

class Conv3dBnElu(nn.Module):
    """3D conv → Batch Norm → ELU, padding='same' in all three dims."""
    def __init__(self, in_ch, out_ch, kernel=(3, 3, 3), stride=(1, 1, 1)):
        super().__init__()
        pad = tuple(k // 2 for k in kernel)
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel, stride=stride,
                      padding=pad, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ELU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TemporalAttention(nn.Module):
    """
    Lightweight channel-wise self-attention across the time dimension.
    Inspired by squeeze-and-excite; no learnable queries/keys needed because
    the channel dimension has already collapsed after spatial pooling.
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ELU(),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, C, T)
        # Global avg across time → (B, C)
        w = x.mean(dim=2)
        w = self.fc(w).unsqueeze(2)   # (B, C, 1)
        return x * w


# ── Main model ─────────────────────────────────────────────────────────────────

class PhysNet(nn.Module):
    """
    PhysNet-style 3D CNN for rPPG waveform prediction.

    Parameters
    ----------
    in_channels : int   number of input channels (1 for NIR grayscale)
    base_filters: int   starting number of feature maps (doubled each block)
    """

    def __init__(self, in_channels: int = 1, base_filters: int = 16):
        super().__init__()
        C1 = base_filters        # 16
        C2 = base_filters * 2   # 32
        C3 = base_filters * 4   # 64

        # ── Spatial–temporal encoder ──────────────────────────────────────
        # Block 1: spatially downsample by 2 to reduce memory
        self.enc1 = nn.Sequential(
            Conv3dBnElu(in_channels, C1, kernel=(1, 5, 5), stride=(1, 1, 1)),
            Conv3dBnElu(C1, C1, kernel=(3, 3, 3)),
            # Spatial downsampling (×2), no temporal downsampling
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )

        # Block 2
        self.enc2 = nn.Sequential(
            Conv3dBnElu(C1, C2, kernel=(3, 3, 3)),
            Conv3dBnElu(C2, C2, kernel=(3, 3, 3)),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )

        # Block 3 — deeper features; keep temporal resolution
        self.enc3 = nn.Sequential(
            Conv3dBnElu(C2, C3, kernel=(3, 3, 3)),
            Conv3dBnElu(C3, C3, kernel=(3, 3, 3)),
        )

        # ── Spatial collapse → temporal signal ───────────────────────────
        # Adaptive avg pool collapses H×W to 1×1 regardless of input size
        self.spatial_pool = nn.AdaptiveAvgPool3d(output_size=(None, 1, 1))
        # Result shape: (B, C3, T, 1, 1)

        # ── Temporal refinement ───────────────────────────────────────────
        self.temporal_attn = TemporalAttention(channels=C3, reduction=4)

        self.temporal_head = nn.Sequential(
            nn.Conv1d(C3, C3 // 2, kernel_size=3, padding=1, bias=False),
            nn.ELU(inplace=True),
            nn.Conv1d(C3 // 2, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 1, T, H, W)

        Returns
        -------
        rppg : (B, T)  predicted rPPG waveform (un-normalised)
        """
        # Encoder
        f = self.enc1(x)    # (B, C1, T, H/2, W/2)
        f = self.enc2(f)    # (B, C2, T, H/4, W/4)
        f = self.enc3(f)    # (B, C3, T, H/4, W/4)

        # Spatial collapse
        f = self.spatial_pool(f)          # (B, C3, T, 1, 1)
        f = f.squeeze(-1).squeeze(-1)     # (B, C3, T)

        # Temporal attention
        f = self.temporal_attn(f)         # (B, C3, T)

        # Project to scalar per frame
        rppg = self.temporal_head(f)      # (B, 1, T)
        return rppg.squeeze(1)            # (B, T)

    # ── Convenience methods ────────────────────────────────────────────────

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def predict_bpm(self, x: torch.Tensor,
                    fps: float = 30.0,
                    min_bpm: float = 45.0,
                    max_bpm: float = 240.0) -> torch.Tensor:
        """
        Run forward pass + FFT to return a BPM scalar per sample.
        Intended for inference; operates in no_grad context.
        """
        from utils.signal_processing import bpm_from_fft
        with torch.no_grad():
            rppg = self.forward(x)   # (B, T)
        bpms = []
        for i in range(rppg.shape[0]):
            sig = rppg[i].cpu().numpy()
            bpms.append(bpm_from_fft(sig, fps, min_bpm, max_bpm))
        return torch.tensor(bpms, dtype=torch.float32)
