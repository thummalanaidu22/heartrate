"""
Plotting helpers for training curves, signal comparisons, and BPM scatter plots.
All figures are saved to disk; matplotlib is used in non-interactive (Agg) mode
so this works on headless servers too.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss_curves(train_losses: list, val_losses: list,
                     save_path: str = "results/loss_curves.png") -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train loss", linewidth=2)
    ax.plot(epochs, val_losses,   label="Val loss",   linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training vs Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[viz] Saved loss curves → {save_path}")


def plot_bpm_scatter(gt_bpms: np.ndarray, pred_bpms: np.ndarray,
                     mae: float, rmse: float, r: float,
                     save_path: str = "results/bpm_scatter.png") -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    lo = min(gt_bpms.min(), pred_bpms.min()) - 5
    hi = max(gt_bpms.max(), pred_bpms.max()) + 5

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(gt_bpms, pred_bpms, alpha=0.6, edgecolors="k", linewidths=0.4)
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="Ideal")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Ground-Truth BPM")
    ax.set_ylabel("Predicted BPM")
    ax.set_title(
        f"BPM Estimation  |  MAE={mae:.2f}  RMSE={rmse:.2f}  r={r:.3f}"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[viz] Saved BPM scatter → {save_path}")


def plot_signal_comparison(gt_signal: np.ndarray, pred_signal: np.ndarray,
                            fps: float,
                            save_path: str = "results/signal_comparison.png") -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    t = np.arange(len(gt_signal)) / fps

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, gt_signal,   color="steelblue", linewidth=1.2)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Ground-Truth rPPG Signal")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, pred_signal, color="darkorange", linewidth=1.2)
    axes[1].set_ylabel("Amplitude")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Predicted rPPG Signal")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[viz] Saved signal comparison → {save_path}")


def plot_metrics_table(metrics: dict,
                       save_path: str = "results/metrics_table.png") -> None:
    """Render a simple metrics table as an image."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rows = [[k, f"{v:.4f}"] for k, v in metrics.items()]

    fig, ax = plt.subplots(figsize=(5, len(rows) * 0.5 + 1))
    ax.axis("off")
    table = ax.table(cellText=rows,
                     colLabels=["Metric", "Value"],
                     loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.5, 1.8)
    ax.set_title("Evaluation Results", fontsize=14, pad=20)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] Saved metrics table → {save_path}")
