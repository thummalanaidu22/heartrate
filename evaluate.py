"""
Evaluation script — computes MAE, RMSE, and Pearson correlation on the test set.

Usage
-----
  python evaluate.py --checkpoint checkpoints/best_model.pt [--data_root PATH]

Outputs:
  - Console table of metrics
  - results/bpm_scatter.png
  - results/metrics_table.png
  - results/signal_comparison.png  (for the first test sample)
"""

import os
import argparse
import json
import numpy as np
import torch
from scipy.stats import pearsonr

import config
from data.dataset import make_loaders
from models.physnet import PhysNet
from utils.signal_processing import bpm_from_fft
from utils.visualization import (
    plot_bpm_scatter, plot_metrics_table, plot_signal_comparison
)


# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate NIR HR Estimator")
    p.add_argument("--checkpoint", required=True,
                   help="Path to model checkpoint (.pt)")
    p.add_argument("--data_root",  default=config.DATA_ROOT)
    p.add_argument("--split",      default="test",
                   choices=["train", "val", "test"])
    return p.parse_args()


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(gt_bpms: np.ndarray,
                    pred_bpms: np.ndarray) -> dict:
    """
    Compute MAE, RMSE, and Pearson r.

    MAE   — mean absolute error (BPM); direct clinical interpretability.
    RMSE  — root mean squared error; penalises large outliers more than MAE.
    r     — Pearson correlation between GT and predicted BPM values.
            High r with poor MAE indicates a systematic bias (offset), which
            is often correctable; low r indicates the model is uncorrelated.
    """
    mae  = float(np.mean(np.abs(pred_bpms - gt_bpms)))
    rmse = float(np.sqrt(np.mean((pred_bpms - gt_bpms) ** 2)))
    if len(gt_bpms) > 1:
        r, p_val = pearsonr(gt_bpms, pred_bpms)
    else:
        r, p_val = float("nan"), float("nan")
    return {"MAE": mae, "RMSE": rmse, "Pearson_r": r, "Pearson_p": p_val}


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else
                          "cpu")

    # ── Load model ────────────────────────────────────────────────────────
    model = PhysNet(in_channels=config.IN_CHANNELS).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[eval] Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # ── DataLoader ────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = make_loaders(
        data_root=args.data_root, batch_size=1
    )
    loader_map = {"train": train_loader, "val": val_loader, "test": test_loader}
    loader = loader_map[args.split]

    # ── Inference ─────────────────────────────────────────────────────────
    all_gt_bpm   = []
    all_pred_bpm = []
    first_gt_sig  = None
    first_pred_sig = None

    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device)
            gt_sig = batch["gt_sig"].cpu().numpy()[0]    # (T,)
            gt_bpm = float(batch["gt_bpm"].cpu().numpy()[0])

            pred_sig = model(frames).cpu().numpy()[0]    # (T,)
            pred_bpm = bpm_from_fft(pred_sig, fps=config.VIDEO_FPS,
                                    min_bpm=config.HR_MIN_BPM,
                                    max_bpm=config.HR_MAX_BPM)

            all_gt_bpm.append(gt_bpm)
            all_pred_bpm.append(pred_bpm)

            # Store first sample for signal-level plot
            if first_gt_sig is None:
                first_gt_sig   = gt_sig
                first_pred_sig = pred_sig

    gt_arr   = np.array(all_gt_bpm)
    pred_arr = np.array(all_pred_bpm)

    # ── Metrics ───────────────────────────────────────────────────────────
    metrics = compute_metrics(gt_arr, pred_arr)
    print("\n──────────────────────────────────────────")
    print(f"  Evaluation on '{args.split}' split ({len(gt_arr)} clips)")
    print("──────────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<15} {v:.4f}")
    print("──────────────────────────────────────────\n")

    # ── Save results ──────────────────────────────────────────────────────
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    with open(os.path.join(config.RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_bpm_scatter(
        gt_arr, pred_arr,
        mae  = metrics["MAE"],
        rmse = metrics["RMSE"],
        r    = metrics["Pearson_r"],
        save_path=os.path.join(config.RESULTS_DIR, "bpm_scatter.png"),
    )
    plot_metrics_table(
        metrics,
        save_path=os.path.join(config.RESULTS_DIR, "metrics_table.png"),
    )
    if first_gt_sig is not None:
        plot_signal_comparison(
            first_gt_sig, first_pred_sig, fps=config.VIDEO_FPS,
            save_path=os.path.join(config.RESULTS_DIR, "signal_comparison.png"),
        )

    print(f"[eval] Results saved to {config.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
