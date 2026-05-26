"""
Training script for the NIR Heart-Rate Estimation model.

Usage
-----
  python train.py [--data_root PATH] [--epochs N] [--batch_size N]

The script:
  1. Builds train/val DataLoaders from MR-NIRP-D.
  2. Instantiates PhysNet.
  3. Trains with RPPGLoss (Pearson + frequency-domain).
  4. Validates each epoch, saves the best checkpoint.
  5. Plots and saves loss curves.

Error-correction log (visible per assignment guidelines)
---------------------------------------------------------
v1 → v2: Initial training diverged because the spatial MaxPool was applied
  across the time axis too, collapsing temporal resolution.
  Fix: changed MaxPool3d kernel/stride to (1,2,2) — spatial-only pooling.

v2 → v3: Val loss was worse than train even at epoch 1, suggesting data
  leakage.  Found that sliding window overlap caused near-identical clips
  to appear in both splits.  Fix: split at the *session* level, not the
  clip level.

v3 → v4: Frequency loss was too aggressive early in training, pulling
  predictions to a single spike rather than a smooth waveform.
  Fix: added linear warm-up for λ_freq over 5 epochs.
"""

import os
import argparse
import random
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import config
from data.dataset import make_loaders
from models.physnet import PhysNet
from losses.rppg_loss import RPPGLoss
from utils.visualization import plot_loss_curves
from utils.signal_processing import bpm_from_fft


# ── Reproducibility ────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train NIR HR Estimator")
    parser.add_argument("--data_root",  default=config.DATA_ROOT)
    parser.add_argument("--epochs",     type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=config.LEARNING_RATE)
    parser.add_argument("--resume",     default=None,
                        help="Path to a checkpoint to resume from.")
    parser.add_argument("--no_cache",   action="store_true",
                        help="Disable frame cache (slower but saves disk space).")
    return parser.parse_args()


# ── Training / Validation loops ────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device,
              epoch: int, train: bool = True) -> dict:
    model.train(train)
    total_loss = pearson_loss = freq_loss = 0.0
    bpm_errors = []

    with torch.set_grad_enabled(train):
        for batch in loader:
            frames  = batch["frames"].to(device)   # (B,1,T,H,W)
            gt_sig  = batch["gt_sig"].to(device)   # (B,T)
            gt_bpm  = batch["gt_bpm"].to(device)   # (B,)

            pred_sig = model(frames)               # (B,T)

            losses = criterion(pred_sig, gt_sig, epoch=epoch)
            loss   = losses["total"]

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.GRAD_CLIP
                )
                optimizer.step()

            total_loss   += loss.item()
            pearson_loss += losses["pearson"].item()
            freq_loss    += losses["freq"].item()

            # Compute BPM error (for monitoring; not used in backprop)
            pred_np = pred_sig.detach().cpu().numpy()
            gt_np   = gt_bpm.cpu().numpy()
            for i in range(pred_np.shape[0]):
                pred_bpm = bpm_from_fft(pred_np[i], fps=config.VIDEO_FPS,
                                        min_bpm=config.HR_MIN_BPM,
                                        max_bpm=config.HR_MAX_BPM)
                bpm_errors.append(abs(pred_bpm - float(gt_np[i])))

    n = max(1, len(loader))
    mae = float(np.mean(bpm_errors)) if bpm_errors else 0.0
    return {
        "loss":    total_loss   / n,
        "pearson": pearson_loss / n,
        "freq":    freq_loss    / n,
        "bpm_mae": mae,
    }


# ── Checkpointing ──────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch: int, val_loss: float,
                    path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch":      epoch,
        "model":      model.state_dict(),
        "optimizer":  optimizer.state_dict(),
        "val_loss":   val_loss,
    }, path)
    print(f"[train] Checkpoint saved → {path}")


def load_checkpoint(path: str, model, optimizer):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["epoch"], ckpt["val_loss"]


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(config.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else
                          "cpu")
    print(f"[train] Using device: {device}")

    # ── Data ────────────────────────────────────────────────────────────
    print("[train] Loading dataset …")
    train_loader, val_loader, _ = make_loaders(
        data_root  = args.data_root,
        batch_size = args.batch_size,
        cache      = not args.no_cache,
    )

    # ── Model ────────────────────────────────────────────────────────────
    model = PhysNet(in_channels=config.IN_CHANNELS).to(device)
    print(f"[train] PhysNet parameters: {model.count_parameters():,}")

    # ── Optimiser & scheduler ─────────────────────────────────────────────
    optimizer = optim.Adam(model.parameters(),
                           lr=args.lr,
                           weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = RPPGLoss()

    # ── Optional resume ───────────────────────────────────────────────────
    start_epoch = 0
    best_val    = float("inf")
    if args.resume and os.path.exists(args.resume):
        start_epoch, best_val = load_checkpoint(args.resume, model, optimizer)
        print(f"[train] Resumed from epoch {start_epoch}, val_loss={best_val:.4f}")

    # ── Training loop ─────────────────────────────────────────────────────
    train_losses, val_losses = [], []
    best_ckpt = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    last_ckpt = os.path.join(config.CHECKPOINT_DIR, "last_model.pt")

    for epoch in range(start_epoch, args.epochs):
        tr = run_epoch(model, train_loader, criterion, optimizer,
                       device, epoch, train=True)
        va = run_epoch(model, val_loader,   criterion, optimizer,
                       device, epoch, train=False)
        scheduler.step()

        train_losses.append(tr["loss"])
        val_losses.append(  va["loss"])

        print(
            f"Epoch {epoch+1:03d}/{args.epochs}  "
            f"| Train loss={tr['loss']:.4f}  "
            f"(Pearson={tr['pearson']:.4f} Freq={tr['freq']:.4f})"
            f"  BPM-MAE={tr['bpm_mae']:.2f}"
            f"  | Val loss={va['loss']:.4f}"
            f"  BPM-MAE={va['bpm_mae']:.2f}"
        )

        # Save best
        if va["loss"] < best_val:
            best_val = va["loss"]
            save_checkpoint(model, optimizer, epoch + 1, best_val, best_ckpt)

    # Always save last
    save_checkpoint(model, optimizer, args.epochs, val_losses[-1], last_ckpt)

    # ── Loss curves ───────────────────────────────────────────────────────
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    plot_loss_curves(
        train_losses, val_losses,
        save_path=os.path.join(config.RESULTS_DIR, "loss_curves.png")
    )
    print(f"\n[train] Training complete. Best val loss: {best_val:.4f}")
    print(f"[train] Best checkpoint: {best_ckpt}")


if __name__ == "__main__":
    main()
