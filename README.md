# Heart Rate Estimation from NIR Facial Videos

A neural network pipeline for remote photoplethysmography (rPPG) using
Near-Infrared (NIR) facial videos from the **MR-NIRP-D** dataset.

---

## Overview

The system estimates heart rate (BPM) by:
1. Detecting and cropping the face region in each NIR frame.
2. Feeding a sliding window of frames into a 3D CNN (PhysNet-style).
3. Predicting an rPPG waveform from the clip.
4. Extracting the dominant frequency via FFT → BPM.

---

## Architecture

```
Input: NIR video clip  (B, 1, T=128, H=64, W=64)
            |
            v
  +-------------------------------------------------+
  |  Encoder Block 1                                |
  |  Conv3d(1->16, 1x5x5) + BN + ELU               |
  |  Conv3d(16->16, 3x3x3) + BN + ELU              |
  |  MaxPool3d(1x2x2)  -> (B,16,T,32,32)           |
  +-------------------------------------------------+
            |
            v
  +-------------------------------------------------+
  |  Encoder Block 2                                |
  |  Conv3d(16->32, 3x3x3) + BN + ELU              |
  |  Conv3d(32->32, 3x3x3) + BN + ELU              |
  |  MaxPool3d(1x2x2)  -> (B,32,T,16,16)           |
  +-------------------------------------------------+
            |
            v
  +-------------------------------------------------+
  |  Encoder Block 3                                |
  |  Conv3d(32->64, 3x3x3) + BN + ELU              |
  |  Conv3d(64->64, 3x3x3) + BN + ELU              |
  |                      -> (B,64,T,16,16)          |
  +-------------------------------------------------+
            |
            v
  AdaptiveAvgPool3d(T,1,1)  -> (B,64,T)
            |
            v
  Temporal Attention (Squeeze-Excite over channels)
            |
            v
  Conv1d(64->32->1)         -> (B,1,T)
            |
            v
  Output: rPPG waveform     (B, T)
            |
            v
  FFT -> dominant frequency in [0.75-4.0 Hz] x 60 -> BPM
```

**Key design choices:**
- **3D convolutions** capture spatiotemporal skin-colour variations directly,
  avoiding a two-stream or hand-crafted ROI design.
- **ELU activations** allow negative signal values; ReLU would clip the rPPG
  waveform and lose phase information.
- **Temporal attention** down-weights frames with heavy motion artefacts.
- **Output is a waveform**, not a scalar BPM, enabling the Pearson loss to
  operate on the full signal shape.

---

## Loss Function

```
L = L_pearson  +  lambda * L_freq

L_pearson = 1 - r(pred_rPPG, gt_rPPG)    [time domain; amplitude-invariant]
L_freq    = KL(GT power spectrum || pred power spectrum) in HR band
lambda ramps from 0 -> 0.5 over 5 warm-up epochs to stabilise early training.
```

**Why Pearson?**  The absolute amplitude of a remote PPG signal is
uninformative; only the temporal shape determines heart rate.  MSE loss
penalises amplitude mismatches and destabilises training.

**Why the frequency loss?**  It explicitly pushes predicted power to the
correct HR frequency bin, complementing the time-domain shape constraint.

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error between predicted and ground-truth BPM |
| **RMSE** | Root Mean Squared Error (penalises large outliers) |
| **Pearson r** | Correlation between predicted and ground-truth BPM values |

---

## Ground Truth Preprocessing

The MR-NIRP-D reference signal is processed as follows:

```
Raw contact PPG signal  (sampled at ~1000 Hz)
        |
        v
1. Detrend   -- remove slow baseline drift (scipy.signal.detrend)
        |
        v
2. Bandpass  -- 4th-order Butterworth, 0.75-4.0 Hz  (45-240 BPM)
        |
        v
3. FFT       -- compute magnitude spectrum
        |
        v
4. Peak pick -- dominant frequency in HR band x 60  ->  BPM scalar
```

The same pipeline is applied to each clip window independently, so the
ground-truth BPM can vary across clips within a long session.

---

## Setup

```bash
# 1. Clone / unzip repository
cd heartrate

# 2. Install dependencies (Python >= 3.9 recommended)
pip install -r requirements.txt

# 3. Download MR-NIRP-D (NIR modality only)
#    https://drive.google.com/drive/folders/1U3fzIOESmaBAyikGF0cKI2wW3YK8JqCK
#    Set the path:
export MRNIRP_ROOT=/path/to/MR-NIRP-D
# Or edit DATA_ROOT in config.py directly.
```

---

## Usage

### Step 0 - Explore dataset
```bash
python explore_dataset.py
```
Prints session inventory, video stats, and saves a BPM histogram.

### Step 1 - Train
```bash
python train.py --epochs 30 --batch_size 4
```
Checkpoints saved to `checkpoints/`.  Loss curves saved to `results/`.

### Step 2 - Evaluate
```bash
python evaluate.py --checkpoint checkpoints/best_model.pt
```
Prints MAE / RMSE / Pearson r and saves scatter plot + metrics table.

### Step 3 - Infer on a new video
```bash
python infer.py --video /path/to/NIR.avi --checkpoint checkpoints/best_model.pt
```

---

## Project Structure

```
heartrate/
├── config.py               -- central hyperparameters
├── train.py                -- training loop
├── evaluate.py             -- test-set evaluation
├── infer.py                -- single-video inference
├── explore_dataset.py      -- dataset inspection utility
├── requirements.txt
├── data/
│   ├── preprocessing.py    -- face detection, video/signal loading
│   └── dataset.py          -- PyTorch Dataset, DataLoader factory
├── models/
│   └── physnet.py          -- PhysNet 3D CNN
├── losses/
│   └── rppg_loss.py        -- Pearson + frequency-domain loss
├── utils/
│   ├── signal_processing.py -- FFT BPM, bandpass, detrend
│   └── visualization.py     -- loss curves, scatter plots
├── checkpoints/            -- saved model weights
└── results/                -- plots and metrics JSON
```

---

## References

- Chen & McDuff, *DeepPhys: Video-Based Physiological Measurement Using
  Convolutional Attention Networks*, ECCV 2018.
- Yu et al., *PhysFormer: Facial Video-Based Physiological Measurement with
  Temporal Difference Transformer*, CVPR 2022.
- Nowara et al., *Near-Infrared Imaging Photoplethysmography During Driving*
  (MR-NIRP-D dataset paper).
