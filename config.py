"""
Central configuration for the HR estimation pipeline.
Adjust DATA_ROOT to point to your MR-NIRP-D download.
"""

import os

# ── Dataset ──────────────────────────────────────────────────────────────────
DATA_ROOT = os.environ.get("MRNIRP_ROOT", "./MR-NIRP-D")
RESULTS_DIR = "./results"
CHECKPOINT_DIR = "./checkpoints"

# Video properties (MR-NIRP-D NIR camera is ~30 fps; confirm from dataset docs)
VIDEO_FPS = 30
CLIP_FRAMES = 128          # frames per training clip (~4.3 s)
FRAME_H = 64               # spatial size fed to the model
FRAME_W = 64

# HR physiological range
HR_MIN_BPM = 45
HR_MAX_BPM = 240
HR_LOW_HZ = HR_MIN_BPM / 60.0   # 0.75 Hz
HR_HIGH_HZ = HR_MAX_BPM / 60.0  # 4.00 Hz

# ── Training ──────────────────────────────────────────────────────────────────
EPOCHS = 30
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
SEED = 42

# Loss weights
LAMBDA_FREQ = 0.5          # weight for frequency-domain loss term

# Train / Val / Test split (leave-one-subject-out is ideal; here we use a
# simple ratio split across clips for tractability)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# remaining 0.15 → test

# ── Model ─────────────────────────────────────────────────────────────────────
IN_CHANNELS = 1            # NIR is grayscale → single channel
