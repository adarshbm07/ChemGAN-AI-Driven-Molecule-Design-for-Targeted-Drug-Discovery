import os
import json
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from tqdm import tqdm

from models.generator import Generator
from models.discriminator import Discriminator

# ==========================================
# CONFIG
# ==========================================

LATENT_DIM = 128

SEQ_LEN = 120

BATCH_SIZE = 32

EPOCHS = 30

LEARNING_RATE = 2e-4

GRAD_CLIP = 1.0

SEED = 42

DATA_DIR = "data/processed"

SAVE_DIR = "saved_models"

os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing device: {device}")

# ==========================================
# CUDA OPTIMIZATION
# ==========================================

torch.backends.cudnn.benchmark = True

# ==========================================
# DETERMINISTIC SEEDS
# ==========================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(SEED)

# ==========================================
# LOAD DATA
# ==========================================

print("\nLoading training tensors...")

train_tensor = torch.load(
    f"{DATA_DIR}/train_data.pt",
    weights_only=False
)

# ==========================================
# CRITICAL FIX
# ==========================================

train_tensor = train_tensor.long()

# ==========================================
# LOAD VOCAB
# ==========================================

with open(
    f"{DATA_DIR}/vocab.json"
) as f:

    vocab = json.load(f)

VOCAB_SIZE = len(vocab)

print(f"Vocabulary Size: {VOCAB_SIZE}")

# ==========================================
# DATASET
# ==========================================

dataset = TensorDataset(train_tensor)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
    drop_last=True
)

# ==========================================
# MODELS
# ==========================================

G = Generator(
    LATENT_DIM,
    SEQ_LEN,
    VOCAB_SIZE
).to(device)

D = Discriminator(
    SEQ_LEN,
    VOCAB_SIZE
).to(device)

# ==========================================
# LOSS FUNCTION
# ==========================================

criterion = nn.BCEWithLogitsLoss()

# ==========================================
# OPTIMIZERS
# ==========================================

g_optimizer = optim.Adam(
    G.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

d_optimizer = optim.Adam(
    D.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

# ==========================================
# TRAINING
# ==========================================

print("\nStarting GAN training...\n")

for epoch in range(EPOCHS):

    G.train()
    D.train()

    g_running_loss = 0.0
    d_running_loss = 0.0

    for batch in tqdm(loader):

        real = batch[0].to(device)

        batch_size = real.size(0)

        # ==================================
        # ONE HOT ENCODING
        # ==================================

        real_onehot = F.one_hot(
            real,
            num_classes=VOCAB_SIZE
        ).float()

        # ==================================
        # LABEL SMOOTHING
        # ==================================

        real_labels = torch.full(
            (batch_size, 1),
            0.9,
            device=device
        )

        fake_labels = torch.full(
            (batch_size, 1),
            0.1,
            device=device
        )

        # ==================================
        # TRAIN DISCRIMINATOR
        # ==================================

        z = torch.randn(
            batch_size,
            LATENT_DIM,
            device=device
        )

        fake_probs = G.sample(z)

        real_logits = D(real_onehot)

        fake_logits = D(
            fake_probs.detach()
        )

        d_real_loss = criterion(
            real_logits,
            real_labels
        )

        d_fake_loss = criterion(
            fake_logits,
            fake_labels
        )

        d_loss = (
            d_real_loss + d_fake_loss
        ) / 2

        # ==================================
        # NAN PROTECTION
        # ==================================

        if torch.isnan(d_loss):
            print("NaN detected in D loss.")
            continue

        d_optimizer.zero_grad()

        d_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            D.parameters(),
            GRAD_CLIP
        )

        d_optimizer.step()

        # ==================================
        # TRAIN GENERATOR
        # ==================================

        z = torch.randn(
            batch_size,
            LATENT_DIM,
            device=device
        )

        fake_probs = G.sample(z)

        fake_logits = D(fake_probs)

        g_loss = criterion(
            fake_logits,
            real_labels
        )

        if torch.isnan(g_loss):
            print("NaN detected in G loss.")
            continue

        g_optimizer.zero_grad()

        g_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            G.parameters(),
            GRAD_CLIP
        )

        g_optimizer.step()

        # ==================================
        # LOSS ACCUMULATION
        # ==================================

        g_running_loss += g_loss.item()

        d_running_loss += d_loss.item()

    # ======================================
    # AVERAGE LOSSES
    # ======================================

    avg_g = g_running_loss / len(loader)

    avg_d = d_running_loss / len(loader)

    print(
        f"\nEpoch [{epoch+1}/{EPOCHS}] "
        f"D Loss: {avg_d:.4f} | "
        f"G Loss: {avg_g:.4f}"
    )

    # ======================================
    # SAVE MODELS
    # ======================================

    torch.save(
        G.state_dict(),
        f"{SAVE_DIR}/generator.pt"
    )

    torch.save(
        D.state_dict(),
        f"{SAVE_DIR}/discriminator.pt"
    )

print("\nTraining completed successfully.") 