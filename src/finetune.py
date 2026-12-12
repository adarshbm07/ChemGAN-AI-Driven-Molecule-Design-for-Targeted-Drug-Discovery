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

FINETUNE_EPOCHS = 10

LEARNING_RATE = 1e-5

GRAD_CLIP = 1.0

SEED = 42

DATA_DIR = "data/processed"

SAVE_DIR = "saved_models"

ACTIVE_FILE = (
    "data/processed/active_learning_smiles.txt"
)

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)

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
# SEEDS
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ==========================================
# LOAD VOCAB
# ==========================================

with open(
    f"{DATA_DIR}/vocab.json"
) as f:

    vocab = json.load(f)

VOCAB_SIZE = len(vocab)

char_to_idx = vocab

pad_idx = vocab["<PAD>"]

start_idx = vocab["<START>"]

end_idx = vocab["<END>"]

print(
    f"Vocabulary Size: {VOCAB_SIZE}"
)

# ==========================================
# LOAD ACTIVE LEARNING SMILES
# ==========================================

with open(
    ACTIVE_FILE
) as f:

    smiles_list = [
        line.strip()
        for line in f
        if line.strip()
    ]

print(
    f"\nActive Learning Samples: "
    f"{len(smiles_list)}"
)

# ==========================================
# ENCODE SMILES
# ==========================================

encoded = []

for smiles in smiles_list:

    seq = [

        start_idx

    ]

    for ch in smiles:

        if ch in char_to_idx:

            seq.append(

                char_to_idx[ch]

            )

    seq.append(

        end_idx

    )

    seq = seq[:SEQ_LEN]

    seq += [

        pad_idx

    ] * (

        SEQ_LEN - len(seq)

    )

    encoded.append(seq)

train_tensor = torch.tensor(
    encoded,
    dtype=torch.long
)

dataset = TensorDataset(
    train_tensor
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

# ==========================================
# LOAD MODELS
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

G.load_state_dict(

    torch.load(
        f"{SAVE_DIR}/generator.pt",
        map_location=device
    )

)

D.load_state_dict(

    torch.load(
        f"{SAVE_DIR}/discriminator.pt",
        map_location=device
    )

)

print(
    "\nPretrained models loaded."
)

# ==========================================
# LOSS
# ==========================================

criterion = nn.BCEWithLogitsLoss()

# ==========================================
# LOW LR FOR FINETUNING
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
# FINETUNE
# ==========================================

print(
    "\nStarting Active Learning Finetuning...\n"
)

for epoch in range(
    FINETUNE_EPOCHS
):

    g_running = 0.0
    d_running = 0.0

    for batch in tqdm(loader):

        real = batch[0].to(device)

        batch_size = real.size(0)

        real_onehot = F.one_hot(
            real,
            num_classes=VOCAB_SIZE
        ).float()

        real_labels = torch.full(
            (batch_size,1),
            0.9,
            device=device
        )

        fake_labels = torch.full(
            (batch_size,1),
            0.1,
            device=device
        )

        # ======================
        # D
        # ======================

        z = torch.randn(
            batch_size,
            LATENT_DIM,
            device=device
        )

        fake = G.sample(z)

        d_real = D(real_onehot)

        d_fake = D(
            fake.detach()
        )

        d_loss = (

            criterion(
                d_real,
                real_labels
            )

            +

            criterion(
                d_fake,
                fake_labels
            )

        ) / 2

        d_optimizer.zero_grad()

        d_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            D.parameters(),
            GRAD_CLIP
        )

        d_optimizer.step()

        # ======================
        # G
        # ======================

        z = torch.randn(
            batch_size,
            LATENT_DIM,
            device=device
        )

        fake = G.sample(z)

        d_fake = D(fake)

        g_loss = criterion(
            d_fake,
            real_labels
        )

        g_optimizer.zero_grad()

        g_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            G.parameters(),
            GRAD_CLIP
        )

        g_optimizer.step()

        g_running += g_loss.item()
        d_running += d_loss.item()

    print(

        f"\nEpoch "
        f"{epoch+1}/"
        f"{FINETUNE_EPOCHS}"

        f" | D: "
        f"{d_running/len(loader):.4f}"

        f" | G: "
        f"{g_running/len(loader):.4f}"

    )

# ==========================================
# SAVE
# ==========================================

torch.save(

    G.state_dict(),

    f"{SAVE_DIR}/generator_finetuned.pt"

)

torch.save(

    D.state_dict(),

    f"{SAVE_DIR}/discriminator_finetuned.pt"

)

print(
    "\nFinetuning completed."
)

print(
    "\nSaved:"
)

print(
    "generator_finetuned.pt"
)