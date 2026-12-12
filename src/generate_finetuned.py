import os
import json
import torch
import pandas as pd
import torch.nn.functional as F

from tqdm import tqdm
from rdkit import Chem
from rdkit import RDLogger

from models.generator import Generator
from rdkit.Chem import QED
from rdkit.Chem import Descriptors

# ==========================================
# SUPPRESS RDKIT WARNINGS
# ==========================================

RDLogger.DisableLog('rdApp.*')

# ==========================================
# CONFIG
# ==========================================

LATENT_DIM = 128

SEQ_LEN = 120

# Generate a larger molecular library
NUM_SAMPLES = 50000

# RTX 3050 safe
BATCH_SIZE = 128

# More exploration
TEMPERATURE = 1.0

# Increase diversity
TOP_K = 20

MODEL_PATH = "saved_models/generator_finetuned.pt"

VOCAB_PATH = "data/processed/vocab.json"

OUTPUT_PATH = (
    "data/processed/generated_smiles_finetuned.csv"
)
# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nUsing device: {device}")

# ==========================================
# LOAD VOCAB
# ==========================================

with open(VOCAB_PATH, "r") as f:
    vocab = json.load(f)

char2idx = vocab

idx2char = {
    int(v): k
    for k, v in vocab.items()
}

VOCAB_SIZE = len(vocab)

PAD_TOKEN = char2idx.get("<PAD>", 0)

START_TOKEN = char2idx.get("<START>", 1)

END_TOKEN = char2idx.get("<END>", 2)

print(f"Vocabulary Size: {VOCAB_SIZE}")

# ==========================================
# LOAD MODEL
# ==========================================

G = Generator(
    latent_dim=LATENT_DIM,
    seq_len=SEQ_LEN,
    vocab_size=VOCAB_SIZE,
    temperature=TEMPERATURE
).to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

G.load_state_dict(checkpoint)

G.eval()

print("Generator loaded successfully.")

# ==========================================
# TOKEN DECODER
# ==========================================

def decode_tokens(token_ids):

    chars = []

    for idx in token_ids:

        idx = int(idx)

        if idx == PAD_TOKEN:
            continue

        if idx == START_TOKEN:
            continue

        if idx == END_TOKEN:
            break

        token = idx2char.get(idx, "")

        chars.append(token)

    smiles = "".join(chars)

    return smiles.strip()

# ==========================================
# TOP-K SAMPLING
# ==========================================

def sample_from_logits(logits):

    logits = logits / TEMPERATURE

    probs = F.softmax(logits, dim=-1)

    top_probs, top_indices = torch.topk(
        probs,
        k=TOP_K,
        dim=-1
    )

    sampled = torch.multinomial(
        top_probs,
        num_samples=1
    ).squeeze(-1)

    final_tokens = top_indices.gather(
        -1,
        sampled.unsqueeze(-1)
    ).squeeze(-1)

    return final_tokens

# ==========================================
# GENERATION LOOP
# ==========================================

generated_smiles = []

valid_count = 0

invalid_count = 0

print("\nGenerating molecules...\n")

import math

num_batches = math.ceil(
    NUM_SAMPLES / BATCH_SIZE
)

with torch.no_grad():

    for _ in tqdm(range(num_batches)):

        # ==================================
        # LATENT VECTOR
        # ==================================

        z = torch.randn(
            BATCH_SIZE,
            LATENT_DIM,
            device=device
        )

        # ==================================
        # GENERATOR OUTPUT
        # shape:
        # [batch, seq_len, vocab]
        # ==================================

        logits = G(z)

        # ==================================
        # TOKEN SAMPLING
        # ==================================

        sampled_tokens = []

        for t in range(SEQ_LEN):

            token_t = sample_from_logits(
                logits[:, t, :]
            )

            sampled_tokens.append(token_t)

        sampled_tokens = torch.stack(
            sampled_tokens,
            dim=1
        )

        # ==================================
        # DECODE
        # ==================================

        for seq in sampled_tokens:

            smiles = decode_tokens(seq)

            # ==============================
            # BASIC FILTERS
            # ==============================

            if len(smiles) < 5:
                invalid_count += 1
                continue

            if " " in smiles:
                invalid_count += 1
                continue

            # ==============================
            # RDKIT VALIDATION
            # ==============================

            try:

                mol = Chem.MolFromSmiles(smiles)

                if mol is None:
                    invalid_count += 1
                    continue

                Chem.SanitizeMol(mol)

                mw = Descriptors.MolWt(mol)

                qed_score = QED.qed(mol)

                # Agrochemical-like filtering

                if mw < 150:
                    invalid_count += 1
                    continue

                if mw > 600:
                    invalid_count += 1
                    continue

                if qed_score < 0.40:
                    invalid_count += 1
                    continue

                canonical = Chem.MolToSmiles(
                    mol,
                    canonical=True
                )

                generated_smiles.append(
                    canonical
                )

                valid_count += 1

            except:
                invalid_count += 1
                continue

# ==========================================
# REMOVE DUPLICATES
# ==========================================

unique_smiles = sorted(
    list(set(generated_smiles))
)

# ==========================================
# SAVE RESULTS
# ==========================================

os.makedirs(
    "data/processed",
    exist_ok=True
)

df = pd.DataFrame({
    "SMILES": unique_smiles
})

df.to_csv(
    OUTPUT_PATH,
    index=False
)

# ==========================================
# METRICS
# ==========================================

validity = (
    valid_count / max(NUM_SAMPLES, 1)
) * 100

uniqueness = (
    len(unique_smiles) / max(valid_count, 1)
) * 100

print("\n===================================")
print("GENERATION FINISHED")
print("===================================")

print(f"Requested Molecules : {NUM_SAMPLES}")

print(f"Valid Molecules     : {valid_count}")

print(f"Invalid Molecules   : {invalid_count}")

print(f"Unique Molecules    : {len(unique_smiles)}")

print(f"Validity Rate       : {validity:.2f}%")

print(f"Uniqueness Rate     : {uniqueness:.2f}%")

print(f"\nSaved to:")
print(OUTPUT_PATH)