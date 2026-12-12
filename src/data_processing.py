import os
import json
import random
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from rdkit import Chem
from sklearn.model_selection import train_test_split

# ==========================================
# CONFIG
# ==========================================

DATA_PATH = "data/raw/dataset_v1.csv"

OUTPUT_DIR = "data/processed"

MAX_LEN = 120
TEST_SIZE = 0.1
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# DETERMINISTIC SEEDS
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ==========================================
# LOAD DATA
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

smiles_column = df.columns[0]

raw_smiles = df[smiles_column].dropna().astype(str)

print(f"Raw molecules: {len(raw_smiles)}")

# ==========================================
# SANITIZE + CANONICALIZE
# ==========================================

valid_smiles = []

print("\nSanitizing molecules...")

for smi in tqdm(raw_smiles):

    try:

        mol = Chem.MolFromSmiles(smi)

        if mol is None:
            continue

        canonical = Chem.MolToSmiles(
            mol,
            canonical=True
        )

        if len(canonical) <= MAX_LEN - 2:
            valid_smiles.append(canonical)

    except:
        continue

# ==========================================
# REMOVE DUPLICATES
# ==========================================

valid_smiles = sorted(list(set(valid_smiles)))

print(f"\nValid unique molecules: {len(valid_smiles)}")

# ==========================================
# BUILD VOCAB
# ==========================================

special_tokens = [
    "<PAD>",
    "<START>",
    "<END>"
]

charset = set()

for smi in valid_smiles:
    charset.update(list(smi))

charset = sorted(list(charset))

vocab = special_tokens + charset

char2idx = {
    token: idx
    for idx, token in enumerate(vocab)
}

idx2char = {
    idx: token
    for token, idx in char2idx.items()
}

# ==========================================
# SAVE VOCAB
# ==========================================

with open(
    f"{OUTPUT_DIR}/vocab.json",
    "w"
) as f:

    json.dump(char2idx, f, indent=4)

print(f"Vocabulary size: {len(vocab)}")

# ==========================================
# ENCODER
# ==========================================

def encode_smiles(smi):

    tokens = (
        ["<START>"]
        + list(smi)
        + ["<END>"]
    )

    encoded = [
        char2idx[t]
        for t in tokens
    ]

    if len(encoded) < MAX_LEN:

        encoded.extend(
            [char2idx["<PAD>"]]
            * (MAX_LEN - len(encoded))
        )

    return encoded[:MAX_LEN]

# ==========================================
# ENCODE DATA
# ==========================================

print("\nEncoding molecules...")

encoded = []

for smi in tqdm(valid_smiles):

    encoded.append(
        encode_smiles(smi)
    )

encoded = np.array(
    encoded,
    dtype=np.int16
)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

train_data, test_data = train_test_split(
    encoded,
    test_size=TEST_SIZE,
    random_state=SEED,
    shuffle=True
)

# ==========================================
# SAVE TENSORS
# ==========================================

torch.save(
    torch.tensor(train_data),
    f"{OUTPUT_DIR}/train_data.pt"
)

torch.save(
    torch.tensor(test_data),
    f"{OUTPUT_DIR}/test_data.pt"
)

# ==========================================
# SAVE TRAIN SMILES
# ==========================================

with open(
    f"{OUTPUT_DIR}/train_smiles.txt",
    "w"
) as f:

    for smi in valid_smiles:
        f.write(smi + "\n")

print("\nData preprocessing completed successfully.")