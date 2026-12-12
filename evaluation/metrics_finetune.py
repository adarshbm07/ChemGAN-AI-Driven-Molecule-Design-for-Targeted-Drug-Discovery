import os
import random
import numpy as np
import pandas as pd

from tqdm import tqdm

from rdkit import Chem
from rdkit import RDLogger

from rdkit.Chem import QED
from rdkit.Chem import AllChem

from rdkit.DataStructs import (
    TanimotoSimilarity
)

# ==========================================
# SUPPRESS RDKIT WARNINGS
# ==========================================

RDLogger.DisableLog("rdApp.*")

# ==========================================
# CONFIG
# ==========================================

# ==========================================
# CONFIG
# ==========================================

GENERATED_PATH = (
    "data/processed/generated_smiles_finetuned.csv"
)

TRAIN_PATH = (
    "data/processed/train_smiles.txt"
)

OUTPUT_VALID_PATH = (
    "data/processed/valid_generated_smiles_finetuned.csv"
)

MAX_DIVERSITY_SAMPLES = 1000

SEED = 42

# ==========================================
# LOAD GENERATED MOLECULES
# ==========================================

print("\nLoading generated molecules...")

generated_df = pd.read_csv(
    GENERATED_PATH
)

generated_smiles = generated_df[
    "SMILES"
].dropna().tolist()

print(
    f"Generated molecules: "
    f"{len(generated_smiles)}"
)

# ==========================================
# LOAD TRAINING SET
# ==========================================

print("\nLoading training molecules...")

with open(TRAIN_PATH, "r") as f:

    training_smiles = set(
        line.strip()
        for line in f
    )

print(
    f"Training molecules: "
    f"{len(training_smiles)}"
)

# ==========================================
# VALIDATION
# ==========================================

valid_smiles = []

invalid_smiles = []

fingerprints = []

qed_scores = []

novel_count = 0

print("\nValidating molecules...\n")

for smi in tqdm(generated_smiles):

    try:

        mol = Chem.MolFromSmiles(smi)

        if mol is None:

            invalid_smiles.append(smi)

            continue

        Chem.SanitizeMol(mol)

        canonical = Chem.MolToSmiles(
            mol,
            canonical=True
        )

        valid_smiles.append(canonical)

        # ==================================
        # NOVELTY
        # ==================================

        if canonical not in training_smiles:

            novel_count += 1

        # ==================================
        # QED
        # ==================================

        qed_value = QED.qed(mol)

        qed_scores.append(qed_value)

        # ==================================
        # FINGERPRINT
        # ==================================

        fp = AllChem.GetMorganFingerprintAsBitVect(
            mol,
            radius=2,
            nBits=2048
        )

        fingerprints.append(fp)

    except:

        invalid_smiles.append(smi)

# ==========================================
# UNIQUE VALID MOLECULES
# ==========================================

unique_valid = sorted(
    list(set(valid_smiles))
)

# ==========================================
# VALIDITY
# ==========================================

validity = (
    len(valid_smiles)
    / max(len(generated_smiles), 1)
) * 100

# ==========================================
# UNIQUENESS
# ==========================================

uniqueness = (
    len(unique_valid)
    / max(len(valid_smiles), 1)
) * 100

# ==========================================
# NOVELTY
# ==========================================

novelty = (
    novel_count
    / max(len(valid_smiles), 1)
) * 100

# ==========================================
# DIVERSITY
# ==========================================

print("\nComputing diversity...")

# Reduce computational load
sampled_fps = random.sample(
    fingerprints,
    min(
        len(fingerprints),
        MAX_DIVERSITY_SAMPLES
    )
)

similarities = []

for i in tqdm(range(len(sampled_fps))):

    for j in range(i + 1, len(sampled_fps)):

        sim = TanimotoSimilarity(
            sampled_fps[i],
            sampled_fps[j]
        )

        similarities.append(sim)

if len(similarities) > 0:

    diversity = 1 - np.mean(similarities)

else:

    diversity = 0.0

# ==========================================
# AVERAGE QED
# ==========================================

if len(qed_scores) > 0:

    avg_qed = np.mean(qed_scores)

else:

    avg_qed = 0.0

# ==========================================
# SAVE VALID MOLECULES
# ==========================================

valid_df = pd.DataFrame({
    "SMILES": unique_valid
})

valid_df.to_csv(
    OUTPUT_VALID_PATH,
    index=False
)

# ==========================================
# FINAL REPORT
# ==========================================

print("\n===================================")
print("CHEMGAN V2 FINETUNED EVALUATION")
print("===================================\n")

print(
    f"Generated Molecules : "
    f"{len(generated_smiles)}"
)

print(
    f"Valid Molecules     : "
    f"{len(valid_smiles)}"
)

print(
    f"Invalid Molecules   : "
    f"{len(invalid_smiles)}"
)

print(
    f"Unique Valid        : "
    f"{len(unique_valid)}"
)

print(
    f"\nValidity            : "
    f"{validity:.2f}%"
)

print(
    f"Uniqueness          : "
    f"{uniqueness:.2f}%"
)

print(
    f"Novelty             : "
    f"{novelty:.2f}%"
)

print(
    f"Diversity           : "
    f"{diversity:.4f}"
)

print(
    f"Average QED         : "
    f"{avg_qed:.4f}"
)

print(
    "\nValid molecules saved to:"
)

print(
    OUTPUT_VALID_PATH
)