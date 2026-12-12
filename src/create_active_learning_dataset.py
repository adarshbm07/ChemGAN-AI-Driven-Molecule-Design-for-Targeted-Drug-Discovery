import pandas as pd
import re
import os

# ==========================================
# FILES
# ==========================================

DOCKING_RESULTS = "docking/docking_results.csv"

SMILES_FILE = (
    "data/processed/valid_generated_smiles.csv"
)

OUTPUT_FILE = (
    "data/processed/active_learning_smiles.txt"
)

TOP_K = 50

# ==========================================
# LOAD DATA
# ==========================================

docking_df = pd.read_csv(
    DOCKING_RESULTS
)

smiles_df = pd.read_csv(
    SMILES_FILE
)

# ==========================================
# TAKE TOP BINDERS
# ==========================================

top_hits = docking_df.head(TOP_K)

selected_smiles = []

for ligand in top_hits["Ligand"]:

    match = re.search(
        r"ligand_(\d+)\.pdb",
        ligand
    )

    if match:

        idx = int(match.group(1))

        if idx < len(smiles_df):

            selected_smiles.append(

                smiles_df.iloc[idx]["SMILES"]

            )

# ==========================================
# DUPLICATE FOR LEARNING SIGNAL
# ==========================================

augmented_smiles = []

for smiles in selected_smiles:

    augmented_smiles.extend(
        [smiles] * 100
    )

# ==========================================
# SAVE
# ==========================================

with open(
    OUTPUT_FILE,
    "w"
) as f:

    for smiles in augmented_smiles:

        f.write(
            smiles + "\n"
        )

print("\n===================================")
print("ACTIVE LEARNING DATASET CREATED")
print("===================================\n")

print(
    f"Top molecules used : "
    f"{len(selected_smiles)}"
)

print(
    f"Training samples : "
    f"{len(augmented_smiles)}"
)

print(
    f"\nSaved to:\n"
    f"{OUTPUT_FILE}"
)