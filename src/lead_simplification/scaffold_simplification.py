import pandas as pd

from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Scaffolds import MurckoScaffold

# =====================================================
# INPUTS
# =====================================================

INPUT_FILE = "data/processed/top_hits_smiles.csv"

OUTPUT_CSV = (
    "data/processed/scaffold_simplified_hits.csv"
)

IMAGE_DIR = (
    "data/processed/scaffold_images"
)

# =====================================================
# SETUP
# =====================================================

import os

os.makedirs(
    IMAGE_DIR,
    exist_ok=True
)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(INPUT_FILE)

records = []

print("\nExtracting Murcko Scaffolds...\n")

# =====================================================
# PROCESS
# =====================================================

for _, row in df.iterrows():

    ligand = row["Ligand"]

    affinity = row["Binding_Affinity"]

    smiles = row["SMILES"]

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:

        print(
            f"Failed: {ligand}"
        )

        continue

    try:

        scaffold = (
            MurckoScaffold
            .GetScaffoldForMol(mol)
        )

        scaffold_smiles = (
            Chem.MolToSmiles(
                scaffold
            )
        )

        records.append({

            "Ligand":
                ligand,

            "Binding_Affinity":
                affinity,

            "Original_SMILES":
                smiles,

            "Scaffold_SMILES":
                scaffold_smiles

        })

        # =====================================
        # SAVE IMAGE
        # =====================================

        img = Draw.MolToImage(
            scaffold,
            size=(500, 500)
        )

        img.save(

            os.path.join(

                IMAGE_DIR,

                ligand.replace(
                    ".pdb",
                    "_scaffold.png"
                )

            )

        )

    except Exception as e:

        print(
            f"Scaffold error: "
            f"{ligand}"
        )

        print(e)

# =====================================================
# SAVE RESULTS
# =====================================================

result = pd.DataFrame(records)

result.to_csv(
    OUTPUT_CSV,
    index=False
)

# =====================================================
# REPORT
# =====================================================

print("\n=================================")
print("SCAFFOLD EXTRACTION COMPLETED")
print("=================================\n")

print(
    f"Input Molecules : "
    f"{len(df)}"
)

print(
    f"Scaffolds Saved : "
    f"{len(result)}"
)

print(
    f"\nCSV:\n"
    f"{OUTPUT_CSV}"
)

print(
    f"\nImages:\n"
    f"{IMAGE_DIR}"
)

print("\nPreview:\n")

print(
    result[
        [
            "Ligand",
            "Scaffold_SMILES"
        ]
    ]
)