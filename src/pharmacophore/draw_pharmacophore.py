import os
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Draw

INPUT_FILE = (
    "data/processed/top_hits_smiles.csv"
)

OUTPUT_DIR = (
    "data/processed/pharmacophore_images"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

df = pd.read_csv(INPUT_FILE)

for _, row in df.iterrows():

    ligand = row["Ligand"]

    smiles = row["SMILES"]

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        continue

    img = Draw.MolToImage(
        mol,
        size=(600,600)
    )

    img.save(

        os.path.join(

            OUTPUT_DIR,

            ligand.replace(
                ".pdb",
                ".png"
            )

        )

    )

print("\n2D structures generated.\n")

print(
    f"Saved:\n{OUTPUT_DIR}"
)