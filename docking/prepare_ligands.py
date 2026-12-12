import os
import subprocess
import pandas as pd

from tqdm import tqdm

from rdkit import Chem
from rdkit import RDLogger

from rdkit.Chem import AllChem

# ==========================================
# SUPPRESS RDKIT WARNINGS
# ==========================================

RDLogger.DisableLog("rdApp.*")

# ==========================================
# PATHS
# ==========================================

INPUT_CSV = (
    "data/processed/valid_generated_smiles_finetuned.csv"
)

LIGAND_DIR = "docking/ligands"

os.makedirs(
    LIGAND_DIR,
    exist_ok=True
)

# ==========================================
# LOAD MOLECULES
# ==========================================

df = pd.read_csv(INPUT_CSV)

smiles_list = df["SMILES"].tolist()

print(
    f"\nLoaded {len(smiles_list)} molecules."
)

# ==========================================
# LIGAND PREPARATION
# ==========================================

successful = 0

failed = 0

print("\nPreparing ligands...\n")

for idx, smiles in enumerate(
    tqdm(smiles_list)
):

    try:

        # ==============================
        # SMILES TO MOLECULE
        # ==============================

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:

            failed += 1

            continue

        # ==============================
        # ADD HYDROGENS
        # ==============================

        mol = Chem.AddHs(mol)

        # ==============================
        # 3D CONFORMER
        # ==============================

        result = AllChem.EmbedMolecule(
            mol,
            randomSeed=42
        )

        if result != 0:

            failed += 1

            continue

        # ==============================
        # GEOMETRY OPTIMIZATION
        # ==============================

        try:

            AllChem.MMFFOptimizeMolecule(
                mol
            )

        except:

            try:

                AllChem.UFFOptimizeMolecule(
                    mol
                )

            except:

                failed += 1

                continue

        # ==============================
        # SAVE PDB
        # ==============================

        ligand_name = f"ligand_{idx}"

        pdb_path = os.path.join(
            LIGAND_DIR,
            f"{ligand_name}.pdb"
        )

        Chem.MolToPDBFile(
            mol,
            pdb_path
        )

        successful += 1

    except:

        failed += 1

        continue

# ==========================================
# FINAL REPORT
# ==========================================

print("\n===================================")
print("LIGAND PREPARATION COMPLETED")
print("===================================\n")

print(f"Successful Ligands : {successful}")

print(f"Failed Ligands     : {failed}")

print(
    f"\nLigands saved to:\n"
    f"{LIGAND_DIR}"
)