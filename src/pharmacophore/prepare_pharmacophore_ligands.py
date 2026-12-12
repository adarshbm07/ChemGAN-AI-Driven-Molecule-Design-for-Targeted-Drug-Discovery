import os
import pandas as pd

from tqdm import tqdm

from rdkit import Chem
from rdkit import RDLogger

from rdkit.Chem import AllChem

# ==========================================
# SUPPRESS WARNINGS
# ==========================================

RDLogger.DisableLog("rdApp.*")

# ==========================================
# PATHS
# ==========================================

INPUT_CSV = (
    "data/processed/pharmacophore_library.csv"
)

LIGAND_DIR = (
    "docking/pharmacophore_ligands"
)

os.makedirs(
    LIGAND_DIR,
    exist_ok=True
)

# ==========================================
# LOAD
# ==========================================

df = pd.read_csv(INPUT_CSV)

smiles_list = df["SMILES"].tolist()

print(
    f"\nLoaded {len(smiles_list)} pharmacophore molecules."
)

# ==========================================
# PREPARATION
# ==========================================

successful = 0
failed = 0

print("\nPreparing pharmacophore ligands...\n")

for idx, smiles in enumerate(
    tqdm(smiles_list)
):

    try:

        mol = Chem.MolFromSmiles(
            smiles
        )

        if mol is None:

            failed += 1

            continue

        # ----------------------------------

        mol = Chem.AddHs(
            mol
        )

        # ----------------------------------

        result = AllChem.EmbedMolecule(

            mol,

            randomSeed=42

        )

        if result != 0:

            failed += 1

            continue

        # ----------------------------------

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

        # ----------------------------------

        ligand_name = (
            f"pharma_{idx}"
        )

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

# ==========================================
# REPORT
# ==========================================

print("\n=================================")
print("PHARMACOPHORE LIGANDS PREPARED")
print("=================================\n")

print(
    f"Successful : {successful}"
)

print(
    f"Failed     : {failed}"
)

print(
    f"\nSaved to:\n{LIGAND_DIR}"
)