import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

CSV_FILE = "data/processed/guided_pharmacophore_library.csv"
OUTPUT_DIR = "pharma_sdf_library"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_FILE)

successful = []
failed = []

for idx, row in df.iterrows():

    smiles = row["SMILES"].strip()
    ligand_name = f"pharma_{idx}"

    try:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError("Invalid SMILES")

        # Add hydrogens
        mol = Chem.AddHs(mol)

        # Generate 3D coordinates
        status = AllChem.EmbedMolecule(
            mol,
            AllChem.ETKDGv3()
        )

        if status != 0:
            raise ValueError("3D embedding failed")

        # Optimize geometry
        AllChem.MMFFOptimizeMolecule(mol)

        writer = Chem.SDWriter(
            os.path.join(OUTPUT_DIR, ligand_name + ".sdf")
        )

        writer.write(mol)
        writer.close()

        successful.append(ligand_name)
        print(f"✓ {ligand_name}")

    except Exception as e:

        failed.append((ligand_name, smiles))

        print(f"✗ {ligand_name}")
        print(e)

print("\n===================================")
print(f"Successful : {len(successful)}")
print(f"Failed     : {len(failed)}")
print("===================================")

if failed:

    failed_df = pd.DataFrame(
        failed,
        columns=["Ligand", "SMILES"]
    )

    failed_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "failed_rdkit.csv"
        ),
        index=False
    )