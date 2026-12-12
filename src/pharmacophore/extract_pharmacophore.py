import pandas as pd

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import Lipinski

# =====================================================
# INPUT
# =====================================================

INPUT_FILE = (
    "data/processed/top_hits_smiles.csv"
)

OUTPUT_FILE = (
    "data/processed/pharmacophore_summary.csv"
)

# =====================================================
# LOAD
# =====================================================

df = pd.read_csv(INPUT_FILE)

records = []

print("\nExtracting pharmacophore features...\n")

# =====================================================
# PROCESS
# =====================================================

for _, row in df.iterrows():

    ligand = row["Ligand"]

    smiles = row["SMILES"]

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        continue

    aromatic_rings = Lipinski.RingCount(
        mol
    )

    hbd = Lipinski.NumHDonors(
        mol
    )

    hba = Lipinski.NumHAcceptors(
        mol
    )

    rot_bonds = Lipinski.NumRotatableBonds(
        mol
    )

    mw = Descriptors.MolWt(
        mol
    )

    logp = Descriptors.MolLogP(
        mol
    )

    records.append({

        "Ligand":
            ligand,

        "MW":
            round(mw,2),

        "LogP":
            round(logp,2),

        "Aromatic_Rings":
            aromatic_rings,

        "HBD":
            hbd,

        "HBA":
            hba,

        "Rotatable_Bonds":
            rot_bonds

    })

# =====================================================
# SAVE
# =====================================================

result = pd.DataFrame(records)

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n=================================")
print("PHARMACOPHORE EXTRACTION COMPLETE")
print("=================================\n")

print(result)

print(
    f"\nSaved:\n{OUTPUT_FILE}"
)