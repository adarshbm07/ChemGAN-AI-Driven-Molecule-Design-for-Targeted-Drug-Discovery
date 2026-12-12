import pandas as pd

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import Lipinski
from rdkit.Chem import Crippen
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.QED import qed

# ==========================================
# INPUTS
# ==========================================

SMILES_FILE = (
    "data/processed/generated_smiles_finetuned.csv"
)

DOCKING_FILE = (
    "docking/docking_results.csv"
)

OUTPUT_FILE = (
    "data/processed/molecule_properties.csv"
)

# ==========================================
# LOAD DATA
# ==========================================

smiles_df = pd.read_csv(
    SMILES_FILE
)

docking_df = pd.read_csv(
    DOCKING_FILE
)

records = []

# ==========================================
# PROCESS
# ==========================================

for _, row in docking_df.iterrows():

    ligand = row["Ligand"]

    affinity = row["Binding_Affinity"]

    idx = int(

        ligand.split("_")[1]
        .replace(".pdb", "")

    )

    smiles = smiles_df.iloc[idx]["SMILES"]

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        continue

    records.append({

        "Ligand": ligand,

        "Binding_Affinity": affinity,

        "SMILES": smiles,

        "MW":
            Descriptors.MolWt(mol),

        "LogP":
            Crippen.MolLogP(mol),

        "TPSA":
            rdMolDescriptors.CalcTPSA(mol),

        "HBA":
            Lipinski.NumHAcceptors(mol),

        "HBD":
            Lipinski.NumHDonors(mol),

        "RotBonds":
            Lipinski.NumRotatableBonds(mol),

        "QED":
            qed(mol)

    })

# ==========================================
# SAVE
# ==========================================

result = pd.DataFrame(records)

result.sort_values(
    "Binding_Affinity",
    inplace=True
)

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nTop 10:\n")

print(result.head(10))