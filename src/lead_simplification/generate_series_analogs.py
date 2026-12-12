import pandas as pd
from rdkit import Chem

# =====================================================
# INPUT / OUTPUT
# =====================================================

INPUT_FILE = (
    "data/processed/scaffold_simplified_hits.csv"
)

OUTPUT_FILE = (
    "data/processed/series_analogs.csv"
)

# =====================================================
# LOAD
# =====================================================

df = pd.read_csv(INPUT_FILE)

records = []

# =====================================================
# SAFE ANALOG GENERATION
# =====================================================

def generate_series(smiles):

    analogs = set()

    # Keep parent scaffold
    analogs.add(smiles)

    # -----------------------------------------
    # Azo modifications
    # -----------------------------------------

    if "N=N" in smiles:

        analogs.add(
            smiles.replace(
                "N=N",
                "NC(=O)"
            )
        )

        analogs.add(
            smiles.replace(
                "N=N",
                "NH"
            )
        )

    # -----------------------------------------
    # Hydrazide modifications
    # -----------------------------------------

    if "NNC" in smiles:

        analogs.add(
            smiles.replace(
                "NNC",
                "NC"
            )
        )

        analogs.add(
            smiles.replace(
                "NNC",
                "OC"
            )
        )

    # -----------------------------------------
    # Fluorine reduction
    # -----------------------------------------

    if "F" in smiles:

        analogs.add(
            smiles.replace(
                "F",
                "",
                1
            )
        )

    # -----------------------------------------
    # Methoxy → Hydroxy
    # -----------------------------------------

    if "COc" in smiles:

        analogs.add(
            smiles.replace(
                "COc",
                "Oc"
            )
        )

    # -----------------------------------------
    # Remove one methyl
    # -----------------------------------------

    if smiles.startswith("CC"):

        analogs.add(
            smiles[1:]
        )

    # -----------------------------------------
    # RDKit validation
    # -----------------------------------------

    valid = []

    for smi in analogs:

        mol = Chem.MolFromSmiles(
            smi
        )

        if mol is not None:

            valid.append(

                Chem.MolToSmiles(
                    mol
                )

            )

    return list(set(valid))

# =====================================================
# PROCESS
# =====================================================

for _, row in df.iterrows():

    ligand = row["Ligand"]

    affinity = row["Binding_Affinity"]

    scaffold = row["Scaffold_SMILES"]

    analogs = generate_series(
        scaffold
    )

    for i, smi in enumerate(
        analogs
    ):

        records.append({

            "Parent":
                ligand,

            "Binding_Affinity":
                affinity,

            "Analog_ID":
                f"{ligand}_S{i+1}",

            "SMILES":
                smi

        })

# =====================================================
# SAVE
# =====================================================

result = pd.DataFrame(
    records
)

result.to_csv(
    OUTPUT_FILE,
    index=False
)

# =====================================================
# REPORT
# =====================================================

print("\n=================================")
print("SERIES ANALOG GENERATION COMPLETE")
print("=================================\n")

print(
    f"Parent Molecules : {len(df)}"
)

print(
    f"Generated Molecules : {len(result)}"
)

print(
    f"\nSaved:\n{OUTPUT_FILE}"
)

print("\nPreview:\n")

print(
    result.head(20)
)