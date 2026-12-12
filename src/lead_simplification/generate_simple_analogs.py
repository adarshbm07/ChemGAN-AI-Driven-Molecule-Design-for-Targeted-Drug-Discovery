import pandas as pd
from rdkit import Chem

# =====================================================
# INPUT / OUTPUT
# =====================================================

INPUT_FILE = "data/processed/scaffold_simplified_hits.csv"

OUTPUT_FILE = (
    "data/processed/simple_analogs.csv"
)

# =====================================================
# LOAD
# =====================================================

df = pd.read_csv(INPUT_FILE)

records = []

# =====================================================
# ANALOG GENERATION RULES
# =====================================================

def create_analogs(smiles):

    analogs = set()

    # -------------------------------------
    # Rule 1
    # Remove fluorines one at a time
    # -------------------------------------

    if "F" in smiles:

        analogs.add(
            smiles.replace("F", "", 1)
        )

    # -------------------------------------
    # Rule 2
    # Remove methoxy -> hydroxy
    # -------------------------------------

    if "COc" in smiles:

        analogs.add(
            smiles.replace(
                "COc",
                "Oc"
            )
        )

    # -------------------------------------
    # Rule 3
    # Hydrazide simplification
    # -------------------------------------

    if "NNC" in smiles:

        analogs.add(
            smiles.replace(
                "NNC",
                "NC"
            )
        )

    # -------------------------------------
    # Rule 4
    # Remove one methyl group
    # -------------------------------------

    if smiles.startswith("CC"):

        analogs.add(
            smiles[1:]
        )

    # -------------------------------------
    # Rule 5
    # Keep original scaffold
    # -------------------------------------

    analogs.add(smiles)

    valid = []

    for smi in analogs:

        mol = Chem.MolFromSmiles(smi)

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

    analogs = create_analogs(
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
                f"{ligand}_A{i+1}",

            "SMILES":
                smi

        })

# =====================================================
# SAVE
# =====================================================

result = pd.DataFrame(records)

result.to_csv(
    OUTPUT_FILE,
    index=False
)

# =====================================================
# REPORT
# =====================================================

print("\n=================================")
print("SIMPLE ANALOG GENERATION COMPLETE")
print("=================================\n")

print(
    f"Parent Molecules : {len(df)}"
)

print(
    f"Generated Analogs : {len(result)}"
)

print(
    f"\nSaved to:\n{OUTPUT_FILE}"
)

print("\nPreview:\n")

print(
    result.head(20)
)