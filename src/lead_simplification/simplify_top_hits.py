import pandas as pd
from rdkit import Chem

# =====================================================
# INPUTS
# =====================================================

INPUT_FILE = "data/processed/top_hits_smiles.csv"

OUTPUT_FILE = (
    "data/processed/simplified_top_hits.csv"
)

# =====================================================
# LOAD
# =====================================================

df = pd.read_csv(INPUT_FILE)

simplified_records = []

# =====================================================
# SIMPLIFICATION RULES
# =====================================================

def generate_variants(smiles):

    variants = []

    # -------------------------------------
    # Rule 1
    # Remove azo groups
    # -------------------------------------

    if "N=N" in smiles:

        variants.append(
            smiles.replace("N=N", "NH")
        )

        variants.append(
            smiles.replace("N=N", "CH2")
        )

        variants.append(
            smiles.replace("N=N", "O")
        )

    # -------------------------------------
    # Rule 2
    # Remove hydrazine motif
    # -------------------------------------

    if "NN" in smiles:

        variants.append(
            smiles.replace("NN", "N")
        )

    # -------------------------------------
    # Rule 3
    # Reduce fluorination
    # -------------------------------------

    if "F" in smiles:

        variants.append(
            smiles.replace("F", "")
        )

    # -------------------------------------
    # Rule 4
    # Remove methoxy
    # -------------------------------------

    if "COc" in smiles:

        variants.append(
            smiles.replace("COc", "Oc")
        )

    return list(set(variants))

# =====================================================
# PROCESS
# =====================================================

for _, row in df.iterrows():

    ligand = row["Ligand"]

    affinity = row["Binding_Affinity"]

    parent_smiles = row["SMILES"]

    # Save parent

    simplified_records.append({

        "Parent": ligand,

        "Type": "Original",

        "Binding_Affinity":
            affinity,

        "SMILES":
            parent_smiles

    })

    # Generate variants

    variants = generate_variants(
        parent_smiles
    )

    for idx, smi in enumerate(
        variants
    ):

        mol = Chem.MolFromSmiles(
            smi
        )

        if mol is None:
            continue

        canonical = Chem.MolToSmiles(
            mol
        )

        simplified_records.append({

            "Parent": ligand,

            "Type":
            f"Variant_{idx+1}",

            "Binding_Affinity":
                affinity,

            "SMILES":
                canonical

        })

# =====================================================
# SAVE
# =====================================================

result = pd.DataFrame(
    simplified_records
)

result.to_csv(
    OUTPUT_FILE,
    index=False
)

# =====================================================
# REPORT
# =====================================================

print("\n=================================")
print("LEAD SIMPLIFICATION COMPLETED")
print("=================================\n")

print(
    f"Input molecules : {len(df)}"
)

print(
    f"Output molecules : {len(result)}"
)

print(
    f"\nSaved to:\n{OUTPUT_FILE}"
)

print("\nPreview:\n")

print(
    result.head(20)
)