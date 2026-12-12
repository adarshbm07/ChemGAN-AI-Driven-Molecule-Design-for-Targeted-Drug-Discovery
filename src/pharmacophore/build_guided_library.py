import pandas as pd

# ==========================================
# PHARMACOPHORE-GUIDED LEADS
# ==========================================
#
# Derived from:
# ligand_73
# ligand_41
# ligand_46
#
# Common pharmacophore:
#
# Aromatic Ring
# +
# Carbonyl
# +
# Nitrogen Acceptor
# +
# Hydrophobic Region
#
# ==========================================

library = [

    # Benzamides

    "NC(=O)c1ccccc1",

    "NC(=O)c1ccc(F)cc1",

    "NC(=O)c1ccc(Cl)cc1",

    # Pyridine amides

    "NC(=O)c1ccncc1",

    "NC(=O)c1ncccc1",

    # Quinoline

    "NC(=O)c1ccc2ccccc2n1",

    # Benzoxazole

    "c1ccc2ocnc2c1",

    "NC(=O)c1ccc2ocnc2c1",

    # Benzimidazole

    "c1ccc2[nH]cnc2c1",

    "NC(=O)c1ccc2[nH]cnc2c1",

    # Pyrimidine

    "NC(=O)c1nccnc1",

    # Triazole

    "NC(=O)c1nncn1",

    # Fluorinated analogs

    "NC(=O)c1cc(F)ccc1F",

    "NC(=O)c1cc(F)ncc1",

    # Phenoxy amide

    "NC(=O)c1ccc(Oc2ccccc2)cc1",

    # Biphenyl amide

    "NC(=O)c1ccc(-c2ccccc2)cc1",

    # Phenyl urea

    "NC(=O)Nc1ccccc1",

    # Pyridyl urea

    "NC(=O)Nc1ccncc1",

    # Benzoxazole urea

    "NC(=O)Nc1ccc2ocnc2c1",

    # Quinoline urea

    "NC(=O)Nc1ccc2ccccc2n1"

]

df = pd.DataFrame({

    "SMILES": library

})

output = (
    "data/processed/guided_pharmacophore_library.csv"
)

df.to_csv(
    output,
    index=False
)

print("\n=================================")
print("GUIDED LIBRARY CREATED")
print("=================================\n")

print(
    f"Molecules: {len(df)}"
)

print(
    f"\nSaved:\n{output}"
)