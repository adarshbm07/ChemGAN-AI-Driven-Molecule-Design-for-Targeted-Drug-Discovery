import pandas as pd

TOP_HITS = "data/processed/top_hits.csv"
GENERATED = "data/processed/generated_smiles_finetuned.csv"

hits = pd.read_csv(TOP_HITS)
generated = pd.read_csv(GENERATED)

records = []

for _, row in hits.iterrows():

    ligand = row["Ligand"]

    idx = int(
        ligand
        .replace("ligand_", "")
        .replace(".pdb", "")
    )

    smiles = generated.iloc[idx]["SMILES"]

    records.append({
        "Ligand": ligand,
        "Binding_Affinity":
            row["Binding_Affinity"],
        "SMILES": smiles
    })

result = pd.DataFrame(records)

output = "data/processed/top_hits_smiles.csv"

result.to_csv(
    output,
    index=False
)

print("\nSaved:")
print(output)

print("\nTop Hits + SMILES:\n")
print(result)