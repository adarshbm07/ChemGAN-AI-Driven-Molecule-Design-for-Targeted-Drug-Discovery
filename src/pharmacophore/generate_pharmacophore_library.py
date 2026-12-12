import pandas as pd

library = [

    "O=C(N)c1ccccc1",

    "O=C(N)c1ncccc1",

    "O=C(N)c1ccc(F)cc1",

    "O=C(N)c1ccc(Cl)cc1",

    "NC(=O)c1ccncc1",

    "NC(=O)c1ccccc1"

]

df = pd.DataFrame({

    "SMILES": library

})

output = (
    "data/processed/pharmacophore_library.csv"
)

df.to_csv(
    output,
    index=False
)

print("\nLibrary created.")

print(
    f"\nSaved:\n{output}"
)