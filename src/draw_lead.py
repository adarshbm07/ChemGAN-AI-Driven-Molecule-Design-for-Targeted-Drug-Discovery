from rdkit import Chem
from rdkit.Chem import Draw

smiles = (
    "CCC1=NOC2=c3ccccc3=CCCC(=O)NC(=CC2)N=N1"
)

mol = Chem.MolFromSmiles(
    smiles
)

img = Draw.MolToImage(
    mol,
    size=(800,600)
)

img.save(
    "ligand_73_2D.png"
)

print(
    "Saved ligand_73_2D.png"
)