from rdkit import Chem
def reverse_smiles(smiles: str) -> str:
    " Generate a mirrored SMILES string by reversing the order of the atoms in the original SMILES string. "
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES {smiles}")

    # Root the SMILES at the last atom
    last_atom_idx = mol.GetNumAtoms() - 1
    print(mol.GetNumAtoms())
    reversed_smiles = Chem.MolToSmiles(mol, rootedAtAtom=last_atom_idx, canonical=False)
    return reversed_smiles

def smiles_to_selfies(smiles: str) -> str:
    import selfies as sf
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "[conversion_failed]"
    try:
        return sf.encoder(Chem.MolToSmiles(mol))
    except Exception:
        return "[conversion_failed]"

# def reverse_smiles_markers(smiles: str) -> str:
#     # getting the mol object from the smiles string
#     mol = Chem.MolFromSmiles(smiles)
#     # getting the index of the atom comes before [*]
#     for atom in mol.GetAtoms():
#         if atom.GetSymbol() == "*":
#             index = atom.GetIdx() - 1
#         # starting the reverse process rooted at the index of the atom comes before [*]
#     reversed_smiles = Chem.MolToSmiles(mol, rootedAtAtom=index, canonical=False)
#     # removing the [*] from the reversed smiles string
#     reversed_smiles = reversed_smiles.replace("*", "")
#     return reversed_smiles


def reverse_marked_smiles(smiles: str) -> str:
    "Generates a new SMILES string by starting from the atom bonded to the [*] in the original SMILES string."
    mol = Chem.MolFromSmiles(smiles)
    # find the atom actually bonded to [*] (its real neighbor in the graph), not just the
    # previous atom by index : a ring-closure digit or a branch like "(C)" right before
    # [*] would otherwise point to the wrong atom
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "*":
            index = atom.GetNeighbors()[0].GetIdx()
        # starting the reverse process rooted at the atom bonded to [*]
    reversed_smiles = Chem.MolToSmiles(mol, rootedAtAtom=index, canonical=False)
    # removing the [*] from the reversed smiles string; when * is written as its own
    # branch (e.g. "c1(*)c...") stripping just the "*" leaves a dangling "()"
    reversed_smiles = reversed_smiles.replace("(*)", "").replace("*", "")
    return reversed_smiles
