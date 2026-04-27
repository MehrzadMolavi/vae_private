#!/usr/bin/env python3
"""Dataset of N-heterocyclic carbene (NHC) ligands built from a combination of linkers,
wingtips, and backbones fragments."""


# list of linkers as a tuple of (SMILES, human-readable name)
linkers = [
    # phenylene is a benzene ring that has two points of attachment (i.e., acting as a bridge between two parts of a cluster)
    ("Cc1ccccc1C", "o-phenylene"),
    ("c1cccc2cccc(c12)", "naphthyl"),
    ("Cc1ccc(cc1)C", "xylyl"),
    ("N1CCN[C]1", "prolyl"),
    # ("", "F2-xylyl"),
]


# list of wingtips connecting on the right hand-side atom as a tuple of (SMILES, human-readable name)
wingtips = [
    # C6H5-CH2-
    ("c1ccc(cc1)C", "benzyl"),
    ("c1ccc(cc1)CC(=O)OCC", "benzyl+COOEt"),
    ("c1cc(ccc1)CC(=O)O", "benzyl+COOH"),
    # ("", "p-ethybenzyl"),
    # ("", "p-azidobenzyl"),
    # ("", "amid"),
    # ("", "amid+lysine"),
]

wingtips_mirrored = [
    # -CH2-C6H5
    ("Cc1ccc(cc1)C", "benzyl"),
    ("CC(=O)OCCc1ccc(cc1)", "COOEt+benzyl"),
    ("CC(=O)Oc1ccc(cc1)", "COOH+benzyl"),
    # ("", "p-ethybenzyl"),
    # ("", "p-azidobenzyl"),
    # ("", "amid"),
    # ("", "amid+lysine"),
]


# list of backbones as a tuple of (SMILES, human-readable name)
backbones = [
    ("N1[C]N(c2ccccc12)", "benzimidazolylidene")
    # ("", "methoxy"),
    # ("", "annellated benzene"),
]
