#!/usr/bin/env python3
"""Dataset of N-heterocyclic carbene (NHC) ligands built from a combination of linkers,
wingtips, and backbones fragments."""


# list of linkers as a tuple of (SMILES, human-readable name)
linkers = [
    # phenylene is a benzene ring that has two points of attachment (i.e., acting as a bridge between two parts of a cluster)
    ("Cc1ccccc1C", "o-phenylene"),
]


# list of wingtips connecting on the right hand-side atom as a tuple of (SMILES, human-readable name)
wintipgs = [
    # C6H5-CH2-
    ("c1ccc(cc1)C", "benzyl")
]


# list of backbones as a tuple of (SMILES, human-readable name)
backbones = [
    ("N1[C]N(c2ccccc12)", "benzimidazolylidene")
]
