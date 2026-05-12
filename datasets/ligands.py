#!/usr/bin/env python3
"""Dataset of N-heterocyclic carbene (NHC) ligands built from a combination of linkers,
wingtips, and backbones fragments."""


# list of linkers as a tuple of (SMILES, human-readable name)
linkers = [
    # phenylene is a benzene ring that has two points of attachment (i.e., acting as a bridge between two parts of a cluster)
    ("Cc1ccccc1C", "o-phenylene"),
    ("c1cccc2cccc(c12)", "naphthyl"),
    ("Cc1ccc(cc1)C", "xylyl"),
    ("C(C)(C)C", "tBu"),
    ("C(C)(C)", "isopropyl"),
    # ("", "prolyl"),
    # ("", "F2-xylyl"),
]


# list of wingtips connecting on the right hand-side atom as a tuple of (SMILES, human-readable name)
wingtips = [
    # C6H5-CH2-
    ("c1ccc(cc1)C", "benzyl"),
    ("N(CC)CC", "benzyl+COOEt"),
    ("c1cc(ccc1)CC(=O)O", "benzyl+COOH"),
    # ("N(CC)CC", "diethylamino"),
    ("CCCCCCCCCCCCO", "dodecylOH"),
    # ("c1cc(C)ccc1S(=O)(=O)", "p-tolylsulfonyl"),
    # ("", "p-ethybenzyl"),
    # ("", "p-azidobenzyl"),
    # ("", "amid"),
    # ("", "amid+lysine"),
]

# wingtips_mirrored = [
#     # -CH2-C6H5
#     ("Cc1ccc(cc1)C", "benzyl"),
#     ("CC(=O)OCCc1ccc(cc1)", "COOEt+benzyl"),
#     ("CC(=O)Oc1ccc(cc1)", "COOH+benzyl"),
#     # ("", "p-ethybenzyl"),
#     # ("", "p-azidobenzyl"),
#     # ("", "amid"),
#     # ("", "amid+lysine"),
# ]


# list of backbones as a tuple of (SMILES, human-readable name)
backbones = [
    ("N1[C]N(c2ccccc12)", "benzimidazolylidene"),
    ("N1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)", "TEG9"),
    ("N1[C]N(c2cc3ccccc3cc12)", "annellated benzene"),
    ("N1C(OC(=O)C(C)(C)C)CN([C]1)", "prolyl+COO-tBu"),
    ("N1CCS(C1(c1ccccc1))", "prolyl(s)+phenyl"),
    ("N1c2ccccc2CN([C]1)", "benzimidazolylidene"),
    ("N1C(=O)C(c2ccccc2)N([C]1)", "benzimidazolylidene+CO"),
    ("N1C(=O)C(C)(C)C(=O)N([C]1)", "benzimidazolylidene+2methyl"),
    ("N1C(=O)C(=O)N([C]1)", "benzimidazolylidene+2carbonyl"),
    ("N1CCCCCN([C]1)", "8prolyl"),
    ("N1CCCN([C]1)", "6prolyl"),
    ("N1C(OC)CN([C]1)", "prolyl+OCH3"),
    ("[CH0]s1NC(OC(=O)C(C)(C)C)CN1", "prolyl+COO-tBu"),
    # ("N1C(OP(=O)(c2ccccc2)c2ccccc2)CN([C]1)", "prolyl+diphenylphosphineoxide"),
    ("N1C(=O)C(C)C(O)N([C]1)", "prolylhydroxy"),
    ("N1CCN([C]1)", "dihydroimidazol-2-ylidene")
]
