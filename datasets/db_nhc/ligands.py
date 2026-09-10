#!/usr/bin/env python3
"""Dataset of N-heterocyclic carbene (NHC) ligands built from a combination of linkers,
wingtips, and backbones fragments."""


# list of linkers as a tuple of (SMILES, human-readable name)
linkers = [
    # phenylene is a benzene ring that has two points of attachment (i.e., acting as a bridge between two parts of a cluster)
    ("Cc1ccccc1C", "o-phenylene"),
    # ("c1cccc2cccc(c12)", "naphthyl"),
    # ("Cc1ccc(cc1)C", "xylyl"),
    # ("Cc1ccc(cc1)C", "xylyl"),
    # ("CCC", "isopropyl"),
    # ("c(c1)cccc1", "m-benzyl"),
    # -------------------------
    # ("C(C)(C)C", "tBu"),
    # ("", "prolyl"),
    # ("", "F2-xylyl"),
]


# list of wingtips connecting on the right hand-side atom as a tuple of (SMILES, human-readable name)
wingtips = [
    ("C(C)(C)", "isopropyl"),
    ("c1ccc(cc1)C", "benzyl"),
    # ("c1cc(C(=O)O)ccc1C", "NA1"),
    # ("c1cc(C(=O)OCC)ccc1C", "NA2"),
    # ("c1cc(C(=O)NCC(=O)OCC)ccc1C", "NA3"),
    # ("c1(C)cc(C)cc(C)c1C", "NA4"),
    # ("c1(F)cc(F)cc(F)c1C", "NA5"),
    # ("c1cc(F)ccc1C", "NA6"),
    # ("c1(C)cc(N(CC)CC)cc(C)c1", "benzyl+COOEt"),
    # ("c1cc(ccc1)CC(=O)O", "benzyl+COOH"),
    # ("N1=CC=CC=C1C", "pyridine1"),
    # ("C1=NC=CC=C1C", "pyridine2"),
    # ("C1=CN=CC=C1C", "pyridine3"),
    # ("c1cc2cc(ccc2cc1)C", "2benzyl"),
    # ("c1(N=[N+]=[N-])ccc(cc1)C", "N3-benzyl"),
    # ("N(CC)(CC)", "diethylamino"),
    # -------------------------
    # ("Cc(c1)c2ccc3cccc4ccc(c1)c2c34", "4benzyl")
    # ("CCCCCCCCCCCCO", "dodecylOH"),
    # ("c1cc(C)ccc1S(=O)(=O)", "p-tolylsulfonyl"),
    # ("", "p-ethybenzyl"),
    # ("", "p-azidobenzyl"),
    # ("", "amid"),
    # ("", "amid+lysine"),
]

right_wingtips = [
    ("C[*](C)(C)", "isopropyl"),
    ("c1ccc(cc1)C[*]", "benzyl"),
    # ("c1cc(C(=O)O)ccc1C[*]", "NA1"),
    # ("c1cc(C(=O)OCC)ccc1C[*]", "NA2"),
    # ("c1cc(C(=O)NCC(=O)OCC)ccc1C[*]", "NA3"),
    # ("c1(C)cc(C)cc(C)c1C[*]", "NA4"),
    # ("c1(F)cc(F)cc(F)c1C[*]", "NA5"),
    # ("c1cc(F)ccc1C[*]", "NA6"),
    # ("c1(C)cc(N(CC)CC)cc(C)c1[*]", "benzyl+COOEt"),
    # ("c1cc(ccc1)CC(=O)O[*]", "benzyl+COOH"),
    # ("N1=CC=CC=C1C[*]", "pyridine1"),
    # ("C1=NC=CC=C1C[*]", "pyridine2"),
    # ("C1=CN=CC=C1C[*]", "pyridine3"),
    # ("c1cc2cc(ccc2cc1)C[*]", "2benzyl"),
    # ("c1(N=[N+]=[N-])ccc(cc1)C[*]", "N3-benzyl"),
    # ("N[*](CC)(CC)", "diethylamino"),
    # -------------------------
    # ("Cc(c1)c2ccc3cccc4ccc(c1)c2c34", "4benzyl")
    # ("N(CC)(CC)", "diethylamino"),
    # ("CCCCCCCCCCCCO", "dodecylOH"),
    # ("c1cc(C)ccc1S(=O)(=O)", "p-tolylsulfonyl"),
    # ("", "p-ethybenzyl"),
    # ("", "p-azidobenzyl"),
    # ("", "amid"),
    # ("", "amid+lysine"),
]

# list of backbones as a tuple of (SMILES, human-readable name)
backbones = [
    ("N1CCN([C]1)", "dihydroimidazol-2-ylidene"),
    ("N1[C]N(c2ccccc12)", "benzimidazolylidene"),
    # ("N1[C]N(c2cc(OCCOCCOCCOC)c(OCCOCCOCCOC)cc12)", "TEG9"),
    # ("N1[C]N(c2cc3ccccc3cc12)", "annellated benzene"),
    # ("N1C(OC(=O)C(C)(C)C)=CN([C]1)", "prolyl+COO-tBu"),
    # ("N1C=CN([C]1)", "Chart1-B"),
    # ("N1C=NN([C]1)", "Chart1-C"),
    # ("N1NNC([C]1)", "Chart1-E"),
    # ("N1CNC([C]1)", "Chart1-F"),
    # ("N1C(C)(C)CC([C]1)", "CAAC-Cy"),
    # ("N1C(c2ccccc2)OC([C]1)", "aoxy-NiPr"),
    # ("N1c2ccccc2CN([C]1)", "benzimidazolylidene"),
    # ("N1C(=O)C(c2ccccc2)N([C]1)", "benzimidazolylidene+CO"),
    # ("N1C(=O)C(C)(C)C(=O)N([C]1)", "benzimidazolylidene+2methyl"),
    # ("N1C(=O)NC(=O)N([C]1)", "DAC7"),
    # ("N1C(=O)C(=O)N([C]1)", "benzimidazolylidene+2carbonyl"),
    # ("N1C(=O)CN([C]1)", "SIMes"),
    # ("N1CCCCCN([C]1)", "8prolyl"),
    # ("N1CCCN([C]1)", "6prolyl"),
    # ("N1C(OC)CN([C]1)", "prolyl+OCH3"),
    # ("N1C(=O)C(C)C(O)N([C]1)", "prolylhydroxy"),
    # ("N1C(=O)C(C)=C(O)N([C]1)", "DAC4"),
    # ("N1C(=O)C(C)=C(OC)N([C]1)", "DAC5"),
    # ("N1C2=C(C3=CC=CC4=CC=CC2=C34)N([C]1)", "ANapy1"),
    # ("N1CC(C)(C)CN([C]1)", "Trazyl"),
    # ("N1C2=CC=CC=C2CN([C]1)", "Anapy2"),
    # ("N1[C]N(c2NccNc12)", "benzimidazolylidene"),
    # ("N1CCO([C]1)", "dihydroimidazol-2-ylidene(O)"),
    # ("N1C=CO([C]1)", "dihydroimidazol-2-ylidene(=O)"),
    # -------------------------
    #  # from where to connect?
    # ("N1CCS(C1(c1ccccc1))", "prolyl(s)+phenyl"),
    # ("[CH0]s1NC(OC(=O)C(C)(C)C)CN1", "prolyl+COO-tBu"),
    # ("N1C(OP(=O)(c2ccccc2)c2ccccc2)CN([C]1)", "prolyl+diphenylphosphineoxide"),
]
