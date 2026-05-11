#!/usr/bin/env python3
"""Generate an HTML table of NHC ligand fragments (wingtips, linkers, backbones)
with SMILES strings and 2D structure images."""

import sys
import os
import base64
from io import BytesIO

# Allow importing from the datasets subdirectory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets.ligands import wingtips, linkers, backbones

from rdkit import Chem
from rdkit.Chem import Draw, AllChem


def mol_to_base64_png(smiles, size=(220, 160)):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    AllChem.Compute2DCoords(mol)
    img = Draw.MolToImage(mol, size=size)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_section(title, fragments, color):
    rows = []
    for i, (smiles, name) in enumerate(fragments, start=1):
        b64 = mol_to_base64_png(smiles)
        img_tag = (
            f'<img src="data:image/png;base64,{b64}" alt="{name}" />'
            if b64
            else '<span class="invalid">Invalid SMILES</span>'
        )
        rows.append(f"""
        <tr>
          <td class="idx">{i}</td>
          <td class="name">{name}</td>
          <td class="smiles">{smiles}</td>
          <td class="struct">{img_tag}</td>
        </tr>""")

    return f"""
  <section>
    <h2 style="border-left: 5px solid {color}; padding-left: 12px;">{title}</h2>
    <table>
      <thead>
        <tr>
          <th style="background:{color};">#</th>
          <th style="background:{color};">Name</th>
          <th style="background:{color};">SMILES</th>
          <th style="background:{color};">2D Structure</th>
        </tr>
      </thead>
      <tbody>{"".join(rows)}
      </tbody>
    </table>
  </section>"""


def generate_html():
    wingtip_section  = build_section("Wingtips",  wingtips,  "#2980b9")
    linker_section   = build_section("Linkers",   linkers,   "#27ae60")
    backbone_section = build_section("Backbones", backbones, "#8e44ad")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>NHC Ligand Fragment Library</title>
  <style>
    body {{
      font-family: "Segoe UI", Arial, sans-serif;
      margin: 50px;
      background: #f4f6f8;
      color: #2c3e50;
    }}
    h1 {{
      font-size: 2em;
      border-bottom: 3px solid #2c3e50;
      padding-bottom: 12px;
      margin-bottom: 30px;
    }}
    section {{ margin-bottom: 60px; }}
    h2 {{ font-size: 1.5em; margin-bottom: 12px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: white;
      box-shadow: 0 2px 8px rgba(0,0,0,0.12);
      border-radius: 6px;
      overflow: hidden;
    }}
    th {{
      color: white;
      padding: 11px 16px;
      text-align: left;
      font-size: 0.9em;
      letter-spacing: 0.05em;
      text-transform: uppercase;
    }}
    td {{
      padding: 10px 16px;
      border-bottom: 1px solid #ecf0f1;
      vertical-align: middle;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: #f0f7ff; }}
    td.idx   {{ width: 40px;  color: #7f8c8d; font-weight: bold; text-align: center; }}
    td.name  {{ width: 220px; font-weight: 600; }}
    td.smiles {{
      font-family: "Courier New", monospace;
      font-size: 11.5px;
      color: #555;
      word-break: break-all;
    }}
    td.struct {{ width: 240px; text-align: center; }}
    td.struct img {{ margin: auto; display: block; border-radius: 4px; }}
    .invalid {{ color: #e74c3c; font-style: italic; }}
  </style>
</head>
<body>
  <h1>NHC Ligand Fragment Library</h1>
  {wingtip_section}
  {linker_section}
  {backbone_section}
</body>
</html>"""


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ligand_fragments_table.html")
    html = generate_html()
    with open(out, "w") as f:
        f.write(html)
    print(f"Table saved to: {out}")
