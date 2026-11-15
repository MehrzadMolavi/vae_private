"""Fragment library and assembly templates for the NHC ligand dataset.

The fragments (wingtips, right wingtips, backbones, linkers) and the templates that combine
them live in ``configs/ligands.yaml``, so they can be edited, or replaced with
another file through ``ligands.path`` in the data-generation config, without touching code.
"""

from pathlib import Path

import yaml

PATH_LIGANDS_DEFAULT = Path(__file__).resolve().parent / "configs" / "ligands.yaml"


def load_ligand_library(path=None):
    """Load and validate a ligand fragment library.

    Parameters
    ----------
    path : str or pathlib.Path or None, optional
        YAML library to read. None reads the built-in ``ligands.yaml``.
        Default: ``None``.

    Returns
    -------
    dict
        ``{"fragments": {role: {"tag": str, "mirror": bool, "items": [(smiles, name), ...]}},
        "templates": {key: {"name": str, "folder": str, "slots": [role, ...],
        "symmetry_tag": bool}}}``.

    Raises
    ------
    OSError
        If the file cannot be opened.
    ValueError
        If the structure is invalid: a role without a tag or items, an item that is not a
        ``[smiles, name]`` pair of strings, a template using an undefined role, or a
        ``symmetry_tag`` template that does not have exactly two backbone slots.
    """
    path = Path(path).expanduser() if path is not None else PATH_LIGANDS_DEFAULT
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or set(raw) - {"fragments", "templates"}:
        raise ValueError(f"{path}: expected only 'fragments' and 'templates' sections")
    fragments = {}
    for role, spec in (raw.get("fragments") or {}).items():
        if not isinstance(spec, dict) or set(spec) - {"tag", "mirror", "items"}:
            raise ValueError(f"{path}: fragments.{role} must be a mapping with tag, mirror and items")
        if not isinstance(spec.get("tag"), str) or not spec["tag"]:
            raise ValueError(f"{path}: fragments.{role}.tag must be a non-empty string")
        items = spec.get("items") or []
        if not items or any(
            not isinstance(i, (list, tuple)) or len(i) != 2 or not all(isinstance(v, str) for v in i)
            for i in items
        ):
            raise ValueError(f"{path}: fragments.{role}.items must be a non-empty list of [smiles, name] strings")
        fragments[role] = {
            "tag": spec["tag"], "mirror": bool(spec.get("mirror", False)),
            "items": [tuple(i) for i in items],
        }
    templates = {}
    for key, spec in (raw.get("templates") or {}).items():
        if not isinstance(spec, dict) or set(spec) - {"name", "folder", "slots", "symmetry_tag"}:
            raise ValueError(f"{path}: templates.{key} must be a mapping with name, folder, slots, symmetry_tag")
        slots = spec.get("slots")
        if not isinstance(slots, list) or not slots or any(s not in fragments for s in slots):
            raise ValueError(f"{path}: templates.{key}.slots must list roles defined under fragments")
        if spec.get("symmetry_tag") and slots.count("backbone") != 2:
            raise ValueError(f"{path}: templates.{key}.symmetry_tag needs exactly two 'backbone' slots")
        templates[key] = {
            "name": str(spec.get("name", key)), "folder": str(spec.get("folder", key)),
            "slots": slots, "symmetry_tag": bool(spec.get("symmetry_tag", False)),
        }
    return {"fragments": fragments, "templates": templates}


# Lists of (SMILES, name) kept for scripts that import them directly.
_library = load_ligand_library()
linkers = _library["fragments"]["linker"]["items"]
wingtips = _library["fragments"]["wingtip"]["items"]
right_wingtips = _library["fragments"]["right_wingtip"]["items"]
backbones = _library["fragments"]["backbone"]["items"]
