"""Generate many training YAML files from one base config by sweeping any parameters."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import copy
import re

import yaml


class _FlowListDumper(yaml.SafeDumper):
    """YAML dumper that writes lists inline, e.g. ``layers: [256, 128, 64]``."""


_FlowListDumper.add_representer(
    list, lambda dumper, data: dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)
)


def _dump(config):
    """Serialize a config mapping to YAML, keeping key order and inline lists."""
    return yaml.dump(config, Dumper=_FlowListDumper, sort_keys=False)


def split_values(text):
    """Split a comma-separated value list, keeping commas inside brackets or braces.

    Parameters
    ----------
    text : str
        Comma-separated values such as ``"0,1"`` or ``"[256,128],[64,32]"``.

    Returns
    -------
    list[str]
        The individual value strings with surrounding whitespace removed.
    """
    parts, depth, current = [], 0, ""
    for char in text:
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    parts.append(current.strip())
    return parts


def parse_assignment(text):
    """Parse ``section.key=value`` into a dotted key and a YAML-typed value.

    Parameters
    ----------
    text : str
        Assignment such as ``training.kld_alpha=1`` or ``autoencoder.params.layers=[256,128]``.

    Returns
    -------
    tuple[str, object]
        The dotted key and its value parsed as YAML (``null`` becomes None, ``1e-4`` a float,
        ``[1, 2]`` a list).

    Raises
    ------
    ValueError
        If the text has no ``=`` or an empty key.
    """
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"Expected key=value, got {text!r}")
    return key.strip(), yaml.safe_load(value.strip())


def set_nested(config, dotted_key, value):
    """Set ``config[a][b][c] = value`` for ``dotted_key = "a.b.c"``, creating mappings as needed.

    Parameters
    ----------
    config : dict
        Mapping modified in place.
    dotted_key : str
        Dot-separated key path.
    value : object
        Value to store.

    Raises
    ------
    ValueError
        If an intermediate entry exists but is not a mapping.
    """
    *parents, leaf = dotted_key.split(".")
    node = config
    for part in parents:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set {dotted_key!r}: {part!r} is not a mapping")
    node[leaf] = value


def expand_variants(grid=(), cases=()):
    """Build the override dictionaries for a sweep.

    Parameters
    ----------
    grid : iterable[str], optional
        ``key=v1,v2,...`` strings. Every combination of all grid values is generated
        (cartesian product).
    cases : iterable[str], optional
        ``key=value,key=value`` strings, each describing one explicit combination. Use these
        when only some combinations are wanted. When cases and a grid are both given, every
        case is combined with every grid combination.

    Returns
    -------
    list[dict[str, object]]
        One ``{dotted_key: value}`` mapping per config to generate (a single empty mapping
        when nothing is swept).
    """
    axes = []
    for item in grid:
        key, sep, values = item.partition("=")
        if not sep:
            raise ValueError(f"Expected key=v1,v2,... got {item!r}")
        axes.append([(key.strip(), yaml.safe_load(v)) for v in split_values(values)])
    grid_combos = [dict(combo) for combo in product(*axes)] if axes else [{}]
    case_list = [dict(parse_assignment(a) for a in split_values(case)) for case in cases] or [{}]
    return [{**case, **combo} for case in case_list for combo in grid_combos]


def _tag(overrides, keys):
    """Return a filename-safe ``leafvalue`` suffix built from the given swept keys."""
    parts = [re.sub(r"[^\w.\-]+", "-", f"{key.split('.')[-1]}{overrides.get(key)}").strip("-") for key in keys]
    return "_" + "_".join(parts)


def generate_configs(base_config, output_dir="configs", grid=(), cases=(), fixed=(), dry_run=False):
    """Write one training YAML per sweep variant, named after its run name.

    Each file is the base config with the variant's overrides applied, and with
    ``paths.path_model_save`` and ``paths.path_latent_output`` set to ``./models/<name>.pt``
    and ``./latents/<name>.npz``. ``<name>`` is the run name derived by
    :class:`config.ExperimentSettings` (architecture, latent size, epochs, batch size, KL
    weight, learning rate, warmup and cycle), with the swept values appended only when
    different variants would otherwise get the same name. Every generated file is validated
    with :func:`config.load_config` before anything is written.

    Parameters
    ----------
    base_config : str or pathlib.Path
        Template training YAML.
    output_dir : str or pathlib.Path, optional
        Directory for the generated YAML files; created if needed.
        Default: ``'configs'``.
    grid : iterable[str], optional
        ``key=v1,v2`` strings swept as a cartesian product (see :func:`expand_variants`).
    cases : iterable[str], optional
        ``key=value,key=value`` strings, one explicit combination each.
    fixed : iterable[str], optional
        ``key=value`` strings applied to every generated config.
    dry_run : bool, optional
        Validate and return the names without writing files.
        Default: ``False``.

    Returns
    -------
    list[tuple[str, pathlib.Path, dict]]
        ``(name, yaml_path, overrides)`` for each generated config.

    Raises
    ------
    ValueError
        If a variant produces an invalid config; the message names the offending overrides.
    """
    from config import load_config

    base = yaml.safe_load(Path(base_config).expanduser().read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("Base config must be a YAML mapping")
    fixed_values = dict(parse_assignment(item) for item in fixed)
    output_dir = Path(output_dir).expanduser()

    built = []
    for overrides in expand_variants(grid, cases):
        config = copy.deepcopy(base)
        for key, value in {**fixed_values, **overrides}.items():
            set_nested(config, key, value)
        set_nested(config, "paths.path_model_save", "def")
        set_nested(config, "paths.path_latent_output", "def")
        probe = output_dir / "_probe.yaml"
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            probe.write_text(_dump(config), encoding="utf-8")
            name = load_config(probe).run_name
        except ValueError as exc:
            raise ValueError(f"Invalid config for {overrides}: {exc}") from exc
        finally:
            probe.unlink(missing_ok=True)
        built.append((name, config, overrides))

    groups = {}
    for name, _, overrides in built:
        groups.setdefault(name, []).append(overrides)
    results, used = [], set()
    for name, config, overrides in built:
        stem = name
        if len(groups[name]) > 1:
            ## the run name does not distinguish these variants: append the keys that differ
            keys = [k for k in overrides if len({repr(o.get(k)) for o in groups[name]}) > 1]
            stem = name + _tag(overrides, keys)
        if stem in used:
            raise ValueError(f"Duplicate sweep variant: {overrides}")
        used.add(stem)
        set_nested(config, "paths.path_model_save", f"./models/{stem}.pt")
        set_nested(config, "paths.path_latent_output", f"./latents/{stem}.npz")
        path = output_dir / f"{stem}.yaml"
        if not dry_run:
            path.write_text(_dump(config), encoding="utf-8")
        results.append((stem, path, overrides))
    return results
