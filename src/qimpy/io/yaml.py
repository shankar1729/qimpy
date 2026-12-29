"""YAML wrappers handling includes, environment substitution, and CLI overrides."""

from __future__ import annotations
from collections.abc import Sequence
import os

import yaml

from qimpy import log
from .dict import key_cleanup, merge as dict_merge, remove_units, unflatten

__all__ = ("load", "dump", "parse_overrides", "load_cli_input")


def load(filename: str, already_included: tuple = tuple()) -> dict:
    """Load input from `filename` in YAML format to a nested dict.
    Handles environment substitution and processes `include` keys.
    Keep track of `already_included` filenames to prevent cyclic includes,
    when recursively processing include directives."""
    with open(filename) as f:
        result = yaml.safe_load(os.path.expandvars(f.read()))
    return _process_includes(result, already_included + (filename,))


def dump(d: dict) -> str:
    """Convert nested dictionary to YAML-format string."""
    return yaml.dump(d, default_flow_style=None, allow_unicode=True)


def parse_overrides(overrides: Sequence[str]) -> dict:
    """Parse CLI `--override` entries into a nested input dictionary.
    Each entry may be `path=yaml_value` (with `.` or `/` path separators) or an
    inline YAML mapping string such as `"{geometry: {relax: {n-iterations: 20}}}"`.
    """
    parsed: list[dict] = []
    for spec in overrides:
        stripped = spec.strip()
        if stripped.startswith("{") or ("=" not in spec):
            data = yaml.safe_load(os.path.expandvars(spec))
            if not isinstance(data, dict):
                raise ValueError(
                    f"Invalid override '{spec}': expected 'key.path=value' or a YAML mapping."
                )
            parsed.append(data)
        else:
            key_path, raw_value = spec.split("=", 1)
            parts = tuple(
                k.strip() for k in key_path.strip().replace("/", ".").split(".")
            )
            if (not key_path.strip()) or any(not p for p in parts):
                raise ValueError(
                    f"Invalid override key path in '{spec}': expected non-empty components."
                )
            value = yaml.safe_load(os.path.expandvars(raw_value))
            parsed.append(unflatten({parts: value}))
    return dict_merge(parsed, match_hyphens=True) if parsed else {}


def load_cli_input(input_file: str, overrides: Sequence[str] = ()) -> dict:
    """Load CLI `.h5` checkpoint or `.yaml` input and merge any `--override` specs."""
    is_checkpoint = input_file.endswith(".h5")
    if is_checkpoint:
        input_dict: dict = dict(checkpoint_in=input_file)
    else:
        input_dict = key_cleanup(load(input_file))
        input_dict.setdefault("checkpoint", os.path.splitext(input_file)[0] + ".h5")

    if overrides:
        override_dict = parse_overrides(overrides)
        input_dict = key_cleanup(
            dict_merge([input_dict, override_dict], match_hyphens=True)
        )

    if (not is_checkpoint) or overrides:
        log.info(f"\n# Processed input:\n{dump(input_dict)}")
    return remove_units(input_dict)


def _process_includes(d: dict, already_included: tuple) -> dict:
    """Recursively process `include` directives in nested dictionary."""
    # Process any includes in inner dictionaries recursively:
    for key, value in d.items():
        if isinstance(value, dict):
            d[key] = _process_includes(value, already_included)
    # Process include at current level:
    include_names = d.pop("include", [])
    if include_names:
        if isinstance(include_names, str):
            include_names = [include_names]  # convert single str to list[str]
        d_list = []
        for include_name in include_names:
            if include_name in already_included:
                raise RecursionError(
                    "Cyclic include "
                    f'{" > ".join(already_included)}'
                    f" > {include_name}"
                )
            d_list.append(load(include_name, already_included))
        d_list.append(d)  # current dict is last (highest priority)
        d = dict_merge(d_list, match_hyphens=True)
    return d
