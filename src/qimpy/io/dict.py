"""Utilities to manipulate dictionaries used as input to constructors."""

from __future__ import annotations
from collections.abc import Callable

from . import Unit

__all__ = ["key_cleanup", "flatten", "unflatten", "merge", "remove_units"]


def key_cleanup(params: dict) -> dict:
    """Clean-up dictionary keys for use in constructors.
    This is required eg. for dicts from YAML to make sure keys are compatible
    with passing as keyword-only arguments to constructors. Currently, this
    replaces hyphens (which look nicer) in keys to underscores internally,
    so that they become valid identifiers within the code."""
    return dict((k.replace("-", "_"), v) for k, v in params.items())


def flatten(d: dict, _key_prefix: tuple = tuple()) -> dict:
    """Convert nested dict `d` to a flat dict with tuple keys.
    Input `_key_prefix` is prepended to the keys of the resulting dict,
    and is used internally for recursively flattening the dict."""
    result = {}
    for key, value in d.items():
        flat_key = _key_prefix + (key,)
        if isinstance(value, dict) and value:
            result.update(flatten(value, flat_key))
        else:
            result[flat_key] = value
    return result


def unflatten(d: dict) -> dict:
    """Unpack tuple keys in `d` to a nested dictionary.
    (Inverse of :func:`flatten`.)"""
    result: dict = {}
    for key_tuple, value in d.items():
        assert isinstance(key_tuple, tuple)
        target = result  # where to add value
        for key in key_tuple[:-1]:
            if key not in target:
                target[key] = {}
            target = target[key]  # traverse down each key in tuple
        target[key_tuple[-1]] = value
    return result


def merge(d_list: list[dict], *, match_hyphens: bool = False) -> dict:
    """Merge a list of nested dictionaries `d_list`.
    The dictionaries are processed in order, with each dictionary overriding
    values associated with keys present in previous dictionaries.
    If `match_hyphens` is True, keys differing only by '-' vs '_' are treated as
    the same key and merged in place."""
    result: dict = {}
    canonical: dict[str, str] = {}  # key.replace('-', '_') -> key in result
    for d in d_list:
        for key, value in d.items():
            target_key = key
            if match_hyphens and (key not in result):
                norm = key.replace("-", "_")
                target_key = canonical.get(norm, key)
            if isinstance(value, dict):
                prev = result.get(target_key)
                result[target_key] = merge(
                    [prev if isinstance(prev, dict) else {}, value],
                    match_hyphens=match_hyphens,
                )
            else:
                result[target_key] = value
            if match_hyphens:
                canonical[target_key.replace("-", "_")] = target_key
    return result


def remove_units(d: dict) -> dict:
    """Recursively remove any units (convert each qimpy.io.Unit to float)."""
    return {
        key: (
            value
            if ((remover := units_remover.get(value.__class__)) is None)
            else remover(value)
        )
        for key, value in d.items()
    }


LT = list | tuple


def remove_units_list(lt: LT) -> LT:
    """Same as `remove_units` but for `list` or `tuple` objects instead."""
    return lt.__class__(
        (
            value
            if ((remover := units_remover.get(value.__class__)) is None)
            else remover(value)
        )
        for value in lt
    )


units_remover: dict[type, Callable] = {
    dict: remove_units,
    list: remove_units_list,
    tuple: remove_units_list,
    Unit: float,
}
