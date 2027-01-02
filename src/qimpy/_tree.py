from __future__ import annotations
from collections.abc import Mapping, Sequence
import json
from typing import Any, TypeVar, Type, final

from qimpy.io import CheckpointPath, CheckpointContext
from qimpy.io.dict import key_cleanup
from . import log

ClassType = TypeVar("ClassType")
TreeNodeType = TypeVar("TreeNodeType", bound="TreeNode")


class TreeNode:
    """Base class of objects in tree for construction and checkpointing.
    Provides functionality to set-up tree heirarchy based on input dicts,
    such as from YAML files, and to output to checkpoints such as in HDF5
    files preserving the same tree structure."""

    child_names: list[str]  #: Names of attributes with child objects.
    variant_name: str  #: Version of children having variants (if any)
    _save_config: dict[str, list[str]] | None  #: Per-stage explicit variable overrides
    _resolved_save_variables: dict[str, tuple[str, ...]] | None

    def __init__(
        self,
        *,
        save: Mapping[str, str | Sequence[str]] | str | None = None,
        **kwargs,
    ):
        self.child_names = []
        self.variant_name = ""
        self._save_config = _normalize_save_config(save)
        self._resolved_save_variables = None

    def save_variable_groups(self) -> dict[str, str | None]:
        """Return mapping of active saveable variable names to default group names.
        Group name `None` indicates an opt-in variable only written when explicitly
        requested in this node's `save` configuration."""
        return {}

    @classmethod
    def _skip_checkpoint_attrs(
        cls, attrs: Mapping[str, Any], params: Mapping[str, Any]
    ) -> tuple[str, ...]:
        """Attribute names in `checkpoint_in` that should not auto-populate `__init__`."""
        return ()

    @final
    def resolve_save(
        self,
        save_stages: Sequence[str],
        group_expansions: Mapping[str, Sequence[str]],
        root_save: Mapping[str, str | Sequence[str]] | None,
    ) -> dict[str, list[str]]:
        """Validate root group selections and resolve variables across this subtree.
        Returns normalized stage -> group list mapping for the root."""
        normalized_root = (
            {} if (root_save is None) else _normalize_save_config(root_save)
        )
        assert normalized_root is not None
        active_groups: dict[str, set[str]] = {stage: set() for stage in save_stages}
        for stage, groups in normalized_root.items():
            if stage not in active_groups:
                raise ValueError(
                    f"Unknown checkpoint save stage '{stage}'; "
                    f"expected one of {tuple(save_stages)}."
                )
            for group in groups:
                if group not in group_expansions:
                    raise ValueError(
                        f"Unknown checkpoint save group '{group}' in stage '{stage}'; "
                        f"expected one of {tuple(group_expansions)}."
                    )
                active_groups[stage].update(group_expansions[group])
        self._resolve_save_tree(save_stages, active_groups)
        return normalized_root

    def _resolve_save_tree(
        self,
        save_stages: Sequence[str],
        active_groups: Mapping[str, set[str]],
    ) -> None:
        """Validate per-node `save` overrides and resolve variables recursively."""
        variable_groups = self.save_variable_groups()
        save_config = self._save_config

        # Collect and validate explicit per-stage additions and '-var' negations:
        add_by_stage: dict[str, list[str]] = {stage: [] for stage in save_stages}
        remove_by_stage: dict[str, set[str]] = {stage: set() for stage in save_stages}
        if save_config is not None:
            for stage, entries in save_config.items():
                if stage not in active_groups:
                    raise ValueError(
                        f"Unknown checkpoint save stage '{stage}' in "
                        f"{type(self).__name__}; expected one of {tuple(save_stages)}."
                    )
                for entry in entries:
                    if entry.startswith("-"):
                        variable = entry[1:]
                        if variable not in variable_groups:
                            raise ValueError(
                                f"Unknown or inactive save variable '{variable}' in "
                                f"{type(self).__name__}.save['{stage}']; available: "
                                f"{tuple(variable_groups)}."
                            )
                        remove_by_stage[stage].add(variable)
                    else:
                        if entry not in variable_groups:
                            raise ValueError(
                                f"Unknown or inactive save variable '{entry}' in "
                                f"{type(self).__name__}.save['{stage}']; available: "
                                f"{tuple(variable_groups)}."
                            )
                        add_by_stage[stage].append(entry)
                conflicts = set(add_by_stage[stage]) & remove_by_stage[stage]
                if conflicts:
                    raise ValueError(
                        f"Conflicting add and remove save entries {sorted(conflicts)} "
                        f"in {type(self).__name__}.save['{stage}']."
                    )

        # Combine active root group defaults with explicit additions/negations:
        resolved: dict[str, tuple[str, ...]] = {}
        for stage in save_stages:
            selected: list[str] = [
                variable
                for variable, group in variable_groups.items()
                if (group is not None) and (group in active_groups[stage])
            ]
            for variable in add_by_stage[stage]:
                if variable not in selected:
                    selected.append(variable)
            if remove_by_stage[stage]:
                selected = [v for v in selected if v not in remove_by_stage[stage]]
            resolved[stage] = tuple(selected)
        self._resolved_save_variables = resolved

        # Recur down child subtree:
        for child_name in self.child_names:
            getattr(self, child_name)._resolve_save_tree(save_stages, active_groups)

    @final
    def save_checkpoint(
        self, cp_path: CheckpointPath, context: CheckpointContext
    ) -> None:
        """Save `self` and all children in hierarchy to `cp_path`.
        Here, `context` selects the resolved variable set for `context.stage`.
        Override `_save_checkpoint` to implement the save functionality."""
        if cp_path.checkpoint is not None:
            if self._resolved_save_variables is None:
                # Fallback for standalone TreeNode unit tests without root resolution:
                stage = context.stage
                self._resolve_save_tree((stage,), {stage: {"minimal", "state"}})
            assert self._resolved_save_variables is not None
            # Mark variant and explicit per-node save config:
            if self.variant_name:
                cp_path.attrs["variant_name"] = self.variant_name
            if self._save_config is not None:
                cp_path.attrs["save"] = json.dumps(self._save_config)
            # Save quantities in self:
            variables = self._resolved_save_variables.get(context.stage, ())
            self._save_checkpoint(cp_path, variables)
            if variables:
                log.info(f'  {cp_path.path} <- {", ".join(variables)}')
            # Recur down the hierarchy:
            for child_name in self.child_names:
                getattr(self, child_name).save_checkpoint(
                    cp_path.relative(child_name), context
                )

    def _save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        """Override to save required attributes and requested `variables` to `cp_path`.
        Input-equivalent quantities should be stored in `cp_path.attrs`, and these
        will be converted to keyword arguments when continuing from checkpoint.
        Datasets corresponding to `variables` should be stored within `cp_path`.
        """

    def add_child(
        self,
        attr_name: str,
        cls: Type[TreeNodeType],
        params: TreeNodeType | dict | str | None,
        checkpoint_in: CheckpointPath,
        attr_variant_name: str = "",
        **kwargs,
    ) -> None:
        """Construct child object `self`.`attr_name` of type `cls`.
        Specifically, construct object from `params` and `kwargs`
        if `params` is a dict, and just from `kwargs` if `params` is None.
        During construction, object and its children will load data from
        `checkpoint_in`, if it contains a loaded checkpoint file and any
        attrs in that location within the checkpoint will also be used as
        keyword arguments for construction (overridable by params, if present).
        Any '-' in the keys of `params` are replaced with '_' for convenience.
        Otherwise check that `params` is already of type `cls`, and if not,
        raise an error clearly stating the types `attr_name` can be.

        Optionally, `attr_variant_name` overrides `attr_name` used in the
        error, which may be useful when the same `attr_name` could be
        initialized by several versions eg. `kpoints` in :class:`Electrons`
        could be `k-mesh` (:class:`Kmesh`) or `k-path` (:class:`Kmesh`).
        For such cases, use `add_child_one_of` instead, which wraps `add_child`
        and handles the selection of which version of the child to use.
        This value is also stored as `variant_name` within the attribute.

        Finally, this routine supports a special case when `params` is str.
        In this case, `params` becomes a `dict` mapping that str to `{}`.
        This is a useful shortcut for a child which has one of many sub-objects.
        The str specifies the name of the sub-object with default parameters.
        The full dict version must be used instead to specify non-default values.
        Typically, the child will use `add_child_one_of` for its initialization.
        This is convenient to simplify syntax for geometry, thermostat etc.
        """
        if params is None:
            params = {}  # Logic below can focus on dict vs cls now.

        if isinstance(params, str):
            params = {params: {}}  # Shortcut for sub-object with default parameters.

        # Try all the valid possibilities:
        if isinstance(params, dict):
            params = key_cleanup(params)  # higher precedence
            if checkpoint_in:
                checkpoint_in = checkpoint_in.member(attr_name)  # traverse if present
                if checkpoint_in:
                    # Load attributes from checkpoint (lower precedence):
                    skip_attrs = cls._skip_checkpoint_attrs(checkpoint_in.attrs, params)
                    for cp_attr_name, cp_attr_value in checkpoint_in.attrs.items():
                        py_name = cp_attr_name.replace("-", "_")
                        if (cp_attr_name != "variant_name") and (
                            py_name not in skip_attrs
                        ):
                            params.setdefault(
                                py_name, CheckpointPath.decode_attr(cp_attr_value)
                            )
            result = cls(**kwargs, **params, checkpoint_in=checkpoint_in)
        elif isinstance(params, cls):
            result = params
        else:
            # Report error with canonicalized class name:
            module = cls.__module__
            module_elems = (
                []
                if module is None
                else ([elem for elem in module.split(".") if not elem.startswith("_")])
            )  # drop internal module names
            module_elems.append(cls.__qualname__)
            class_name = ".".join(module_elems)
            a_name = attr_variant_name if attr_variant_name else attr_name
            raise TypeError(f"{a_name} must be dict or {class_name}")

        # Add as an attribute and child in hierarchy:
        setattr(self, attr_name, result)
        self.child_names.append(attr_name)
        result.variant_name = attr_variant_name

    class ChildOptions:
        """Arguments to `qimpy.TreeNode.add_child`.
        Used to specify multiple option lists in `qimpy.TreeNode.add_child_one_of`.
        """

        def __init__(
            self,
            attr_variant_name: str,
            cls: Type[TreeNodeType],
            params: TreeNodeType | dict | None,
            **kwargs,
        ) -> None:
            self.attr_variant_name = attr_variant_name
            self.cls = cls
            self.params = params
            self.kwargs = kwargs

    def add_child_one_of(
        self,
        attr_name: str,
        checkpoint_in: CheckpointPath,
        *args: ChildOptions,
        have_default: bool,
    ) -> None:
        """Invoke `add_child` on one of several child options in `args`.
        At most one of the child options should have a `params` that is not None.
        If `have_default`, create child with the first class and default `params`.
        Otherwise, at least one of the child options should have a non-None `params`.

        If loading from `checkpoint_in`, this will search for attribute named
        `attr_name` in the checkpoint and use that to select the child if none
        are specified.  If parameters for a different child are specified,
        that takes precedence and checkpoint_in will be suppressed for that
        child's initialization (as the data within would be incompatible).
        """
        # Check checkpoint for child version it contains if any:
        variant_name = ""
        if cp_child := checkpoint_in.member(attr_name):
            variant_name = cp_child.attrs.get("variant_name", "")
        else:
            checkpoint_in = CheckpointPath()

        # Check argument list:
        arg_options = [arg for arg in args if (arg.params is not None)]
        if len(arg_options) > 1:
            arg_option_names = ", ".join(arg.attr_variant_name for arg in arg_options)
            raise ValueError(f"Cannot use more than one of {arg_option_names}")
        if not (arg_options or have_default or variant_name):
            arg_names = ", ".join(arg.attr_variant_name for arg in args)
            raise ValueError(f"At least one of {arg_names} must be specified")

        # Determine child based on arguments, checkpoint or default:
        if arg_options:
            arg_sel = arg_options[0]  # parameters explicitly specified
        elif checkpoint_in:
            for arg in args:
                if arg.attr_variant_name == variant_name:
                    arg_sel = arg  # version selected by checkpoint
                    break
            else:
                raise KeyError(f"{variant_name=} not recognized for {attr_name}")
        else:
            arg_sel = args[0]  # default

        # Prevent loading data from inconsistent checkpoint:
        if checkpoint_in and (arg_sel.attr_variant_name != variant_name):
            log.warning(
                f"Not loading {arg_sel.attr_variant_name} from checkpoint which"
                f" contains {variant_name} of {attr_name}."
            )
            checkpoint_in = CheckpointPath()

        self.add_child(
            attr_name,
            arg_sel.cls,
            arg_sel.params,
            checkpoint_in,
            arg_sel.attr_variant_name,
            **arg_sel.kwargs,
        )


def _normalize_save_config(
    save: Mapping[str, str | Sequence[str]] | str | None,
) -> dict[str, list[str]] | None:
    """Normalize `save` input mapping to `{stage: [entry, ...]}`."""
    if save is None:
        return None
    if isinstance(save, str):
        save = CheckpointPath.decode_attr(save)
    if not isinstance(save, Mapping):
        raise ValueError(
            "save must be a mapping from stage names to variable or group names"
        )
    normalized: dict[str, list[str]] = {}
    for stage, entries in save.items():
        if not isinstance(stage, str):
            raise ValueError(f"save stage key must be a string, got {stage!r}")
        if isinstance(entries, str):
            raw_entries = [entries]
        elif isinstance(entries, Sequence):
            raw_entries = [str(entry) for entry in entries]
        else:
            raise ValueError(
                f"save entries for stage '{stage}' must be a string or sequence, "
                f"got {entries!r}"
            )
        normalized[stage] = [
            (
                ("-" + e[1:].replace("-", "_"))
                if e.startswith("-")
                else e.replace("-", "_")
            )
            for e in raw_entries
        ]
    return normalized
