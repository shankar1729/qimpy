from pathlib import Path
import pytest

from qimpy.io import Unit, dict as qdict, yaml as qyaml


def test_flatten_unflatten_empty_dicts() -> None:
    """Verify `flatten` and `unflatten` preserve empty nested dicts."""
    sample = {"a": {"b": 1, "empty": {}}, "top_empty": {}}
    flat = qdict.flatten(sample)
    assert flat == {("a", "b"): 1, ("a", "empty"): {}, ("top_empty",): {}}
    assert qdict.unflatten(flat) == sample


def test_merge_preserves_empty_dicts_and_overrides() -> None:
    """Verify `merge` preserves empty sub-dicts and handles mixed type overrides."""
    base = {
        "fluid": {"linear": {"screening-length": 5.74}},
        "a": "scalar",
        "b": {"x": 1},
    }
    override = {"fluid": {"linear": {"GLSSA13": {}}}, "a": {"y": 2}, "b": "scalar"}
    merged = qdict.merge([base, override])
    assert merged == {
        "fluid": {"linear": {"screening-length": 5.74, "GLSSA13": {}}},
        "a": {"y": 2},
        "b": "scalar",
    }
    # Merging an empty dict over a populated one preserves existing keys:
    assert qdict.merge([{"a": {"x": 1}}, {"a": {}}]) == {"a": {"x": 1}}

    # match_hyphens merges '-' and '_' spellings cleanly in place:
    hyphen_merged = qdict.merge(
        [
            {"electrons": {"k-mesh": {"size": [4, 4, 4]}}},
            {"electrons": {"k_mesh": {"size": [8, 8, 8]}, "save": {"end": ["-C"]}}},
        ],
        match_hyphens=True,
    )
    assert hyphen_merged == {
        "electrons": {"k-mesh": {"size": [8, 8, 8]}, "save": {"end": ["-C"]}}
    }


def test_parse_overrides_and_load_cli_input(tmp_path: Path) -> None:
    """Verify `--override` parsing (paths, YAML dicts, units, errors) and CLI loading."""
    parsed = qyaml.parse_overrides(
        [
            "geometry.relax.n-iterations=20",
            "electrons/save/end=[-C]",
            "fluid.T=300 K",
            "{lattice: {movable: true}, electrons: {k-mesh: null}}",
        ]
    )
    assert parsed["geometry"] == {"relax": {"n-iterations": 20}}
    assert parsed["electrons"] == {"save": {"end": ["-C"]}, "k-mesh": None}
    assert parsed["fluid"] == {"T": Unit(300.0, "K")}
    assert parsed["lattice"] == {"movable": True}

    with pytest.raises(ValueError, match="Invalid override"):
        qyaml.parse_overrides(["not_a_key_val_or_mapping"])
    with pytest.raises(ValueError, match="Invalid override key path"):
        qyaml.parse_overrides(["a..b=1"])

    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text(
        "electrons:\n  k-mesh:\n    size: [4, 4, 4]\ngeometry:\n  relax:\n    n-iterations: 3\n"
    )
    yaml_file = tmp_path / "calc.yaml"
    yaml_file.write_text(
        f"include: {base_yaml}\n"
        "lattice:\n  movable: yes\n"
        "electrons:\n  k_mesh: null\n"
    )
    loaded_yaml = qyaml.load_cli_input(
        str(yaml_file),
        ["geometry.relax.n_iterations=20", "fluid.T=298 K", "checkpoint=custom.h5"],
    )
    assert loaded_yaml["electrons"] == {"k-mesh": None}
    assert loaded_yaml["geometry"] == {"relax": {"n-iterations": 20}}
    assert loaded_yaml["fluid"]["T"] == pytest.approx(float(Unit(298.0, "K")))
    assert loaded_yaml["checkpoint"] == "custom.h5"

    loaded_h5 = qyaml.load_cli_input(
        str(tmp_path / "calc.h5"),
        ["geometry.relax.n-iterations=25", "checkpoint=ext.h5"],
    )
    assert loaded_h5 == {
        "checkpoint_in": str(tmp_path / "calc.h5"),
        "geometry": {"relax": {"n-iterations": 25}},
        "checkpoint": "ext.h5",
    }
