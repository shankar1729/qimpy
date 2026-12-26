from qimpy.io import dict as qdict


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
