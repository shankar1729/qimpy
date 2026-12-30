from __future__ import annotations
from pathlib import Path

from mpi4py import MPI
import pytest
import torch

from qimpy import rc
from qimpy.compile import (
    compile as qimpy_compile,
    get_cache_path,
    get_cache_tag,
    get_compile_mode,
    get_default_cache_path,
    is_torch_compile,
    load_cache,
    save_cache,
    update_compile,
)
from qimpy.compile.warm_cache import parse_scopes, warm_transport


def test_compile_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QIMPY_COMPILE_MODE switches backend and keeps rc.compile synced."""
    fn = lambda x: x + 1.0  # noqa: E731
    try:
        for disabled in ("", "none", "eager", "0", "false"):
            monkeypatch.setenv("QIMPY_COMPILE_MODE", disabled)
            update_compile(rc.device, rc.use_accelerator)
            assert get_compile_mode() == "eager"
            assert not is_torch_compile()
            assert rc.compile is qimpy_compile
            assert rc.compile(fn) is fn

        monkeypatch.setenv("QIMPY_COMPILE_MODE", "default")
        update_compile(rc.device, rc.use_accelerator)
        assert get_compile_mode() == "default"
        assert is_torch_compile()
    finally:
        monkeypatch.delenv("QIMPY_COMPILE_MODE", raising=False)
        update_compile(rc.device, rc.use_accelerator)


def test_cache_tag_and_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify cache tag formatting and QIMPY_COMPILE_CACHE overrides."""
    try:
        monkeypatch.setenv("QIMPY_COMPILE_MODE", "default")
        update_compile(torch.device("cpu"), False)
        tag = get_cache_tag(torch.device("cpu"), False)
        assert tag.startswith("cpu_default_torch")

        monkeypatch.delenv("QIMPY_COMPILE_CACHE", raising=False)
        default_path = get_default_cache_path(torch.device("cpu"), False)
        assert get_cache_path(torch.device("cpu"), False) == default_path
        assert default_path.name == f"{tag}.bin"

        for disabled in ("", "0", "false", "none", "off"):
            monkeypatch.setenv("QIMPY_COMPILE_CACHE", disabled)
            assert get_cache_path(torch.device("cpu"), False) is None

        custom = tmp_path / "custom_cache.bin"
        monkeypatch.setenv("QIMPY_COMPILE_CACHE", str(custom))
        assert get_cache_path(torch.device("cpu"), False) == custom
    finally:
        monkeypatch.delenv("QIMPY_COMPILE_MODE", raising=False)
        monkeypatch.delenv("QIMPY_COMPILE_CACHE", raising=False)
        update_compile(rc.device, rc.use_accelerator)


def test_parse_scopes() -> None:
    """Verify warm-up scope parsing defaults, expansion, and validation."""
    assert parse_scopes(None) == ["dft", "fluid"]
    assert parse_scopes(["dft,transport", "fluid"]) == ["dft", "transport", "fluid"]
    assert parse_scopes(["all"]) == ["dft", "fluid", "transport"]
    assert parse_scopes(["transport", "all"]) == ["transport", "dft", "fluid"]
    with pytest.raises(ValueError, match="Unknown warm-up scope"):
        parse_scopes(["unknown"])


def test_save_and_load_cache_mpi(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify save_cache + MPI-broadcast load_cache round-trip safely."""
    shared_dir = Path(rc.comm.bcast(str(tmp_path) if rc.is_head else "", root=0))
    cache_file = shared_dir / "qimpy_test_cache.bin"
    comm_node = rc.comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        monkeypatch.setenv("QIMPY_COMPILE_MODE", "default")
        monkeypatch.setenv("QIMPY_COMPILE_CACHE", str(cache_file))
        update_compile(rc.device, rc.use_accelerator)
        if not is_torch_compile() or not hasattr(
            torch.compiler, "save_cache_artifacts"
        ):
            pytest.skip("torch.compile artifact caching unavailable")

        # Missing cache file should cleanly return False without errors:
        assert not load_cache(rc.comm, comm_node, rc.device, rc.use_accelerator)

        # Warm minimal transport kernel on rank 0 and persist atomically:
        if rc.is_head:
            inductor_tmp = shared_dir / "inductor_save"
            monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(inductor_tmp))
            warm_transport(rc.device, verbose=False)
            n_bytes, n_artifacts = save_cache(cache_file)
            assert n_bytes > 0
            assert n_artifacts > 0
        rc.comm.Barrier()

        # Load on all ranks (rank 0 reads once, broadcasts, node heads unpack):
        monkeypatch.setenv(
            "TORCHINDUCTOR_CACHE_DIR", str(shared_dir / f"inductor_load_{rc.i_proc}")
        )
        assert load_cache(rc.comm, comm_node, rc.device, rc.use_accelerator)
    finally:
        comm_node.Free()
        monkeypatch.delenv("QIMPY_COMPILE_MODE", raising=False)
        monkeypatch.delenv("QIMPY_COMPILE_CACHE", raising=False)
        monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
        update_compile(rc.device, rc.use_accelerator)
