from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace

from mpi4py import MPI
import pytest
import torch

from qimpy import rc
from qimpy.compile import (
    compile as qimpy_compile,
    export_cache_bytes,
    fresh_cache_context,
    get_cache_path,
    get_cache_tag,
    get_compile_mode,
    get_default_cache_path,
    is_torch_compile,
    load_cache,
    merge_cache_blobs,
    save_cache,
    update_compile,
    write_cache_blob,
)
from qimpy.compile.warm_cache import (
    _dft_tasks,
    _fluid_tasks,
    _run_tasks,
    _transport_tasks,
    parse_scopes,
    warm_cache,
    warm_transport,
)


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


def test_count_cache_info_artifacts() -> None:
    """Verify artifact counting handles both CacheInfo.artifacts and 2.7 fields."""
    from qimpy.compile._cache import _count_cache_info_artifacts

    assert _count_cache_info_artifacts(None) == 0
    info_28 = SimpleNamespace(artifacts={"inductor": ["a", "b"], "aot": ["c"]})
    assert _count_cache_info_artifacts(info_28) == 3
    info_27 = SimpleNamespace(inductor_artifacts=["a", "b"], autotune_artifacts=["c"])
    assert _count_cache_info_artifacts(info_27) == 3


def test_parse_scopes() -> None:
    """Verify warm-up scope parsing defaults, expansion, and validation."""
    assert parse_scopes(None) == ["dft", "fluid"]
    assert parse_scopes(["dft,transport", "fluid"]) == ["dft", "transport", "fluid"]
    assert parse_scopes(["all"]) == ["dft", "fluid", "transport"]
    assert parse_scopes(["transport", "all"]) == ["transport", "dft", "fluid"]
    with pytest.raises(ValueError, match="Unknown warm-up scope"):
        parse_scopes(["unknown"])


def test_warm_tasks_and_progress(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `(x/N)` task progress formatting and eager execution across scopes."""
    try:
        monkeypatch.setenv("QIMPY_COMPILE_MODE", "eager")
        update_compile(rc.device, rc.use_accelerator)
        tasks = [
            *_dft_tasks(rc.device),
            *_fluid_tasks(rc.device),
            *_transport_tasks(rc.device),
        ]
        n_calls = _run_tasks(tasks, verbose=True)
        assert n_calls == 88 + 8 + 2
        out = capsys.readouterr().out
        assert f"(1/{len(tasks)}) DFT XC: lda.ke_tf..." in out
        assert f"({len(tasks)}/{len(tasks)}) Transport: EMField Advect..." in out
    finally:
        monkeypatch.delenv("QIMPY_COMPILE_MODE", raising=False)
        update_compile(rc.device, rc.use_accelerator)


def test_merge_cache_blobs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify merge_cache_blobs combines and deduplicates serialized artifacts."""
    shared_dir = Path(rc.comm.bcast(str(tmp_path) if rc.is_head else "", root=0))
    merged_file = shared_dir / "merged_cache.bin"
    comm_node = rc.comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        monkeypatch.setenv("QIMPY_COMPILE_MODE", "default")
        monkeypatch.setenv("QIMPY_COMPILE_CACHE", str(merged_file))
        update_compile(rc.device, rc.use_accelerator)
        if not is_torch_compile() or not hasattr(
            torch.compiler, "save_cache_artifacts"
        ):
            pytest.skip("torch.compile artifact caching unavailable")

        if rc.is_head:
            monkeypatch.setenv(
                "TORCHINDUCTOR_CACHE_DIR", str(shared_dir / "inductor_merge")
            )
            with fresh_cache_context():
                from qimpy.dft.electrons.xc import lda

                fn_lda = lda.ke_tf()
                n = torch.full((1, 4, 4, 4), 0.25, dtype=torch.double, device=rc.device)
                z = torch.tensor(0.0, device=rc.device)
                fn_lda(n, z, z, z, False)
                blob_a, count_a = export_cache_bytes()

            with fresh_cache_context():
                warm_transport(rc.device, verbose=False)
                blob_b, count_b = export_cache_bytes()

            merged_pair, count_pair = merge_cache_blobs([blob_a, blob_b])
            merged, count_merged = merge_cache_blobs([blob_a, blob_b, blob_a])
            assert count_a > 0 and count_b > 0
            assert count_merged == count_pair >= max(count_a, count_b)
            assert merged == merged_pair
            write_cache_blob(merged_file, merged)
        rc.comm.Barrier()

        monkeypatch.setenv(
            "TORCHINDUCTOR_CACHE_DIR", str(shared_dir / f"inductor_merged_{rc.i_proc}")
        )
        assert load_cache(rc.comm, comm_node, rc.device, rc.use_accelerator)
    finally:
        comm_node.Free()
        monkeypatch.delenv("QIMPY_COMPILE_MODE", raising=False)
        monkeypatch.delenv("QIMPY_COMPILE_CACHE", raising=False)
        monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
        update_compile(rc.device, rc.use_accelerator)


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
            with fresh_cache_context():
                torch.compiler.reset()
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

        # Also test warm_cache end-to-end across all active MPI ranks:
        e2e_file = shared_dir / "warm_cache_e2e.bin"
        _, n_bytes, n_artifacts = warm_cache(["transport"], e2e_file)
        assert n_bytes > 0 and n_artifacts > 0
        if rc.is_head:
            assert e2e_file.is_file()
    finally:
        comm_node.Free()
        monkeypatch.delenv("QIMPY_COMPILE_MODE", raising=False)
        monkeypatch.delenv("QIMPY_COMPILE_CACHE", raising=False)
        monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
        update_compile(rc.device, rc.use_accelerator)
