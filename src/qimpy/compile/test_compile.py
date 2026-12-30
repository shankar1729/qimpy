from __future__ import annotations

import pytest
import torch

from qimpy import rc
from qimpy.compile import (
    compile as qimpy_compile,
    get_compile_mode,
    is_torch_compile,
    update_compile,
)


def _add_one(x: torch.Tensor) -> torch.Tensor:
    return x + 1.0


def test_compile_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QIMPY_COMPILE_MODE switches backend and keeps rc.compile synced."""
    try:
        for disabled in ("", "none", "eager", "0", "false"):
            monkeypatch.setenv("QIMPY_COMPILE_MODE", disabled)
            update_compile(rc.device, rc.use_accelerator)
            assert get_compile_mode() == "eager"
            assert not is_torch_compile()
            assert rc.compile is qimpy_compile
            assert rc.compile(_add_one) is _add_one

        monkeypatch.setenv("QIMPY_COMPILE_MODE", "jit-script")
        update_compile(rc.device, rc.use_accelerator)
        assert get_compile_mode() in ("jit-script", "eager")
        assert not is_torch_compile()
        assert torch.isclose(rc.compile(_add_one)(torch.tensor(2.0)), torch.tensor(3.0))

        monkeypatch.setenv("QIMPY_COMPILE_MODE", "default")
        update_compile(rc.device, rc.use_accelerator)
        assert get_compile_mode() == "default"
        assert is_torch_compile()
    finally:
        monkeypatch.delenv("QIMPY_COMPILE_MODE", raising=False)
        update_compile(rc.device, rc.use_accelerator)
