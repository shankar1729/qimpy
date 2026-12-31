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


def test_compile_domain_and_reps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify auto defaults by reps and per-domain QIMPY_COMPILE_MODE_<DOMAIN>."""
    domain_vars = (
        "QIMPY_COMPILE_MODE",
        "QIMPY_COMPILE_MODE_XC",
        "QIMPY_COMPILE_MODE_FLUID",
    )
    try:
        # In auto mode, low reps uses jit-script (or eager) while high reps uses
        # the full auto backend (identical to domain="", reps="high").
        monkeypatch.setenv("QIMPY_COMPILE_MODE", "auto")
        monkeypatch.delenv("QIMPY_COMPILE_MODE_XC", raising=False)
        monkeypatch.delenv("QIMPY_COMPILE_MODE_FLUID", raising=False)
        update_compile(rc.device, rc.use_accelerator)
        assert get_compile_mode("xc", reps="low") in ("jit-script", "eager")
        assert not is_torch_compile("xc", reps="low")
        high_mode = get_compile_mode()
        assert get_compile_mode("fluid", reps="high") == high_mode
        assert is_torch_compile("fluid", reps="high") == is_torch_compile()

        # Domain override takes precedence over top-level QIMPY_COMPILE_MODE.
        monkeypatch.setenv("QIMPY_COMPILE_MODE", "eager")
        monkeypatch.setenv("QIMPY_COMPILE_MODE_XC", "auto")
        update_compile(rc.device, rc.use_accelerator)
        assert get_compile_mode() == "eager"
        assert get_compile_mode("fluid", reps="high") == "eager"
        assert get_compile_mode("xc", reps="low") in ("jit-script", "eager")

        # Top-level explicit mode applies unless overridden for that domain.
        monkeypatch.setenv("QIMPY_COMPILE_MODE", "default")
        monkeypatch.delenv("QIMPY_COMPILE_MODE_XC", raising=False)
        monkeypatch.setenv("QIMPY_COMPILE_MODE_FLUID", "jit-script")
        update_compile(rc.device, rc.use_accelerator)
        assert get_compile_mode("xc", reps="low") == "default"
        assert is_torch_compile("xc", reps="low")
        assert get_compile_mode("fluid", reps="high") in ("jit-script", "eager")

        fn = rc.compile(_add_one, domain="xc", reps="low")
        assert torch.isclose(fn(torch.tensor(2.0)), torch.tensor(3.0))

        with pytest.raises(ValueError, match="Unknown compile reps"):
            get_compile_mode("xc", reps="medium")  # type: ignore[arg-type]
    finally:
        for var in domain_vars:
            monkeypatch.delenv(var, raising=False)
        update_compile(rc.device, rc.use_accelerator)
