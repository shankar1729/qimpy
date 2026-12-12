import numpy as np
import torch
import pytest
from scipy.special import spherical_jn

from qimpy import rc, log
from qimpy.io import log_config
from . import special


@pytest.mark.mpi_skip
def test_jl(plt=None):
    x = np.logspace(-3, 3, 6000)
    l_max = 6
    jl_ref = [spherical_jn(l, x) / (x**l) for l in range(l_max + 1)]
    jl_test = rc.to_np(special.jl_by_xl(l_max, rc.from_np(x)))
    err_mean_all = 0.0
    err_max_all = 0.0
    for l in range(l_max + 1):
        err_scale = np.maximum(x ** (l + 1), 1)  # to match forms near 0 and infty
        err = np.abs(jl_test[l] - jl_ref[l]) * err_scale
        err_mean = err.mean()
        err_max = err.max()
        if plt is not None:
            plt.plot(x, err, label=f"l = {l}")
            log.info(f"l: {l}  ErrMean: {err_mean:.3e}  ErrMax: {err_max:.3e}")
        err_mean_all += err_mean / (l_max + 1)
        err_max_all = max(err_max_all, err_max)
    log.info(f"l<={l_max}  ErrMean: {err_mean_all:.3e}  ErrMax: {err_max_all:.3e}")
    assert err_mean_all <= 1e-16
    assert err_max_all <= 2e-15


@pytest.mark.mpi_skip
def test_erf_by_x_prime_by_x(plt=None):
    x = torch.logspace(-5, -4, 1000, device=rc.device)
    ref = ((2.0 / np.sqrt(np.pi)) * x * (-(x**2)).exp() - torch.special.erf(x)) / (x**3)
    test = special.erf_by_x_prime_by_x(x)
    err_scale = x.square().clip(max=1)  # always used multiplied by x^2
    err = (test - ref).abs() * err_scale
    if plt is not None:
        plt.plot(rc.to_np(x), rc.to_np(err), label="(1/$x$) d(erf($x$)/$x$)/d$x$")
    assert torch.all(err < 3e-16)


@pytest.mark.mpi_skip
def test_expm1_by_x_prime(plt=None):
    x = torch.logspace(-5, -4, 1000, device=rc.device)
    ref = (torch.exp(x) * x - torch.expm1(x)) / x.square()
    test = special.expm1_by_x_prime(x)
    err_scale = x.abs().clip(max=1)  # always used multiplied by x
    err = (test - ref).abs() * err_scale
    if plt is not None:
        plt.plot(rc.to_np(x), rc.to_np(err), label="d((exp($x$)-1)/$x$)/d$x$")
    assert torch.all(err < 3e-16)


def main():
    import matplotlib.pyplot as plt

    log_config()
    rc.init()
    test_jl(plt)
    test_erf_by_x_prime_by_x(plt)
    test_expm1_by_x_prime(plt)
    plt.xscale("log")
    plt.yscale("log")
    plt.ylim(1e-17, None)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
