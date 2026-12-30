import torch
import pytest

from qimpy import rc
from qimpy.io import log_config
from .quintic_spline import get_coeff, evaluate, Interpolator


def get_test_data():
    def f_test(x):
        """Non-trivial test function with correct symmetries"""
        return torch.exp(-torch.sin(0.01 * x * x)) * torch.cos(0.1 * x)

    def f_test_prime(x):
        """Analytical derivative of above."""
        return -torch.exp(-torch.sin(0.01 * x * x)) * (
            torch.sin(0.1 * x) * 0.1
            + torch.cos(0.01 * x * x) * 0.02 * x * torch.cos(0.1 * x)
        )

    dx = 0.1
    x = torch.arange(0.0, 40.0, dx, device=rc.device)
    x_fine = torch.linspace(x.min(), x.max() - 1e-6 * dx, 2001, device=rc.device)
    y = f_test(x)
    y_fine = f_test(x_fine)
    y_prime_fine = f_test_prime(x_fine)
    y_coeff = get_coeff(y)  # blip coefficients
    return dx, x_fine, y_fine, y_prime_fine, y_coeff


@pytest.mark.mpi_skip
def test_interpolator():
    dx, x_fine, y_fine, y_prime_fine, y_coeff = get_test_data()
    assert (y_fine - Interpolator(x_fine, dx, 0)(y_coeff)).norm() < dx**4
    assert (y_prime_fine - Interpolator(x_fine, dx, 1)(y_coeff)).norm() < dx**3

    # Verify batched / strided coefficient slices and adjoint gradient:
    n_c = len(y_coeff)
    rng = torch.Generator(device=rc.device).manual_seed(0)
    full_coeff = torch.randn((n_c, 7), generator=rng, device=rc.device)
    for cols in (slice(2, 3), slice(1, 5)):
        strided = full_coeff[:, cols]
        assert not strided.is_contiguous()
        interp = Interpolator(x_fine, dx, 0, need_grad=True)
        val_strided = interp(strided)
        val_contig = interp(strided.contiguous())
        assert torch.allclose(val_strided, val_contig, atol=1e-14)
        w = torch.randn_like(val_strided)
        grad_w = interp.grad(w)
        assert torch.allclose(
            (val_strided * w).sum(),
            (strided[: grad_w.shape[0]] * grad_w).sum(),
            atol=1e-12,
        )

    # Verify direct evaluate() matches Interpolator for 1D and batched coefficients:
    for deriv in range(5):
        assert torch.allclose(
            evaluate(x_fine, dx, y_coeff, deriv),
            Interpolator(x_fine, dx, deriv)(y_coeff),
            rtol=1e-11,
            atol=1e-10,
        )
        assert torch.allclose(
            evaluate(x_fine, dx, full_coeff[:, 1:4], deriv),
            Interpolator(x_fine, dx, deriv)(full_coeff[:, 1:4]),
            rtol=1e-11,
            atol=1e-10,
        )

    # Verify fused multi-derivative evaluate() matches single-derivative calls:
    v0, v1, v2 = evaluate(x_fine, dx, y_coeff, (0, 1, 2))
    assert torch.allclose(v0, evaluate(x_fine, dx, y_coeff, 0), atol=1e-15)
    assert torch.allclose(v1, evaluate(x_fine, dx, y_coeff, 1), atol=1e-15)
    assert torch.allclose(v2, evaluate(x_fine, dx, y_coeff, 2), atol=1e-15)
    bv0, bv1 = evaluate(x_fine, dx, full_coeff[:, 1:4], (0, 1))
    assert torch.allclose(bv0, evaluate(x_fine, dx, full_coeff[:, 1:4], 0), atol=1e-15)
    assert torch.allclose(bv1, evaluate(x_fine, dx, full_coeff[:, 1:4], 1), atol=1e-15)

    # Verify odd left-boundary extension on antisymmetric smooth function:
    x_odd = torch.arange(0.0, 20.0, dx, device=rc.device)
    x_odd_fine = torch.linspace(0.0, x_odd.max() - 1e-6 * dx, 1001, device=rc.device)
    y_odd = torch.sin(0.2 * x_odd) * torch.exp(-0.01 * x_odd * x_odd)
    y_odd_fine = torch.sin(0.2 * x_odd_fine) * torch.exp(
        -0.01 * x_odd_fine * x_odd_fine
    )
    y_odd_p_fine = (
        0.2 * torch.cos(0.2 * x_odd_fine)
        - 0.02 * x_odd_fine * torch.sin(0.2 * x_odd_fine)
    ) * torch.exp(-0.01 * x_odd_fine * x_odd_fine)
    y_odd_coeff = get_coeff(y_odd, odd=True)
    assert torch.allclose(y_odd_coeff[:2], -y_odd_coeff[3:5].flip(0), atol=1e-14)
    assert (y_odd_fine - evaluate(x_odd_fine, dx, y_odd_coeff, 0)).norm() < dx**4
    assert (y_odd_p_fine - evaluate(x_odd_fine, dx, y_odd_coeff, 1)).norm() < dx**3


def main():
    """Run test and additionally plot for visual inspection."""
    import matplotlib.pyplot as plt

    log_config()
    rc.init()

    # Plot a single blip function for testing:
    plt.figure()
    coeff = torch.zeros(12)
    coeff[5] = 1
    t = torch.linspace(0.0, 12.0, 101, device=rc.device)
    for deriv in range(5):
        plt.plot(
            t.to(rc.cpu),
            Interpolator(t, 2.0, deriv)(coeff).to(rc.cpu),
            label=f"Deriv: {deriv}",
        )
    plt.axhline(0, color="k", ls="dotted")
    plt.legend()

    # Generate test data:
    dx, x_fine, y_fine, y_prime_fine, y_coeff = get_test_data()

    # Plot results:
    plt.figure()
    plt.plot(
        x_fine.to(rc.cpu),
        y_fine.to(rc.cpu),
        "k--",
        label="Reference data",
        zorder=10,
    )
    plt.plot(
        x_fine.to(rc.cpu),
        y_prime_fine.to(rc.cpu),
        "k:",
        label="Reference derivative",
        zorder=10,
    )
    for deriv in range(5):
        plt.plot(
            x_fine.to(rc.cpu),
            Interpolator(x_fine, dx, deriv)(y_coeff).to(rc.cpu),
            label=f"Interpolant (deriv: {deriv})",
            lw=3,
        )
    plt.axhline(0, color="k", ls="dotted")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
