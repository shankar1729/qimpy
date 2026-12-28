import argparse

import torch
import numpy as np

from qimpy import rc, log
from qimpy.io import log_config
from qimpy.mpi import ProcessGrid
from qimpy.transport.material import fermi
from qimpy.transport.material.single_band import SingleBand


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize SingleBand e-e scattering rates with optional Fermi drift."
    )
    parser.add_argument(
        "--v-drift",
        type=float,
        default=0.0,
        help="Drift velocity along +kx as a fraction of vF (|v_drift| < 1).",
    )
    parser.add_argument(
        "--kmesh",
        type=int,
        default=1200,
        help="Uniform k-mesh size N along kx and ky (N x N x 1).",
    )
    parser.add_argument(
        "--n-angle-bins",
        type=int,
        default=12,
        help="Number of angular bins for direction-dependent rate analysis.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=32,
        help="Real-space block size in Scatter.rho_dot.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="",
        help="Optional filename prefix to save figures as PDFs instead of blocking.",
    )
    return parser.parse_args()


def visualize_scatter(args: argparse.Namespace) -> None:
    if abs(args.v_drift) >= 1.0:
        raise ValueError(
            f"|v_drift| must be < 1 for linear dispersion, got {args.v_drift}"
        )

    process_grid = ProcessGrid("rk", (-1, 1))
    vF = 0.375  # Graphene Fermi velocity
    mu = 0.01  # ~ 0.3 eV
    T = 0.0002  # ~ 60 K
    nT_core = 5.0
    # Expand bare-energy k-point window so |E_tilted - mu| <= nT_core * T is complete
    # at every angle around the tilted Fermi surface:
    nT_above = ((mu + nT_core * T) / (1.0 - abs(args.v_drift)) - mu) / T
    nT_below = (mu - (mu - nT_core * T) / (1.0 + abs(args.v_drift))) / T

    material = SingleBand(
        process_grid=process_grid,
        lattice=dict(
            periodic=[True, True, False], system=dict(name="hexagonal", a=4.651, c=15)
        ),
        kmesh=[args.kmesh, args.kmesh, 1],
        mu=mu,
        T=T,
        nT_below=nT_below,
        nT_above=nT_above,
        v=vF,
        scatter=dict(
            dE=0.00005, epsilon_bg=1.0, lambda_D=10.0, block_size=args.block_size
        ),
    )

    # Background Fermi distribution, optionally tilted by drift velocity u = v_drift * vF x_hat:
    k_cart = material.k @ material.lattice.Gbasis.T
    E = material.E.flatten()
    u_x = args.v_drift * vF
    E_tilted = E - u_x * k_cart[:, 0]
    f0 = fermi(E_tilted, mu, T)
    f0_dot = material.rho_dot(f0[None, :], 0.0)[0]

    # Create single-carrier perturbations at each k:
    f = f0.tile((len(f0), 1))
    df = torch.where(f0 < 0.5, +0.01, -0.01)
    f += torch.diag(df)

    # Compute linearized rate of change of occupations and various moments:
    f_dot_lin = material.rho_dot(f, 0.0) - f0_dot
    tau_inv_ee = -torch.diag(f_dot_lin) / df
    N_dot = f_dot_lin.sum(dim=1).abs().sum().item()
    E_dot = (f_dot_lin @ E).abs().sum().item()
    k_dot = (f_dot_lin @ material.k).norm(dim=-1).sum().item()

    # Report background steady-state quality and conservation accuracy:
    rate_scale = tau_inv_ee.abs().max().item()
    log.info(
        f"Background steady-state residual: {f0_dot.abs().max().item() / rate_scale:.3e}"
    )
    f_dot_sum = torch.diag(f_dot_lin).abs().sum().item()  # typical scale for rates
    N_dot_ref = f0.sum().item() * f_dot_sum  # characteristic number rate scale
    E_dot_ref = N_dot_ref * T  # corresponding energy scale
    k_dot_ref = N_dot_ref * (mu / vF)  # corresponding momentum scale
    log.info(f"Number conservation accuracy: {N_dot / N_dot_ref:.3e}")
    log.info(f"Energy conservation accuracy: {E_dot / E_dot_ref:.3e}")
    log.info(f"Momentum conservation accuracy: {k_dot / k_dot_ref:.3e}")

    # Plot carrier scattering rate vs tilted quasiparticle energy (and direction if drifted):
    from matplotlib import pyplot as plt

    kx, ky, _ = rc.to_np(k_cart).T
    theta = np.arctan2(ky, kx)
    cos_th = np.cos(theta)
    Ediff = rc.to_np(E_tilted - mu)
    tau_inv_np = rc.to_np(tau_inv_ee).flatten()
    core = np.abs(Ediff) <= nT_core * T

    Ediff_core = Ediff[core]
    tau_core = tau_inv_np[core]
    quadratic_model = Ediff_core**2 + (np.pi * T) ** 2
    D_ee = np.linalg.lstsq(quadratic_model[:, None], tau_core, rcond=None)[0][0]
    log.info(f"Overall lifetime fit parameter, D_ee = {D_ee:.3e}")

    E_plot = np.linspace(Ediff_core.min(), Ediff_core.max(), 200)
    fit_curve = D_ee * (E_plot**2 + (np.pi * T) ** 2)
    xlabel = r"$E - \mathbf{u}\cdot\mathbf{k} - \mu$" if args.v_drift else r"$E - \mu$"

    if args.v_drift == 0.0:
        fig1, ax1 = plt.subplots()
        ax1.scatter(Ediff_core, tau_core, marker="+", label="single_band.Scatter")
        ax1.plot(
            E_plot,
            fit_curve,
            label=rf"Isotropic fit, $D_{{ee}} = {D_ee:.2e}$",
        )
        ax1.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax1.set_xlabel(xlabel)
        ax1.set_ylabel(r"$\tau_{ee}^{-1}$")
        ax1.set_ylim(0, None)
        ax1.legend()
        fig1.tight_layout()
    else:
        fig, (ax_e, ax_ang) = plt.subplots(1, 2, figsize=(12, 4.8))
        sc = ax_e.scatter(
            Ediff_core,
            tau_core,
            c=cos_th[core],
            cmap="coolwarm",
            s=18,
            alpha=0.85,
            label="single_band.Scatter",
        )
        fig.colorbar(
            sc, ax=ax_e, label=r"$\cos\theta$ ($\hat{\mathbf{k}}\cdot\hat{\mathbf{u}}$)"
        )
        ax_e.plot(
            E_plot,
            fit_curve,
            "k--",
            lw=1.5,
            label=rf"Isotropic fit, $D_{{ee}} = {D_ee:.2e}$",
        )
        ax_e.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax_e.set_xlabel(xlabel)
        ax_e.set_ylabel(r"$\tau_{ee}^{-1}$")
        ax_e.set_ylim(0, None)
        ax_e.set_title(rf"Energy dependence ($u/v_F = {args.v_drift:+.3f}$)")
        ax_e.legend()

        # Angular bin fits for D_ee(theta) and Fermi-surface scattering rate:
        bin_edges = np.linspace(-np.pi, np.pi, args.n_angle_bins + 1)
        theta_centers, D_bins, fs_rates = [], [], []
        theta_core = theta[core]
        for th_lo, th_hi in zip(bin_edges[:-1], bin_edges[1:]):
            in_bin = (theta_core >= th_lo) & (theta_core < th_hi)
            if not np.any(in_bin):
                continue
            q_bin = Ediff_core[in_bin] ** 2 + (np.pi * T) ** 2
            D_bin = np.linalg.lstsq(q_bin[:, None], tau_core[in_bin], rcond=None)[0][0]
            near_fs = in_bin & (np.abs(Ediff_core) <= 0.75 * T)
            fs_rate = np.mean(tau_core[near_fs]) if np.any(near_fs) else np.nan
            theta_centers.append(0.5 * (th_lo + th_hi) * 180.0 / np.pi)
            D_bins.append(D_bin)
            fs_rates.append(fs_rate)
        theta_centers = np.array(theta_centers)
        D_bins = np.array(D_bins)
        fs_rates = np.array(fs_rates)

        ax_ang.plot(
            theta_centers, D_bins / D_ee, "o-", label=r"$D_{ee}(\theta) / D_{ee}$"
        )
        ax_ang.plot(
            theta_centers,
            fs_rates / (D_ee * (np.pi * T) ** 2),
            "s--",
            label=r"$\tau_{ee}^{-1}(\mathrm{FS}, \theta) / [D_{ee}(\pi T)^2]$",
        )
        ax_ang.axhline(1.0, color="k", ls=":", lw=1.0)
        ax_ang.set_xlabel(r"$\theta$ [deg] (relative to drift $\mathbf{u}$)")
        ax_ang.set_ylabel("Normalized scattering rate")
        ax_ang.set_xlim(-180, 180)
        ax_ang.set_title("Angular anisotropy")
        ax_ang.legend()
        fig.tight_layout()

    # Spatial/k-space visualization:
    i_k = int(
        torch.argmax(
            (E_tilted - mu).abs() * torch.tensor(core, device=rc.device)
        ).item()
    )
    f_dot_i = rc.to_np(f_dot_lin[i_k])
    f_dot_i[i_k] = 0.0
    cmax = np.max(np.abs(f_dot_i))

    if args.v_drift == 0.0:
        fig2, ax2 = plt.subplots()
        sc2 = ax2.scatter(kx, ky, c=f_dot_i, cmap="RdBu", vmin=-cmax, vmax=cmax)
        fig2.colorbar(sc2, ax=ax2, label="df/dt")
        ax2.scatter(kx[i_k], ky[i_k], marker="+", color="k")
        ax2.set_aspect("equal")
        fig2.tight_layout()
    else:
        fig2, (ax_df, ax_tau) = plt.subplots(1, 2, figsize=(11.5, 4.8))
        sc_df = ax_df.scatter(
            kx, ky, c=f_dot_i, cmap="RdBu", vmin=-cmax, vmax=cmax, s=14
        )
        fig2.colorbar(sc_df, ax=ax_df, label="df/dt")
        ax_df.scatter(kx[i_k], ky[i_k], marker="+", color="k")
        ax_df.set_aspect("equal")
        ax_df.set_xlabel(r"$k_x$")
        ax_df.set_ylabel(r"$k_y$")
        ax_df.set_title("Single-carrier scattering kernel df/dt")

        sc_tau = ax_tau.scatter(kx[core], ky[core], c=tau_core, cmap="viridis", s=16)
        fig2.colorbar(sc_tau, ax=ax_tau, label=r"$\tau_{ee}^{-1}$")
        ax_tau.set_aspect("equal")
        ax_tau.set_xlabel(r"$k_x$")
        ax_tau.set_ylabel(r"$k_y$")
        ax_tau.set_title(
            rf"$\tau_{{ee}}^{{-1}}(\mathbf{{k}})$ ($u/v_F = {args.v_drift:+.3f}$)"
        )
        fig2.tight_layout()

    if args.save:
        for i_fig, num in enumerate(plt.get_fignums(), start=1):
            out_path = f"{args.save}_{i_fig}.pdf"
            plt.figure(num).savefig(out_path, dpi=150)
            log.info(f"Saved figure to {out_path}")
    else:
        plt.show()


if __name__ == "__main__":
    log_config()
    rc.init()
    visualize_scatter(parse_args())
