from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import torch.distributed as dist

from qimpy import dft, rc
from qimpy.io import CheckpointPath
from qimpy.grid import FieldH, FieldR
from . import Wavefunction

_N_CUT = 1e-16  # Regularization threshold for orbital-free spin/density denominator


@dataclass
class DensityFields:
    """Density fields and derivatives prepared on demand for :class:`DensityTerm`s."""

    n_tilde: FieldH
    n: FieldR | None = None
    Dn: FieldR | None = None
    lap: FieldR | None = None
    tau: FieldR | None = None


class SpinBasis:
    """Transform real-space fields and gradients to/from local collinear spin basis."""

    n_densities: int
    n_spins: int
    _Mvec: torch.Tensor
    _MmagInv: torch.Tensor
    _Mhat: torch.Tensor

    def __init__(self, n_in: FieldR) -> None:
        self.n_densities = n_in.data.shape[0]
        self.n_spins = 1 if self.n_densities == 1 else 2
        if self.n_densities == 4:
            self._Mvec = n_in.data[1:]
            self._MmagInv = 1.0 / self._Mvec.norm(dim=0).clamp(min=_N_CUT)
            self._Mhat = self._Mvec * self._MmagInv

    def to_spins(self, X_in: FieldR) -> torch.Tensor:
        """Transform `X_in` from density/magnetization to local spin channels."""
        x_in = X_in.data
        if self.n_densities == 1:
            return x_in
        x = torch.empty((2,) + x_in.shape[1:], dtype=x_in.dtype, device=x_in.device)
        if self.n_densities == 4:
            n_batch = len(x_in.shape) - 4
            Mhat_view = self._Mhat.view((3,) + (1,) * n_batch + self._Mhat.shape[1:])
            xM = (x_in[1:] * Mhat_view).sum(dim=0)
            x[0] = 0.5 * (x_in[0] + xM)
            x[1] = 0.5 * (x_in[0] - xM)
        else:  # n_densities == 2:
            x[0] = 0.5 * (x_in[0] + x_in[1])
            x[1] = 0.5 * (x_in[0] - x_in[1])
        return x

    def from_spins(self, x: torch.Tensor) -> torch.Tensor:
        """Transform scalar local-spin field `x` back to density/magnetization layout."""
        if self.n_densities == 1:
            return x
        out = torch.empty(
            (self.n_densities,) + x.shape[1:], dtype=x.dtype, device=x.device
        )
        out[0] = x[0] + x[1]
        if self.n_densities == 4:
            out[1:] = (x[0] - x[1]) * self._Mhat
        else:  # n_densities == 2:
            out[1] = x[0] - x[1]
        return out

    def from_spins_grad(
        self, X_out_grad: FieldR, x: torch.Tensor, n_in_grad: FieldR
    ) -> torch.Tensor:
        """Adjoint of :meth:`from_spins`: gradient wrt `x` and `Mhat` in `n_in_grad`."""
        g = X_out_grad.data
        if self.n_densities == 1:
            return g
        if self.n_densities == 4:
            gM = (g[1:] * self._Mhat).sum(dim=0)
            n_in_grad.data[1:] += (
                (x[0] - x[1]) * self._MmagInv * (g[1:] - self._Mhat * gM)
            )
            return torch.stack((g[0] + gM, g[0] - gM))
        return torch.stack((g[0] + g[1], g[0] - g[1]))

    def to_spins_grad(
        self, x_grad: torch.Tensor, X_in: FieldR, n_in_grad: FieldR
    ) -> None:
        """Accumulate gradient wrt `X_in` (and `Mhat` in `n_in_grad`) from `x_grad`."""
        assert X_in.grad is not None
        if self.n_densities == 1:
            X_in.grad.data += x_grad
            return
        X_in.grad.data[0] += 0.5 * (x_grad[0] + x_grad[1])
        x_diff_grad = 0.5 * (x_grad[0] - x_grad[1])
        if self.n_densities == 4:
            n_batch = len(x_grad.shape) - 4
            Mhat_view = self._Mhat.view((3,) + (1,) * n_batch + self._Mhat.shape[1:])
            X_in.grad.data[1:] += x_diff_grad * Mhat_view
            x_vec = X_in.data[1:]
            M_grad = (
                x_diff_grad
                * self._MmagInv
                * (x_vec - Mhat_view * (Mhat_view * x_vec).sum(dim=0))
            )
            if n_batch:
                M_grad = M_grad.sum(dim=tuple(range(1, 1 + n_batch)))
            n_in_grad.data[1:] += M_grad
        else:  # n_densities == 2:
            X_in.grad.data[1] += x_diff_grad


def _tau_of(n_s: torch.Tensor, Dn_s: torch.Tensor, n_spins: int) -> torch.Tensor:
    """Orbital-free (TF + vW) kinetic energy density per local spin channel."""
    n_safe = n_s.clamp(min=_N_CUT)
    tf_prefac = 0.3 * ((3.0 * (np.pi**2) * n_spins) ** (2.0 / 3.0))
    tau_tf = tf_prefac * (n_safe ** (5.0 / 3.0))
    sigma_diag = Dn_s.square().sum(dim=1)
    tau_vw = torch.where(n_s > _N_CUT, sigma_diag / (8.0 * n_safe), 0.0)
    return tau_tf + tau_vw


class DensityTerm(Protocol):
    """Energy functional term depending on electron density and derivatives."""

    need_n: bool
    need_sigma: bool
    need_lap: bool
    need_tau: bool

    def update(
        self,
        system: dft.System,
        fields: DensityFields,
        *,
        requires_grad: bool,
    ) -> None:
        """Update term energy in `system.energy` and accumulate potentials."""
        ...

    def accumulate_geometry_grad(
        self,
        system: dft.System,
        fields: DensityFields,
    ) -> None:
        """Accumulate term contributions to lattice and ionic-field gradients."""
        ...


class Density:
    """Electron density (`n_tilde`, optional `tau_tilde`) and registered `DensityTerm`s.

    Coupled with :class:`Nonlocal` for ultrasoft pseudopotentials:
    `update_density` includes `augmentation.density(...)` in `n_tilde`, and
    `update_potential` / `set_potential` propagate `n_tilde.grad` (`V_ks`) to
    `augmentation.density_grad(...)` (updating `ions.D_eff`).
    `accumulate_geometry_grad` preserves `n_tilde.grad` so `Nonlocal` can use
    it in `augmentation.geometry_grad(el.density.n_tilde.grad)`.
    """

    electrons: dft.electrons.Electrons
    terms: list[DensityTerm]
    n_tilde: FieldH
    tau_tilde: FieldH
    n_aug_tilde: FieldH | None
    _V_aug_offset: FieldH | None

    def __init__(
        self,
        system: dft.System,
        terms: Sequence[DensityTerm] = (),
        cp_el: CheckpointPath = CheckpointPath(),
    ) -> None:
        self.electrons = system.electrons
        self.terms = []
        self.n_aug_tilde = None
        self._V_aug_offset = None
        for term in terms:
            self.register(term)
        if cp_el:
            self._load_checkpoint(system, cp_el)

    def register(self, term: DensityTerm) -> None:
        """Register a grid-density energy term."""
        if term not in self.terms:
            self.terms.append(term)

    @property
    def need_n(self) -> bool:
        """Whether any registered density term requires real-space density `n`."""
        return any(term.need_n for term in self.terms)

    @property
    def need_sigma(self) -> bool:
        """Whether any registered density term requires spatial gradient `Dn`."""
        return any(term.need_sigma for term in self.terms)

    @property
    def need_lap(self) -> bool:
        """Whether any registered density term requires Laplacian `lap`."""
        return any(term.need_lap for term in self.terms)

    @property
    def need_tau(self) -> bool:
        """Whether any registered density term requires kinetic energy density `tau`."""
        return any(term.need_tau for term in self.terms)

    @property
    def n_aug_grad(self) -> FieldH:
        """Potential conjugate to ultrasoft augmentation charge `n_aug_tilde`."""
        if self._V_aug_offset is None:
            return self.n_tilde.grad
        return self.n_tilde.grad + self._V_aug_offset

    def update_density(self, system: dft.System) -> None:
        """Collect `n_tilde` (and `tau_tilde` if needed) from `system.electrons`."""
        el = self.electrons
        C_occ = el.C[:, :, : el.fillings.n_bands]
        f = el.fillings.f
        need_Mvec = el.need_Mvec
        collected = (
            ~(el.basis.collect_density(C_occ, f, need_Mvec, need_tau=self.need_tau))
        ).to(system.grid)
        collected.symmetrize(spin_vector=need_Mvec)
        if (augmentation := system.ions.augmentation) is not None:
            n_aug_tilde = augmentation.density(C_occ, f, need_Mvec)
            n_aug_tilde.symmetrize(spin_vector=need_Mvec)
            collected[0] += n_aug_tilde
            self.n_aug_tilde = n_aug_tilde if self.need_tau else None
        else:
            self.n_aug_tilde = None
        self.n_tilde = collected[0]
        self.tau_tilde = (
            collected[1] if self.need_tau else FieldH(system.grid, shape_batch=(0,))
        )

    def initialize_atomic(self, system: dft.System) -> None:
        """Initialize `n_tilde` (and Thomas-Fermi `tau_tilde`) from atomic densities."""
        el = self.electrons
        self.n_aug_tilde = None
        self._V_aug_offset = None
        self.n_tilde = system.ions.get_atomic_density(
            system.grid, el.fillings.n_electrons, el.fillings.M
        )
        if self.need_tau:
            prefactor = 0.3 * ((3 * (np.pi**2)) ** (2.0 / 3.0))
            n_r = (~self.n_tilde).data.clamp(min=0.0)
            self.tau_tilde = ~FieldR(system.grid, data=(prefactor * (n_r ** (5 / 3))))
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))

    def _propagate_potential_grad(self, system: dft.System) -> None:
        """Symmetrize potentials and propagate `n_tilde.grad` to augmentation."""
        need_Mvec = self.electrons.need_Mvec
        if self.need_tau:
            V = FieldH(
                self.n_tilde.grid,
                data=torch.stack((self.n_tilde.grad.data, self.tau_tilde.grad.data)),
            )
            V.symmetrize(spin_vector=need_Mvec)
            self.n_tilde.grad.data.copy_(V.data[0])
            self.tau_tilde.grad.data.copy_(V.data[1])
        else:
            self.n_tilde.grad.symmetrize(spin_vector=need_Mvec)
        if (augmentation := system.ions.augmentation) is not None:
            augmentation.density_grad(self.n_aug_grad)

    def _evaluate_terms(
        self,
        system: dft.System,
        n_tilde: FieldH,
        tau_tilde: FieldH,
        *,
        requires_grad: bool,
        accumulate_geometry: bool,
    ) -> FieldH:
        """Prepare `DensityFields`, evaluate all terms, and propagate gradients back.
        Returns `n_with_core_tilde` (with accumulated gradient when `requires_grad`)."""
        n_tilde.requires_grad_(requires_grad, clear=True)
        tau_tilde.requires_grad_(requires_grad, clear=True)
        if not accumulate_geometry:
            self._V_aug_offset = None

        need_sigma = self.need_sigma
        need_lap = self.need_lap
        need_tau = self.need_tau
        has_n_aug = self.n_aug_tilde is not None
        has_n_core = any(bool(ps.n_core.f.any()) for ps in system.ions.pseudopotentials)
        need_tau_aug = need_tau and (has_n_aug or has_n_core)

        # Prepare detached shared real-space fields on demand (one IFFT per active channel):
        with torch.no_grad():
            n_with_core_tilde = n_tilde + system.ions.n_core_tilde
            n = (~n_with_core_tilde) if (self.need_n or need_tau_aug) else None
            Dn = (
                ~(n_with_core_tilde.gradient(dim=1))
                if (need_sigma or need_tau_aug)
                else None
            )
            lap = (~(n_with_core_tilde.laplacian())) if need_lap else None
            tau = (~tau_tilde) if need_tau else None

            if need_tau_aug:
                assert (n is not None) and (Dn is not None) and (tau is not None)
                spin_basis = SpinBasis(n)
                n_val_tilde = (
                    n_tilde
                    if (self.n_aug_tilde is None)
                    else (n_tilde - self.n_aug_tilde)
                )
                n_val_in = ~n_val_tilde
                Dn_val_in = ~(n_val_tilde.gradient(dim=1))
                n_s = spin_basis.to_spins(n)
                Dn_s = spin_basis.to_spins(Dn)
                n_val_s = spin_basis.to_spins(n_val_in)
                Dn_val_s = spin_basis.to_spins(Dn_val_in)

        n_with_core_tilde.requires_grad_(requires_grad, clear=True)
        if need_tau_aug:
            assert tau is not None
            n_of = n_s.clone().detach().requires_grad_(requires_grad)
            Dn_of = Dn_s.detach().requires_grad_(requires_grad)
            n_val_of = n_val_s.clone().detach().requires_grad_(requires_grad)
            Dn_val_of = Dn_val_s.detach().requires_grad_(requires_grad)
            tau_of_diff = _tau_of(n_of, Dn_of, spin_basis.n_spins) - _tau_of(
                n_val_of, Dn_val_of, spin_basis.n_spins
            )
            tau.data = tau.data + spin_basis.from_spins(tau_of_diff.detach())

        fields = DensityFields(n_tilde=n_tilde, n=n, Dn=Dn, lap=lap, tau=tau)
        for field in (n, Dn, lap, tau):
            if field is not None:
                field.requires_grad_(requires_grad, clear=True)

        # Evaluate registered density terms:
        for term in self.terms:
            if accumulate_geometry:
                term.accumulate_geometry_grad(system, fields)
            else:
                term.update(system, fields, requires_grad=requires_grad)

        if not requires_grad:
            return n_with_core_tilde

        # Propagate real-space term gradients back to reciprocal space and stress:
        grid = system.grid
        if tau is not None:
            assert tau.grad is not None
            tau_tilde.grad += ~tau.grad
            if need_tau_aug:
                assert (n is not None) and (Dn is not None)
                assert n.grad is not None and Dn.grad is not None
                tau_of_grad = spin_basis.from_spins_grad(
                    tau.grad, tau_of_diff.detach(), n.grad
                )
                tau_of_diff.backward(tau_of_grad)
                assert (
                    (n_of.grad is not None)
                    and (Dn_of.grad is not None)
                    and (n_val_of.grad is not None)
                    and (Dn_val_of.grad is not None)
                )
                spin_basis.to_spins_grad(n_of.grad, n, n.grad)
                spin_basis.to_spins_grad(Dn_of.grad, Dn, n.grad)
                n_val_in.requires_grad_(True, clear=True)
                Dn_val_in.requires_grad_(True, clear=True)
                spin_basis.to_spins_grad(n_val_of.grad, n_val_in, n.grad)
                spin_basis.to_spins_grad(Dn_val_of.grad, Dn_val_in, n.grad)
                V_val_diff = ~(n_val_in.grad) - (~(Dn_val_in.grad)).divergence(dim=1)
                n_tilde.grad += V_val_diff
                if has_n_aug and (not accumulate_geometry):
                    self._V_aug_offset = -V_val_diff
                if grid.lattice.requires_grad:
                    grid.lattice.grad -= (
                        Dn_val_in.grad[:, None, :] ^ Dn_val_in[:, :, None]
                    ).sum(dim=0)

        if lap is not None:
            assert lap.grad is not None
            lap_grad_tilde = ~lap.grad
            n_with_core_tilde.grad += lap_grad_tilde.laplacian()
            if grid.lattice.requires_grad:
                grid.lattice.grad += 2.0 * (
                    n_with_core_tilde.gradient()[:, None]
                    ^ lap_grad_tilde.gradient()[None, :]
                ).sum(dim=2)

        if Dn is not None:
            assert Dn.grad is not None
            n_with_core_tilde.grad -= (~Dn.grad).divergence(dim=1)
            if grid.lattice.requires_grad:
                grid.lattice.grad -= (Dn.grad[:, None, :] ^ Dn[:, :, None]).sum(dim=0)

        if n is not None:
            assert n.grad is not None
            n_with_core_tilde.grad += ~n.grad

        return n_with_core_tilde

    def update_potential(self, system: dft.System, requires_grad: bool = True) -> None:
        """Update density-dependent energy terms and electron potentials."""
        n_with_core_tilde = self._evaluate_terms(
            system,
            self.n_tilde,
            self.tau_tilde,
            requires_grad=requires_grad,
            accumulate_geometry=False,
        )
        if requires_grad:
            self.n_tilde.grad += n_with_core_tilde.grad
            self._propagate_potential_grad(system)

    def update_energy(self, system: dft.System) -> None:
        pass

    def set_potential(
        self, system: dft.System, V_n: FieldH, V_tau: FieldH | None = None
    ) -> None:
        """Set density potential(s) directly (e.g., potential mixing or fixed-H)."""
        self.n_tilde.grad = V_n
        if (augmentation := system.ions.augmentation) is not None:
            augmentation.density_grad(self.n_aug_grad)
        if V_tau is not None:
            self.tau_tilde.grad = V_tau

    def add_hamiltonian(self, C: Wavefunction, HC: Wavefunction) -> None:
        """Apply local and optional kinetic potentials to `C`, accumulating into `HC`."""
        V = (
            FieldH(
                self.n_tilde.grid,
                data=torch.stack((self.n_tilde.grad.data, self.tau_tilde.grad.data)),
            )
            if self.need_tau
            else self.n_tilde.grad
        )
        HC += C.basis.apply_potential(V, C)

    def accumulate_geometry_grad(
        self, system: dft.System, C_occ: Wavefunction, wf: torch.Tensor
    ) -> None:
        """Accumulate geometry gradients from density terms and `tau_tilde`."""
        n_xc = self.n_tilde.clone()
        tau_xc = self.tau_tilde.clone()
        n_with_core_tilde = self._evaluate_terms(
            system,
            n_xc,
            tau_xc,
            requires_grad=True,
            accumulate_geometry=True,
        )

        if system.ions.n_core_tilde.requires_grad:
            system.ions.n_core_tilde.grad += n_with_core_tilde.grad

        if system.lattice.requires_grad and self.need_tau:
            lattice_grad_mine = torch.zeros((3, 3), device=rc.device)
            for i_dir in range(3):
                HC = C_occ.basis.apply_potential(
                    tau_xc.grad, C_occ.basis.apply_gradient(C_occ, i_dir)
                )
                for j_dir in range(i_dir, 3):
                    C_grad = C_occ.basis.apply_gradient(C_occ, j_dir)
                    result = -torch.einsum(
                        "ijk,ijklm->", wf, (HC.coeff * C_grad.coeff.conj()).real
                    )
                    lattice_grad_mine[i_dir, j_dir] += result
                    if i_dir != j_dir:
                        lattice_grad_mine[j_dir, i_dir] += result
            dist.all_reduce(lattice_grad_mine, group=self.electrons.group)
            system.lattice.grad += lattice_grad_mine

    def _load_checkpoint(self, system: dft.System, cp_el: CheckpointPath) -> None:
        """Load saved density and potential fields independently when present."""
        n_densities = self.electrons.n_densities
        has_n = cp_el.member("n")
        has_V_ks = cp_el.member("V_ks")
        if not (has_n or has_V_ks):
            return
        if has_n:
            n = FieldR(system.grid, shape_batch=(n_densities,))
            n.read(cp_el.relative("n"))
            self.n_tilde = ~n
        else:
            self.n_tilde = FieldH(system.grid, shape_batch=(n_densities,))

        has_tau = self.need_tau and cp_el.member("tau")
        has_V_tau = self.need_tau and cp_el.member("V_tau")
        if has_tau:
            tau = FieldR(system.grid, shape_batch=(n_densities,))
            tau.read(cp_el.relative("tau"))
            self.tau_tilde = ~tau
        elif has_V_tau:
            self.tau_tilde = FieldH(system.grid, shape_batch=(n_densities,))
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))

        if self.need_tau and cp_el.member("n_aug"):
            n_aug = FieldR(system.grid, shape_batch=(n_densities,))
            n_aug.read(cp_el.relative("n_aug"))
            self.n_aug_tilde = ~n_aug
        if self.need_tau and cp_el.member("V_aug_offset"):
            V_aug_offset = FieldR(system.grid, shape_batch=(n_densities,))
            V_aug_offset.read(cp_el.relative("V_aug_offset"))
            self._V_aug_offset = ~V_aug_offset

        if has_V_ks:
            V_ks = FieldR(system.grid, shape_batch=(n_densities,))
            V_ks.read(cp_el.relative("V_ks"))
            V_tau_tilde: FieldH | None = None
            if has_V_tau:
                V_tau = FieldR(system.grid, shape_batch=(n_densities,))
                V_tau.read(cp_el.relative("V_tau"))
                V_tau_tilde = ~V_tau
            self.set_potential(system, ~V_ks, V_tau_tilde)

    def load_fixed_hamiltonian(self, system: dft.System, system_H: dft.System) -> None:
        """Load converged potentials from `system_H`."""
        el_H = system_H.electrons
        if (not hasattr(el_H.density, "n_tilde")) or (
            el_H.density.n_tilde.grad is None
        ):
            raise ValueError(
                "Density fixed_H calculation requires converged 'V_ks' "
                "(from a checkpoint with group 'potential' or a converged System)."
            )
        n_densities = self.electrons.n_densities
        V_ks = el_H.density.n_tilde.grad.to(system.grid)
        self.n_tilde = FieldH(system.grid, shape_batch=(n_densities,))
        V_n = FieldH(system.grid, data=V_ks.data.detach())
        self.n_aug_tilde = None
        self._V_aug_offset = (
            None
            if (el_H.density._V_aug_offset is None)
            else FieldH(
                system.grid,
                data=el_H.density._V_aug_offset.to(system.grid).data.detach(),
            )
        )
        if self.need_tau:
            if (
                (not el_H.density.need_tau)
                or (not hasattr(el_H.density, "tau_tilde"))
                or (el_H.density.tau_tilde.grad is None)
            ):
                raise ValueError(
                    "Meta-GGA fixed_H calculation requires 'V_tau' in reference system."
                )
            V_tau = el_H.density.tau_tilde.grad.to(system.grid)
            self.tau_tilde = FieldH(system.grid, shape_batch=(n_densities,))
            V_tau_tilde: FieldH | None = FieldH(system.grid, data=V_tau.data.detach())
        else:
            self.tau_tilde = FieldH(system.grid, shape_batch=(0,))
            V_tau_tilde = None
        self.set_potential(system, V_n, V_tau_tilde)

    def save_variable_groups(self, *, fixed_H: bool) -> dict[str, str | None]:
        """Return `{variable: group}` mapping for active density/potential fields."""
        groups: dict[str, str | None] = {}
        has_ultrasoft = self.electrons.basis.ions.has_ultrasoft
        if not fixed_H:
            if self.need_n:
                groups["n"] = "density"
            if self.need_tau:
                groups["tau"] = "density"
                if has_ultrasoft:
                    groups["n_aug"] = "density"
        groups["V_ks"] = "potential"
        if self.need_tau:
            groups["V_tau"] = "potential"
            if has_ultrasoft and ((not fixed_H) or (self._V_aug_offset is not None)):
                groups["V_aug_offset"] = "potential"
        return groups

    def save_checkpoint(
        self, cp_path: CheckpointPath, variables: Sequence[str]
    ) -> None:
        """Write requested density and potential variables to checkpoint."""
        if ("n" in variables) and hasattr(self, "n_tilde"):
            (~self.n_tilde).write(cp_path.relative("n"))
        if ("V_ks" in variables) and (
            hasattr(self, "n_tilde") and (self.n_tilde.grad is not None)
        ):
            (~self.n_tilde.grad).write(cp_path.relative("V_ks"))
        if ("tau" in variables) and self.need_tau and hasattr(self, "tau_tilde"):
            (~self.tau_tilde).write(cp_path.relative("tau"))
        if (
            ("V_tau" in variables)
            and self.need_tau
            and hasattr(self, "tau_tilde")
            and (self.tau_tilde.grad is not None)
        ):
            (~self.tau_tilde.grad).write(cp_path.relative("V_tau"))
        if ("n_aug" in variables) and (self.n_aug_tilde is not None):
            (~self.n_aug_tilde).write(cp_path.relative("n_aug"))
        if ("V_aug_offset" in variables) and (self._V_aug_offset is not None):
            (~self._V_aug_offset).write(cp_path.relative("V_aug_offset"))
