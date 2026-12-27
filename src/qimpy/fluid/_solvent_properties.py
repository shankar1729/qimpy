from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, NamedTuple

from qimpy.io import Unit, InvalidInputException
from qimpy.io._unit import UnitOrFloat


class DielectricProperty(NamedTuple):
    """Solvent dielectric properties used in Linear and Nonlinear fluid models."""

    epsilon_0: float  #: Static dielectric constant
    epsilon_inf: float  #: Optical dielectric constant
    p_mol: float  #: Dipole moment per molecule
    N_bulk: float  #: Bulk number density of molecules


DIELECTRIC_PROPERTIES: dict[str, DielectricProperty] = {
    "H2O": DielectricProperty(
        epsilon_0=78.4, epsilon_inf=1.77, p_mol=0.92466, N_bulk=4.9383e-3
    ),
    "CHCl3": DielectricProperty(
        epsilon_0=4.8069, epsilon_inf=2.09, p_mol=0.49091, N_bulk=1.109e-3
    ),
    "CCl4": DielectricProperty(
        epsilon_0=2.238, epsilon_inf=2.13, p_mol=0.0, N_bulk=9.205e-4
    ),
    "CH3CN": DielectricProperty(
        epsilon_0=38.8, epsilon_inf=1.81, p_mol=1.89, N_bulk=1.709e-3
    ),
    "DMC": DielectricProperty(
        epsilon_0=3.1, epsilon_inf=1.87, p_mol=0.16, N_bulk=1.059e-3
    ),
    "EC": DielectricProperty(
        epsilon_0=90.5, epsilon_inf=2.00, p_mol=2.88, N_bulk=1.339e-3
    ),
    "PC": DielectricProperty(
        epsilon_0=64.0, epsilon_inf=2.02, p_mol=2.95, N_bulk=1.039e-3
    ),
    "DMF": DielectricProperty(
        epsilon_0=38.0, epsilon_inf=2.05, p_mol=2.19, N_bulk=1.153e-3
    ),
    "THF": DielectricProperty(
        epsilon_0=7.6, epsilon_inf=1.98, p_mol=0.90, N_bulk=1.100e-3
    ),
    "DMSO": DielectricProperty(
        epsilon_0=48.0, epsilon_inf=2.19, p_mol=1.56, N_bulk=1.256e-3
    ),
    "CH2Cl2": DielectricProperty(
        epsilon_0=9.08, epsilon_inf=1.424, p_mol=0.89, N_bulk=1.392e-3
    ),
    "Ethanol": DielectricProperty(
        epsilon_0=24.3, epsilon_inf=1.361, p_mol=0.76, N_bulk=1.528e-3
    ),
    "Methanol": DielectricProperty(
        epsilon_0=32.66, epsilon_inf=1.328, p_mol=0.791, N_bulk=2.203e-3
    ),
    "Octanol": DielectricProperty(
        epsilon_0=10.30, epsilon_inf=2.036, p_mol=0.661, N_bulk=5.646e-4
    ),
    "EthylEther": DielectricProperty(
        epsilon_0=4.34, epsilon_inf=1.82, p_mol=0.487, N_bulk=8.5e-4
    ),
    "Chlorobenzene": DielectricProperty(
        epsilon_0=5.69, epsilon_inf=2.32, p_mol=0.72, N_bulk=8.74e-4
    ),
    "Isobutanol": DielectricProperty(
        epsilon_0=17.93, epsilon_inf=1.949, p_mol=0.646, N_bulk=9.668e-4
    ),
    "CarbonDisulfide": DielectricProperty(
        epsilon_0=2.641, epsilon_inf=2.641, p_mol=0.0, N_bulk=1.48e-3
    ),
    "Glyme": DielectricProperty(
        epsilon_0=7.20, epsilon_inf=1.90, p_mol=0.0, N_bulk=8.586e-4
    ),
    "EthyleneGlycol": DielectricProperty(
        epsilon_0=41.4, epsilon_inf=1.43, p_mol=0.0, N_bulk=1.60e-3
    ),
}


def antoine_pvap(T: float, A: float, B: float, C: float) -> float:
    """Return vapor pressure in atomic units via Antoine equation ``10**(A - B / (C + T_K))`` [kPa]."""
    T_K = T / Unit.MAP["K"]
    return Unit.MAP["kPa"] * (10.0 ** (A - B / (C + T_K)))


DEFAULT_TEMPERATURE: float = 298.0 * Unit.MAP["K"]


class CavitationProperty(NamedTuple):
    """Solvent cavitation parameters for nonlocal WDA fluid models."""

    N_bulk: float  #: Bulk number density of solvent molecules
    R_vdw: float  #: Solvent van der Waals radius [a0]
    P_vap: float  #: Solvent vapor pressure at default T [Eh/a0^3]
    sigma_bulk: float  #: Bulk liquid surface tension [Eh/a0^2]


CAVITATION_PROPERTIES: dict[str, CavitationProperty] = {
    "H2O": CavitationProperty(
        N_bulk=4.9383e-3,
        R_vdw=1.385 * Unit.MAP["Angstrom"],
        P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 7.31549, 1794.88, -34.764),
        sigma_bulk=4.62e-5,
    ),
    "CHCl3": CavitationProperty(
        N_bulk=1.109e-3,
        R_vdw=2.53 * Unit.MAP["Angstrom"],
        P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 5.96288, 1106.94, -54.598),
        sigma_bulk=1.71e-5,
    ),
    "CCl4": CavitationProperty(
        N_bulk=9.205e-4,
        R_vdw=2.69 * Unit.MAP["Angstrom"],
        P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 6.10445, 1265.63, -41.002),
        sigma_bulk=1.68e-5,
    ),
    "CH3CN": CavitationProperty(
        N_bulk=1.709e-3,
        R_vdw=2.12 * Unit.MAP["Angstrom"],
        P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 6.52111, 1492.375, -24.208),
        sigma_bulk=1.88e-5,
    ),
    "DMSO": CavitationProperty(
        N_bulk=1.256e-3,
        R_vdw=2.378 * Unit.MAP["Angstrom"],
        P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 7.23039, 2239.161, -29.215),
        sigma_bulk=2.80e-5,
    ),
    "Octanol": CavitationProperty(
        N_bulk=5.646e-4,
        R_vdw=3.348 * Unit.MAP["Angstrom"],
        P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 8.47682, 2603.359, -48.799),
        sigma_bulk=1.766e-5,
    ),
}


class IonProperty(NamedTuple):
    """Ion properties used in Linear and Nonlinear fluid models."""

    Z: float  #: Charge on ion
    Rhs: float  #: Hard-sphere radius of ion (to set packing limit)


@dataclass
class FluidIon:
    """Resolved fluid ion species with concentration and physical properties."""

    name: str  #: Ion name (preset key or custom identifier)
    concentration: float  #: Bulk ion number density [a0^-3]
    Z: float  #: Ion charge [e]
    Rhs: float  #: Hard-sphere radius [a0]


ION_PROPERTIES: dict[str, IonProperty] = {
    "Na+": IonProperty(Z=+1.0, Rhs=0.986 * Unit.MAP["Angstrom"]),
    "K+": IonProperty(Z=+1.0, Rhs=1.433 * Unit.MAP["Angstrom"]),
    "Cl-": IonProperty(Z=-1.0, Rhs=1.837 * Unit.MAP["Angstrom"]),
    "F-": IonProperty(Z=-1.0, Rhs=1.27 * Unit.MAP["Angstrom"]),
    "ClO4-": IonProperty(Z=-1.0, Rhs=2.34 * Unit.MAP["Angstrom"]),
}


def set_component_properties(
    component: str,
    property_map: Mapping[str, NamedTuple],
    specified_values: dict[str, Any],
    model,
) -> None:
    """Merge default and specified component properties from `property_map`.
    Get default properties from `property_map` for `component` if present,
    replace them by any explicitly specified values from `specified_values`,
    ensure every property is resolved, and set them as attrs of `model`."""
    if component in property_map:
        defaults = property_map[component]
        for key, value in specified_values.items():
            if value is None:
                specified_values[key] = getattr(defaults, key)

    for key, value in specified_values.items():
        if value is None:
            if component:
                raise InvalidInputException(
                    f"{component=} not parameterized for {model.__class__.__name__}."
                    f" Available options: {', '.join(property_map.keys())}"
                )
            raise InvalidInputException(
                f"{key} must be specified explicitly for {model.__class__.__name__}"
                " when component is not specified."
            )
        setattr(model, key, value)


def _resolve_single_ion(
    name: str,
    *,
    concentration: UnitOrFloat | None = None,
    Z: float | None = None,
    Rhs: UnitOrFloat | None = None,
) -> FluidIon:
    """Resolve one ion entry from `ION_PROPERTIES` with optional overrides."""
    if concentration is None:
        raise InvalidInputException(
            f"`concentration` must be specified for ion {name!r}."
        )
    conc = float(concentration)
    if conc < 0.0:
        raise InvalidInputException(
            f"`concentration` for ion {name!r} must be non-negative."
        )
    rhs_val = None if (Rhs is None) else float(Rhs)

    ion = FluidIon(name=name, concentration=conc, Z=0.0, Rhs=0.0)
    set_component_properties(name, ION_PROPERTIES, dict(Z=Z, Rhs=rhs_val), ion)
    ion.Z = float(ion.Z)
    ion.Rhs = float(ion.Rhs)
    if abs(ion.Z) <= 1e-12:
        raise InvalidInputException(f"Ion {name!r} must have non-zero charge `Z`.")
    if ion.Rhs < 0.0:
        raise InvalidInputException(f"`Rhs` for ion {name!r} must be non-negative.")
    return ion


def resolve_ions(
    ions: Mapping[str, UnitOrFloat | Mapping[str, Any] | FluidIon] | None,
) -> list[FluidIon]:
    """Resolve ion mapping into validated, charge-neutral `FluidIon` entries.

    Each value in `ions` may be a scalar/`Unit` concentration (loading defaults
    from `ION_PROPERTIES`), a parameter dict with `concentration` and optional
    `Z`/`Rhs` overrides, or a `FluidIon` instance.
    """
    if not ions:
        return []

    resolved: list[FluidIon] = []
    for name, spec in ions.items():
        if isinstance(spec, FluidIon):
            ion = _resolve_single_ion(
                spec.name,
                concentration=spec.concentration,
                Z=spec.Z,
                Rhs=spec.Rhs,
            )
        elif isinstance(spec, Mapping):
            ion = _resolve_single_ion(name, **spec)
        else:
            ion = _resolve_single_ion(name, concentration=spec)
        if ion.concentration > 0.0:
            resolved.append(ion)

    net_charge = sum(ion.concentration * ion.Z for ion in resolved)
    if abs(net_charge) > 1e-12:
        raise InvalidInputException(
            f"Bulk fluid ions are not charge-neutral (net charge {net_charge:.3e} a0^-3)."
        )
    return resolved


def calc_kappa_sq(ions: Sequence[FluidIon], T: float) -> float:
    """Return bulk Debye screening factor ``4*pi * sum(N_i * Z_i**2) / T`` [a0^-2]."""
    return (4.0 * math.pi / T) * sum(ion.concentration * (ion.Z**2) for ion in ions)
