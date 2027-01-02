from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
import json
import math
from typing import Any, NamedTuple

from qimpy import log
from qimpy.io import Unit, InvalidInputException
from qimpy.io._unit import UnitOrFloat


class DielectricProperty(NamedTuple):
    """Solvent dielectric properties used in Linear and Nonlinear fluid models."""

    epsilon_0: float  #: Static dielectric constant
    epsilon_inf: float  #: Optical dielectric constant
    p_mol: float  #: Dipole moment per molecule
    N_bulk: float  #: Bulk number density of molecules


@cache
def get_dielectric_properties() -> dict[str, DielectricProperty]:
    """Return cached solvent dielectric property presets keyed by solvent name."""
    return {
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
            epsilon_0=9.08, epsilon_inf=2.028, p_mol=0.89, N_bulk=1.392e-3
        ),
        "Ethanol": DielectricProperty(
            epsilon_0=24.3, epsilon_inf=1.852, p_mol=0.76, N_bulk=1.528e-3
        ),
        "Methanol": DielectricProperty(
            epsilon_0=32.66, epsilon_inf=1.764, p_mol=0.791, N_bulk=2.203e-3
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
            epsilon_0=41.4, epsilon_inf=2.045, p_mol=0.0, N_bulk=1.60e-3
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


@cache
def get_cavitation_properties() -> dict[str, CavitationProperty]:
    """Return cached solvent cavitation property presets keyed by solvent name."""
    a0 = Unit.MAP["Angstrom"]
    return {
        "H2O": CavitationProperty(
            N_bulk=4.9383e-3,
            R_vdw=1.385 * a0,
            P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 7.31549, 1794.88, -34.764),
            sigma_bulk=4.62e-5,
        ),
        "CHCl3": CavitationProperty(
            N_bulk=1.109e-3,
            R_vdw=2.53 * a0,
            P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 5.96288, 1106.94, -54.598),
            sigma_bulk=1.71e-5,
        ),
        "CCl4": CavitationProperty(
            N_bulk=9.205e-4,
            R_vdw=2.69 * a0,
            P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 6.10445, 1265.63, -41.002),
            sigma_bulk=1.68e-5,
        ),
        "CH3CN": CavitationProperty(
            N_bulk=1.709e-3,
            R_vdw=2.12 * a0,
            P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 6.52111, 1492.375, -24.208),
            sigma_bulk=1.88e-5,
        ),
        "DMSO": CavitationProperty(
            N_bulk=1.256e-3,
            R_vdw=2.378 * a0,
            P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 7.23039, 2239.161, -29.215),
            sigma_bulk=2.80e-5,
        ),
        "Octanol": CavitationProperty(
            N_bulk=5.646e-4,
            R_vdw=3.348 * a0,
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


@cache
def get_ion_properties() -> dict[str, IonProperty]:
    """Return cached electrolyte ion property presets keyed by ion name."""
    a0 = Unit.MAP["Angstrom"]
    return {
        "Na+": IonProperty(Z=+1.0, Rhs=0.986 * a0),
        "K+": IonProperty(Z=+1.0, Rhs=1.433 * a0),
        "Cl-": IonProperty(Z=-1.0, Rhs=1.837 * a0),
        "F-": IonProperty(Z=-1.0, Rhs=1.27 * a0),
        "ClO4-": IonProperty(Z=-1.0, Rhs=2.34 * a0),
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
    """Resolve one ion entry from :func:`get_ion_properties` with optional overrides."""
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
    set_component_properties(name, get_ion_properties(), dict(Z=Z, Rhs=rhs_val), ion)
    ion.Z = float(ion.Z)
    ion.Rhs = float(ion.Rhs)
    if abs(ion.Z) <= 1e-12:
        raise InvalidInputException(f"Ion {name!r} must have non-zero charge `Z`.")
    if ion.Rhs < 0.0:
        raise InvalidInputException(f"`Rhs` for ion {name!r} must be non-negative.")
    return ion


def serialize_ions(ions: Sequence[FluidIon]) -> str:
    """Serialize resolved `FluidIon` list as JSON for checkpoint attributes."""
    return json.dumps(
        {
            ion.name: {"concentration": ion.concentration, "Z": ion.Z, "Rhs": ion.Rhs}
            for ion in ions
        }
    )


def resolve_ions(
    ions: Mapping[str, UnitOrFloat | Mapping[str, Any] | FluidIon] | str | None,
) -> list[FluidIon]:
    """Resolve ion mapping (or JSON string from checkpoint) into `FluidIon` entries.

    Each value in `ions` may be a scalar/`Unit` concentration (loading defaults
    from :func:`get_ion_properties`), a parameter dict with `concentration` and optional
    `Z`/`Rhs` overrides, or a `FluidIon` instance.
    """
    if isinstance(ions, str):
        ions = json.loads(ions)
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


def format_T(T: float) -> str:
    """Format fluid temperature in Hartree and Kelvin."""
    return f"{T:g} Eh ({T / Unit.MAP['K']:.1f} K)"


def log_electrolyte(
    ions: Sequence[FluidIon],
    screening_length: float | None,
    *,
    mode: str = "linear Debye",
) -> None:
    """Log electrolyte screening parameters and resolved ion species."""
    if not ions:
        log.info("  Electrolyte: none")
        return
    molar = Unit.MAP["M"]
    ion_desc = ", ".join(
        f"{ion.name} (Z={ion.Z:+.3g}, {ion.concentration / molar:g} M,"
        f" Rhs={ion.Rhs:g} a0)"
        for ion in ions
    )
    assert screening_length is not None
    log.info(
        f"  Electrolyte: {mode}  screening_length: {screening_length:g} a0"
        f"  ions: {ion_desc}"
    )


class FluidSite(NamedTuple):
    """Molecular site geometry and radial density/polarizability parameters."""

    name: str  #: Site identifier
    atomic_number: int  #: Nuclear atomic number (0 for dummy/void sites)
    positions: tuple[tuple[float, float, float], ...]  #: Site coordinates [a0]
    Z_elec: float = 0.0  #: Site electron count
    a_elec: float = 0.0  #: Exponential decay length of site electron density [a0]
    sigma_elec: float = (
        0.0  #: Optional erfc smoothing width for peaked exponential [a0]
    )
    rc_elec: float = 0.0  #: Optional cutoff radius for peaked exponential [a0]
    Z_nuc: float = 0.0  #: Site core/nuclear positive charge
    sigma_nuc: float = 0.0  #: Gaussian width of nuclear charge [a0]
    alpha: float = 0.0  #: Site static dipole polarizability [a0^3]
    a_pol: float = 0.0  #: Exponential decay length of site polarizability [a0]


def _site_sigma_nuc(vdw_radius_angstrom: float) -> float:
    return (vdw_radius_angstrom * Unit.MAP["Angstrom"]) / 6.0


def _h2o_sites() -> tuple[FluidSite, ...]:
    a0 = Unit.MAP["Angstrom"]
    r_OH = 0.967 * a0
    half_theta = 0.5 * 104.2 * math.pi / 180.0
    y_H = r_OH * math.sin(half_theta)
    z_H = r_OH * math.cos(half_theta)
    return (
        FluidSite(
            "O",
            8,
            ((0.0, 0.0, 0.0),),
            Z_elec=6.826,
            a_elec=0.36935,
            sigma_elec=0.36823,
            rc_elec=0.51523,
            Z_nuc=6.0,
            sigma_nuc=_site_sigma_nuc(1.52),
            alpha=3.73,
            a_pol=0.32,
        ),
        FluidSite(
            "H",
            1,
            ((0.0, -y_H, z_H), (0.0, +y_H, z_H)),
            Z_elec=0.587,
            a_elec=0.34641,
            sigma_elec=2.0 * 0.34641 / math.sqrt(math.pi),
            rc_elec=0.0,
            Z_nuc=1.0,
            sigma_nuc=_site_sigma_nuc(1.20),
            alpha=3.30,
            a_pol=0.39,
        ),
    )


def _chcl3_sites() -> tuple[FluidSite, ...]:
    a0 = Unit.MAP["Angstrom"]
    z_C = 0.523 * a0
    r_CCl = 1.804 * a0
    r_CH = 1.091 * a0
    theta = 107.8 * math.pi / 180.0
    rho_Cl = r_CCl * math.sin(theta)
    z_Cl = z_C + r_CCl * math.cos(theta)
    s3_2 = math.sqrt(0.75)
    return (
        FluidSite(
            "C",
            6,
            ((0.0, 0.0, z_C),),
            Z_elec=4.256,
            a_elec=0.49,
            sigma_elec=0.48,
            rc_elec=0.67,
            Z_nuc=4.0,
            sigma_nuc=_site_sigma_nuc(1.70),
            alpha=6.05,
            a_pol=0.36,
        ),
        FluidSite(
            "H",
            1,
            ((0.0, 0.0, z_C + r_CH),),
            Z_elec=0.756,
            a_elec=0.36,
            sigma_elec=2.0 * 0.36 / math.sqrt(math.pi),
            rc_elec=0.0,
            Z_nuc=1.0,
            sigma_nuc=_site_sigma_nuc(1.20),
            alpha=9.13,
            a_pol=0.41,
        ),
        FluidSite(
            "Cl",
            17,
            (
                (0.0, rho_Cl, z_Cl),
                (+s3_2 * rho_Cl, -0.5 * rho_Cl, z_Cl),
                (-s3_2 * rho_Cl, -0.5 * rho_Cl, z_Cl),
            ),
            Z_elec=6.996,
            a_elec=0.45,
            sigma_elec=0.51,
            rc_elec=1.01,
            Z_nuc=7.0,
            sigma_nuc=_site_sigma_nuc(1.75),
            alpha=15.8,
            a_pol=0.46,
        ),
    )


def _ccl4_sites() -> tuple[FluidSite, ...]:
    a0 = Unit.MAP["Angstrom"]
    r_CCl = 1.801 * a0
    s8_9 = math.sqrt(8.0) / 3.0
    s3_2 = math.sqrt(0.75)
    return (
        FluidSite(
            "C",
            6,
            ((0.0, 0.0, 0.0),),
            Z_elec=4.980,
            a_elec=0.61,
            sigma_elec=0.37,
            rc_elec=0.53,
            Z_nuc=4.0,
            sigma_nuc=_site_sigma_nuc(1.70),
            alpha=5.24,
            a_pol=0.35,
        ),
        FluidSite(
            "Cl",
            17,
            (
                (0.0, 0.0, r_CCl),
                (0.0, r_CCl * s8_9, -r_CCl / 3.0),
                (+s3_2 * r_CCl * s8_9, -0.5 * r_CCl * s8_9, -r_CCl / 3.0),
                (-s3_2 * r_CCl * s8_9, -0.5 * r_CCl * s8_9, -r_CCl / 3.0),
            ),
            Z_elec=6.755,
            a_elec=0.44,
            sigma_elec=0.52,
            rc_elec=1.04,
            Z_nuc=7.0,
            sigma_nuc=_site_sigma_nuc(1.75),
            alpha=18.1,
            a_pol=0.47,
        ),
    )


def _ch3cn_sites() -> tuple[FluidSite, ...]:
    a0 = Unit.MAP["Angstrom"]
    z_C2 = 0.165 * a0
    r_CC = 1.462 * a0
    r_CN = 1.161 * a0
    r_CH = 1.098 * a0
    theta = 110.22 * math.pi / 180.0
    rho_H = r_CH * math.sin(theta)
    z_H = z_C2 - r_CC + r_CH * math.cos(theta)
    s3_2 = math.sqrt(0.75)
    return (
        FluidSite(
            "C1",
            6,
            ((0.0, 0.0, z_C2 - r_CC),),
            Z_elec=4.7128,
            a_elec=0.44,
            Z_nuc=4.0,
            sigma_nuc=_site_sigma_nuc(1.70),
            alpha=4.49,
            a_pol=0.35,
        ),
        FluidSite(
            "C2",
            6,
            ((0.0, 0.0, z_C2),),
            Z_elec=3.4832,
            a_elec=0.39,
            Z_nuc=4.0,
            sigma_nuc=_site_sigma_nuc(1.70),
            alpha=7.18,
            a_pol=0.39,
        ),
        FluidSite(
            "H",
            1,
            (
                (0.0, rho_H, z_H),
                (+s3_2 * rho_H, -0.5 * rho_H, z_H),
                (-s3_2 * rho_H, -0.5 * rho_H, z_H),
            ),
            Z_elec=0.7659,
            a_elec=0.28,
            Z_nuc=1.0,
            sigma_nuc=_site_sigma_nuc(1.20),
            alpha=4.33,
            a_pol=0.37,
        ),
        FluidSite(
            "N",
            7,
            ((0.0, 0.0, z_C2 + r_CN),),
            Z_elec=5.5063,
            a_elec=0.37,
            Z_nuc=5.0,
            sigma_nuc=_site_sigma_nuc(1.55),
            alpha=5.85,
            a_pol=0.35,
        ),
    )


@cache
def get_solvent_sites() -> dict[str, tuple[FluidSite, ...]]:
    """Return cached molecular site geometries/densities keyed by solvent name."""
    return {
        "H2O": _h2o_sites(),
        "CHCl3": _chcl3_sites(),
        "CCl4": _ccl4_sites(),
        "CH3CN": _ch3cn_sites(),
    }


def _clo4_sites() -> tuple[FluidSite, ...]:
    d = 1.563 * Unit.MAP["Angstrom"] / math.sqrt(3.0)
    return (
        FluidSite(
            "Cl",
            17,
            ((0.0, 0.0, 0.0),),
            Z_elec=6.2308,
            a_elec=0.48793,
            sigma_elec=0.45657,
            rc_elec=0.93371,
            Z_nuc=7.0,
            sigma_nuc=_site_sigma_nuc(1.75),
        ),
        FluidSite(
            "O",
            8,
            ((d, d, d), (d, -d, -d), (-d, d, -d), (-d, -d, d)),
            Z_elec=6.4423,
            a_elec=0.36013,
            sigma_elec=0.37371,
            rc_elec=0.51636,
            Z_nuc=6.0,
            sigma_nuc=_site_sigma_nuc(1.52),
        ),
    )


@cache
def get_ion_sites() -> dict[str, tuple[FluidSite, ...]]:
    """Return cached electrolyte ion site geometries/densities keyed by ion name."""
    return {
        "Na+": (
            FluidSite(
                "Na",
                11,
                ((0.0, 0.0, 0.0),),
                Z_elec=8.1383,
                a_elec=0.19682,
                sigma_elec=0.41314,
                rc_elec=0.71491,
                Z_nuc=9.1383,
                sigma_nuc=_site_sigma_nuc(1.16),
            ),
        ),
        "K+": (
            FluidSite(
                "K",
                19,
                ((0.0, 0.0, 0.0),),
                Z_elec=8.3230,
                a_elec=0.35529,
                sigma_elec=0.45583,
                rc_elec=0.82179,
                Z_nuc=9.3230,
                sigma_nuc=_site_sigma_nuc(1.51),
            ),
        ),
        "Cl-": (
            FluidSite(
                "Cl",
                17,
                ((0.0, 0.0, 0.0),),
                Z_elec=9.6677,
                a_elec=0.54615,
                sigma_elec=2.0 * 0.54615 / math.sqrt(math.pi),
                rc_elec=0.0,
                Z_nuc=8.6677,
                sigma_nuc=_site_sigma_nuc(1.67),
            ),
        ),
        "F-": (
            FluidSite(
                "F",
                9,
                ((0.0, 0.0, 0.0),),
                Z_elec=8.0,
                a_elec=0.38886,
                sigma_elec=2.0 * 0.38886 / math.sqrt(math.pi),
                rc_elec=0.0,
                Z_nuc=7.0,
                sigma_nuc=_site_sigma_nuc(1.19),
            ),
        ),
        "ClO4-": _clo4_sites(),
    }
