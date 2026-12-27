from typing import NamedTuple

from qimpy.io import Unit, InvalidInputException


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
    "CH3CN": DielectricProperty(
        epsilon_0=38.8, epsilon_inf=1.81, p_mol=1.89, N_bulk=1.709e-3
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
    "CH3CN": CavitationProperty(
        N_bulk=1.709e-3,
        R_vdw=2.12 * Unit.MAP["Angstrom"],
        P_vap=antoine_pvap(DEFAULT_TEMPERATURE, 6.52111, 1492.375, -24.208),
        sigma_bulk=1.88e-5,
    ),
}


class IonProperty(NamedTuple):
    """Ion properties used in Linear and Nonlinear fluid models."""

    Z: float  #: Charge on ion
    Rhs: float  #: Hard-sphere radius of ion (to set packing limit)


ION_PROPERTIES: dict[str, IonProperty] = {
    "Na+": IonProperty(Z=+1.0, Rhs=0.986 * Unit.MAP["Angstrom"]),
    "K+": IonProperty(Z=+1.0, Rhs=1.433 * Unit.MAP["Angstrom"]),
    "Cl-": IonProperty(Z=-1.0, Rhs=1.837 * Unit.MAP["Angstrom"]),
    "F-": IonProperty(Z=-1.0, Rhs=1.27 * Unit.MAP["Angstrom"]),
    "ClO4-": IonProperty(Z=-1.0, Rhs=2.34 * Unit.MAP["Angstrom"]),
}


def set_solvent_properties(
    solvent: str,
    property_map: dict[str, NamedTuple],
    specified_values: dict[str, float | None],
    model,
) -> None:
    """Merge default and specified solvent properties/parameters.
    Get default properties from `property_map` for `solvent`.
    Replace them by any explicitly specified values from `specified_values`.
    Ensure that every property has been set (if solvent is not specified)
    and then set all of them as attrs of `model`."""
    if solvent:
        if solvent not in property_map:
            raise InvalidInputException(
                f"{solvent=} not parameterized for {model.__class__.__name__}."
                f" Available options: {', '.join(property_map.keys())}"
            )
        defaults = property_map[solvent]
        for key, value in specified_values.items():
            if value is None:
                specified_values[key] = getattr(defaults, key)

    for key, value in specified_values.items():
        if value is None:
            raise InvalidInputException(
                f"{key} must be specified explicitly for {model.__class__.__name__}"
                " when solvent is not specified."
            )
        setattr(model, key, value)
