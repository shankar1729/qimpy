Metal surfaces and solid–liquid interfaces
==========================================

Extending the 2D :doc:`graphene <twod>` setup to multi-layer metal slabs lets us
compute surface formation energies, work functions, potentials of zero charge
(PZCs), and interfacial charge distributions in vacuum and liquid electrolyte.

Here we simulate a 3-layer Pt(111) slab in vacuum and 1.0 M aqueous NaF using
:doc:`CANDLE </yamldoc/qimpy.fluid.variants.CANDLE>`, compare surface energies
and potentials, introduce a planar-averaging analysis script, and demonstrate
spatial cavity masking via :doc:`fluid.cavity-mask </yamldoc/qimpy.fluid.CavityMask>`.

Bulk reference and Pt(111) vacuum slab
--------------------------------------

First compute the bulk FCC Pt reference energy per atom (:math:`a = 7.41\ a_0`,
3.92 Å) in ``pt_bulk.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        modification: face-centered
        a: 7.41

    ions:
      pseudopotentials:
        - GBRV/$ID_pbesol.uspp
      coordinates:
        - [Pt, 0, 0, 0]

    electrons:
      xc:
        functional: gga-pbesol
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [8, 8, 8]
      fillings:
        smearing: fermi
        sigma: 0.01

    grid:
      ke-cutoff: 100.0

    checkpoint: pt_bulk.h5

For the (111) surface, transform FCC lattice vectors to a hexagonal supercell
with in-plane lattice constant :math:`a_{111} = a / \sqrt{2} = 5.23966\ a_0` and
interlayer spacing :math:`d_{111} = a / \sqrt{3} = 4.27817\ a_0`. Using three
symmetric layers in a :math:`c = 30.0\ a_0` box
(:math:`\Delta z = d_{111} / c = 0.142606`) in ``pt111_vacuum.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: hexagonal
        a: 5.23966
        c: 30.0
      periodic: [yes, yes, no]

    ions:
      pseudopotentials:
        - GBRV/$ID_pbesol.uspp
      coordinates:
        - [Pt,  0.333333333333, -0.333333333333, -0.142606]
        - [Pt,  0.000000000000,  0.000000000000,  0.000000]
        - [Pt, -0.333333333333,  0.333333333333,  0.142606]

    electrons:
      xc:
        functional: gga-pbesol
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [8, 8, 1]
      fillings:
        smearing: fermi
        sigma: 0.01

    grid:
      ke-cutoff: 100.0

    coulomb:
      embed: yes

    checkpoint: pt111_vacuum.h5

.. important::

   **Why ``coulomb.embed: yes`` matters for slabs**: Analytic 2D slab Coulomb
   truncation cuts off interactions at half the Coulomb box height
   (:math:`|z - z'| = L_z^{\mathrm{coul}}/2`). For a single atomic sheet
   (:doc:`twod`), :math:`L_z = 20\text{--}30\ a_0` already keeps all pairs
   inside :math:`L_z/2`. Here, the 3-layer slab spans :math:`z \in [-4.28, +4.28]\ a_0`
   (over :math:`10\ a_0` including valence tails), so an un-embedded
   :math:`L_z = 30\ a_0` cell has :math:`|z - z'| > 15\ a_0` between opposite
   surfaces and outer vacuum, distorting the vacuum potential. Enabling
   ``coulomb.embed: yes`` doubles the Coulomb grid along :math:`z` to
   :math:`60\ a_0` at minimal extra cost while keeping the electronic grid at
   :math:`30\ a_0` (and matches the embedded grid used by solvation next).

Run both vacuum calculations:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i pt_bulk.yaml | tee pt_bulk.out
    (qimpy) $ python -m qimpy.dft -c 4 -i pt111_vacuum.yaml | tee pt111_vacuum.out

Solvated Pt(111) interface and PZC
----------------------------------

Restart from ``pt111_vacuum.h5`` in 1.0 M aqueous NaF with ``CANDLE`` in
``pt111_CANDLE.yaml``:

.. code-block:: yaml

    checkpoint-in: pt111_vacuum.h5

    coulomb:
      embed: yes

    fluid:
      solvent: H2O
      ions:
        Na+: 1.0 M
        F-: 1.0 M
      linear:
        CANDLE: {}
      save:
        end: [phi, shape, rho_bound]

    checkpoint: pt111_CANDLE.h5

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i pt111_CANDLE.yaml | tee pt111_CANDLE.out

Compute the surface formation energy (dividing by :math:`2 A_{\mathrm{cell}}`
for top and bottom faces; here :math:`A_{\mathrm{cell}} = 23.776\ a_0^2` and
:math:`E_{\mathrm{bulk}} = -105.277867\ E_h`), work function
:math:`\Phi_{\mathrm{vac}} = -\mu_{\mathrm{vac}}`, and PZC relative to SHE
(:math:`V_{\mathrm{SHE}} = -(\mu_{\mathrm{solv}} - \mu_{\mathrm{SHE}})` with
the CANDLE calibration :math:`\mu_{\mathrm{SHE}} = -4.66\ \text{eV}`):

=============== ==================== ============================== ======================
Environment     Energy (:math:`E_h`) :math:`E_{\mathrm{surf}}` (eV/nm\ :sup:`2`) :math:`\mu` (eV)
=============== ==================== ============================== ======================
Vacuum          -315.775111          11.952                         -5.753 (:math:`\Phi = 5.753\ \text{eV}`)
1 M NaF (CANDLE) -315.776392         11.691                         -5.499 (:math:`V_{\mathrm{PZC}} = +0.839\ \text{V}` vs. SHE)
=============== ==================== ============================== ======================

Solvation stabilizes the Pt(111) surface slightly (:math:`-0.261\ \text{eV/nm}^2`)
and shifts :math:`\mu` upward by :math:`+0.254\ \text{eV}` due to interfacial
water dipole orientation, giving a PZC of :math:`+0.839\ \text{V}` vs. SHE.

Planar averaging along the surface normal
-----------------------------------------

For slab checkpoints, averaging 3D fields over the in-plane :math:`(x, y)` axes
makes interfacial electron tails, cavity boundaries, and double-layer bound
charge easy to inspect quantitatively. Because ``pt111_CANDLE.h5`` saves
``n`` on the solute grid centered at :math:`z = 0` and ``fluid/*`` fields on the
2× embedded fluid cell, using ``prepare_solute_geometry`` and
``align_field_to_solute`` from :mod:`qimpy.interfaces._checkpoint` aligns both
onto a common :math:`z` axis cleanly:

.. code-block:: python

    import h5py
    import matplotlib.pyplot as plt
    import numpy as np
    from qimpy.interfaces._checkpoint import align_field_to_solute, prepare_solute_geometry

    with h5py.File("pt111_CANDLE.h5", "r") as f:
        geo = prepare_solute_geometry(f, center=(False, False, True))
        Rbasis_sol, _, _, periodic, center_sol, shape_sol, shift_frac_sol, wrap_axes = geo
        Lz_sol = float(np.linalg.norm(Rbasis_sol[:, 2]))

        def planar_z(field_name: str) -> tuple[np.ndarray, np.ndarray]:
            field = align_field_to_solute(
                f, field_name, Rbasis_sol, shape_sol, periodic,
                center_sol, shift_frac_sol, wrap_axes,
            )
            dz = float(np.linalg.norm(field.Rbasis[:, 2])) / field.data.shape[2]
            z = np.arange(field.data.shape[2]) * dz + field.origin[2]
            return z, field.data.mean(axis=(0, 1))

        z_n, n_avg = planar_z("n")
        z_fl, shape_avg = planar_z("fluid/shape")
        _, rho_b_avg = planar_z("fluid/rho_bound")

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.0, 5.2))
    axes[0].plot(z_n, n_avg, "k-")
    axes[0].set_ylabel(r"$\bar{n}(z)$ [$a_0^{-3}$]")
    axes[1].plot(z_fl, shape_avg, "C0-")
    axes[1].set_ylabel("Fluid cavity shape")
    axes[2].plot(z_fl, rho_b_avg, "C1-")
    axes[2].axhline(0.0, color="k", ls="dotted", lw=0.8)
    axes[2].set_ylabel(r"$\bar{\rho}_{\mathrm{bound}}(z)$ [$a_0^{-3}$]")
    axes[2].set_xlabel(r"$z$ [$a_0$] (centered in solute cell)")
    axes[2].set_xlim(0.0, Lz_sol)
    plt.tight_layout()
    plt.savefig("Pt111_planar_avg.png", dpi=150)

.. image:: Pt111_planar_avg.png

Notice the three Pt layers centered at :math:`z = 15\ a_0`, the smooth transition
of the fluid cavity ``shape`` from 0 in the slab interior to 1 in bulk
electrolyte, and the dipolar ``rho_bound`` peaks at both solid–liquid interfaces.

Excluding interior cavities with ``fluid.cavity-mask.slab``
-----------------------------------------------------------

In open oxide slabs, wide-gap insulators, or tight interlayer geometries where
isodensity contours can leave unphysical nonzero ``shape`` pockets inside the
solid interior (or when solvating only one side of an asymmetric slab),
``fluid.cavity-mask.slab`` enforces a smooth ``erfc`` exclusion mask over
fractional interval ``[start, stop]`` along ``axis``:

.. code-block:: yaml

    fluid:
      solvent: H2O
      ions:
        Na+: 1.0 M
        F-: 1.0 M
      cavity-mask:
        slab:
          axis: 2
          start: -0.15
          stop: 0.15
          sigma: 0.5
      linear:
        CANDLE: {}

You can optionally supply separate ``start-ion`` and ``stop-ion`` bounds if
bulk electrolyte ions should be excluded over a wider region than the solvent
dielectric. For this close-packed Pt(111) slab, the electron density already
keeps interior ``shape`` at :math:`< 10^{-13}`, so adding the mask reproduces
the identical free energy (:math:`-315.776392\ E_h`) while guarding against
interior fluid pockets cleanly.
