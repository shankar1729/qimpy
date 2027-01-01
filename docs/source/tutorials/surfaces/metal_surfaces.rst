Metal surfaces
==============

Extending the insulating :doc:`oxide slab <oxide_surfaces>` workflow to metallic
electrodes introduces electronic smearing (``fillings.smearing``), so each
calculation reports an equilibrium electron chemical potential :math:`\mu` that
gives both the vacuum work function :math:`\Phi_{\mathrm{vac}} = -\mu_{\mathrm{vac}}`
and the solvated potential of zero charge (PZC).

Here we simulate a 3-layer Pt(111) slab in vacuum and 1.0 M aqueous NaF using
:doc:`CANDLE </yamldoc/qimpy.fluid.variants.CANDLE>` with ``GBRV/$ID_pbe.uspp``,
compute its surface energy, work function, and PZC, and inspect the neutral
solid–liquid interface profile.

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
        - GBRV/$ID_pbe.uspp
      coordinates:
        - [Pt, 0, 0, 0]

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [8, 8, 8]
      fillings:
        smearing: fermi
        sigma: 0.01
      save:
        end: []

    grid:
      ke-cutoff: 100.0

Running ``mpirun -n 4 python -m qimpy.dft -i pt_bulk.yaml -o pt_bulk.out``
yields :math:`A_{\mathrm{bulk}} = -105.348420\ E_h` per Pt atom.

For the (111) surface, transform FCC lattice vectors to a hexagonal supercell
with in-plane lattice constant :math:`a_{111} = a / \sqrt{2} = 5.23966\ a_0` and
interlayer spacing :math:`d_{111} = a / \sqrt{3} = 4.27817\ a_0`. Using three
symmetric layers in a :math:`c = 30.0\ a_0` box
(:math:`\Delta z = d_{111} / c = 0.142606`) in ``pt111_vac.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: hexagonal
        a: 5.23966
        c: 30.0
      periodic: [yes, yes, no]
      center: [0.0, 0.0, 0.0]

    coulomb:
      embed: yes

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp
      coordinates:
        - [Pt, 0.000000, 0.000000, -0.142606]
        - [Pt, 0.333333, 0.666667,  0.000000]
        - [Pt, 0.666667, 0.333333,  0.142606]

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [8, 8, 1]
      fillings:
        smearing: fermi
        sigma: 0.01

    grid:
      ke-cutoff: 100.0

    checkpoint: pt111_vac.h5

With two equivalent faces of area
:math:`A_{\mathrm{cell}} = \frac{\sqrt{3}}{2} a_{111}^2 = 23.7767\ a_0^2`
(:math:`2 A_{\mathrm{cell}} = 0.133159\ \text{nm}^2`), running vacuum Pt(111)
yields:

* :math:`A_{\mathrm{vac}} = -316.000836\ E_h`, giving vacuum surface energy
  :math:`E_{\mathrm{surf,vac}} = (A_{\mathrm{vac}} - 3 A_{\mathrm{bulk}}) /
  (2 A_{\mathrm{cell}}) = 9.079\ \text{eV/nm}^2`,
* :math:`\mu_{\mathrm{vac}} = -0.206450\ E_h`, corresponding to a work function
  of :math:`\Phi_{\mathrm{vac}} = -\mu_{\mathrm{vac}} = 5.618\ \text{eV}`.

Solvated Pt(111) and potential of zero charge
---------------------------------------------

Starting from ``pt111_vac.h5``, add 1.0 M aqueous NaF using ``CANDLE`` and save
``fluid/shape`` and ``fluid/rho_bound`` for post-processing:

.. code-block:: bash

    mpirun -n 4 python -m qimpy.dft -i pt111_vac.h5 \
      -O "fluid.solvent=H2O" "fluid.ions={Na+: 1.0 M, F-: 1.0 M}" \
         "fluid.linear={CANDLE: {}}" "fluid.save={end: [phi, shape, rho_bound]}" \
      checkpoint=pt111_CANDLE.h5 -o pt111_CANDLE.out

Reusing the converged vacuum wavefunctions keeps the solvated SCF lightweight.
Because ``fluid`` automatically enables 2× Coulomb embedding along the
non-periodic :math:`z` axis (:math:`60\ a_0`), it matches ``coulomb.embed: yes``
from the vacuum run and establishes a bulk-electrolyte reference of
:math:`\phi \to 0` far from the slab. From ``pt111_CANDLE.out``:

.. list-table:: Pt(111) vacuum vs. 1.0 M NaF (CANDLE, PBE)
   :header-rows: 1

   * - Environment
     - Total energy :math:`A` [:math:`E_h`]
     - :math:`E_{\mathrm{surf}}` [:math:`\mathrm{eV/nm^2}`]
     - :math:`\mu` [:math:`E_h`]
     - :math:`-\mu` [eV]
   * - Vacuum
     - -316.000836
     - 9.079
     - -0.206450
     - 5.618
   * - 1 M NaF (CANDLE)
     - -316.002084
     - 8.823
     - -0.196856
     - 5.357

Solvation stabilizes the Pt(111) surface by :math:`-0.256\ \text{eV/nm}^2` and
shifts :math:`\mu` upward by :math:`+0.261\ \text{eV}` due to interfacial water
dipole orientation. Taking the calibrated ``CANDLE`` absolute potential of the
standard hydrogen electrode (:math:`\mu_{\mathrm{SHE}} = -4.66\ \text{eV}`), the
predicted PZC is
:math:`V_{\mathrm{SHE}}(\mathrm{PZC}) = (-\mu_{\mathrm{solv}} - 4.66\ \text{eV}) / e = +0.697\ \text{V}` vs. SHE.

Applying the planar-averaging snippet from :doc:`oxide_surfaces` to
``pt111_CANDLE.h5`` produces the interfacial profiles below:

.. image:: Pt111_planar_avg.png

Notice the three Pt layers centered at :math:`z = 15\ a_0`, the smooth cavity
transition outside the surface Pt layers (unlike :math:`\mathrm{TiO_2}(110)`,
close-packed FCC Pt keeps interior ``shape`` identically zero), and the
symmetric ``rho_bound`` dipole layers on both faces. This neutral
``pt111_CANDLE.h5`` checkpoint serves as the PZC starting state for the
:doc:`fixed_potential` tutorial.
