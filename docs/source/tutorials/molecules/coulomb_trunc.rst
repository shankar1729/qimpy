Coulomb truncation and checkpoint outputs
=========================================

Plane-wave DFT naturally applies periodic boundary conditions in all three dimensions.
For an isolated molecule, periodic copies in neighboring cells interact spuriously
through long-range electrostatics (dipole–dipole terms decay only as :math:`1/L^3`),
forcing unnecessarily large boxes unless those image interactions are removed.

In QimPy, you eliminate periodic image interactions simply by marking the
non-periodic axes as ``no`` in :doc:`lattice </yamldoc/qimpy.lattice.Lattice>`,
which activates truncated Coulomb potentials in :doc:`coulomb </yamldoc/qimpy.grid.coulomb.Coulomb>`.
This tutorial compares box-size convergence with and without truncation on water,
and inspects the HDF5 checkpoint outputs including Kohn-Sham orbitals.

Box-size convergence with Coulomb truncation
--------------------------------------------

Save the following input for a water molecule in ``water.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        a: 16.0
      periodic: [no, no, no]
      center: [0.0, 0.0, 0.0]

    ions:
      pseudopotentials:
        - SG15/$ID_ONCV_PBE.upf
      fractional: no
      coordinates:
        - [H, 0.0, -1.432, +0.6]
        - [H, 0.0, +1.432, +0.6]
        - [O, 0.0,  0.000, -0.6]

    electrons:
      basis:
        ke-cutoff: 25.0

Setting ``periodic: [no, no, no]`` automatically switches ``coulomb`` to the
numerical Wigner-Seitz truncated Coulomb kernel centered at ``lattice.center``
(here ``[0, 0, 0]``, matching the molecule's center of coordinates). Setting
``coulomb: {analytic: yes}`` instead selects spherical truncation of radius ``a / 2``.

To test convergence with box length ``a`` from 12 to 24 bohrs, reuse ``water.yaml``
directly from the command line using ``-O`` / ``--override``:

.. code-block:: bash

    for a in 12 16 20 24; do
        python -m qimpy.dft -i water.yaml -O lattice.system.a=$a lattice.periodic="[yes, yes, yes]" checkpoint=water-${a}-per.h5 | tee water-${a}-per.out
        python -m qimpy.dft -i water.yaml -O lattice.system.a=$a checkpoint=water-${a}-iso.h5 | tee water-${a}-iso.out
    done
    grep "Relax:" water-*-per.out water-*-iso.out

Comparing periodic vs. truncated total energies (using PBE norm-conserving pseudopotentials):

========= ======================== ========================
``a``     Periodic (:math:`E_h`)   Truncated (:math:`E_h`)
========= ======================== ========================
12        -17.034069               -17.033444
16        -17.034382               -17.034147
20        -17.034311               -17.034184
24        -17.034253               -17.034176
========= ======================== ========================

With Coulomb truncation, the energy already converges to within
:math:`4 \times 10^{-5}\ E_h` by ``a = 16`` bohrs (avoiding the roughly :math:`3.4\times`
more grid points needed at ``a = 24``).

Inspecting HDF5 outputs and Kohn-Sham orbitals
----------------------------------------------

By default, QimPy saves the electronic state (``C``, ``eig``, ``f``) and fields
(``n``, ``V_ks``) in the HDF5 checkpoint (here ``water-16-iso.h5``, or run
``python -m qimpy.dft -i water.yaml`` to write ``water.h5``). Inspect the contents
with ``h5dump -H water.h5``, or read arrays directly in Python using ``h5py``:

.. code-block:: python

    import h5py
    import numpy as np

    with h5py.File("water.h5", "r") as f:
        n = f["electrons/n"][0]          # total density on real-space grid
        V_ks = f["electrons/V_ks"][0]    # self-consistent Kohn-Sham potential
        eig = f["electrons/eig"][0, 0]   # Kohn-Sham eigenvalues at Gamma
        Rbasis = f["lattice"].attrs["Rbasis"]
        dV = abs(np.linalg.det(Rbasis)) / np.prod(n.shape)
        print("N_electrons:", dV * n.sum())
        print("Valence eigenvalues (Eh):", eig)

Because ``water.h5`` stores the plane-wave coefficients ``electrons/C``, you can
reconstruct and visualize individual real-space Kohn-Sham orbitals directly from
the checkpoint without rerunning DFT. Below we plot the highest occupied orbital
(``orbital[3]``, the :math:`1b_1` oxygen lone pair) with opposite-sign lobes in
yellow and cyan using ``qimpy.interfaces.x3d``:

.. code-block:: python

    from qimpy.interfaces.x3d import Contour, view_checkpoint

    view_checkpoint(
        "water.h5",
        contours=[
            Contour("orbital[3]", level=+0.06, color=(0.95, 0.85, 0.1, 0.7)),
            Contour("orbital[3]", level=-0.06, color=(0.0, 0.75, 0.95, 0.7)),
        ],
    )

Because ``lattice.periodic`` is ``[no, no, no]``, ``view_checkpoint`` automatically
centers the molecule inside the box for unbroken rendering. Drag to rotate the
interactive 3D HOMO lobes below:

.. raw:: html

   <iframe src="../../_static/x3d/water_orbital.html"
           style="width: 100%; height: 420px; border: 1px solid #ddd; border-radius: 4px;"
           title="Interactive 3D HOMO orbital of H2O"></iframe>

To export the same orbital to an XSF file for VESTA or XCrySDen, pass
``--data-symbol`` with the orbital selector and ``--center``:

.. code-block:: bash

    (qimpy) $ python -m qimpy.interfaces.xsf -c water.h5 -x water-homo.xsf -d "orbital[3]" --center

Try ``orbital[0]`` through ``orbital[2]`` as well: ``orbital[0]`` is nodeless,
while higher occupied states show characteristic nodal planes reflecting the
molecular symmetry.
