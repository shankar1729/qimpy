DFT+U for correlated magnetic insulators
========================================

Semilocal functionals such as PBE suffer from self-interaction errors,
which lead to the well-known underestimation of band gaps in DFT.
This can be particularly severe for localized :math:`3d` or :math:`4f` shells,
where the artificial delocalization of these orbitals can even close the band
gap of transition-metal oxides, predicting them to be metallic instead of insulating.
This tutorial demonstrates rotationally invariant
:doc:`DFT+U </yamldoc/qimpy.dft.electrons.xc.PlusU>` 
to address this issue, using antiferromagnetic rock-salt FeO as an example.

Antiferromagnetic supercell setup
---------------------------------

The primitive rock-salt FCC cell of FeO contains only a single Fe atom, which would
force a ferromagnetic solution. To allow opposite spins on adjacent (001) Fe
planes, double the third lattice vector using ``lattice.scale: [1, 1, 2.01]``
(with a small 0.5% symmetry-breaking distortion along :math:`z` so symmetries do
not artificially constrain the magnetic planes) and assign opposite initial
moments ``{M: +5}`` and ``{M: -5}`` in ``feo_base.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        modification: face-centered
        a: 8.16
      scale: [1, 1, 2.01]

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp
      coordinates:
        - [Fe, 0.0, 0.0, 0.00, {M: +5}]
        - [Fe, 0.0, 0.0, 0.50, {M: -5}]
        - [O,  0.5, 0.5, 0.25]
        - [O,  0.5, 0.5, 0.75]

    electrons:
      spin-polarized: yes
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [6, 6, 3]
      fillings:
        smearing: fermi
        kT: 0.01

    grid:
      ke-cutoff: 100.0

First run bare PBE, then add a Hubbard correction :math:`U - J = 0.158\ E_h`
(4.3 eV) on the Fe :math:`d` shell via ``electrons.xc.plus-U``:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i feo_base.yaml -O checkpoint=feo_pbe.h5 | tee feo_pbe.out
    (qimpy) $ python -m qimpy.dft -c 4 -i feo_base.yaml \
      -O 'electrons.xc.plus-U={Fe d: 0.158}' checkpoint=feo_u.h5 | tee feo_u.out

In YAML input files, specify ``plus-U`` directly inside ``electrons.xc`` (for
example ``plus-U: {'Fe d': 4.3 eV}`` or ``0.158`` in Hartrees; optional leading
shell indices such as ``1d`` or ``2p`` disambiguate multiple bound shells of
the same angular momentum in a pseudopotential).

Band-gap opening and localized moments
--------------------------------------

Inspect the eigenvalues and occupations stored in ``feo_pbe.h5`` and
``feo_u.h5``:

.. code-block:: python

    import h5py
    import numpy as np

    for name in ("feo_pbe.h5", "feo_u.h5"):
        with h5py.File(name, "r") as f:
            eig = np.asarray(f["electrons/eig"][:])
            occ = np.asarray(f["electrons/fillings/f"][:])
            vbm = float(eig[occ > 0.5].max())
            cbm = float(eig[occ < 0.5].min())
            print(f"{name}: gap = {(cbm - vbm) * 27.211386:.3f} eV")

===================== ==================== ==================== ======================
Method                Energy (:math:`E_h`) Fe Löwdin ``M``      Gap (eV)
===================== ==================== ==================== ======================
Bare ``gga-pbe``      -282.641945          antiferromagnetic    0.04 (metallic)
``plus-U: Fe d``      -282.526577          ±3.747               1.71 (insulating)
===================== ==================== ==================== ======================

In both runs, total magnetization ``M`` remains zero while the local Fe moments
alternate between the two sublattices (and O atoms carry zero net moment).
Adding ``+U`` stabilizes high-spin localized :math:`3d` occupations by penalizing
fractional occupancy, opening a 1.71 eV insulating gap where bare PBE leaves the
:math:`d` bands essentially closed across the Fermi level.

Checkpoint variables for DFT+U
------------------------------

When ``plus-U`` is active, checkpoints store two HDF5 datasets under
``/electrons/xc/plus_U`` (each of shape ``(n_spins, n_orb_tot, n_orb_tot)``,
here ``(2, 10, 10)`` for two spin channels and two 5-orbital Fe :math:`d` shells):

* ``rho`` (in checkpoint group ``density``): the atomic orbital occupation matrices.
* ``U_rho`` (in checkpoint group ``potential``): the Hubbard orbital potential matrices.

Keep this in mind when customizing :doc:`checkpoint outputs </tutorials/checkpoints>`:
fixed-Hamiltonian band structure calculations (``electrons.fixed-H``) with DFT+U
need ``U_rho`` from the ``potential`` group, which is included automatically in
the default ``end`` stage.
