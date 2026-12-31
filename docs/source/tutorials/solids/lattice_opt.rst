Lattice optimization and dispersion corrections
===============================================

So far, the solid tutorials have kept the simulation cell fixed. Optimizing a
crystal structure in general requires relaxing both the internal ionic
coordinates and the lattice vectors simultaneously, and for weakly bound layered
or molecular crystals also requires van der Waals (dispersion) corrections beyond
semilocal DFT.

This tutorial demonstrates:

1. Simultaneous lattice and ionic relaxation of strained diamond silicon,
   including multi-stage restarts that rebuild the plane-wave basis on the
   relaxed cell.
2. Dispersion-corrected cell optimization of layered graphite using
   :doc:`DFT-D2 </yamldoc/qimpy.dft.ions.vdw.D2>` and
   :doc:`DFT-D3 </yamldoc/qimpy.dft.ions.vdw.D3>`.

Simultaneous lattice and ionic relaxation (diamond Si)
------------------------------------------------------

Set ``lattice.movable: yes`` in ``si_stage1.yaml`` on a deliberately expanded
diamond silicon cell (cubic lattice constant :math:`a = 11.3\ a_0`, about 10%
larger than equilibrium) with perturbed internal coordinates:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        modification: face-centered
        a: 11.3
      movable: yes

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp
      fractional: yes
      coordinates:
        - [Si, 0.00, 0.00, 0.00]
        - [Si, 0.30, 0.30, 0.30]

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [6, 6, 6]

    grid:
      ke-cutoff: 100.0

    geometry:
      relax:
        n-iterations: 15
        stress-threshold: 1.e-5

    checkpoint: si_stage1.h5

Run stage 1:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i si_stage1.yaml | tee si_stage1.out

Each ``Relax`` step now prints the ``Rbasis`` matrix (columns in bohrs), the
Cartesian ``Stress`` tensor (:math:`E_h/a_0^3`), the ``Strain`` tensor relative
to the initial cell, and a ``|stress|`` convergence metric alongside ``fmax``:

* Use ``lattice.move-scale`` (default ``[1, 1, 1]``) to precondition lattice
  motion relative to internal ionic degrees of freedom or to constrain specific
  lattice vectors by setting their scale factor to ``0`` (for example,
  ``move-scale: [0, 0, 1]`` optimizes only the third lattice vector).
* Setting ``lattice.compute-stress: yes`` computes and reports the stress tensor
  even when ``lattice.movable`` is disabled.

In stage 1, L-BFGS converges in 9 iterations to ``A = -9.595866 Eh`` with
symmetric fractional positions ``[0.02495, ...]`` and ``[0.27505, ...]``
(restoring the ideal ``0.25`` diamond sublattice spacing with a harmless global
translation) and a relaxed lattice parameter :math:`a = 10.333\ a_0`.

Multi-stage restart resetting the plane-wave basis
--------------------------------------------------

During a single relaxation, QimPy holds the FFT grid dimensions and plane-wave
basis index table fixed while ``Rbasis`` changes. That keeps the potential energy
surface smooth for L-BFGS (avoiding discontinuous Pulay steps as reciprocal
lattice vectors cross ``ke-cutoff``), but after a large volume change the fixed
basis no longer corresponds precisely to the requested ``ke-cutoff`` (here,
``(36, 36, 36)`` with average ``n_basis: 1540.4`` was chosen for :math:`a = 11.3`).

Note that restarting via ``checkpoint-in: si_stage1.h5`` reloads the stored
``grid`` and ``basis`` index table from the checkpoint rather than regenerating
them. To continue on a freshly initialized basis matching the relaxed cell,
export the relaxed ``Rbasis`` and fractional positions from ``si_stage1.h5`` into
``si_relaxed_geom.yaml``:

.. code-block:: python

    import h5py
    import numpy as np
    import yaml
    from qimpy.interfaces._checkpoint import get_ion_symbols

    with h5py.File("si_stage1.h5", "r") as f:
        Rbasis = np.asarray(f["lattice"].attrs["Rbasis"], dtype=float)
        pos = np.asarray(f["ions/positions"][:], dtype=float)
        symbols = get_ion_symbols(f)

    geom = {
        "lattice": {"vectors": np.round(Rbasis.T, 8).tolist()},
        "ions": {
            "fractional": True,
            "coordinates": [
                [str(s), *np.round(p, 8).tolist()] for s, p in zip(symbols, pos)
            ],
        },
    }
    with open("si_relaxed_geom.yaml", "w") as out:
        yaml.safe_dump(geom, out, sort_keys=False)

Include ``si_relaxed_geom.yaml`` in ``si_stage2.yaml`` and run a second
relaxation:

.. code-block:: yaml

    include: si_relaxed_geom.yaml

    lattice:
      movable: yes

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [6, 6, 6]

    grid:
      ke-cutoff: 100.0

    geometry:
      relax:
        n-iterations: 10
        stress-threshold: 1.e-5

    checkpoint: si_stage2.h5

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i si_stage2.yaml | tee si_stage2.out

Because stage 2 initializes from scratch on the relaxed geometry, QimPy selects
a smaller wavefunction grid ``(32, 32, 32)`` with ``n_basis: 1179.2``, and
converges in 1 step (``|stress|: 8.8e-7``, residual strain ``~1e-6``) at
:math:`a = 10.333\ a_0` (:math:`5.468` Å, within 0.7% of the experimental
:math:`10.263\ a_0`, typical for PBE).

Visualizing the lattice + ion relaxation trajectory
---------------------------------------------------

Since ``geometry.relax`` records both ``positions`` and ``Rbasis`` at each
step in ``/geometry/action/history``, ``qimpy.interfaces.x3d`` animates both the
deforming unit cell wireframe and atomic motion in notebooks (using ``repeat=(2, 2, 2)``
to visualize multiple periodic cells):

.. code-block:: python

    from qimpy.interfaces.x3d import view_checkpoint

    view_checkpoint("si_stage1.h5", animated=True, repeat=(2, 2, 2))

.. raw:: html

   <iframe src="../../_static/x3d/si_relax.html"
           style="width: 100%; height: 420px; border: 1px solid #ddd; border-radius: 4px;"
           title="Animated 3D trajectory of strained diamond Si cell and ion relaxation"></iframe>

You can also export the full variable-cell trajectory as an animated XSF file
(``PRIMVEC`` + ``PRIMCOORD`` per frame) for external viewers:

.. code-block:: bash

    (qimpy) $ python -m qimpy.interfaces.xsf -c si_stage1.h5 -x si_relax.axsf --animated

Dispersion corrections (graphite)
---------------------------------

While PBE describes strong covalent bonds accurately (such as Si above and the
in-plane :math:`sp^2` graphene sheets), it omits long-range van der Waals (vdW)
correlations that bind layers together. Hexagonal AB-stacked graphite
(experimental :math:`a = 4.651\ a_0`, :math:`c = 12.676\ a_0`, interlayer
spacing :math:`c/2 = 3.35\ \text{Å}`) makes this shortcoming clear.

Define the common graphite setup in ``graphite_base.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: hexagonal
        a: 4.651
        c: 12.676
      movable: yes

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp
      fractional: yes
      coordinates:
        - [C,  0.000000000000,  0.000000000000, 0.0]
        - [C,  0.333333333333, -0.333333333333, 0.0]
        - [C,  0.000000000000,  0.000000000000, 0.5]
        - [C, -0.333333333333,  0.333333333333, 0.5]

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [12, 12, 4]
      fillings:
        smearing: Fermi
        sigma: 0.01

    grid:
      ke-cutoff: 100.0

    geometry:
      relax:
        n-iterations: 12
        stress-threshold: 1.e-5

Now compare four cases by creating small wrapper YAML files (or overriding via
``-O``):

* **No dispersion (``graphite_pbe.yaml``)**:

  .. code-block:: yaml

      include: graphite_base.yaml
      checkpoint: graphite_pbe.h5

* **DFT-D2 (``graphite_d2.yaml``)**: adds Grimme's pairwise :math:`-s_6 C_6 / R^6`
  term (`Initializing DFT-D2 dispersion: C: C6: 30.354 Eh*a0^6 R0: 2.744 a0`,
  with optional per-element ``overrides`` and global scaling ``s6``):

  .. code-block:: yaml

      include: graphite_base.yaml
      ions:
        vdw:
          d2: {}
      checkpoint: graphite_d2.h5

* **DFT-D3 with Becke–Johnson damping (``graphite_d3_bj.yaml``, default for ``d3``)**
  and **zero damping (``graphite_d3_zero.yaml``)**: compute coordination-dependent
  :math:`C_6` and :math:`C_8` coefficients dynamically from local geometry:

  .. code-block:: yaml

      include: graphite_base.yaml
      ions:
        vdw:
          d3:
            damping: bj   # or 'zero'
      checkpoint: graphite_d3_bj.h5

Run all four relaxations:

.. code-block:: bash

    for tag in pbe d2 d3_bj d3_zero; do
      python -m qimpy.dft -c 4 -i "graphite_${tag}.yaml" | tee "graphite_${tag}.out"
    done

All methods reproduce the stiff in-plane covalent lattice constant :math:`a`
within :math:`0.2\%`, whereas the interlayer :math:`c` spacing separates them
cleanly:

.. list-table::
   :header-rows: 1
   :widths: 28 16 16 16 18

   * - Method
     - :math:`a` (:math:`a_0`)
     - :math:`c` (:math:`a_0`)
     - :math:`\Delta c`
     - Energy (:math:`E_h`)
   * - Experiment
     - 4.651
     - 12.676
     - —
     - —
   * - ``gga-pbe`` (no vdW)
     - 4.660
     - 14.820
     - +16.9%
     - -22.980207
   * - ``ions.vdw.d2``
     - 4.652
     - 12.134
     - -4.3%
     - -22.996949
   * - ``ions.vdw.d3`` (``zero``)
     - 4.658
     - 12.932
     - +2.0%
     - -22.992637
   * - ``ions.vdw.d3`` (``bj``)
     - 4.657
     - 12.674
     - -0.02%
     - -23.001430

Without dispersion, PBE severely overestimates the interlayer spacing by nearly
17%. DFT-D2 captures interlayer binding but slightly overbinds (:math:`-4.3\%`),
while geometry-dependent DFT-D3 brings :math:`c` within 2% under zero damping and
virtually onto the experimental spacing under Becke–Johnson damping.
