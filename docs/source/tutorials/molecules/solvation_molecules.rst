Solvation of molecules
======================

Many chemical reactions take place in solution rather than in vacuum.
Explicitly sampling thousands of solvent configurations with *ab initio* molecular
dynamics is computationally demanding, so continuum solvation models
provide a practical alternative by treating the equilibrium solvent response
self-consistently within individual configurations of the solute.

This tutorial computes the hydration free energy of a water molecule across
QimPy's :doc:`fluid </yamldoc/qimpy.fluid.Fluid>` hierarchy and visualizes the
induced bound charge density in the solvent.

Vacuum reference and linear continuum solvation
-----------------------------------------------

First, optimize an isolated water molecule in vacuum in ``Vacuum.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        a: 12.0
      periodic: [no, no, no]

    ions:
      pseudopotentials:
        - SG15/$ID_ONCV_PBE.upf
      fractional: no
      coordinates:
        - [O, 0.00,  0.00,  0.00]
        - [H, 0.00, +1.13, +1.45]
        - [H, 0.00, +1.13, -1.45]

    electrons:
      basis:
        ke-cutoff: 20.0

    geometry:
      relax:
        n-iterations: 10

Run the vacuum relaxation to generate ``Vacuum.h5``:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -i Vacuum.yaml | tee Vacuum.out

Next, run a continuum solvation calculation starting from the relaxed vacuum
geometry and wavefunctions in ``CANDLE.yaml``:

.. code-block:: yaml

    checkpoint-in: Vacuum.h5

    coulomb:
      embed: yes

    geometry: fixed

    fluid:
      solvent: H2O
      linear:
        CANDLE: {}
      save:
        end: [phi, rho_bound, shape]

Notice two details here:

* **Embedded fluid grid**: Non-periodic fluid calculations require embedding on
  an expanded cell (``coulomb.embed: yes``, which spans twice the cell length along
  non-periodic axes by default) so the solvent polarization decays smoothly without
  periodic-image artifacts. When starting a solvated calculation from scratch,
  ``coulomb.embed`` is enabled automatically (and QimPy first converges an initial
  vacuum step before turning on the solvent). When restarting via ``checkpoint-in``
  from a vacuum checkpoint (which saved ``embed: false``), enable ``coulomb.embed: yes``
  explicitly.
* **Optional fluid field output**: By default, checkpoints save only the fluid potential
  ``phi`` (part of the ``state`` group). Diagnostic fields such as ``rho_bound``
  (bound charge density), ``shape`` (dielectric cavity), ``eps``, and electrolyte
  ``rho_ion`` are opt-in via ``fluid.save`` and are written on the expanded fluid grid.

Run the solvated calculation:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -i CANDLE.yaml | tee CANDLE.out

The energy breakdown at the end now includes an ``Afluid`` contribution, and
subtracting the vacuum energy gives the solvation free energy
(:math:`-17.039304 - (-17.026109) = -0.013195\ E_h \approx -8.28\ \text{kcal/mol}`).

Visualizing the solvent bound charge
------------------------------------

Using ``qimpy.interfaces.x3d``, fluid fields on the expanded embedded grid are
automatically rolled and centered onto the solute unit cell, so negative and positive
induced bound charge contours wrap cleanly around the H and O atoms:

.. code-block:: python

    from qimpy.interfaces.x3d import Contour, view_checkpoint

    view_checkpoint(
        "CANDLE.h5",
        contours=[
            Contour("fluid/rho_bound", level=+0.002, color=(0.95, 0.85, 0.1, 0.65)),
            Contour("fluid/rho_bound", level=-0.002, color=(0.0, 0.75, 0.95, 0.65)),
        ],
    )

Drag to rotate the resulting interactive 3D bound charge around H\ :sub:`2`\ O
(yellow lobes near the hydrogens are the positive contour levels corresponding
to negative charge density (electron-is-positive convention for rho_bound),
while the cyan lobes near oxygen are the negative contour levels corresponding
to positive charge density):

.. raw:: html

   <iframe src="../../_static/x3d/water_solv_bound.html"
           style="width: 100%; height: 420px; border: 1px solid #ddd; border-radius: 4px;"
           title="Interactive 3D solvent bound charge around H2O"></iframe>

You can also export any fluid field to XSF for external visualization tools using:

.. code-block:: bash

    (qimpy) $ python -m qimpy.interfaces.xsf -c CANDLE.h5 -x CANDLE.xsf -d fluid/rho_bound --center

Hierarchy of fluid models in QimPy
----------------------------------

QimPy implements three fluid model classes under :doc:`fluid </yamldoc/qimpy.fluid.Fluid>`,
configurable directly in YAML or overridden on the CLI from ``CANDLE.yaml``:

* **Linear (`fluid.linear`)**: Solves the linearized Poisson-Boltzmann equation with
  a choice of cavity variants:

  * ``GLSSA13`` (default if no variant block is specified): simple isodensity cavity
    plus effective surface tension and dispersion.
  * ``SCCS``: self-consistent continuum solvation parametrizations.
  * ``CANDLE``: charge-asymmetric nonlocally-determined local-electric cavity
    (recommended general-purpose continuum model, especially for charged species and interfaces).

* **Nonlinear (`fluid.nonlinear`)**: Includes rotational dielectric saturation and
  optional asymmetric finite-size steric ion screening (useful for highly charged
  solutes and differential capacitance of electrochemical interfaces), supporting
  variants including ``GLSSA13``, ``SoftSphere``, and ``CANON``.

* **SaLSA (`fluid.salsa`)**: Spherically-averaged liquid susceptibility ansatz using a
  nonlocal angular-momentum solvent response and density-overlap cavity, providing a
  more physical (roughly an order of magnitude more expensive) nonlocal benchmark.

Comparing single-point hydration free energies on the ``a = 12`` bohr box (with
PBE norm-conserving pseudopotentials):

======================== ==================== ==========================================
Model                    Energy (:math:`E_h`) :math:`\Delta A_{\text{solv}}` (kcal/mol)
======================== ==================== ==========================================
``salsa``                -17.035618           -5.97
``GLSSA13`` (linear)     -17.037892           -7.39
``GLSSA13`` (nonlinear)  -17.037618           -7.22
``CANDLE``               -17.039304           -8.28
``SCCS``                 -17.033850           -4.86
======================== ==================== ==========================================

For a neutral water molecule (experimental hydration free energy
:math:`\approx -6.33\ \text{kcal/mol}`), all models give reasonable agreement; the
differences become dramatic for charged species such as anions, explored next.
