Solvation of ions
=================

Neutral molecules in solution interact with the surrounding dielectric primarily
through local dipole and hydrogen-bonding response. Charged species (ions)
additionally interact strongly with mobile electrolyte ions in the solvent, and
their solvation free energies show pronounced cation–anion asymmetry: water
molecules approach negative ions more closely with their hydrogen ends than they
approach positive ions with their oxygen lone pairs.

This tutorial introduces continuum electrolyte solvation for charged species by
computing the aqueous auto-ionization free energy of water,

.. math::

   2\,\text{H}_2\text{O} \longrightarrow \text{H}_3\text{O}^+ + \text{OH}^-,

in 1.0 M aqueous NaF using QimPy's :doc:`fluid </yamldoc/qimpy.fluid.Fluid>`
models and YAML environment-variable substitution.

Reusable templates with YAML environment substitution
-----------------------------------------------------

Because all three calculations share the same simulation cell, cutoff, solvent,
electrolyte, and relaxation settings, place the shared configuration in a single
``common.yaml`` template and parameterize the solute structure and charge via
environment variables:

.. code-block:: yaml

    include: ${CONFIG}.yaml

    lattice:
      system:
        name: cubic
        a: 12.0
      periodic: [no, no, no]

    ions:
      pseudopotentials:
        - SG15/$ID_ONCV_PBE.upf
      fractional: no

    electrons:
      basis:
        ke-cutoff: 20.0
      fillings:
        charge: ${CHARGE}

    fluid:
      solvent: H2O
      ions:
        Na+: 1.0 M
        F-: 1.0 M
      linear:
        CANDLE: {}
      save:
        end: [phi, rho_bound]

    geometry:
      relax:
        n-iterations: 5
        fmax-threshold: 1.e-3

    checkpoint: ${CONFIG}.h5

Create the three solute geometry files containing only ``ions.coordinates`` (in
bohr):

* ``H2O.yaml``:

  .. code-block:: yaml

      ions:
        coordinates:
          - [O, 0.000,  0.000, 0.000]
          - [H, 0.000, +1.448, 1.122]
          - [H, 0.000, -1.448, 1.122]

* ``H3O+.yaml``:

  .. code-block:: yaml

      ions:
        coordinates:
          - [O,  0.00,  0.00,  0.00]
          - [H,  1.81, -0.25, -0.25]
          - [H, -0.25,  1.81, -0.25]
          - [H, -0.25, -0.25,  1.81]

* ``OH-.yaml``:

  .. code-block:: yaml

      ions:
        coordinates:
          - [O, 0.00, 0.00, 0.00]
          - [H, 0.00, 0.00, 1.84]

Notice two key conventions in ``common.yaml``:

* **Physical net charge**: ``electrons.fillings.charge`` specifies the physical
  net charge of the system (:math:`N_e = Z_{\text{valence}} - \text{charge}`).
  Therefore, ``H3O+`` uses ``CHARGE=+1`` and ``OH-`` uses ``CHARGE=-1``, making
  all three closed-shell 8-electron species (unlike JDFTx, where
  ``elec-initial-charge`` measures excess electron count with the opposite sign).
* **Continuum electrolyte**: ``fluid.ions: {Na+: 1.0 M, F-: 1.0 M}`` adds a
  linearized Poisson-Boltzmann (Debye-Hückel) ionic screening response with
  screening length :math:`5.74\ a_0`. We choose Na\ :sup:`+`\ /F\ :sup:`-`\  as
  a canonical non-adsorbing background electrolyte, because the continuum fluid
  only captures mean-field electrostatics and steric/cavitation effects rather
  than specific chemical binding to the solute.

Running CANDLE and comparing against GLSSA13
--------------------------------------------

Run the three ``CANDLE`` relaxations sequentially by setting ``CONFIG`` and
``CHARGE`` for each species:

.. code-block:: bash

    for pair in "H2O 0" "H3O+ +1" "OH- -1"; do
      set -- $pair
      CONFIG="$1" CHARGE="$2" python -m qimpy.dft -c 4 -i common.yaml -o "${CONFIG}_CANDLE.out"
    done

To compare against the charge-symmetric ``GLSSA13`` model without editing any
YAML files, restart single-point calculations directly from each converged
``CANDLE`` checkpoint using ``--override`` (``-O``):

.. code-block:: bash

    for sp in H2O H3O+ OH-; do
      python -m qimpy.dft -c 4 -i "${sp}.h5" \
        -O geometry=fixed 'fluid.linear={GLSSA13: {}}' "checkpoint=${sp}_GLSSA13.h5" \
        -o "${sp}_GLSSA13.out"
    done

Because ``-i ${sp}.h5`` initializes from the checkpoint without merging an input
YAML file's ``fluid.linear.CANDLE`` block, ``fluid.linear={GLSSA13: {}}`` cleanly
replaces the fluid variant while keeping all cell, ion, electron, and solvent
settings from the checkpoint.

Water auto-ionization energetics and charge asymmetry
-----------------------------------------------------

Comparing the converged free energies :math:`A` (in Hartrees, using the
packaged PBE norm-conserving pseudopotentials on the ``a = 12.0`` bohr box) gives
the electronic+solvation reaction energy
:math:`\Delta A = A(\text{H}_3\text{O}^+) + A(\text{OH}^-) - 2\,A(\text{H}_2\text{O})`:

.. list-table::
   :header-rows: 1
   :widths: 18 18 22 18 22

   * - Species
     - CANDLE :math:`A`
     - CANDLE :math:`A_{\text{fluid}}`
     - GLSSA13 :math:`A`
     - GLSSA13 :math:`A_{\text{fluid}}`
   * - H\ :sub:`2`\ O
     - -17.039352
     - -0.017120
     - -17.037910
     - -0.015232
   * - H\ :sub:`3`\ O\ :sup:`+`
     - -17.466205
     - -0.110712
     - -17.471371
     - -0.127205
   * - OH\ :sup:`-`
     - -16.566401
     - -0.133905
     - -16.520110
     - -0.074185
   * - **Reaction**
     - **+0.046097**
     -
     - **+0.084340**
     -

From the reaction free energy, the water dissociation constant follows as

.. math::

   \mathrm{p}K_w = -\log_{10}([\text{H}_3\text{O}^+][\text{OH}^-])
   = \frac{\Delta A}{\ln(10)\, k_B T} - 2\log_{10}[\text{H}_2\text{O}],

with :math:`k_B T = 0.000944\ E_h` (298 K) and :math:`[\text{H}_2\text{O}] = 55.5\ \text{M}`:

* **CANDLE**: :math:`\Delta A = +0.046097\ E_h` (+28.9 kcal/mol) predicts
  :math:`\mathrm{p}K_w = 17.7`, close to the experimental value of 14.0.
* **GLSSA13**: :math:`\Delta A = +0.084340\ E_h` (+52.9 kcal/mol) overestimates
  :math:`\mathrm{p}K_w = 35.3` by more than 21 units.

Looking at the breakdown, neutral H\ :sub:`2`\ O and cationic H\ :sub:`3`\ O\ :sup:`+`
agree closely between the two models, whereas ``GLSSA13`` severely under-solvates
the anion OH\ :sup:`-` (by 0.0463 :math:`E_h`, or 29.0 kcal/mol). By accounting
for charge asymmetry in the cavity and nonlocal response, ``CANDLE`` naturally
describes both cations and anions with a single parameterization. (Full
thermochemical accuracy also requires vibrational zero-point and thermal free
energies, which nearly cancel here because the number of O–H bonds is conserved.)

Visualizing bound charge around OH\ :sup:`-`
--------------------------------------------

Render the induced solvent bound charge density ``fluid/rho_bound`` around
``OH-.h5`` with ``qimpy.interfaces.x3d``:

.. code-block:: python

    from qimpy.interfaces.x3d import Contour, view_checkpoint

    view_checkpoint(
        "OH-.h5",
        contours=[
            Contour("fluid/rho_bound", level=+0.003, color=(0.95, 0.85, 0.1, 0.65)),
            Contour("fluid/rho_bound", level=-0.003, color=(0.0, 0.75, 0.95, 0.65)),
        ],
    )

.. raw:: html

   <iframe src="../../_static/x3d/oh_candle_bound.html"
           style="width: 100%; height: 420px; border: 1px solid #ddd; border-radius: 4px;"
           title="Interactive 3D solvent bound charge around OH-"></iframe>

Notice the tight positive bound-charge shell (yellow) drawn closely around the
negatively charged oxygen atom, balanced by negative bound charge (cyan) near the
hydrogen end. As before, you can export the same centered dataset to XSF with:

.. code-block:: bash

    (qimpy) $ python -m qimpy.interfaces.xsf -c OH-.h5 -x OH-.xsf -d fluid/rho_bound --center
