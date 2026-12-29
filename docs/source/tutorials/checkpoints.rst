Checkpoints and Restarts
========================

QimPy stores calculation settings and state in self-contained HDF5 (``.h5``)
checkpoint files, mirroring the YAML input hierarchy. Every component's input
parameters are stored as HDF5 attributes alongside binary datasets for wavefunctions,
densities, potentials, atomic geometry, and trajectory history.

Output and Input Files (``checkpoint`` vs. ``checkpoint-in``)
-------------------------------------------------------------

When running a YAML input file such as ``calc.yaml``:

.. code-block:: bash

    python -m qimpy.dft -i calc.yaml

* ``checkpoint`` controls **where checkpoints are written**. If omitted in YAML,
  the CLI defaults it to ``<yaml_stem>.h5`` (``calc.h5`` above). Set ``checkpoint: null``
  to disable writing checkpoints altogether.
* ``checkpoint-in`` controls **whether an existing checkpoint is loaded at startup**,
  and defaults to ``null`` (start from scratch). QimPy does **not** automatically
  reload ``calc.h5`` when re-running ``calc.yaml``.

Per-Stage and Iteration-Numbered Checkpoints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``checkpoint`` may be either a single filename string or a mapping from stage names
to filenames or format templates:

.. code-block:: yaml

    checkpoint:
      geometry: geom_{:04d}.h5
      end: final.h5

For ``qimpy.dft``, valid stages are ``geometry`` (written after each relaxation or
molecular dynamics step) and ``end`` (written at the end of the calculation). Any
``{:04d}`` (or ``{i_iter:04d}``) format placeholder is replaced by the iteration
index. Omitting a stage from the dictionary skips writing checkpoints at that stage.

For ``qimpy.transport``, valid stages are ``step`` (regular collated output frames
during time evolution) and ``end`` (final step or steady-state solution).

During repeated overwrites of the same file (such as ``calc.h5``), QimPy writes
to ``calc.h5.part`` and atomically rotates the previous file to ``calc.h5.bak`` to
avoid corruption on wall-time limits or interruptions.

Continuing vs. Overriding Settings
----------------------------------

1. **Continue with identical settings (no YAML file)**:

   Pass an existing checkpoint file directly to ``-i``:

   .. code-block:: bash

       python -m qimpy.dft -i calc.h5

   (Works identically for ``python -m qimpy.transport -i frame0100.h5``.)
   QimPy reconstructs all component parameters from the checkpoint's HDF5
   attributes, loads saved arrays, and restores the original ``checkpoint`` and
   ``save`` settings, updating the output checkpoint just as the original YAML run
   would have done.

2. **Continue and override specific settings (``--override`` or ``checkpoint-in``)**:

   For quick parameter adjustments, such as running additional relaxation, MD, or
   time-evolution steps, pass ``-O`` / ``--override`` directly alongside an existing
   checkpoint (or YAML file) without creating a new input file:

   .. code-block:: bash

       python -m qimpy.dft -i relax.h5 -O geometry.relax.n-iterations=30

   You can pass multiple ``key.path=value`` entries (using YAML syntax, including units,
   lists, and ``null``) or inline YAML mappings, e.g. also redirecting the output
   checkpoint with ``checkpoint=extend.h5``.

   For larger modifications, create a short YAML file (e.g., ``extend.yaml``) pointing
   to the previous checkpoint via ``checkpoint-in``, specifying only the settings you want
   to change or add:

   .. code-block:: yaml

       checkpoint-in: relax.h5
       geometry:
         relax:
           n-iterations: 30

   Unspecified parameters are inherited from ``relax.h5``, while any keys set in
   ``extend.yaml`` take precedence. Because ``extend.yaml`` defaults ``checkpoint``
   to ``extend.h5``, ``relax.h5`` is left untouched.

.. note::
   When changing incompatible options during a restart, such as switching
   between relaxation and molecular dynamics or switching fluid models, only
   compatible state is loaded; incompatible child state is ignored cleanly.

Fixed-Hamiltonian (``fixed-H``) Calculations
--------------------------------------------

For band-structure or dense k-mesh NSCF runs:

.. code-block:: yaml

    include: scf.yaml
    electrons:
      fixed-H: scf.h5
      k-mesh: null
      k-path:
        dk: 0.05
        points: [[0, 0, 0, G], [0.5, 0, 0, X]]

* **Semi-local / meta-GGA / DFT+U**: Only the converged Kohn-Sham potentials in the
  ``potential`` group (``V_ks``, plus ``V_tau`` / ``V_aug_offset`` for meta-GGAs and
  ``U_rho`` for DFT+U) are needed from ``scf.h5``.
* **Hybrid / exact-exchange (EXX) functionals**: Exact exchange constructs the
  Fock operator from the occupied orbitals, so the reference SCF checkpoint must
  also include the full electronic ``state`` (in particular wavefunctions ``C`` and
  occupations ``f``).

Selecting What to Save and When (``save``)
------------------------------------------

Checkpoint contents are controlled at two levels: **variable groups** at the
root (``System`` / ``Transport``) and **individual variables or negations** on
specific child components. All ``save`` keys and variable names are validated at
startup before calculations begin.

Root-Level Variable Groups
~~~~~~~~~~~~~~~~~~~~~~~~~~

At the top level of ``qimpy.dft.System``, ``save`` maps each stage (``geometry``,
``end``) to one or more groups:

* ``minimal``: Light restart state for geometry/dynamics steps (atomic velocities,
  forces, lattice stress and strain rate, Nose-Hoover thermostat/barostat
  velocities, trajectory ``history``).
* ``state``: Full restart state (implies ``minimal``), adding wavefunctions ``C``,
  eigenvalues ``eig``, occupations ``f``, and fluid potential ``phi``.
* ``density``: Electron density ``n``, meta-GGA kinetic energy density ``tau``,
  ultrasoft ``n_aug``, and DFT+U atomic density matrix ``rho``.
* ``potential``: Kohn-Sham potential ``V_ks``, meta-GGA ``V_tau`` / ``V_aug_offset``,
  and DFT+U potential ``U_rho``.

The default DFT configuration is equivalent to:

.. code-block:: yaml

    save:
      geometry: [minimal]
      end: [state, density, potential]

This keeps intermediate ``geometry`` checkpoints fast and compact while producing
complete ``end`` checkpoints.

In ``qimpy.transport.Transport``, supported stages are ``step`` and ``end`` with
groups ``minimal`` (``observables`` and ``probes``) and ``state`` (implies ``minimal``
and adds the density matrix ``rho``), defaulting to:

.. code-block:: yaml

    save:
      step: [minimal]
      end: [state]

Per-Component Variables, Opt-In Outputs, and Negation (``-var``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Individual components accept their own ``save`` mapping using component-specific
variable names. Prefixing a name with ``-`` suppresses a variable even when its
group is active at the root:

* **Keep checkpoints compact at end by omitting wavefunctions ``C``**:

  .. code-block:: yaml

      electrons:
        save:
          end: [-C]

* **Save optional real-space fluid diagnostic fields at end**:

  Solvation cavity shapes, local permittivity, and fluid bound/ionic charge
  densities are opt-in and saved on the fluid grid (which corresponds to the
  expanded grid when Coulomb embedding is active):

  .. code-block:: yaml

      fluid:
        linear: CANDLE
        save:
          end: [shape, eps, rho_bound, rho_ion, rho]

  Available opt-in variables on ``fluid``:

  * ``shape``: Masked dielectric cavity shape function
  * ``shape_ion``: Masked ionic cavity shape function (``Linear`` / ``Nonlinear``)
  * ``eps``: Local dielectric permittivity
  * ``rho_bound``: Solvent bound charge density
  * ``rho_ion``: Electrolyte screening charge density (when electrolyte ions are present)
  * ``rho``: Total fluid charge density (``rho_bound + rho_ion``)

* **Disable trajectory history collection in relax/dynamics**:

  .. code-block:: yaml

      geometry:
        dynamics:
          history: false

  Or selectively suppress writing ``history`` at a specific stage via
  ``history: {save: {geometry: [-history]}}``.

Always-Saved Structural Metadata
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Configuration attributes (HDF5 ``attrs``) and small structural datasets needed to
reconstruct the system (such as ``lattice``, ``ions`` symbols/types/positions/``Q``/``M``,
``symmetries``, ``kpoints``, and ``basis`` index tables) are always written whenever a
checkpoint is created, regardless of ``save`` settings. Attribute writes are not
logged individually; the calculation log succinctly prints only the HDF5 path and
variable datasets written at each stage.
