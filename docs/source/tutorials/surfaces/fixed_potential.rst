Fixed-potential calculations for electrochemistry
=================================================

Electrochemical reactions occur at constant electrode potential :math:`V`
rather than constant electron count :math:`N`. In continuum electrolyte models,
the bulk electrolyte far from the electrode establishes a zero electrostatic
potential reference, so fixing the electron chemical potential
:math:`\mu` via :doc:`electrons.fillings </yamldoc/qimpy.dft.electrons.Fillings>`
(``mu-constrain: yes``) holds the electrode potential fixed and optimizes the
grand potential :math:`\Phi(\mu) = A(N) - \mu N`.

Since an electron has charge :math:`-e`, raising the electrode potential by
:math:`\Delta V` relative to the potential of zero charge (PZC) lowers the
chemical potential:

.. math::

    \mu = \mu_{\mathrm{PZC}} - \frac{\Delta V\ [\mathrm{V}]}{27.211386\ \mathrm{eV}/E_h}

and the excess electron count :math:`\Delta N = N(\mu) - N_0` equilibrates at
each potential with opposite counter-charge in the electrolyte ions
(``fluid.ions``).

.. important::

    Because neutral metal slabs have equal top and bottom (111) faces, excess
    charge distributes equally across both faces, so the surface charge density
    per face is :math:`\sigma = -e\,\Delta N / (2 A_{\mathrm{cell}})`.


Variational ``electrons.minimize`` vs. ``SCF``
----------------------------------------------

Fixed-potential DFT couples Fermi fillings directly to the long-wavelength
electrostatic potential across the solid–liquid double layer, making charge
sloshing and nonlinear electrolyte responses challenging for standard density
mixing in :doc:`electrons.scf </yamldoc/qimpy.dft.electrons.SCF>`. For example,
stepping the 3-layer Pt(111) slab directly to :math:`+0.6\ \mathrm{V}` vs. PZC
in ``CANDLE`` under default ``SCF`` fails to converge in 50 iterations, even
with :ref:`charge-step-max <charge_step_max_note>`.

Using variational :doc:`electrons.minimize </yamldoc/qimpy.dft.electrons.Minimize>`
optimizes :math:`(C, H_{\mathrm{aux}})` along a strict variational line
minimization of :math:`\Phi` and converges cleanly across all potentials. When
coupling fixed-:math:`\mu` minimization to nonlinear electrolytes
(:doc:`fluid.nonlinear </yamldoc/qimpy.fluid.Nonlinear>`), large initial
subspace-rotation steps can inject dozens of electrons on the first line-search
trial; setting ``subspace-rotation-factor: 0.05`` keeps the initial
:math:`H_{\mathrm{aux}}` preconditioner well-conditioned while
``subspace-rotation-adjust`` tunes it dynamically during CG iterations.

.. _charge_step_max_note:

.. note::

    If you run fixed-:math:`\mu` with ``electrons.scf``,
    ``electrons.fillings.charge-step-max`` (default ``0.01`` of
    ``n_electrons_neutral``, with an internal floor of 1 electron) clamps
    transient per-step electron-count swings between updates.


Chained fixed-potential sweep with ``--override``
-------------------------------------------------

Starting from the neutral PBE ``CANDLE`` checkpoint ``pt111_CANDLE.h5`` from
:doc:`metal_surfaces` (:math:`N_0 = 48.0`, :math:`\mu_0 = -0.196856\ E_h`), you
can sweep applied potentials using chained checkpoints and ``-O`` / ``--override``
without writing a separate input file per voltage:

.. code-block:: bash

    # Positive potentials relative to CANDLE PZC (mu0 = -0.196856 Eh):
    mpirun -n 4 python -m qimpy.dft -i pt111_CANDLE.h5 \
      -O "electrons.minimize={}" "electrons.fillings.mu=-0.207881" \
         "electrons.fillings.mu-constrain=yes" \
      checkpoint=candle_+0.3.h5 -o candle_+0.3.out

    mpirun -n 4 python -m qimpy.dft -i candle_+0.3.h5 \
      -O "electrons.minimize={}" "electrons.fillings.mu=-0.218906" \
         "electrons.fillings.mu-constrain=yes" \
      checkpoint=candle_+0.6.h5 -o candle_+0.6.out

    # Negative potentials:
    mpirun -n 4 python -m qimpy.dft -i pt111_CANDLE.h5 \
      -O "electrons.minimize={}" "electrons.fillings.mu=-0.185831" \
         "electrons.fillings.mu-constrain=yes" \
      checkpoint=candle_-0.3.h5 -o candle_-0.3.out

    mpirun -n 4 python -m qimpy.dft -i candle_-0.3.h5 \
      -O "electrons.minimize={}" "electrons.fillings.mu=-0.174806" \
         "electrons.fillings.mu-constrain=yes" \
      checkpoint=candle_-0.6.h5 -o candle_-0.6.out

For comparison with a nonlinear electrolyte, repeat from ``pt111_vac.h5`` using
:doc:`GLSSA13 </yamldoc/qimpy.fluid.variants.GLSSA13>`:

.. code-block:: bash

    # First obtain the neutral GLSSA13 PZC state (mu0 = -0.195812 Eh):
    mpirun -n 4 python -m qimpy.dft -i pt111_vac.h5 \
      -O "electrons.minimize={}" "fluid.solvent=H2O" \
         "fluid.ions={Na+: 1.0 M, F-: 1.0 M}" "fluid.nonlinear={GLSSA13: {}}" \
      checkpoint=glssa_0.0.h5 -o glssa_0.0.out

    # Then sweep e.g. dV = +0.3 V (mu = -0.206837 Eh) with damped subspace rotation:
    mpirun -n 4 python -m qimpy.dft -i glssa_0.0.h5 \
      -O "electrons.minimize={subspace-rotation-factor: 0.05}" \
         "electrons.fillings.mu=-0.206837" "electrons.fillings.mu-constrain=yes" \
      checkpoint=glssa_+0.3.h5 -o glssa_+0.3.out

Chaining each checkpoint from the adjacent potential reuses both the
self-consistent wavefunctions/density and the converged fluid potential
``fluid/phi``, converging each voltage in a single run.


Linear vs. nonlinear differential capacitance
---------------------------------------------

From the converged electron counts (:math:`N - 48.0`) and cell area
:math:`2 A_{\mathrm{cell}} = \sqrt{3}\,a_{111}^2 \times (0.529177\times 10^{-8}\ \mathrm{cm}/a_0)^2 = 1.3316\times 10^{-15}\ \mathrm{cm}^2`,
we extract the surface charge :math:`\sigma` and differential capacitance
:math:`C_{\mathrm{diff}} = d\sigma/dV` across :math:`[-0.6, +0.6]\ \mathrm{V}` vs. PZC:

.. list-table:: Pt(111) charging curve in 1 M aqueous NaF (PBE)
   :header-rows: 1

   * - :math:`V - V_{\mathrm{PZC}}` [V]
     - :math:`\sigma_{\mathrm{CANDLE}}` [:math:`\mu\mathrm{C/cm^2}`]
     - :math:`C_{\mathrm{diff,CANDLE}}` [:math:`\mu\mathrm{F/cm^2}`]
     - :math:`\sigma_{\mathrm{GLSSA13}}` [:math:`\mu\mathrm{C/cm^2}`]
     - :math:`C_{\mathrm{diff,GLSSA13}}` [:math:`\mu\mathrm{F/cm^2}`]
   * - -0.6
     - -20.82
     - 46.7
     - -9.28
     - 15.4
   * - -0.3
     - -6.82
     - 34.7
     - -4.65
     - 15.5
   * - 0.0
     - 0.00
     - 17.0
     - 0.00
     - 15.3
   * - +0.3
     - +3.40
     - 11.6
     - +4.52
     - 15.0
   * - +0.6
     - +6.94
     - 11.8
     - +9.03
     - 15.0

Plotting both curves side by side:

.. image:: Pt111_charging_curve.png

Two distinct physical regimes appear immediately:

* **Charge-asymmetric linear model (CANDLE)** tracks the electron density
  envelope asymmetrically around PZC via its electrostatic cavity
  coupling, yielding ~3–4× larger capacitance on the negatively charged side
  (cations / positive interface potential) than on the positively charged side.
* **Charge-symmetric nonlinear model (GLSSA13)** pairs a symmetric isodensity
  cavity with nonlinear Langevin dielectric saturation and steric ion packing,
  producing a nearly symmetric charging curve around :math:`15\ \mu\mathrm{F/cm^2}`
  over this moderate potential window.

Note also that the grand potential :math:`\Phi(\mu)` satisfies the
thermodynamic Legendre relation :math:`\partial \Phi / \partial \mu = -N`: for
``CANDLE``, :math:`\Phi` moves from :math:`-306.553001\ E_h` at PZC
(:math:`A_0 - \mu_0 N_0`) to :math:`-307.613091\ E_h` at :math:`-0.6\ \mathrm{V}`
(:math:`\Delta\Phi = -1.060090\ E_h`, comprising :math:`-N_0\Delta\mu = -1.058400\ E_h`
plus the negative capacitive energy :math:`-\frac{1}{2} C (\Delta V)^2`).
