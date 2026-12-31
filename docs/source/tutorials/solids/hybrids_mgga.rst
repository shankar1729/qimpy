Meta-GGAs and hybrid functionals in solids
==========================================

Semilocal GGA functionals such as PBE underestimate semiconductor band gaps
because they lack derivative discontinuities and retain electron
self-interaction. Moving up Jacob's ladder to kinetic-energy-dependent
meta-GGAs (:math:`\tau`-dependent functionals like ``mgga-r2scan``) and
hybrid functionals that mix in nonlocal exact Fock exchange (such as
``hyb-hse06`` and ``hyb-pbe0``) progressively restores accurate electronic
structure and band gaps.

This tutorial compares ``gga-pbe``, ``mgga-r2scan``, ``hyb-hse06``, and
``hyb-pbe0`` on bulk diamond silicon, and demonstrates a targeted
:math:`\Gamma \to X` band structure path using ``fixed-H``.

.. note::

   QimPy supports ultrasoft pseudopotentials for both meta-GGAs (density- and
   :math:`\tau`-augmentation) and exact exchange (via pair-density
   augmentation). However, evaluating exact exchange with ultrasoft pair
   augmentation is several times slower than with norm-conserving pseudopotentials,
   so this tutorial uses norm-conserving SG15 pseudopotentials
   to keep run times under ~1.5 minutes per hybrid calculation.

Comparing GGA, meta-GGA, and hybrids on Si
------------------------------------------

Define a compact bulk silicon setup in ``si_base.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        modification: face-centered
        a: 10.263

    ions:
      pseudopotentials:
        - SG15/$ID_ONCV_PBE.upf
      coordinates:
        - [Si, 0.00, 0.00, 0.00]
        - [Si, 0.25, 0.25, 0.25]

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [4, 4, 4]
      fillings:
        n-bands: 8

Evaluate all four functionals using ``--override``:

.. code-block:: bash

    for xc in gga-pbe mgga-r2scan hyb-hse06 hyb-pbe0; do
      python -m qimpy.dft -c 4 -i si_base.yaml \
        -O "electrons.xc.functional=${xc}" "checkpoint=si_${xc}.h5" | tee "si_${xc}.out"
    done

Notice several key details in the logs and checkpoints:

* **Meta-GGA kinetic-energy density**: Under ``mgga-r2scan``, checkpoints store
  the positive kinetic-energy density ``tau`` and potential ``V_tau`` alongside
  ``n`` and ``V_ks`` (in groups ``density`` and ``potential``, respectively).
* **Exact-exchange regularization and ACE**: Hybrid functionals initialize an
  :doc:`exact-exchange </yamldoc/qimpy.dft.electrons.xc.exact_exchange.ExactExchange>`
  operator (default ``regularization: wigner-seitz-truncated``, using an
  unscreened 0D truncated Coulomb kernel for ``hyb-pbe0`` or a range-separated
  :math:`\omega = 0.11\ a_0^{-1}` screened kernel for ``hyb-hse06``). Adaptively
  Compressed Exchange (``use-ace: yes``, enabled by default) accelerates SCF inner
  loops by compressing the exact-exchange action onto low-rank projectors rebuilt
  each outer step.

Extracting the direct gap at :math:`\Gamma` from ``/electrons/eig`` on the
:math:`4 \times 4 \times 4` mesh:

.. list-table::
   :header-rows: 1
   :widths: 20 22 22 24

   * - Functional
     - Total :math:`A` (:math:`E_h`)
     - ``EXX`` (:math:`E_h`)
     - Direct :math:`\Gamma` gap (eV)
   * - ``gga-pbe``
     - -7.875982
     - —
     - 2.543
   * - ``mgga-r2scan``
     - -7.877989
     - —
     - 2.713
   * - ``hyb-hse06``
     - -7.878534
     - -0.416182
     - 3.339
   * - ``hyb-pbe0``
     - -7.881825
     - -0.534956
     - 4.021

Resolving the indirect gap along :math:`\Gamma \to X` with ``fixed-H``
----------------------------------------------------------------------

Although the direct :math:`\Gamma`-point gap is available directly on the
:math:`4 \times 4 \times 4` SCF mesh, silicon has an **indirect** fundamental
band gap whose conduction band minimum (CBM) sits roughly 85% of the way along
:math:`\Gamma \to X` (fractional coordinates near ``[0, 0.425, 0.425]``). A
coarse :math:`4 \times 4 \times 4` grid only samples fractions ``0``, ``0.25``,
and ``0.5``, missing the true CBM. Instead of converging a much denser SCF grid,
we can evaluate non-SCF eigenvalues along a tailored 6-interval :math:`\Gamma \to X`
path (``dk: 0.11``, giving 7 k-points whose fifth step ``[0, 0.4167, 0.4167]``
at 83.3% lands right near the CBM) using ``electrons.fixed-H``.

In semilocal DFT (see :doc:`band_structures`), a ``fixed-H`` calculation only
needs the local Kohn-Sham potential ``V_ks`` (the ``potential`` checkpoint
group). Hybrid functionals, however, evaluate the Fock exchange operator from the
occupied Kohn-Sham orbitals :math:`C_{n\mathbf{k}}` and occupations
:math:`f_{n\mathbf{k}}` on the reference ``k-mesh``, so ``fixed-H`` requires the
reference checkpoint to contain the ``state`` group (wavefunctions ``C`` and
fillings ``f``, saved by default at ``end``) on a matching wavefunction grid
shape.

Create ``si_gx.yaml`` targeting the top valence and lowest conduction bands:

.. code-block:: yaml

    include: si_base.yaml

    electrons:
      k-mesh: null
      k-path:
        dk: 0.11
        points:
          - [0.0, 0.0, 0.0, $\Gamma$]
          - [0.0, 0.5, 0.5, X]
      fillings:
        n-bands: 5
        n-bands-extra: 3
      davidson:
        eig-threshold: 1.e-6

Setting ``n-bands: 5`` with ``n-bands-extra: 3`` gives Davidson an 8-band
subspace while stopping as soon as bands 0–4 (covering the VBM at band 3 and CBM
at band 4) are converged to ``1.e-6`` :math:`E_h`, keeping the hybrid band-path
step fast across all four functionals:

.. code-block:: bash

    for xc in gga-pbe mgga-r2scan hyb-hse06 hyb-pbe0; do
      python -m qimpy.dft -c 4 -i si_gx.yaml \
        -O "electrons.xc.functional=${xc}" \
           "electrons.fixed-H=si_${xc}.h5" \
           "checkpoint=band_${xc}.h5" | tee "band_${xc}.out"
    done

.. note::

   Along an arbitrary ``k-path``, ACE projectors built on the ``k-mesh`` cannot
   be reused directly, so Davidson evaluates full exact exchange against the
   unfolded occupied states in ``si_${xc}.h5``. Focusing the path tightly on
   :math:`\Gamma \to X` keeps this cost modest on a few CPU cores (~1–1.5 min
   per hybrid).

Comparing the resulting indirect gap
:math:`E_{\text{CBM}}(\mathbf{k}_{5/6}) - E_{\text{VBM}}(\Gamma)` from
``band_${xc}.h5``:

.. list-table::
   :header-rows: 1
   :widths: 22 24 24 24

   * - Functional
     - Indirect gap (eV)
     - Direct :math:`\Gamma` gap (eV)
     - CBM location
   * - ``gga-pbe``
     - 0.541
     - 2.543
     - ``[0, 0.4167, 0.4167]``
   * - ``mgga-r2scan``
     - 0.690
     - 2.713
     - ``[0, 0.4167, 0.4167]``
   * - ``hyb-hse06``
     - 1.182
     - 3.339
     - ``[0, 0.4167, 0.4167]``
   * - ``hyb-pbe0``
     - 1.837
     - 4.021
     - ``[0, 0.4167, 0.4167]``

On the tailored :math:`\Gamma \to X` path, ``gga-pbe`` predicts only 0.541 eV
and ``mgga-r2scan`` raises it to 0.690 eV, whereas screened hybrid
``hyb-hse06`` gives **1.182 eV** in close agreement with experiment (~1.17 eV),
and global hybrid ``hyb-pbe0`` widens the gap further to 1.837 eV.

You can visualize all four band dispersions together around the mid-gap
reference (:math:`E - \mu`) using ``qimpy.interfaces.bandstructure`` with
``-r`` (``--relative-to-mu``) and ``-y`` (``--ylim``):

.. code-block:: bash

    (qimpy) $ python -m qimpy.interfaces.bandstructure \
      -c band_gga-pbe.h5 band_mgga-r2scan.h5 band_hyb-hse06.h5 band_hyb-pbe0.h5 \
      -l PBE r2SCAN HSE06 PBE0 \
      -u eV -r -y -3 3 \
      -o Si_hybrids_bandstructure.png

.. image:: Si_hybrids_bandstructure.png
