Open-shell systems, Hartree-Fock, and hybrids
==============================================

This tutorial covers spin-polarized calculations, self-interaction error, exact
exchange, and hybrid functionals in QimPy using an isolated hydrogen atom.

First, set up a spin-unpolarized hydrogen atom calculation in a 15-bohr truncated
cubic box. Save the following to ``Hatom.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        a: 15.0  # bohrs
      periodic: [no, no, no]

    ions:
      pseudopotentials:
        - SG15/$ID_ONCV_PBE.upf
      coordinates:
        - [H, 0.0, 0.0, 0.0]

    electrons:
      basis:
        ke-cutoff: 25.0

and run

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -i Hatom.yaml | tee Hatom.out

With default PBE pseudopotentials, the converged energy is around
:math:`F = -0.4596\ E_h`, noticeably higher than the exact hydrogen ground-state
energy :math:`-0.5\ E_h` (:math:`-1\ \text{Ry} = -13.6\ \text{eV}`).

The reason for this discrepancy is that DFT calculations are spin-unpolarized by
default, forcing the single electron to be split equally between up and down spin
channels. For the hydrogen atom, the single electron must carry net magnetization
:math:`M = N_\uparrow - N_\downarrow = +1` or :math:`-1`. Enable spin polarization
and set initial magnetization ``M: 1`` in ``Hatom.yaml``:

.. code-block:: yaml

    electrons:
      basis:
        ke-cutoff: 25.0
      spin-polarized: yes
      fillings:
        M: 1

Rerunning QimPy now gives :math:`F = -0.4993\ E_h`, in close agreement with the exact
energy (and ``M: -1`` produces the identical result).

Self-interaction error, Hartree-Fock, and hybrid functionals
-----------------------------------------------------------

Even though the spin-polarized PBE total energy is accurate, inspect the occupied
Kohn-Sham eigenvalue saved in ``Hatom.h5``:

.. code-block:: bash

    (qimpy) $ h5dump -d /electrons/eig Hatom.h5

Notice that the occupied :math:`1s` eigenvalue under PBE is roughly
:math:`-0.279\ E_h` instead of the exact ionization energy :math:`-0.500\ E_h`.
This error comes from **self-interaction**: in semilocal functionals like PBE,
the Hartree potential spuriously makes the single electron interact with its own
charge density, and the approximate PBE exchange-correlation potential only
partially cancels that unphysical self-repulsion.

In exact Hartree-Fock (HF) exchange, self-interaction cancels identically for
one-electron systems. Hybrid functionals mix a fraction of exact exchange into
semilocal DFT to mitigate self-interaction error. You can select ``hartree-fock``
or internal hybrids such as ``hyb-pbe0`` and ``hyb-hse06`` via
:doc:`xc </yamldoc/qimpy.dft.electrons.xc.XC>` (using ``-O`` to compare directly
against ``Hatom.yaml``, writing separate checkpoints):

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -i Hatom.yaml -O electrons.xc.functional=hartree-fock checkpoint=H_hf.h5 | tee H_hf.out
    (qimpy) $ python -m qimpy.dft -i Hatom.yaml -O electrons.xc.functional=hyb-pbe0 checkpoint=H_pbe0.h5 | tee H_pbe0.out
    (qimpy) $ python -m qimpy.dft -i Hatom.yaml -O electrons.xc.functional=hyb-hse06 checkpoint=H_hse06.h5 | tee H_hse06.out

Comparing total energies and occupied eigenvalues across functionals:

================== ==================== ==========================
Functional         Energy (:math:`E_h`) Occupied eig (:math:`E_h`)
================== ==================== ==========================
``gga-pbe``        -0.499325             -0.279169
``hyb-hse06``      -0.501005             -0.320573
``hyb-pbe0``       -0.500821             -0.335488
``hartree-fock``   -0.499675             -0.499651
================== ===================== ==========================

With ``hartree-fock``, self-interaction vanishes and both the total energy and the
occupied eigenvalue recover :math:`-0.500\ E_h`, while the 25% exact-exchange
hybrids (``hyb-hse06`` screened, ``hyb-pbe0`` unscreened) partially shift the
eigenvalue downward. Internally, QimPy accelerates exact-exchange SCF iterations using
Adaptively Compressed Exchange (``exact-exchange.use-ace: yes`` by default) and
supports both norm-conserving and ultrasoft pseudopotentials.
