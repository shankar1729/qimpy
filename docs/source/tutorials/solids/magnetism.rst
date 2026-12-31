Collinear and non-collinear magnetism
=====================================

Spin-unpolarized calculations pair electrons in doubly occupied spatial
orbitals (:math:`n_\uparrow = n_\downarrow`). Many transition-metal systems,
however, lower their energy through exchange splitting between spin channels,
leading to net spin polarization in a single direction, or even non-collinear
spin textures, where spin directions change with position.
This tutorial covers collinear ferromagnetism in BCC iron and symmetry-reduced
non-collinear spin ordering in a frustrated chromium trimer.

Collinear ferromagnetism (BCC Fe)
---------------------------------

Iron crystallizes in a body-centered cubic lattice with :math:`a = 5.42\ a_0`
(2.87 Å). Enable spin polarization via ``electrons.spin-polarized: yes`` and set
an initial magnetization guess via ``electrons.fillings`` in ``fe_bcc.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        modification: body-centered
        a: 5.42

    ions:
      pseudopotentials:
        - GBRV/$ID_pbesol.uspp
      coordinates:
        - [Fe, 0, 0, 0]

    electrons:
      xc:
        functional: gga-pbesol
      spin-polarized: yes
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [12, 12, 12]
      fillings:
        smearing: fermi
        kT: 0.01
        M: 3.0
        M-constrain: no

    grid:
      ke-cutoff: 100.0

    checkpoint: fe_bcc.h5

Run the calculation:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i fe_bcc.yaml | tee fe_bcc.out

Observe how collinear spin affects the initialization and output log:

* The 48 space-group symmetries reduce the :math:`12 \times 12 \times 12` k-mesh
  to 72 irreducible k-points, with 2 explicit spin channels each.
* Every ``FillingsUpdate`` line prints the total magnetization ``M`` alongside
  ``mu`` and ``n_electrons``. Starting from ``M = 3.0`` with
  ``M-constrain: no``, the magnetization relaxes self-consistently to
  ``M: [2.25625]`` Bohr magnetons at :math:`A = -125.101529\ E_h`.
* The Löwdin population printout after ``SCF`` convergence estimates an atomic
  moment ``{Q: +0.06450, M: 2.26786}`` on Fe.

Controlling total magnetization and magnetic fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can also constrain the total spin moment (fixed-spin-moment calculation) or
apply an external Zeeman field ``B`` via ``--override``:

.. code-block:: bash

    # Fixed total magnetization (M = 1.5 mu_B):
    (qimpy) $ python -m qimpy.dft -c 4 -i fe_bcc.h5 \
      -O electrons.fillings.M=1.5 electrons.fillings.M-constrain=yes \
      checkpoint=fe_bcc_constrained.h5 | tee fe_bcc_constrained.out

    # Free magnetization under external magnetic field (B = 0.005):
    (qimpy) $ python -m qimpy.dft -c 4 -i fe_bcc.yaml \
      -O electrons.fillings.M-constrain=no electrons.fillings.B=0.005 \
      checkpoint=fe_bcc_B.h5 | tee fe_bcc_B.out

Holding ``M = 1.5`` raises the energy by :math:`0.00393\ E_h`
(:math:`A = -125.097596\ E_h`, Löwdin ``M: 1.50957``), whereas applying
``B = 0.005`` increases the unconstrained moment to ``M: [2.48652]`` (Löwdin
``M: 2.49806``).

Inspecting and visualizing spin density
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In collinear spin-polarized checkpoints, ``/electrons/n`` has shape
``(2, Nx, Ny, Nz)`` (``(2, 24, 24, 24)`` here), storing total charge density in
``n[0]`` and spin magnetization density :math:`n_\uparrow - n_\downarrow` in
``n[1]``. ``qimpy.interfaces.x3d`` and ``qimpy.interfaces.xsf`` expose
``n_up``, ``n_dn``, and ``M`` directly:

.. code-block:: python

    from qimpy.interfaces.x3d import Contour, view_checkpoint

    view_checkpoint(
        "fe_bcc.h5",
        contours=[
            Contour("M", level=+0.05, color=(0.95, 0.4, 0.1, 0.7)),
            Contour("M", level=-0.0015, color=(0.1, 0.6, 0.95, 0.7)),
        ],
        repeat=(2, 2, 2),
    )

.. raw:: html

   <iframe src="../../_static/x3d/fe_spin.html"
           style="width: 100%; height: 420px; border: 1px solid #ddd; border-radius: 4px;"
           title="Interactive 3D spin density M in a 2x2x2 BCC Fe cell"></iframe>

The strong positive spin lobes (orange) are localized on the Fe :math:`3d` sites,
surrounded by a weak negative interstitial polarization (blue). The same field can be
exported to XSF with ``python -m qimpy.interfaces.xsf -c fe_bcc.h5 -x fe_M.xsf -d M``.

Non-collinear magnetism (frustrated Cr\ :sub:`3`)
-------------------------------------------------

When magnetic moments point in different spatial directions (such as
geometrically frustrated triangular magnets or spin spirals), set both
``spin-polarized: yes`` and ``spinorial: yes`` under ``electrons``, and specify
3-component initial magnetic vectors ``M: [Mx, My, Mz]`` per ion in ``cr3_nc.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: hexagonal
        a: 10.0
        c: 8.0

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp
      fractional: no
      coordinates:
        - [Cr,  2.500000,  0.000000, 0.0, {M: [ 3.0,  0.000000, 0.0]}]
        - [Cr, -1.250000,  2.165064, 0.0, {M: [-1.5,  2.598076, 0.0]}]
        - [Cr, -1.250000, -2.165064, 0.0, {M: [-1.5, -2.598076, 0.0]}]

    electrons:
      spin-polarized: yes
      spinorial: yes
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [1, 1, 2]
      fillings:
        smearing: fermi
        sigma: 0.01

    grid:
      ke-cutoff: 100.0

    checkpoint: cr3_nc.h5

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i cr3_nc.yaml | tee cr3_nc.out

In spinorial mode:

* QimPy enforces the magnetic space group compatible with the specified axial
  moment vectors, reducing the 24 point-group symmetries of the hexagonal
  lattice to 6 space-group symmetries with basis.
* ``FillingsUpdate`` converges to zero net magnetization
  ``M: [0.00000, 0.00000, 0.00000]``, while the Löwdin analysis preserves the
  frustrated 120° texture with local moments of magnitude :math:`4.276\ \mu_B`:
  ``[4.27566, 0, 0]``, ``[-2.13783, +3.70283, 0]``, and
  ``[-2.13783, -3.70283, 0]``.
* ``/electrons/n`` in ``cr3_nc.h5`` has shape ``(4, 48, 48, 40)``, storing
  ``(n_tot, M_x, M_y, M_z)`` on the real-space density grid.
