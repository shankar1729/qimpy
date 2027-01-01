Two-dimensional materials
=========================

Having covered isolated molecules (`periodic: [no, no, no]`) and bulk
crystals (`periodic: [yes, yes, yes]`), this section treats layered and
slab geometries that are periodic in two in-plane dimensions and finite along
the surface normal:

.. code-block:: yaml

    lattice:
      periodic: [yes, yes, no]

This selects 2D slab Coulomb truncation along the third lattice vector, allowing
the vacuum potential to decay exponentially away from the layer(s) so that
absolute Kohn-Sham eigenvalues and work functions converge rapidly with cell
height.

Here we demonstrate 2D slab truncation on monolayer graphene, verify its Dirac
cone at :math:`K`, and test work-function convergence against vertical box size
:math:`L_z`.

Monolayer graphene and Dirac-point band structure
-------------------------------------------------

Set up a single graphene sheet (peeled from the AB-stacked graphite cell in
:doc:`../solids/lattice_opt`) in ``graphene.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: hexagonal
        a: 4.651
        c: 15.0
      periodic: [yes, yes, no]

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp
      coordinates:
        - [C, 0.000000000000,  0.000000000000, 0.0]
        - [C, 0.333333333333, -0.333333333333, 0.0]

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [12, 12, 1]
      fillings:
        smearing: fermi
        sigma: 0.01

    grid:
      ke-cutoff: 100.0

    checkpoint: graphene.h5

Note ``k-mesh.size: [12, 12, 1]``: with non-periodic boundary conditions along
:math:`z`, only a single k-point is needed along the third axis.
Run the SCF calculation:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i graphene.yaml | tee graphene.out

Next, evaluate the band dispersion along :math:`\Gamma \to M \to K \to \Gamma`
in ``bandstruct.yaml``:

.. code-block:: yaml

    include: graphene.yaml

    electrons:
      k-mesh: null
      k-path:
        dk: 0.03
        points:
          - [0.000000,  0.000000, 0.0, $\Gamma$]
          - [0.500000,  0.000000, 0.0, M]
          - [0.666667, -0.333333, 0.0, K]
          - [0.000000,  0.000000, 0.0, $\Gamma$]
      fixed-H: graphene.h5
      fillings:
        n-bands: 8

    checkpoint: bandstruct.h5

Run and plot relative to the Fermi level using :mod:`qimpy.interfaces.bandstructure`:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -c 4 -i bandstruct.yaml | tee bandstruct.out
    (qimpy) $ python -m qimpy.interfaces.bandstructure \
      -c bandstruct.h5 -u eV -r -y -6 6 -o graphene_bandstructure.png

.. image:: graphene_bandstructure.png

The valence and conduction :math:`\pi` bands cross at :math:`E - \mu = 0`
at the :math:`K` point, forming graphene's characteristic linear Dirac cone.

Work-function convergence with slab Coulomb truncation
------------------------------------------------------

For a neutral slab or 2D sheet in vacuum, 2D Coulomb truncation fixes the
zero of electrostatic potential at :math:`z \to \pm\infty`, so :math:`-\mu`
directly equals the work function :math:`\Phi`. Without truncation (3D
periodic boundary conditions), the mean potential has an arbitrary cell-average
offset that shifts :math:`\mu` slowly as :math:`1/L_z`.

Compare ``periodic: [yes, yes, no]`` against ``periodic: [yes, yes, yes]`` across
vertical cell heights :math:`L_z \in \{15, 20, 25, 30\}\ a_0` using
``--override``:

.. code-block:: bash

    for Lz in 15 20 25 30; do
      python -m qimpy.dft -c 4 -i graphene.yaml -O "lattice.system.c=${Lz}" checkpoint=null
      python -m qimpy.dft -c 4 -i graphene.yaml -O "lattice.system.c=${Lz}" "lattice.periodic=[yes, yes, yes]" checkpoint=null
    done

.. list-table::
   :header-rows: 1
   :widths: 16 26 26 26

   * - :math:`L_z` (:math:`a_0`)
     - :math:`\mu` (truncated, :math:`E_h`)
     - :math:`\Phi = -\mu` (eV)
     - :math:`\mu` (periodic, :math:`E_h`)
   * - 15
     - -0.154242
     - 4.197
     - +0.020075
   * - 20
     - -0.155654
     - 4.236
     - -0.023978
   * - 25
     - -0.155683
     - 4.236
     - -0.050313
   * - 30
     - -0.155682
     - 4.236
     - -0.067875

With 2D slab truncation, the work function converges exponentially to
:math:`4.236\ \text{eV}` (:math:`\mu = -0.15568\ E_h`) already by
:math:`L_z = 20\ a_0`, whereas 3D periodic boundary conditions continue drifting
substantially even at :math:`L_z = 30\ a_0`.
(The work function can be extracted with similar covergence from the 
periodic boundary condition results, by subtracting the electrostatic potential
in the vacuum region far away from the graphene; this boundary condition is 
instead automatically satisfied in the slab-truncated case.)
