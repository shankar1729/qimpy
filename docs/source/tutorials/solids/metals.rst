Metals
======

Silicon, the crystalline solid we have worked with is a semiconductor with a band gap which we identified in :doc:`band_structures`. This gap clearly demarcates occupied states from unoccupied states for all k-points, so electron fillings are straightforward: the lowest ``n_electrons / 2`` bands of all k-points are filled, and the remaining are empty. This is no longer true for metals, where one or more bands are partially filled, and these fillings (or occupation factors) must be optimized self-consistently. This tutorial introduces such a calculation for platinum.

Platinum is a face-centered cubic metal with a cubic lattice constant of 3.92 Angstroms (7.41 bohrs), which we can specify easily in the input file ``totalE.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        modification: face-centered
        a: 3.92 Å

    ions:
      pseudopotentials:
        - SG15/$ID_ONCV_PBE.upf
      coordinates:
        - [Pt, 0, 0, 0] #just one atom per unit cell
     
    electrons:
      k-mesh: 
        size: [12, 12, 12]
       
      fillings:
        smearing: fermi
        kT: 0.01 #Hartree
      
    grid:
      ke-cutoff: 100 #Hartree

The key addition is the ``fillings`` block specifying ``smearing: fermi`` and ``kT: 0.01``, which sets occupations using a Fermi function based on the current Kohn-Sham eigenvalues rather than fixing them at startup (the default used so far). The ``smearing`` option selects the functional form (Fermi-Dirac here; see :doc:`fillings </yamldoc/qimpy.dft.electrons.Fillings>` for other options), and ``kT`` sets the smearing temperature in Hartrees.

Metals are much more sensitive to k-point sampling, because for some bands, a part of the Brillouin zone is filled and the remainder is empty, separated by a Fermi surface. The number of k-points directly determines how accurately the Fermi surface(s) can be resolved. The Fermi temperature is essentially a smoothing parameter that allows us to resolve the Fermi surface accurately at moderate k-point counts. Note that the temperature we chose is around ten times room temperature in order to increase the smoothing and use a practical number of k-points.

Run the calculation (which writes ``totalE.h5`` by default) using 

.. code-block:: bash

  (qimpy) $ python -m qimpy.dft -i totalE.yaml -o totalE.out

and examine the output file. The main difference is that every SCF line is preceded by a line starting with ``FillingsUpdate``. This line reports the chemical potential ``mu`` of the Fermi function that produces the correct number of electrons with the current Kohn-Sham eigenvalues, and the number of electrons ``n_electrons``, which of course stays constant.

Also notice that the energy in the SCF lines is labeled ``F`` rather than ``Etot``. Without smearing, total energy satisfies a variational principle at fixed occupations. With electronic smearing, the occupations equilibrate at the specified smearing temperature, so the Helmholtz free energy ``F = Etot - T*S`` (where ``S`` is electronic entropy) is the appropriate variational free energy. Note the corresponding ``TS`` term in the energy breakdown at the end as well. Additionally, note that ``n_bands`` in ``fillings`` is larger than ``n_electrons / 2``, since the calculation requires empty states above the Fermi level.

Then you can specify the k-point path through the Brillouin Zone similarly to :doc:`band_structures` in ``bandstruct.yaml``:

.. code-block:: yaml

  include: totalE.yaml

  electrons:

    fillings:
      n-bands: 12
      n-bands-extra: 5

    fixed-H: totalE.h5 #fixed Hamiltonian so there's no more SCF

    k-mesh: null #de-specify the k-mesh from totalE.yaml

    k-path:
      dk: 0.05
      points:
        - [0, 0, 0, $\Gamma$]
        - [0, 0.5, 0.5, X]
        - [ 0.25, 0.75, 0.5, W]
        - [0.5, 0.5, 0.5, L]
        - [0, 0, 0, $\Gamma$]
        - [ 0.375, 0.75, 0.375, K]

and run it (producing ``bandstruct.h5`` by default) with 

.. code-block:: bash

   (qimpy) $ python -m qimpy.dft -i bandstruct.yaml -o bandstruct.out

Now when you inspect the electron fillings at each k-point using :code:`h5dump -g electrons/fillings bandstruct.h5` you should see that some bands completely filled, some bands are completely empty, and in the middle there are some partially filled bands, implying they've crossed the Fermi level. 

Finally you can produce the band structure plot with 

.. code-block:: bash

   (qimpy) $ python -m qimpy.interfaces.bandstructure -c bandstruct.h5 -o Pt_bandstructure.png

which should produce 

.. image:: Pt_bandstructure.png


