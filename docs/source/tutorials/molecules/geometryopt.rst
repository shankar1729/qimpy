Geometry optimization
=====================

.. image:: water.gif
    :width: 400
    :align: center

So far, we have calculated the energy of a water molecule with specified atom positions.
This tutorial shows you how to optimize the geometry of the molecule (i.e. atom positions),
and also how to continue a calculation.

This time, let's start with a very coarse geometry.
In reality, the water molecule has an O-H bond length of roughly 0.97 Angstrom and a bond angle of 104.5 degrees.
To give the geometry optimizer something to do, let's start with a bond length of 1 Angstrom and bond angle of 90 degrees.
Save the following to `water.yaml` including ionic relaxation,
and more converged box sizes and plane-wave cutoffs:

.. code-block:: yaml

    lattice:
      system:
        name: cubic
        a: 20.0

    electrons:
      basis:
        ke-cutoff: 30

    ions:
      pseudopotentials:
        - SG15/$ID_ONCV_PBE.upf
      fractional: no
      coordinates:
        - [H, 0., -0.706 Å, +0.353 Å]
        - [H, 0., +0.706 Å, +0.353 Å]
        - [O, 0.,  0.00000, -0.353 Å]

    geometry:
      relax:
        n-iterations: 3
        energy-threshold: 5.e-5
        fmax-threshold: 5.e-4    # Threshold on the maximum force

and run

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -i water.yaml -o water.out

Notice that in this run, after finishing one electronic optimization (lines starting with **SCF**),
the calculation prints a line starting with **Relax** with the same energy as the last preceding SCF step.
The next entry on that line labelled **fmax** is the maximum Cartesian force on the atoms.
This line was present even in previous calculations without geometry optimization,
but those calculations wrapped up after printing this line.
This time, however, since the maximum force is larger than the threshold we specified,
the geometry optimizer proceeds to update the atomic positions and rerun SCF.

We can examine the progress of the geometry optimizer by pulling out the lines containing **Relax**:

.. code-block:: bash

    (qimpy) $ grep Relax water.out

Note that the geometry optimizer updates the ionic positions three times (limited by the **n-iterations** we specified),
but does not yet reach the maximum force or energy-difference convergence criteria we specified.
Fortunately, the output of the calculation is automatically saved to the default HDF5 checkpoint file `water.h5` (named from `water.yaml`),
where it stores the converged wavefunctions, the updated geometry and more (check :code:`h5dump --header water.h5`).

To continue the calculation with more relaxation steps directly from `water.h5`,
use ``-O`` / ``--override`` while appending to ``water.out``:

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -i water.h5 -O geometry.relax.n-iterations=20 -o water.out

(Alternatively, for larger edits, create a continuation YAML file with
``checkpoint-in: water.h5``, ``checkpoint: water.h5``, and the modified settings.)
Note that QimPy does **not** automatically reload ``water.h5`` when re-running
``water.yaml`` unless ``checkpoint-in`` is specified or ``water.h5`` itself is passed
to ``-i``. See :doc:`/tutorials/checkpoints` for details.
To overwrite the output file when running a calculation use

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -i water.yaml -o water.out --no-append

On the other hand, if you are using tee to pipe to standard output please note that the default behavior is to overwrite the output file.
To append the output file while piping to standard output use

.. code-block:: bash

    (qimpy) $ python -m qimpy.dft -i water.yaml | tee water.out --append

Examine the output file again.
(If you appended the output file, scroll past the first calculation to where the second one begins.)
Note that unlike previous times, the calculation skips the optimization of the electronic states in the atomic-orbital
subspace (lines starting with **LCAO**) because the wavefunctions have already been read in.
The first **SCF** completes very quickly since it starts with previously converged wavefunctions at the last ionic positions.
Look at the remaining ionic steps (using grep Relax again):
the geometry optimizer now converges with maximum force within the threshold we specified.

Calculate the DFT-predicted bond length and angle from the positions written at the end of `water.out` or by using the
checkpoint file (:code:`h5dump -d /ions/positions water.h5`).
With the SG15 pseudopotentials and the PBE exchange-correlation functional,
I get a converged O-H bond length of 0.97 A and an H-O-H bond angle of 104.3 degrees.

We can visualize the geometry optimization trajectory interactively in a Jupyter
notebook directly from `water.h5` using ``qimpy.interfaces.x3d``:

.. code-block:: python

    from qimpy.interfaces.x3d import view_checkpoint

    view_checkpoint("water.h5", animated=True, center=(True, True, True))

Drag to rotate the animated relaxation trajectory below:

.. raw:: html

   <iframe src="../../_static/x3d/water_relax.html"
           style="width: 100%; height: 420px; border: 1px solid #ddd; border-radius: 4px;"
           title="Animated 3D geometry optimization of H2O"></iframe>

Alternatively, export an animated XSF trajectory using ``qimpy.interfaces.xsf``:

.. code-block:: bash

    (qimpy) $ python -m qimpy.interfaces.xsf -c water.h5 -x water.axsf --animated

Unfortunately, VESTA does not support animated XSF files.
Open this file in XCrysDen instead, and you should be able to click through a number of slides corresponding to the geometry optimization steps.
As before, you need to change the boundary settings to see the molecule intact instead of torn across the boundaries.
Change the unit of repetition in the XCrysDen menu: Display -> Unit of Repetition -> Translational asymmetric unit.
(Or pass ``--center`` when `lattice.periodic` is disabled to center it automatically.)
