Oxide surfaces
==============

Transition-metal oxide surfaces combine alternating ionic surface sites, deep
coordination trenches between surface oxygen rows, and open bulk channels.
Using a 3-layer rutile :math:`\mathrm{TiO_2}(110)` slab in vacuum and 1.0 M
aqueous NaF (PBE with ``GBRV/$ID_pbe.uspp``), this tutorial introduces:

* Setting up multi-species insulating slabs with 2D Coulomb truncation and
  ``coulomb.embed: yes``,
* Extracting planar-averaged electron density, fluid cavity shape, bound charge,
  and electrostatic potential profiles with :mod:`qimpy.interfaces._checkpoint`,
* Comparing nonlocal :doc:`CANDLE </yamldoc/qimpy.fluid.variants.CANDLE>` against
  local isodensity :doc:`GLSSA13 </yamldoc/qimpy.fluid.variants.GLSSA13>`, and
* Suppressing unphysical interior fluid leakage with
  :doc:`fluid.cavity-mask.slab </yamldoc/qimpy.fluid.CavityMask>`.

Bulk rutile :math:`\mathrm{TiO_2}` and (110) vacuum slab
----------------------------------------------------------

First compute the bulk tetragonal rutile :math:`\mathrm{TiO_2}` reference
(:math:`a = 8.67\ a_0`, :math:`c = 5.59\ a_0`, 2 formula units / 6 atoms) in
``tio2_bulk.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: tetragonal
        a: 8.67
        c: 5.59

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp
      coordinates:
        - [Ti, 0.5000, 0.5000, 0.5]
        - [Ti, 0.0000, 0.0000, 0.0]
        - [O,  0.6958, 0.6958, 0.0]
        - [O,  0.8042, 0.1958, 0.5]
        - [O,  0.3042, 0.3042, 0.0]
        - [O,  0.1958, 0.8042, 0.5]

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [4, 4, 6]
      save:
        end: []

    grid:
      ke-cutoff: 100.0

Running ``mpirun -n 4 python -m qimpy.dft -i tio2_bulk.yaml -o tio2_bulk.out``
gives :math:`A_{\mathrm{bulk}} = -184.224061\ E_h` per bulk unit cell. Note
that PBE (``gga-pbe``) is QimPy's default exchange–correlation functional.

For the (110) surface, the in-plane orthorhombic repeat lengths are
:math:`a_{110} = \sqrt{2}\,a = 12.26123\ a_0` and :math:`b = c_{\mathrm{bulk}} =
5.59\ a_0`. Three symmetric :math:`\mathrm{TiO_2}` layers (3 bulk formula-unit
cells, 18 atoms) span :math:`17.06\ a_0` between outermost bridging oxygen atoms.
Choosing vertical box height :math:`c = 38.0\ a_0` keeps all inter-atomic
separations below :math:`c/2 = 19.0\ a_0` (required for 2D Coulomb
truncation) while leaving :math:`\sim 21\ a_0` (11.1 Å) of vacuum. In
``tio2_vac.yaml``:

.. code-block:: yaml

    lattice:
      system:
        name: orthorhombic
        a: 12.26123
        b: 5.59
        c: 38.0
      periodic: [yes, yes, no]
      center: [0.0, 0.0, 0.0]

    coulomb:
      embed: yes

    ions:
      pseudopotentials:
        - GBRV/$ID_pbe.uspp
      coordinates:
        # Ions of each species must be grouped consecutively:
        - [Ti, 0.0000, 0.5, -0.16134]
        - [Ti, 0.5000, 0.0, -0.16134]
        - [Ti, 0.0000, 0.0,  0.00000]
        - [Ti, 0.5000, 0.5,  0.00000]
        - [Ti, 0.0000, 0.5,  0.16134]
        - [Ti, 0.5000, 0.0,  0.16134]
        - [O,  0.0000, 0.0, -0.22450]
        - [O,  0.6958, 0.5, -0.16134]
        - [O,  0.3042, 0.5, -0.16134]
        - [O,  0.0000, 0.0, -0.09816]
        - [O,  0.5000, 0.0, -0.06318]
        - [O,  0.1958, 0.5,  0.00000]
        - [O,  0.8042, 0.5,  0.00000]
        - [O,  0.5000, 0.0,  0.06318]
        - [O,  0.0000, 0.0,  0.09816]
        - [O,  0.6958, 0.5,  0.16134]
        - [O,  0.3042, 0.5,  0.16134]
        - [O,  0.0000, 0.0,  0.22450]

    electrons:
      basis:
        ke-cutoff: 20.0
      k-mesh:
        size: [3, 6, 1]

    grid:
      ke-cutoff: 100.0

    checkpoint: tio2_vac.h5

.. note::

    QimPy's ``ions.coordinates`` parser requires all atoms of a given element to
    be listed consecutively (all ``Ti`` before all ``O`` above), and 2D slab
    Coulomb truncation checks that the atomic slab span along the surface normal
    is strictly less than :math:`L_z / 2`. We also keep ``coulomb.embed: yes``
    so vacuum and solvated slabs evaluate electrostatics consistently without
    artificial periodic ringing.

Nonlocal CANDLE vs. local GLSSA13 and interior fluid leakage
------------------------------------------------------------

Because rutile :math:`\mathrm{TiO_2}(110)` has narrow atomic channels in the
bulk and exposed 5-fold coordinated Ti trenches beneath the bridging oxygen
rows (:math:`|z| = 6.13\ a_0` vs. :math:`8.53\ a_0`), continuum cavities behave
very differently between nonlocal and local solvation models. Restart from
``tio2_vac.h5`` in 1.0 M aqueous NaF under both models while saving
``fluid/shape`` and ``fluid/rho_bound``:

.. code-block:: bash

    # 1. Nonlocal CANDLE solvation:
    mpirun -n 4 python -m qimpy.dft -i tio2_vac.h5 \
      -O "fluid.solvent=H2O" "fluid.ions={Na+: 1.0 M, F-: 1.0 M}" \
         "fluid.linear={CANDLE: {}}" \
         "fluid.save={end: [phi, shape, rho_bound]}" \
      checkpoint=tio2_candle.h5 -o tio2_candle.out

    # 2. Local isodensity GLSSA13 (unmasked):
    mpirun -n 4 python -m qimpy.dft -i tio2_vac.h5 \
      -O "fluid.solvent=H2O" "fluid.ions={Na+: 1.0 M, F-: 1.0 M}" \
         "fluid.nonlinear={GLSSA13: {}}" \
         "fluid.save={end: [phi, shape, rho_bound]}" \
      checkpoint=tio2_glssa.h5 -o tio2_glssa.out

Inspecting the checkpoints reveals two clear symptoms of local-cavity leakage in
``GLSSA13``:

* Inside the crystal interior (:math:`|z - L_z/2| < 8.0\ a_0`), ``CANDLE``'s
  nonlocal sphere convolution keeps ``shape`` identically zero (3D max
  :math:`8.1 \times 10^{-8}`), whereas unmasked ``GLSSA13`` develops pockets
  between subsurface layers (3D max :math:`5.15 \times 10^{-3}`, planar mean
  :math:`6.33 \times 10^{-4}`).
* At the outer bridging-oxygen plane (:math:`|z - L_z/2| \approx 8.87\ a_0`),
  ``GLSSA13`` already reaches a 3D max cavity value of :math:`0.925` inside the
  surface trenches (compared to :math:`2\times 10^{-4}` for ``CANDLE``), sharply
  over-stabilizing the surface energy and inducing a :math:`+1.77\ \text{eV}`
  internal electrostatic shift.

Fixing interior pockets with ``fluid.cavity-mask.slab``
-------------------------------------------------------

To prevent continuum fluid from leaking inside an open crystal or into unwanted
interlayer gaps, apply a smooth ``erfc`` exclusion mask over fractional
coordinates ``[start, stop]`` along ``axis`` via
:doc:`fluid.cavity-mask.slab </yamldoc/qimpy.fluid.CavityMask>`:

.. code-block:: bash

    mpirun -n 4 python -m qimpy.dft -i tio2_glssa.h5 \
      -O "fluid.cavity-mask={slab: {axis: 2, start: -0.22, stop: 0.22, sigma: 0.5}}" \
      checkpoint=tio2_glssa_mask.h5 -o tio2_glssa_mask.out

(Use separate ``start-ion`` and ``stop-ion`` bounds if bulk ions must be excluded
over a wider window than the solvent dielectric.) With ``[-0.22, +0.22]``
matching the interior of the bridging oxygen layers (:math:`\pm 0.2245`), the
mask reduces interior leakage 300× (planar mean max
:math:`6.33\times 10^{-4} \to 2.09\times 10^{-6}`):

.. list-table:: Rutile :math:`\mathrm{TiO_2}(110)` surface energies (:math:`2A = 0.3839\ \mathrm{nm}^2`), potential steps, and band-edge shifts
   :header-rows: 1

   * - Setup
     - :math:`A` [:math:`E_h`]
     - :math:`E_{\mathrm{surf}}` [:math:`\mathrm{eV/nm^2}`]
     - Interior ``shape`` mean max
     - Mid-slab :math:`\Delta \bar{V}_{\mathrm{KS}}` [eV]
     - VBM (:math:`\Delta\mathrm{VBM}`) [eV]
     - Gap [eV]
   * - Vacuum
     - -552.551678
     - 8.542
     - —
     - 0.000
     - -6.892 (0.000)
     - 0.944
   * - ``CANDLE``
     - -552.577106
     - 6.740
     - :math:`2.1\times 10^{-10}`
     - +0.096
     - -6.800 (+0.092)
     - 1.360
   * - ``GLSSA13`` (unmasked)
     - -552.600306
     - 5.095
     - :math:`6.3\times 10^{-4}`
     - +1.770
     - -5.573 (+1.319)
     - 1.529
   * - ``GLSSA13`` + slab mask
     - -552.598424
     - 5.229
     - :math:`2.1\times 10^{-6}`
     - +1.666
     - -5.656 (+1.236)
     - 1.507

Even with interior pockets eliminated by the mask, ``GLSSA13`` still predicts a
much larger surface stabilization (:math:`3.31` vs. :math:`1.80\ \mathrm{eV/nm^2}`)
because its unmasked outer cavity creeps ~2 :math:`a_0` closer to the exposed
:math:`\mathrm{Ti}` sites than water molecules physically fit; nonlocal ``CANDLE``
avoids both artifacts automatically. The band-edge shifts reinforce this
picture: in ``CANDLE``, the small interfacial potential step
(:math:`\Delta \bar{V}_{\mathrm{KS}} = +0.096\ \text{eV}`) matches the valence-band
maximum shift (:math:`\Delta\mathrm{VBM} = +0.092\ \text{eV}`), while surface
screening opens the 3-layer slab gap from :math:`0.944` to :math:`1.360\ \text{eV}`.
In ``GLSSA13``, pulling positive bound charge closer to the exposed surface pushes
the interior potential up by :math:`+1.77\ \text{eV}` (`+1.67` eV masked) and
correspondingly shifts the VBM by more than :math:`+1.2\ \text{eV}`.

Planar averaging and band-edge extraction
-----------------------------------------

For any slab checkpoint, averaging 3D fields over the in-plane :math:`(x, y)`
axes makes cavity profiles, interfacial bound charge, and electrostatic steps
easy to inspect alongside the valence and conduction band edges from
``electrons/eig``. Because solvated checkpoints store ``n`` and ``V_ks`` on the
solute grid centered at :math:`z = 0` and ``fluid/*`` datasets on the 2×
embedded fluid grid, :func:`~qimpy.interfaces._checkpoint.prepare_solute_geometry`
and :func:`~qimpy.interfaces._checkpoint.align_field_to_solute` place all fields
on a common :math:`z` coordinate cleanly:

.. code-block:: python

    import h5py
    import matplotlib.pyplot as plt
    import numpy as np
    from qimpy.interfaces._checkpoint import align_field_to_solute, prepare_solute_geometry

    EH_TO_EV = 27.211386245988

    with (
        h5py.File("tio2_vac.h5", "r") as fv,
        h5py.File("tio2_candle.h5", "r") as fc,
        h5py.File("tio2_glssa.h5", "r") as fg,
        h5py.File("tio2_glssa_mask.h5", "r") as fm,
    ):
        geo = prepare_solute_geometry(fv, center=(False, False, True))
        R, _, _, periodic, c_sol, sh, shift_f, wrap_axes = geo
        Lz = float(np.linalg.norm(R[:, 2]))

        def planar_z(f: h5py.File, name: str) -> tuple[np.ndarray, np.ndarray]:
            fld = align_field_to_solute(
                f, name, R, sh, periodic, c_sol, shift_f, wrap_axes
            )
            dz = float(np.linalg.norm(fld.Rbasis[:, 2])) / fld.data.shape[2]
            z = np.arange(fld.data.shape[2]) * dz + fld.origin[2]
            return z, fld.data.mean(axis=(0, 1))

        z_n, v_vac = planar_z(fv, "V_ks")
        _, v_can = planar_z(fc, "V_ks")
        _, v_gls = planar_z(fg, "V_ks")
        _, v_msk = planar_z(fm, "V_ks")
        z_f, s_can = planar_z(fc, "fluid/shape")
        _, s_gls = planar_z(fg, "fluid/shape")
        _, s_msk = planar_z(fm, "fluid/shape")
        _, rb_can = planar_z(fc, "fluid/rho_bound")
        _, rb_gls = planar_z(fg, "fluid/rho_bound")
        _, rb_msk = planar_z(fm, "fluid/rho_bound")

        # Extract VBM, CBM, and mid-slab potential step (144 electrons -> 72 occupied bands):
        mid = np.abs(z_n - Lz / 2) < 2.0
        vbm_vac = fv["electrons/eig"][0, :, 71].max() * EH_TO_EV
        for name, fh, v_sol in [
            ("Vacuum", fv, v_vac),
            ("CANDLE", fc, v_can),
            ("GLSSA13", fg, v_gls),
            ("GLSSA13+mask", fm, v_msk),
        ]:
            vbm = fh["electrons/eig"][0, :, 71].max() * EH_TO_EV
            cbm = fh["electrons/eig"][0, :, 72].min() * EH_TO_EV
            dv_mid = (v_sol[mid].mean() - v_vac[mid].mean() - (v_sol[0] - v_vac[0])) * EH_TO_EV
            print(f"{name:12s}: VBM={vbm:+.3f} (dVBM={vbm-vbm_vac:+.3f}), gap={cbm-vbm:.3f}, dV_KS={dv_mid:+.3f} eV")

    m_f = (z_f >= 0.0) & (z_f <= Lz)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.8, 6.4))
    axes[0].plot(z_f[m_f], s_can[m_f], label="CANDLE (nonlocal)")
    axes[0].plot(z_f[m_f], s_gls[m_f], "--", label="GLSSA13 (unmasked)")
    axes[0].plot(z_f[m_f], s_msk[m_f], "-.", label="GLSSA13 + slab mask")
    axes[0].set_ylabel("Fluid cavity shape")
    axes[0].legend(frameon=False)

    ax_in = axes[0].inset_axes([0.36, 0.22, 0.28, 0.50])
    m_in = (z_f >= 11.5) & (z_f <= 26.5)
    for prof, ls in [(s_can, "-"), (s_gls, "--"), (s_msk, "-.")]:
        ax_in.plot(z_f[m_in], prof[m_in] * 1e3, ls)
    ax_in.set_xlim(11.5, 26.5)
    ax_in.set_ylim(-0.05, 0.72)

    axes[1].plot(z_f[m_f], rb_can[m_f], label="CANDLE")
    axes[1].plot(z_f[m_f], rb_gls[m_f], "--", label="GLSSA13")
    axes[1].plot(z_f[m_f], rb_msk[m_f], "-.", label="GLSSA13 + mask")
    axes[1].set_ylabel(r"$\bar{\rho}_{\mathrm{bound}}(z)$ [$a_0^{-3}$]")
    axes[1].legend(frameon=False)

    for v_sol, lbl, ls in [
        (v_can, "CANDLE", "-"),
        (v_gls, "GLSSA13", "--"),
        (v_msk, "GLSSA13 + mask", "-."),
    ]:
        axes[2].plot(z_n, (v_sol - v_vac - (v_sol[0] - v_vac[0])) * EH_TO_EV, ls, label=lbl)
    axes[2].set_ylabel(r"$\Delta \bar{V}_{\mathrm{KS}}(z)$ [eV]")
    axes[2].set_xlabel(r"$z$ [$a_0$] (slab centered at $L_z/2 = 19\ a_0$)")
    axes[2].set_xlim(0.0, Lz)
    plt.tight_layout()
    plt.savefig("TiO2_110_planar_avg.png", dpi=180)

.. image:: TiO2_110_planar_avg.png

Notice in the inset how the two unmasked ``GLSSA13`` interior pockets between the
outer and central :math:`\mathrm{TiO_2}` sheets vanish under the slab mask and
never appear in nonlocal ``CANDLE``. In the middle panel, ``GLSSA13`` pulls positive
bound charge ~1 :math:`a_0` closer to the slab than ``CANDLE``, driving the larger
interior electrostatic potential step and VBM upward shift in the bottom panel
(note also the faint interior bound-charge ripples around :math:`z \approx 15.8`
and :math:`22.2\ a_0` that disappear once the slab mask is applied).
