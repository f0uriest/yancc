============================
Loading Magnetic Fields
============================

Every yancc solve starts with a :class:`~yancc.Field` representing
:math:`B(\theta, \zeta)` on a single flux surface. The class has six
constructors covering the equilibrium formats yancc supports:

================================================== ================================================================
Constructor                                        Source
================================================== ================================================================
:meth:`~yancc.Field.from_desc`                     In-memory ``desc.equilibrium.Equilibrium`` object
:meth:`~yancc.Field.from_vmec`                     VMEC ``wout`` netCDF file
:meth:`~yancc.Field.from_gvec`                     ``gvec.State`` object or GVEC run directory
:meth:`~yancc.Field.from_booz_xform`               BOOZ_XFORM ``boozmn`` netCDF file
:meth:`~yancc.Field.from_ipp_bc`                   IPP ``.bc`` (Boozer coordinate) file
:meth:`~yancc.Field.from_boozer`                   Raw Boozer-coordinate data, no file
================================================== ================================================================

The shared invocation is::

    field = Field.from_<format>(source, rho, ntheta, nzeta, ...)

Conventions common to every constructor
=======================================

Radial coordinate
-----------------

Every constructor takes ``rho``, the square root of normalized toroidal
flux:

.. math::

    \rho = \sqrt{\psi_t / \psi_{t,\mathrm{LCFS}}} = \sqrt{s}.

If your input is :math:`s`, pass ``rho = np.sqrt(s)``. If it is the
dimensional minor radius :math:`r`, pass ``rho = r / a_minor``. yancc never
takes :math:`s` or :math:`r` directly. See :ref:`/quickstart.ipynb#radial-coordinate-convention` for
why this matters for gradients as well.

Surface resolution
------------------

``ntheta`` and ``nzeta`` must both be **odd**.

``nzeta`` covers a single field period :math:`[0, 2\pi / \mathrm{NFP})`,
not the full torus. The number of field periods is read from the file.

Surface angles
--------------

The field is sampled at ``field.theta`` and ``field.zeta``, uniform grids
starting at zero. Every constructor that reads an equilibrium gives the same
orientation of the angles:

* :math:`\zeta` increases counter-clockwise about the :math:`Z` axis, in the
  same direction as the cylindrical angle :math:`\phi`.
* :math:`(\rho, \theta, \zeta)` is right handed, so the Jacobian ``field.sqrtg``
  is positive.

The orientation is found from the geometry of the surface and the angles of
the source are reversed where needed. The field itself is never changed: its
direction is the one in the source, expressed in these angles. In terms of the
angles of each source:

* ``from_desc``: the DESC angles, which already have this orientation.
* ``from_vmec``: :math:`\zeta` is the VMEC toroidal angle, which is
  :math:`\phi`. VMEC angles are usually left handed (``signgs = -1``), in
  which case :math:`\theta = -\theta_\mathrm{VMEC}`.
* ``from_booz_xform`` and ``from_ipp_bc``: :math:`\zeta` is the Boozer toroidal
  angle, which increases with :math:`\phi`. Files computed from VMEC
  equilibria are usually left handed, in which case
  :math:`\theta = -\theta_\mathrm{Boozer}`.
* ``from_gvec``: GVEC angles are right handed, but the GVEC toroidal angle can
  run opposite to :math:`\phi`. In that case both angles are reversed,
  :math:`(\theta, \zeta) = (-\theta_\mathrm{GVEC}, -\zeta_\mathrm{GVEC})`.

``from_boozer`` and the ``Field`` constructor take values on the surface
without its geometry, so they cannot check the orientation. Their inputs must
be given in angles with this orientation.

Any other function on the surface that is passed to yancc has to be sampled
at ``field.theta`` and ``field.zeta`` in these angles. In particular a
function of the VMEC angles, for example output from another code that uses
them such as SFINCS, must be reflected in :math:`\theta` to be used with a
field from ``from_vmec`` of a usual (left handed) VMEC equilibrium. For
values ``f_vmec`` of shape ``(ntheta, nzeta)`` on the same uniform grid this is

.. code-block:: python

    f_yancc = np.roll(np.flip(f_vmec, axis=0), 1, axis=0)

Axisymmetric (tokamak) fields
-----------------------------

For an axisymmetric device (a tokamak) the field has no toroidal variation,
so pass ``nzeta=1`` to any constructor. yancc then treats the surface as
zeta-independent: the toroidal derivative drops out
(:math:`\partial / \partial \zeta = 0`) and the value of ``NFP`` is
irrelevant. The poloidal resolution ``ntheta`` is chosen exactly as for a
stellarator. For example::

    field = Field.from_desc(eq, rho=0.5, ntheta=17, nzeta=1)

Stellarator symmetry
--------------------

``from_vmec`` and ``from_booz_xform`` accept only stellarator-symmetric
equilibria; they raise on load if asymmetric modes are present.
Asymmetric equilibria must be loaded through ``from_desc`` or ``from_gvec``, or
constructed manually with ``from_boozer``.

By format
=========

DESC (``from_desc``)
--------------------

The most direct path if your equilibrium is already in DESC:

.. code-block:: python

    import desc
    from yancc import Field

    eq = desc.examples.get("NCSX")
    field = Field.from_desc(eq, rho=0.5, ntheta=17, nzeta=37)

``eq`` must be a single ``desc.equilibrium.Equilibrium`` instance. Non-stellarator
symmetric and stellarator symmetric equilibria are both supported.

VMEC ``wout`` (``from_vmec``)
-----------------------------

.. code-block:: python

    field = Field.from_vmec("wout_NCSX.nc", rho=0.5, ntheta=17, nzeta=37)

Reads from a VMEC netCDF ``wout`` file. Stellarator-symmetric only.

GVEC (``from_gvec``)
--------------------

.. code-block:: python

    import gvec
    from yancc import Field

    state = gvec.find_state("path/to/gvec/run")
    field = Field.from_gvec(state, rho=0.5, ntheta=17, nzeta=37)

``state`` is either a ``gvec.State`` or the path to a GVEC run directory, in
which case the latest state in that directory is used. Requires the ``gvec``
package (``pip install gvec``). The field is evaluated in GVEC's own
:math:`(\theta, \zeta)` coordinates, with both angles reversed if needed so that
:math:`\zeta` increases with the cylindrical angle :math:`\phi`. ``rho`` is the
square root of normalized toroidal flux regardless of the toroidal flux profile
used in the GVEC run.
Non-stellarator symmetric and stellarator symmetric equilibria are both supported.

BOOZ_XFORM ``boozmn`` (``from_booz_xform``)
-------------------------------------------

.. code-block:: python

    field = Field.from_booz_xform(
        "boozmn_wout_NCSX.nc",
        rho=jnp.sqrt(0.2),
        ntheta=17,
        nzeta=33,
        cutoff=1e-5,
    )

The ``cutoff`` argument drops Fourier modes with
:math:`|b_{mn}| < \mathrm{cutoff} \cdot |b_{00}|` before evaluating
:math:`B(\theta, \zeta)`. ``cutoff = 1e-5`` is a conservative trim that
removes numerically tiny modes without affecting physical structure; useful
for convergence at low collisionality. To do a spectral-content study
independent of grid resolution, vary ``cutoff`` with ``ntheta``/``nzeta``
held fixed.

The requested ``rho`` must lie within the range of surfaces on which the
Boozer transform was computed in the input file.

Stellarator-symmetric only.

IPP ``.bc`` (``from_ipp_bc``)
-----------------------------

.. code-block:: python

    field = Field.from_ipp_bc("NCSX.bc", rho=0.5, ntheta=17, nzeta=37, cutoff=1e-5)

Reads the IPP Boozer-coordinate ``.bc`` text format. The ``cutoff``
argument behaves identically to ``from_booz_xform``.

Direct Boozer construction (``from_boozer``)
--------------------------------------------

If your data is already in Boozer coordinates but not in a format yancc
reads, use :meth:`~yancc.Field.from_boozer` directly:

.. code-block:: python

    field = Field.from_boozer(
        rho=0.5,
        Bmag=Bmag,        # shape (ntheta, nzeta), uniform Boozer angles
        I=I,              # Boozer toroidal current  [T*m]
        G=G,              # Boozer poloidal current  [T*m]
        iota=iota,        # rotational transform     [dimensionless]
        Psi=Psi,          # total LCFS toroidal flux [Wb]
        R_major=R0,       # [m]
        a_minor=a,        # [m]
        NFP=NFP,
    )

``Bmag`` must be sampled at uniformly spaced angles on
:math:`(\theta_\mathrm{Boozer}, \zeta_\mathrm{Boozer}) \in [0, 2\pi) \times [0, 2\pi / \mathrm{NFP})`.
The endpoints should not be included (ie, ``theta=np.linspace(0, 2*np.pi, ntheta, endpoint=False)``)
Optional ``dBdt`` and ``dBdz`` can be supplied if you have analytic
derivatives; otherwise yancc computes them from ``Bmag``. ``B0`` defaults
to the surface average of :math:`|B|`.

This is also the cleanest way to construct synthetic / test fields (e.g.
analytic tokamak limits, single-helicity reductions).

Major radius
============

A :class:`~yancc.Field` can hold the major radius ``R`` of its nodes and its
derivative ``dRdrho`` with respect to :math:`\rho` at fixed angles. They are only
needed for a toroidally rotating plasma (``solve_dke(..., rotation=...)``, see
:doc:`theory`) and for the flux of toroidal angular momentum, both in axisymmetric
fields. The constructors for DESC, VMEC, ``booz_xform`` and IPP ``.bc`` files compute
them, and they can be passed to :class:`~yancc.Field` and
:meth:`~yancc.Field.from_boozer` directly.

Tips
====

- **Multi-surface scans.** Call the constructor once per surface; there is
  no built-in iterator. Cost per Field is small, so caching all surfaces
  upfront is fine.
- **Resampling.** :meth:`~yancc.Field.resample` returns a new Field
  on a different ``ntheta, nzeta`` without re-reading the source file —
  use this for spatial-grid convergence studies.
