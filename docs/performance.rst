==========================
Performance and Resolution
==========================

This page is a practical guide to picking grid sizes, tuning the solver, and
making batched/JAX-transformed runs efficient. It is not a benchmark report —
the right resolutions depend on your device and the quantity you care about,
so the recommendations below are starting points, not final answers.

Picking grid resolutions
========================

A yancc solve has four resolution parameters:

- ``nx`` — collocation nodes in the speed coordinate :math:`x = v / v_{th}`.
  Set on :class:`~yancc.MaxwellSpeedGrid`. Used by the full
  DKE only; the MDKE is monoenergetic and has no speed grid.
- ``nalpha`` — points along the pitch-angle :math:`\alpha \in [0, \pi]`. Set
  on :class:`~yancc.UniformPitchAngleGrid`.
- ``ntheta`` — points along the poloidal angle :math:`\theta \in [0, 2\pi]`
  on the flux surface. Set when constructing :class:`~yancc.Field`.
- ``nzeta`` — points along the toroidal angle :math:`\zeta \in [0, 2\pi/NFP]`
  on the flux surface. Also set on :class:`~yancc.Field`.

What each grid actually resolves
--------------------------------

``ntheta, nzeta``
  The variation of :math:`B(\theta, \zeta)` and of the perturbed distribution
  on the flux surface. For ``ntheta = 15-45`` is the usual range, for ``nzeta = 33-129``,
  with larger values needed for low collisionality.


``nalpha``
  Pitch-angle resolution. This is almost always the most demanding axis at
  low collisionality, because trapped/passing boundary layers narrow as
  :math:`\nu^* \to 0`. The number of points usually scales like :math:`1/\sqrt{\nu^*}`,
  with the usual range of ``nalpha = 65-257``. At high collisionality this can be usually
  be reduced slightly.


``nx``
  Speed resolution. Because the speed grid is collocated on Maxwell-weighted
  polynomials (not finite differences), thermal moments converge with very
  few points: ``nx = 5–8`` is the usual range and ``nx = 6`` is a sensible
  starting point. Larger values may be needed for multiple species at high
  collisionality.

Doing a convergence study
-------------------------

The right way to pick resolutions is to fix the inputs (field, species,
:math:`E_\rho`) and run a sweep, ideally on the moment you actually care
about (e.g. ``<particle_flux>`` or ``Dij[1,1]``):

.. code-block:: python

    import jax
    from yancc import UniformPitchAngleGrid, solve_mdke

    def D11(na):
        pitchgrid = UniformPitchAngleGrid(na)
        sol, _ = solve_mdke(field, pitchgrid, erhohat, nuhat)
        return sol.get("Dij")[0, 0]

    for na in [33, 49, 65, 97, 129]:
        print(na, D11(na))

Double the resolution until the moment of interest changes by less than
your acceptable tolerance, then back off one step. Sweep one axis at a time:
``nalpha`` first (usually the binding one), then ``ntheta``/``nzeta``, then
``nx``.

Axisymmetric fields
-------------------

The upwind stencil for the first derivatives, ``p1="4d"``, is the default and the
general recommendation. For the moments in an axisymmetric field (``nzeta=1``) the
centered stencil ``p1="4z"`` is recommended instead: it reaches the same accuracy on a
coarser grid, and the difference grows as the collisionality drops. For the two
species DSHAPE tokamak case of the tests at :math:`\rho=0.5`, the largest differences
from SFINCS in the particle fluxes, heat fluxes, flows and bootstrap current are:

==================================  ==========  ==========
``ntheta``, ``nalpha``, ``nx``      ``"4d"``    ``"4z"``
==================================  ==========  ==========
41, 65, 8                           58%         4.5%
71, 81, 12                          22%         3.0%
65, 193, 12                         5.8%        1.3%
==================================  ==========  ==========

The largest is that of the ion particle flux in each case. For the other quantities
they are 27%, 17% and 2.2% with ``"4d"`` and 4.2%, 1.7% and 0.2% with ``"4z"``.

The centered stencil has no numerical dissipation, which limits where it applies:

- It needs an odd number of points in ``theta``, as the field loaders require (see
  :doc:`loading_fields`). With an even number the operator has a checkerboard null
  mode and is singular.
- A feature of the distribution function that the grid does not resolve, such as the
  boundary layer between trapped and passing particles, which gets thinner as the
  collisionality drops, shows up as oscillations at the grid scale, where the upwind
  stencil smears it out. The comparison above is of moments only. Check that the
  quantities of interest are converged in ``nalpha`` and ``ntheta``, and prefer the
  upwind stencil if the distribution function itself is needed.

The multigrid preconditioner takes many iterations for the centered stencils (413
applications of the operator for ``rtol=1e-6`` on the second of these grids, where the
upwind stencil takes 60), so they are best used with
``preconditioner="axisymmetric"`` (see :doc:`tuning`), which takes 11 to 15 for either
stencil on these grids:

.. code-block:: python

    sol, info = solve_dke(
        field, pitchgrid, speedgrid, species, Erho=Erho,
        p1="4z", preconditioner="axisymmetric",
    )

How cost scales
===============

The DKE is solved on a grid of total size

.. math::

    N \;=\; n_s \cdot n_x \cdot n_\alpha \cdot n_\theta \cdot n_\zeta,

(where :math:`n_s` is the number of kinetic species). Memory and per-iteration
cost are roughly linear in :math:`N`. The MDKE has the same structure with
:math:`n_x = n_s = 1`, so it is much cheaper.

Several less obvious scalings are worth knowing:

- **Species count.** :math:`n_s` enters both as a grid axis and through the
  field-particle collision operator, which couples species pairwise. Going
  from 1 species to 2 typically increases solve time by more than 2×;
  going from 2 to 3 by less.
- **Background species** (the ``background`` argument to
  :func:`~yancc.solve_dke`) only appear in the collision operator and
  are much cheaper than promoting them to kinetic species. Use ``background``
  for impurities you don't need flux information about.
- **Low collisionality.** Iteration counts grow as :math:`\nu^* \to 0`. If
  you are scanning down in collisionality, expect the lowest collisionality in the
  scan to dominate the total time — and to be the run most sensitive to
  ``nalpha``.
- **Tolerance.** The default ``rtol=1e-5`` is conservative for transport
  moments. Loosening to ``1e-4`` or ``1e-3`` often reduces the iteration count without
  visibly affecting fluxes; tighten only if you need it.

JAX, JIT, and vmap
==================

:func:`~yancc.solve_dke` and :func:`~yancc.solve_mdke` are JAX
functions, which has a few practical consequences.

Compilation cost
----------------

The first call with a given set of *static* shapes (grid sizes, number of
species) triggers a JIT compile that can take tens of seconds for the full
DKE. Subsequent calls with the same shapes reuse the compiled code and are
fast. To amortize the compile cost, run multiple cases at the same
resolution in the same Python process, or consider enabling
`JAX's persistent compile cache <https://docs.jax.dev/en/latest/persistent_compilation_cache.html>`_

Changing any grid size, the species list length, or the ``background`` list
length triggers a recompile.

Batching with vmap
------------------

For scans over inputs (eg ``Erho``, ``EparB``, ``erhohat``, ``nuhat``),
``jax.vmap`` is dramatically more efficient than a Python loop because it
fuses the solves into a single batched linear solve:

.. code-block:: python

    import jax, jax.numpy as jnp
    from yancc import solve_mdke

    def one(erhohat, nuhat):
        sol, _ = solve_mdke(field, pitchgrid, erhohat, nuhat)
        return sol.get("Dij")

    erhohats = jnp.linspace(-1e-3, 1e-3, 21)
    nuhats   = jnp.full_like(erhohats, 1e-2)
    Dij_scan = jax.vmap(one)(erhohats, nuhats)   # shape (21, 3, 3)

This requires that the grid sizes and species list be the same across the
batch, since they are static.

Many cases at once
------------------

:func:`~yancc.solve_dke_batch` does this for the full DKE, for scans and databases
with more cases than fit in memory at once:

.. code-block:: python

    from yancc import solve_dke_batch

    # fields, species and rotations: one entry for each case
    results, info = solve_dke_batch(
        fields, pitchgrid, speedgrid, species, Erho, rotation=rotations, rtol=1e-6
    )
    results["<heat_flux>"]   # shape (ncases, ns)
    info["success"]          # shape (ncases,)

- Each input is given either for every case (a sequence of cases, or one object whose
  arrays have a leading batch dimension) or once for all cases.
- The cases are solved ``batch_size`` at a time. By default that is as many as are
  estimated to fit in half of the free memory of the GPU, and every case on a CPU.
  Each batch size is compiled once: a last incomplete chunk is padded.
- Only the requested ``outputs`` are kept, by default the fluxes, flows and bootstrap
  current, so the distribution functions never leave the device.
- The Krylov iterations of a chunk run in lockstep until its slowest case converges.
  Converged cases are frozen and take the same number of iterations as alone, and a
  case that fails (``info["success"]``, also False for non-finite outputs) does not
  affect the others. ``retry_options`` solves the failed cases a second time with
  other options.
- For axisymmetric fields the default is ``preconditioner="axisymmetric"`` with
  ``p1="4z"`` and a small Krylov space (``m=24``): it converges in few iterations, and
  a larger space only costs memory and time. On a GPU its direct solves are products
  of dense blocks (``axisymmetric_options={"blocks": True}``, the default there),
  which batch well: the coarse level is factored as a chain of blocks of poloidal
  points instead of one dense matrix, and the plane solves use explicit inverses of
  their pivot blocks.
- On a node with several GPUs run one process for each GPU (``CUDA_VISIBLE_DEVICES``),
  each with its share of the cases, as in ``examples/tokamak_database.py``.

Solves per second of D + C + e plasmas in Miller equilibria with ``rtol=1e-6`` and the
default batch size, after compilation (40 to 60 s for each batch size), on one NVIDIA
A100 with 80 GB and on one node with 64 cores of AMD EPYC 7763 running one single
solve at a time in each of 64 processes:

========================== ========== ================ =============== ==============
``nalpha x ntheta x nx``   unknowns   A100, at rest    A100, rotating  CPU, rotating
========================== ========== ================ =============== ==============
65 x 41 x 6                48k        65               51              29
257 x 61 x 6               282k       15               14              4.5
129 x 81 x 10              313k       9.4              8.7             1.9
========================== ========== ================ =============== ==============

A case takes about 0.3 GB of device memory at the first resolution, 2 GB at the second
and 2.6 GB at the third. With the dense blocks on a GPU, the largest part of the time of
a case at the third resolution is the factorization of the plane solves, followed by
that of the coarse level.

For derivatives of a batch use ``jax.vmap`` over a function that calls
:func:`~yancc.solve_dke` directly, as above.

Differentiation
---------------

The solvers are differentiable; ``jax.jacfwd`` / ``jax.jacrev`` work for
gradients of fluxes with respect to input parameters (e.g. field strength, temperature,
density, electric field). Differentiating with respect to a
:class:`~yancc.LocalMaxwellian` or :class:`~yancc.Field` also works, but
will return a pytree of gradients, so it may be helpful to define a helper function to
differentiate first:

.. code-block:: python

    import jax
    from yancc import Field, solve_mdke

    def solve(B):
        field = Field.from_boozer(Bmag=B, **other_field_inputs)
        sol, _ = solve_mdke(field, pitchgrid, erhohat, nuhat)
        return sol.get("Dij")

    dDij_dB = jax.jacrev(solve)(B)   # shape (3, 3, nt, nz)


CPU vs GPU
==========

yancc inherits its hardware support from JAX. In broad terms:

- **CPU** is fine for the MDKE and for small-to-medium full-DKE runs (single
  species, modest grids).
- **GPU** wins for the full DKE at production resolution, large species
  counts, or large vmapped scans. Memory is usually the binding constraint:
  the dense distribution function alone is
  :math:`8 n_s n_x n_\alpha n_\theta n_\zeta` bytes, and the multigrid
  preconditioner adds several copies.

If you hit out-of-memory errors on GPU, the cheapest fix is usually to
reduce the size of the krylov space ``m`` and increase the iteration count ``maxiter``.

Multiple devices
----------------

A single DKE solve can be split across several devices by species and speed, so that
each device only holds part of the problem. Pass a ``jax.sharding.Mesh`` with axes
named ``"species"`` and/or ``"speed"`` to :func:`~yancc.solve_dke` or
:func:`~yancc.solve_dke_ambipolar`:

.. code-block:: python

    import jax
    from jax.sharding import AxisType
    from yancc import solve_dke

    # 2 species, nx = 8, on 8 GPUs: one species per device along "species",
    # speed split in 4 along "speed"
    mesh = jax.make_mesh(
        (2, 4), ("species", "speed"), axis_types=(AxisType.Auto, AxisType.Auto)
    )
    sol, info = solve_dke(field, pitchgrid, speedgrid, species, Erho, mesh=mesh)

The mesh must satisfy:

- the axis types are ``AxisType.Auto`` (not the default ``Explicit``);
- the ``"species"`` size divides the number of species and the ``"speed"`` size
  divides ``nx``;
- speed is only split when the ``"species"`` axis has one device per species.

The result is the same as without a mesh, up to roundoff. Memory per device falls
roughly in proportion to the number of devices, apart from the direct solve on the
coarsest multigrid level, whose size doesn't depend on the resolution and which is
kept whole on every device. The same ``mesh`` works when calling ``solve_dke`` inside
``jax.jit``.

Other tips
==========

- **Verbose mode.** ``verbose=2`` prints Krylov residuals at every outer
  iteration; this is the first thing to look at when a solve is slow or not
  converging. ``verbose=3`` adds multigrid-level residuals if you want to
  debug preconditioner behavior.
- **Reuse the field.** :class:`~yancc.Field` construction (especially
  via ``from_vmec`` / ``from_booz_xform``) reads the file from disk and does
  Fourier work; build it once per surface and pass it to as many solves as
  you need.
- **Check that your gradients are in** :math:`\rho`. A wrong factor of
  ``a_minor`` in ``dndrho`` / ``dTdrho`` will not produce an error — the
  solve will succeed and the fluxes will silently be wrong by the same
  factor. See :ref:`/quickstart.ipynb#radial-coordinate-convention` in the quickstart.
