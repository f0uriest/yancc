Changelog
=========

v0.0.4
------
### New features
- New ``Field.from_gvec`` constructor to load a flux surface from a GVEC equilibrium,
  given either a ``gvec.State`` or a GVEC run directory.
- New preconditioner for axisymmetric fields, ``solve_dke(...,
  preconditioner="axisymmetric")``: a direct solve on the first Legendre modes in
  pitch, followed by direct solves on the pitch/theta plane of each species and speed. It
  takes a similar, small number of iterations at any collisionality and for any
  stencil, including the centered ones (``p1="4z"``), which converge slowly with the
  multigrid preconditioner.

- ``solve_dke_batch`` solves many independent cases (fields, species, electric
  fields, rotations) at once with ``jax.vmap``, in chunks that fit in the memory of the
  device, and returns only the requested fluxes together with the convergence of each
  case. Cases that fail do not affect the others and can be solved a second time with
  other options. Meant for scans and databases on a GPU; see "Many cases at once" in
  the performance guide and ``examples/tokamak_database.py``.

- ``axisymmetric_options={"blocks": True}`` (the default on a GPU) makes the direct
  solves of the preconditioner for axisymmetric fields products of dense blocks: the
  coarse level is a chain of blocks of poloidal points with a step of iterative
  refinement instead of one dense matrix, and the plane solves use explicit inverses.
  Same preconditioner up to rounding, about three times the throughput of batches at
  high resolution on a GPU.

- Toroidal rotation of the plasma in axisymmetric fields, at speeds up to the order of
  the ion thermal speed: ``solve_dke(..., preconditioner="axisymmetric",
  rotation=yancc.Rotation(omega, domega_drho))``. The DKE is solved in the rotating
  frame, with the variation of the potential and of the densities on the surface, the
  centrifugal and Coriolis forces, the collision operator of the local densities and
  the drive by the rotation shear. Benchmarked against NEO.
- ``Field`` has new optional attributes ``R`` and ``dRdrho``, the major radius of its
  nodes and its radial derivative. They are computed automatically when loading from
  DESC, VMEC, ``booz_xform`` and IPP ``.bc`` files, and can be passed to ``Field`` and
  ``Field.from_boozer`` directly.
- New ``DKESolution`` outputs:
    - ``"<angular_momentum_flux>"``: radial flux of toroidal angular momentum.
    - ``"<energy_flux>"``: energy flux in a rotating plasma, in the rotating or the
      lab frame.
    - ``"<nondissipative_particle_flux>"``, ``"<nondissipative_heat_flux>"``,
      ``"<nondissipative_angular_momentum_flux>"``: fluxes in a rotating plasma on a
      surface without up-down symmetry that do not depend on the solution.
    - ``"Phi_0"``, ``"n0"``: potential and densities on the surface in a rotating
      plasma.

### Bug fixes
- ``Field.from_vmec``, ``Field.from_booz_xform`` and ``Field.from_ipp_bc`` now find the
  orientation of the angles in the file from the geometry of the surface, and keep the
  direction of the magnetic field as given in the file. The poloidal angle is reversed
  only when the angles in the file are left handed, so that the coordinates are always
  right handed. Previously ``from_booz_xform`` and ``from_ipp_bc`` forced the field to
  point along the toroidal angle, which reversed the field of equilibria with the
  opposite field direction and flipped the sign of the bootstrap current and Ware pinch,
  and ``from_vmec`` always reversed the poloidal angle, which gave inconsistent signs
  for right handed (``signgs = 1``) VMEC files. Fields from files that were already
  handled correctly, such as left handed VMEC equilibria, are unchanged.
- The angles used by each ``Field`` constructor are now documented in the "Surface
  angles" section of the loading fields page, including how to convert functions on the
  surface given in VMEC angles.


v0.0.3
------
### New features
- ``Field`` has a new optional attribute ``g_sup_rr``, the radial metric element
  ``|grad(rho)|^2``. It is computed automatically when loading from DESC, VMEC,
  ``booz_xform`` and IPP ``.bc`` files, and can be passed to ``Field`` and
  ``Field.from_boozer`` directly.
- New ``DKESolution`` outputs:
    - ``"<momentum_flux>"``: radial flux of parallel momentum times field strength.
    - ``"Phi_1"``: variation of the electrostatic potential on the surface from
      quasi-neutrality.
    - ``"n1"``, ``"n"``, ``"p1"``, ``"p"``: density and pressure perturbations and
      totals on the surface, with the totals including the Boltzmann response to
      ``Phi_1``.
    - ``"<classical_particle_flux>"`` and ``"<classical_heat_flux>"``: classical
      transport fluxes, including the effect of ``Phi_1``. The Coulomb logarithm can
      be overridden with the ``coulomb_log`` keyword.
    - ``"Vperp"``, ``"V^theta"``, ``"V^zeta"``: perpendicular (diamagnetic and ExB)
      flow, and the contravariant poloidal and toroidal components of the total flow.
  ``Vperp`` and the classical fluxes require ``Field.g_sup_rr``.
- New smoothers, including a theta/zeta plane smoother using surface averaged wind
  and fast diagonalization via a 2d Fourier transform, and theta/zeta line smoothers retaining coupling
  between the L0 and L1 Legendre modes in pitch to damp errors that are not smoothed
  by collisions.
- The multigrid option ``smooth_type`` is now a comma separated string listing the
  smoothers to apply and their order, for both the DKE and MDKE. The new defaults are
  ``"plane,s,x,a,l01t,l01z"`` for the DKE (the frozen plane, block-Jacobi lines in
  species, speed and pitch, and new ``"l01t"`` and ``"l01z"`` theta and zeta line
  smoothers acting on the lowest two Legendre moments in pitch) and ``"plane,a,t,z"``
  for the MDKE (the frozen plane and pitch, theta and zeta lines). The previous integer
  values are no longer accepted. See the tuning guide.
- The multigrid option ``smooth_weights`` can now be a dict mapping entries of
  ``smooth_type`` to their relaxation weight, with the other smoothers using their
  defaults. A single value now applies to every smoother.
- The recycled Krylov subspace ``info["U"]``, ``info["C"]`` returned by ``solve_dke``
  and ``DKESolution.f1_krylov`` are now tuples of the parts for ``f1`` and for the
  source terms, rather than single stacked arrays. The ``U`` and ``f1`` warm start
  options of ``solve_dke`` accept either form.
- ``solve_dke`` now stops once the remaining residual is at the level that rounding
  error in the matrix-vector product can explain. At very high collisionality the large
  pitch angle scattering frequency at the lowest speed nodes limits the attainable
  residual, and the solve previously ran to ``maxiter`` and reported failure even
  though the solution was as accurate as it could be.
- New ``solve_dke`` option ``fluid_correction`` (default ``True``) that combines the
  multigrid preconditioner with an exact correction of the density, energy and parallel
  momentum of each species at every point on the flux surface. This makes the solve
  much more robust at high collisionality, often cutting the number of iterations by
  5-10x for less than 2% extra cost per iteration. Each species' correction is weighted
  smoothly from 0 at low collisionality to 1 at high collisionality, and the correction
  is skipped entirely when no species is collisional.
- ``solve_dke`` and ``solve_dke_ambipolar`` take a new ``mesh`` argument, a
  ``jax.sharding.Mesh`` with axes ``"species"`` and/or ``"speed"``, to split a single
  solve across several devices and reduce the memory needed on each. See the
  "Multiple devices" section of the performance docs.


### Performance improvements
- The DKE multigrid preconditioner no longer fixes the density and energy gauge by
  replacing equations at a grid point. The levels keep the null space of the DKE, and
  the direct solve on the coarsest level shifts it away from zero instead. This
  removes nearly singular coarse modes that slowed or stalled convergence at low
  collisionality, and reduces the number of iterations on most problems. The point
  gauge is still available with the multigrid option ``gauge=True``.
- The direct solve on the coarsest multigrid level now applies a step of iterative
  refinement against the coarse operator, removing most of the error left by the LU
  factorization of badly scaled multispecies coarse matrices.
- All smoothers on a multigrid level are now built from a single shared operator,
  reducing the compile time of the preconditioner by about a third.
- Reduced rounding error in the pitch angle scattering operator, which at high
  collisionality could act as a large spurious sink of isotropic (density and energy)
  perturbations.
- The Fokker-Planck collision operator no longer includes the flux surface averaged
  exchange of density and energy between species (the equilibration of the background
  Maxwellian temperatures). This happens over the slower transport timescale and
  doesn't belong in the DKE. Removing it puts each species' surface-constant density
  and temperature perturbations in the null space of the operator, which makes
  convergence much smoother at high collisionality. The local exchange between
  species' temperature perturbations is kept, because it sets the fluxes at high
  collisionality, so fluxes are unaffected.

### Bug fixes
- The field particle collision operators now project from pitch nodes to Legendre
  modes with a weighted Galerkin projection rather than an unweighted least squares
  fit, so the density and energy moments match the pitch quadrature used elsewhere and
  unresolved high order modes are not mixed into the low order ones.


v0.0.2
------
### New features
- New function ``solve_dke_ambipolar`` to find the ambipolar radial electric field(s)
  where the radial current vanishes, along with the corresponding DKE solutions. Multiple
  roots are found using a Newton/secant iteration with deflation, reusing the Krylov
  solution and recycled subspace between solves. See the "Ambipolar root finding
  options" section of the advanced tuning docs for details.
- ``Field`` creation methods can now be ``vmap``ed over radial position ``rho``.
- MDKE smoothers now support ``smooth_solver="banded"`` and ``"cr"`` storage formats.


### Performance improvements
- Refactoring to reduce compile time, should be ~50% less
- ``RosenbluthPotentials`` with ``quad=False`` now use a fixed Gauss-Legendre quadrature
  rather than using incomplete gamma functions. This is both faster and more accurate
  over the ranges commonly in use (``nx <= 20``, ``nL<=16``). ``quad=True`` still uses
  adaptive quadrature which is the most robust but slower.
- ``solve_dke`` now measures the residual of multispecies problems in an entropy-weighted
  norm, so each species' residual is measured relative to its own Maxwellian rather than
  being dominated by the species with the largest distribution function. This changes
  the meaning of ``rtol`` and the reported residual in ``info["res"]``.
- The energy scattering collision operator now uses a Galerkin discretization in speed,
  which guarantees the discrete operator is definite. The previous collocation
  discretization could introduce spurious unstable modes that caused slow or failed
  convergence in some multispecies cases.
- Reduced GPU memory usage in the Krylov solvers, avoiding duplicate copies of the
  Krylov basis and recycled subspace.
- The direct solve on the coarsest multigrid level now equilibrates the coarse matrix
  before factoring it. This improves robustness for multispecies problems, where the
  coarse matrix can be badly scaled and previously could stall the outer Krylov solve.
- The dense coarse grid operator is now built a chunk of columns at a time, which
  significantly reduces peak memory. The chunk size can be set with the
  ``as_matrix_chunk`` key of ``multigrid_options``.

### Bug fixes
- Fix small indexing bug with monoenergetic distribution function. Moments such as
  ``D_ij`` are unaffected, but directly indexing the distribution function was
  mis-ordered.
- ``vmap`` over ``solve_dke`` now no longer prints on every iteration with
  ``verbose=True``. Now the krylov solvers only print when requested, and when
  ``vmap``ed they print the largest residual in the batch.
- Fix ordering of particle and heat sources in ``DKESolution`` for multispecies cases.
  Sources are now correctly paired per species; previously the particle and heat
  sources could be assigned to the wrong species when ``ns > 1``.
- Fix calculation of the covariant field components ``I`` and ``G`` for fields that are
  not in Boozer coordinates.
- Fix multigrid coarsening when one or more axes are clipped at their minimum
  resolution. The remaining axes now absorb the extra coarsening, so each coarse level
  is close to its target size rather than being under-coarsened.
- Fix Krylov subspace recycling for transposed solves (used for reverse mode AD), and
  for recycled subspaces containing zero or linearly dependent vectors, which could
  previously corrupt the residual.
- Krylov solvers no longer return NaN when the initial guess is already the exact
  solution.

### Misc
- New dependency on ``optimistix``. Added support for python 3.14, and extended the
  supported version ranges of ``jax``, ``numpy``, ``quadax`` and ``scipy``.

v0.0.1
------
- Initial release
