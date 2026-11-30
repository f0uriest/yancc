"""Stuff for multigrid cycles."""

import functools
from typing import Any

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, Int

from ._linalg import AbstractYanccOperator, DenseLUInverseOperator
from ._sharding import _shard_dke
from ._smoothers import (
    DKEFrozenPlaneSmoother,
    DKEJacobiSmoother,
    DKEL01LineSmoother,
    DKELaplacian,
    MDKEFrozenPlaneSmoother,
    MDKEJacobiSmoother,
    MDKEL01LineSmoother,
)
from ._trajectories import DKE, MDKE
from .field import Field
from .velocity_grids import UniformPitchAngleGrid


@functools.partial(jax.jit, static_argnames=["p1", "p2"])
@jax.named_call
def get_mdke_operators(fields, pitchgrids, erhohat, nuhat, p1, p2, gauge, **options):
    """Get multigrid operators for each field, pitchgrid."""
    operators = []
    for field, pitchgrid in zip(fields, pitchgrids):
        op = MDKE(
            field, pitchgrid, erhohat, nuhat, p1=p1, p2=p2, gauge=gauge, **options
        )
        operators.append(op)
    return operators


@functools.partial(jax.jit, static_argnames=["p1", "p2", "mesh"])
@jax.named_call
def get_dke_operators(
    fields,
    pitchgrids,
    speedgrid,
    species,
    Erho,
    background,
    potentials,
    p1,
    p2,
    gauge,
    coulomb_log=None,
    mesh=None,
    Phi1s=None,
    **options,
):
    """Get multigrid operators for each field, pitchgrid.

    ``Phi1s``, if given, is the variation of the potential on the surface sampled on
    the grid of each field.

    If ``mesh`` is given, the operators are split across it by species and speed.
    """
    if Phi1s is None:
        Phi1s = [None] * len(fields)
    operators = []
    for field, pitchgrid, Phi1 in zip(fields, pitchgrids, Phi1s):
        op = DKE(
            field,
            pitchgrid,
            speedgrid,
            species,
            Erho,
            background,
            potentials,
            p1=p1,
            p2=p2,
            gauge=gauge,
            coulomb_log=coulomb_log,
            Phi1=Phi1,
            **options,
        )
        operators.append(_shard_dke(op, mesh))
    return operators


# Axorder for each DKE line smoother; the last axis is the relaxed direction. The
# lines are solved independently so the order of the batch axes doesn't change the
# result, but keeping species and speed leading (where possible) keeps the stored
# factors and the state vector aligned when the batch is split across devices by
# species and speed.
_DKE_LINE_AXORDERS = {
    "x": "satzx",
    "a": "sxtza",
    "s": "xatzs",
    "z": "sxatz",
    "t": "sxazt",
}
_DKE_SMOOTHER_TOKENS = (*_DKE_LINE_AXORDERS, "plane", "l01t", "l01z")


def _parse_smooth_type(smooth_type: str, valid: tuple[str, ...]) -> list[str]:
    """Split a comma separated smoother specification into validated tokens."""
    tokens = [tok.strip() for tok in smooth_type.split(",")]
    if not tokens or any(tok == "" for tok in tokens):
        raise ValueError(f"smooth_type {smooth_type!r} has an empty entry")
    unknown = [tok for tok in tokens if tok not in valid]
    if unknown:
        raise ValueError(
            f"smooth_type {smooth_type!r} has unknown entries {unknown}, "
            f"expected a comma separated list of {list(valid)}"
        )
    return tokens


def _smoother_weights(weight, tokens: list[str]) -> list[Any]:
    """Relaxation weight for each smoother token.

    A dict gives the weight of each token, with tokens not in it using the smoother's
    default, while any other weight applies to every smoother.
    """
    if not isinstance(weight, dict):
        return [weight for _ in tokens]
    unknown = [key for key in weight if key not in tokens]
    if unknown:
        raise ValueError(
            f"smoother weights given for {unknown}, which are not in smooth_type "
            f"{tokens}"
        )
    return [weight.get(tok) for tok in tokens]


@eqx.filter_jit
@jax.named_call
def get_dke_smoothers(
    fields,
    pitchgrids,
    speedgrid,
    species,
    Erho,
    background,
    potentials,
    p1,
    p2,
    gauge,
    smooth_type,
    smooth_solver,
    weight,
    operator_weights=None,
    coulomb_log=None,
    operators=None,
    mesh=None,
    Phi1s=None,
    **options,
):
    """Get the multigrid smoothers for each field, pitchgrid.

    ``smooth_type`` is a comma separated list of smoothers, applied in the given order
    on every level: ``"x"``, ``"a"``, ``"s"``, ``"z"``, ``"t"`` are block Jacobi line
    smoothers along speed, pitch, species, zeta and theta, ``"plane"`` is the frozen
    (theta, zeta) plane smoother, and ``"l01t"`` and ``"l01z"`` are theta and zeta line
    smoothers on the l = 0, 1 Legendre subspace in pitch.

    ``weight`` is the relaxation weight of every smoother, or a dict from smoother
    names in ``smooth_type`` to the weight of each. Smoothers without a weight, or all
    of them if ``weight`` is None, use their default.

    ``operators``, if given, are the DKE operator on each level built from the same
    arguments, and are shared by the smoothers rather than building new ones.

    ``Phi1s``, if given, is the variation of the potential on the surface sampled on
    the grid of each field.

    If ``mesh`` is given, the smoothers are split across it by species and speed.
    """
    tokens = _parse_smooth_type(smooth_type, _DKE_SMOOTHER_TOKENS)
    weights = _smoother_weights(weight, tokens)
    if operators is None:
        operators = [None] * len(fields)
    if Phi1s is None:
        Phi1s = [None] * len(fields)
    smoothers = []
    for field, pitchgrid, operator, Phi1 in zip(fields, pitchgrids, operators, Phi1s):
        if operator is None:
            # every smoother on a level is built from the same operator, which only
            # differs in the axis ordering, so it is built once and relabeled
            operator = DKE(
                field,
                pitchgrid,
                speedgrid,
                species,
                Erho,
                background,
                potentials,
                p1=p1,
                p2=p2,
                gauge=gauge,
                operator_weights=operator_weights,
                coulomb_log=coulomb_log,
                Phi1=Phi1,
            )
        common: dict[str, Any] = dict(
            field=field,
            pitchgrid=pitchgrid,
            speedgrid=speedgrid,
            species=species,
            Erho=Erho,
            Phi1=Phi1,
            background=background,
            potentials=potentials,
            p1=p1,
            p2=p2,
            gauge=gauge,
            operator_weights=operator_weights,
            coulomb_log=coulomb_log,
            operator=operator,
        )
        group = []
        for tok, w in zip(tokens, weights):
            if tok in _DKE_LINE_AXORDERS:
                smoother = DKEJacobiSmoother(
                    **common,
                    axorder=_DKE_LINE_AXORDERS[tok],
                    smooth_solver=smooth_solver,
                    weight=w,
                    **options,
                )
            elif tok == "plane":
                smoother = DKEFrozenPlaneSmoother(**common, weight=w)
            else:  # tok in ("l01t", "l01z"), the only remaining valid token
                smoother = DKEL01LineSmoother(**common, line=tok[-1], weight=w)
            group.append(_shard_dke(smoother, mesh))
        smoothers.append(group)
    return smoothers


# Axorder for each MDKE line smoother; the last axis is the relaxed direction.
_MDKE_LINE_AXORDERS = {"a": "tza", "t": "zat", "z": "atz"}
_MDKE_SMOOTHER_TOKENS = (*_MDKE_LINE_AXORDERS, "plane", "l01t", "l01z")


@eqx.filter_jit
@jax.named_call
def get_mdke_smoothers(
    fields,
    pitchgrids,
    erhohat,
    nuhat,
    p1,
    p2,
    gauge,
    smooth_type,
    smooth_solver,
    weight,
    operators=None,
):
    """Get the multigrid smoothers for each field, pitchgrid.

    ``smooth_type`` is a comma separated list of smoothers, applied in the given order
    on every level: ``"a"``, ``"t"``, ``"z"`` are block Jacobi line smoothers along
    pitch, theta and zeta, ``"plane"`` is the frozen (theta, zeta) plane smoother, and
    ``"l01t"`` and ``"l01z"`` are theta and zeta line smoothers on the l = 0, 1
    Legendre subspace in pitch.

    ``weight`` is the relaxation weight of every smoother, or a dict from smoother
    names in ``smooth_type`` to the weight of each. Smoothers without a weight, or all
    of them if ``weight`` is None, use their default.

    ``operators``, if given, are the MDKE operator on each level built from the same
    arguments, and are shared by the smoothers rather than building new ones.
    """
    tokens = _parse_smooth_type(smooth_type, _MDKE_SMOOTHER_TOKENS)
    weights = _smoother_weights(weight, tokens)
    if operators is None:
        operators = [None] * len(fields)
    smoothers = []
    for field, pitchgrid, operator in zip(fields, pitchgrids, operators):
        if operator is None:
            # every smoother on a level is built from the same operator, which only
            # differs in the axis ordering, so it is built once and relabeled
            operator = MDKE(field, pitchgrid, erhohat, nuhat, p1=p1, p2=p2, gauge=gauge)
        common: dict[str, Any] = dict(
            field=field,
            pitchgrid=pitchgrid,
            erhohat=erhohat,
            nuhat=nuhat,
            p1=p1,
            p2=p2,
            gauge=gauge,
            operator=operator,
        )
        group = []
        for tok, w in zip(tokens, weights):
            if tok in _MDKE_LINE_AXORDERS:
                smoother = MDKEJacobiSmoother(
                    **common,
                    axorder=_MDKE_LINE_AXORDERS[tok],
                    smooth_solver=smooth_solver,
                    weight=w,
                )
            elif tok == "plane":
                smoother = MDKEFrozenPlaneSmoother(**common, weight=w)
            else:  # tok in ("l01t", "l01z"), the only remaining valid token
                smoother = MDKEL01LineSmoother(**common, line=tok[-1], weight=w)
            group.append(smoother)
        smoothers.append(group)
    return smoothers


def _nearest(x: float, minval: int) -> int:
    """Round x to the nearest integer, floored at minval"""
    return max(int(round(x)), minval)


def _water_fill_coarsen(sizes, floors, target_ratio):
    """Shrink ``sizes`` so their product drops by ``target_ratio``, spread as
    evenly as possible in log-space, without taking any axis below its floor.

    An axis already close to its floor can't absorb its share of a uniform
    per-axis factor; naively applying that factor anyway (and letting it clip)
    silently under-coarsens, since the clipped axis then does not contribute
    its assumed share of the reduction. Instead, an axis that would fall below
    its floor at the current shared factor is clamped there, and the ratio it
    failed to contribute is redistributed over the remaining axes.
    """
    sizes = list(sizes)
    out: list[int] = [0] * len(sizes)
    remaining = target_ratio
    # Axes closest to their floor (smallest sizes[i]/floors[i]) clip first.
    order = sorted(range(len(sizes)), key=lambda i: sizes[i] / floors[i])
    for idx, i in enumerate(order):
        s = remaining ** (1 / (len(sizes) - idx))
        if sizes[i] / s < floors[i]:
            out[i] = floors[i]
            remaining = max(remaining / (sizes[i] / floors[i]), 1.0)
        else:
            free = order[idx:]
            s = remaining ** (1 / len(free))
            for j in free:
                out[j] = _nearest(sizes[j] / s, floors[j])
            return out
    return out


def get_grid_resolutions(
    ns: int,
    nx: int,
    na: int,
    nt: int,
    nz: int,
    coarse_N: int = 8000,
    min_na: int = 5,
    min_nt: int = 5,
    min_nz: int = 5,
    max_grids: int | None = None,
    coarsening_factor: int | float | None = None,
) -> list[tuple]:
    """Determine resolutions for multigrid scheme.

    Every coarse level scales all of ``na, nt, nz`` by the same factor, so the
    coarse grids keep (approximately) the finest grid's aspect ratio, subject to
    the per-axis floors ``min_na, min_nt, min_nz`` that keep the finite-difference
    stencil resolvable. The coarsening is chosen so the coarsest grid lands close
    to ``coarse_N``.

    The number of levels and the coarsening factor are two views of the same
    schedule, so at most one may be specified:

    - ``max_grids`` given: coarsen by ~2 per axis per level, but never use more
      than ``max_grids`` levels; if that cap is hit, coarsen harder per level so
      the coarsest grid still lands on ``coarse_N`` (compile time grows with the
      number of levels, so fewer levels is allowed and preferred).
    - ``coarsening_factor`` given: use that factor and pick the number of levels
      so the coarsest grid lands as close to ``coarse_N`` as possible.
    - neither given: coarsen by ~2 per axis per level, landing on ``coarse_N``.

    Parameters
    ----------
    ns, nx, na, nt, nz: int
        Resolutions in each coordinate of the finest grid.
    coarse_N : int
        Approximate desired size of the coarsest grid.
    min_na, min_nt, min_nz : int
        Minimum resolution in each coordinate.
    max_grids : int
        Maximum number of grids in the multigrid scheme. Mutually exclusive with
        ``coarsening_factor``.
    coarsening_factor : int, float
        How much to coarsen each coordinate at each level. Mutually exclusive
        with ``max_grids``.

    Returns
    -------
    resolutions : list of tuple of int
        Each list element is a tuple of resolutions at a given grid level, each
        tuple is the resolution (ns, nx, na, nt, nz), ordered coarse -> fine.
    """
    if coarsening_factor is not None and max_grids is not None:
        raise ValueError("Cannot specify both coarsening_factor and max_grids")

    coarse_N = max(coarse_N, ns * nx * min_na * min_nt * min_nz)
    N = ns * nx * na * nt * nz
    dim = 2 if nz == 1 else 3  # tokamak vs stellarator

    finest = (ns, nx, na, nt, nz)
    # Finest grid already at/below the target coarse size: one grid is enough.
    if N <= coarse_N:
        return [finest]

    # total finest/coarsest size ratio, spread over ``dim`` coarsened axes.
    R = N / coarse_N
    if coarsening_factor is not None:
        # honor the requested factor; choose the number of levels that lands the
        # coarsest grid closest to coarse_N.
        factor = float(coarsening_factor)
        nsteps = max(round(np.log(R) / (dim * np.log(factor))), 1)
    else:
        # ~factor-2 coarsening per axis, landing on coarse_N. max_grids only
        # caps this: if the natural schedule already fits, use it as-is;
        # otherwise coarsen harder so the coarsest still lands on coarse_N.
        nsteps = max(round(np.log(R) / (dim * np.log(2))), 1)
        if max_grids is not None:
            nsteps = min(nsteps, max(int(max_grids) - 1, 1))
        factor = R ** (1 / (dim * nsteps))

    # Build fine -> coarse by uniform geometric scaling of every axis (which
    # preserves the finest grid's aspect ratio), water-filled across na, nt, nz
    # so a floor-clipped axis (eg. nt already near min_nt) doesn't silently
    # under-coarsen the level. The remaining axes take up its share instead,
    # keeping each level's total size close to its target. Skip a level if
    # integer rounding makes it identical to the previous one.
    resolutions = [finest]
    for i in range(1, nsteps + 1):
        na_i, nt_i, nz_i = _water_fill_coarsen(
            (na, nt, nz), (min_na, min_nt, min_nz), R ** (i / nsteps)
        )
        res = (ns, nx, na_i, nt_i, nz_i)
        if res != resolutions[-1]:
            resolutions.append(res)
    return resolutions[::-1]


def resample_surface_function(
    f: Float[Array, "nt nz"] | None, fields: list[Field]
) -> list[Float[Array, "nt nz"]] | None:
    """Resample a function on the flux surface to the grid of each field.

    Parameters
    ----------
    f : jax.Array, shape(nt, nz) or None
        Function on the flux surface, sampled on a uniform (theta, zeta) grid.
    fields : list[Field]
        Fields whose grids to resample to.

    Returns
    -------
    fs : list[jax.Array] or None
        ``f`` on the grid of each field, or None if ``f`` is None.
    """
    if f is None:
        return None
    f = jnp.asarray(f)
    return [
        (
            f
            if (field.ntheta, field.nzeta) == f.shape
            else interpax.fft_interp2d(f, field.ntheta, field.nzeta)
        )
        for field in fields
    ]


@eqx.filter_jit
@jax.named_call
def get_fields_grids(
    field,
    pitchgrid,
    resolutions,
):
    """Get fields and grids for multigrid problem.

    Parameters
    ----------
    field : Field
        Field at sufficient resolution to represent B.
    pitchgrid : PitchAngleGrid
        Pitch angle grid data.
    resolutions : array-like, shape(num_grid, 5)
        Resolutions at each grid level in (ns, nx, na, nt, nz)

    Returns
    -------
    fields : list[Field]
        fields at each resolution level
    pitchgrids : list[PitchAngleGrid]
        grids at each resolution level

    """
    fields = []
    grids = []
    for res in resolutions:
        _, _, na, nt, nz = res
        fields.append(field.resample(nt, nz))
        grids.append(pitchgrid.resample(na))
    return fields, grids


@functools.partial(jax.jit, static_argnames=["prefix_size", "method"])
@jax.named_call
def get_prolongations(fields, pitchgrids, prefix_size=1, method="linear"):
    """Build coarse->fine prolongation operators between adjacent grid levels.

    Parameters
    ----------
    fields : list[Field]
        Fields at each level, ordered coarse to fine.
    pitchgrids : list[UniformPitchAngleGrid]
        Pitch angle grids at each level, ordered coarse to fine.
    prefix_size : int
        Product of leading axes that don't change between levels (e.g.
        ``len(species) * speedgrid.nx``).
    method : str
        Interpolation method.

    Returns
    -------
    prolongations : list[Prolongation]
        ``prolongations[k]`` maps level ``k`` (coarse) to level ``k+1`` (fine),
        for ``k`` in ``0 .. len(fields) - 2``.
    """
    return [
        Prolongation(
            field_coarse=fields[k],
            field_fine=fields[k + 1],
            pitchgrid_coarse=pitchgrids[k],
            pitchgrid_fine=pitchgrids[k + 1],
            prefix_size=prefix_size,
            method=method,
        )
        for k in range(len(fields) - 1)
    ]


@functools.partial(jax.jit, static_argnames=["prefix_size", "method"])
@jax.named_call
def get_restrictions(fields, pitchgrids, prefix_size=1, method="linear"):
    """Build fine->coarse restriction operators between adjacent grid levels.

    Parameters
    ----------
    fields : list[Field]
        Fields at each level, ordered coarse to fine.
    pitchgrids : list[UniformPitchAngleGrid]
        Pitch angle grids at each level, ordered coarse to fine.
    prefix_size : int
        Product of leading axes that don't change between levels (e.g.
        ``len(species) * speedgrid.nx``).
    method : str
        Interpolation method that defines the underlying prolongation.

    Returns
    -------
    restrictions : list[Restriction]
        ``restrictions[k]`` maps level ``k+1`` (fine) to level ``k`` (coarse),
        for ``k`` in ``0 .. len(fields) - 2``.
    """
    return [
        Restriction(
            field_coarse=fields[k],
            field_fine=fields[k + 1],
            pitchgrid_coarse=pitchgrids[k],
            pitchgrid_fine=pitchgrids[k + 1],
            prefix_size=prefix_size,
            method=method,
        )
        for k in range(len(fields) - 1)
    ]


def _smoother_branches(smoothers):
    """Smoother applications as branches for jax.lax.switch."""
    # Smoothing loops iterate over the smoother index with a switch instead of
    # unrolling the smoothers in Python, so the operator mv between smoothers has a
    # single call site. Each call site is compiled separately, and for a multigrid
    # cycle every copy is repeated at every level, which dominates compile time.
    return [lambda r, Mi=Mi: Mi.mv(r) for Mi in smoothers]


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def standard_smooth(x, operator, rhs, smoothers, nsteps=1, verbose=False, r0=None):
    """Apply smoothing operators to operator @ x = rhs.

    Returns (x, r) with r = rhs - operator.mv(x). The residual is maintained as
    part of the loop carry so callers can avoid a separate `rhs - operator.mv(x)`
    mv after smoothing. Pass r0 if the initial residual is known cheaply (e.g.,
    r0=rhs when x is zero) to skip the initial residual mv.
    """
    if r0 is None:
        r0 = rhs - operator.mv(x)

    # Loop over (step, smoother) pairs so operator.mv has a single call site.
    nsmoothers = len(smoothers)
    branches = _smoother_branches(smoothers)
    axorders = [Mi.axorder for Mi in smoothers]

    def body(n, state):
        x, r = state
        i = n % nsmoothers
        dx = jax.lax.switch(i, branches, r)
        x = x + dx
        r = rhs - operator.mv(x)
        if verbose:
            err = jnp.linalg.norm(r) / jnp.linalg.norm(rhs)
            jax.debug.callback(
                lambda n, i, err: print(
                    f"v={int(n) // nsmoothers} after {axorders[int(i)]} "
                    f"err: {float(err):.3e}"
                ),
                n,
                i,
                err,
                ordered=True,
            )
        return x, r

    x, r = jax.lax.fori_loop(0, nsteps * nsmoothers, body, (x, r0))
    return x, r


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def adpative_smooth(x, operator, rhs, smoothers, nsteps=1, verbose=False, r0=None):
    """Apply smoothing operators to operator @ x = rhs.

    Returns (x, r) with r = rhs - operator.mv(x). Pass r0 to skip the initial
    residual mv (e.g., r0=rhs when x is zero).
    """
    if r0 is None:
        r0 = rhs - operator.mv(x)
    res0 = res1 = jnp.linalg.norm(r0)

    def cond(state):
        k, x, r, res0, res1 = state
        # do at least 1 step but may stop early if residuals are increasing
        # note that this is just a heuristic. Residuals may increase even though error
        # decreases, but increasing residual can cause problems when used as a
        # preconditioner with GMRES.
        return (k < jnp.abs(nsteps)) & (res1 <= res0)

    branches = _smoother_branches(smoothers)
    axorders = [Mi.axorder for Mi in smoothers]

    def body(state):
        k, x, r, res0, res1 = state

        def sweep(i, xr):
            x, r = xr
            dx = jax.lax.switch(i, branches, r)
            x = x + dx
            r = rhs - operator.mv(x)
            if verbose:
                err = jnp.linalg.norm(r) / jnp.linalg.norm(rhs)
                jax.debug.callback(
                    lambda k, i, err: print(
                        f"v={int(k)} after {axorders[int(i)]} err: {float(err):.3e}"
                    ),
                    k,
                    i,
                    err,
                    ordered=True,
                )
            return x, r

        x, r = jax.lax.fori_loop(0, len(smoothers), sweep, (x, r))
        res0 = res1
        res1 = jnp.linalg.norm(r)
        return k + 1, x, r, res0, res1

    _, x, r, _, _ = jax.lax.while_loop(cond, body, (0, x, r0, res0, res1))
    return x, r


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def krylov1_smooth(x, operator, rhs, smoothers, nsteps=1, verbose=False, r0=None):
    """Apply smoothing operators to operator @ x = rhs.

    Returns (x, r) with r = rhs - operator.mv(x). Pass r0 to skip the initial
    residual mv (e.g., r0=rhs when x is zero).
    """
    if r0 is None:
        r0 = rhs - operator.mv(x)

    branches = _smoother_branches(smoothers)

    def sweep(i, state):
        x, r, rs, dxs = state
        rs = rs.at[i].set(r)
        dx = jax.lax.switch(i, branches, r)
        dxs = dxs.at[i].set(dx)
        x = x + dx
        r = rhs - operator.mv(x)
        return x, r, rs, dxs

    def body(k, state):
        x0, r = state
        rs = jnp.empty((len(smoothers) + 1, rhs.size))
        dxs = jnp.empty((len(smoothers), rhs.size))
        _, r, rs, dxs = jax.lax.fori_loop(0, len(smoothers), sweep, (x0, r, rs, dxs))
        rs = rs.at[-1].set(r)

        rb = rs[0]
        dr = -jnp.diff(rs, axis=0)

        alpha = jnp.linalg.lstsq(dr.T, rb)[0]
        x = x0 + dxs.T @ alpha
        # r_new = rhs - A x = rs[0] - dr.T @ alpha (free, since dr[i] = A dx_i)
        r = rb - dr.T @ alpha

        if verbose:
            err = jnp.linalg.norm(r) / jnp.linalg.norm(rhs)
            jax.debug.print(
                "v={k} err: {err:.3e} alpha: {alpha}",
                err=err,
                k=k,
                alpha=alpha,
                ordered=True,
            )

        return x, r

    x, r = jax.lax.fori_loop(0, nsteps, body, (x, r0))
    return x, r


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def krylov1s_smooth(x, operator, rhs, smoothers, nsteps=1, verbose=False, r0=None):
    """Apply smoothing operators to operator @ x = rhs.

    Returns (x, r) with r = rhs - operator.mv(x). Pass r0 to skip the initial
    residual mv (e.g., r0=rhs when x is zero).
    """
    L = DKELaplacian(
        operator.field, operator.pitchgrid, operator.speedgrid, operator.species, True
    )

    if r0 is None:
        r0 = rhs - operator.mv(x)

    branches = _smoother_branches(smoothers)
    nsmoothers = len(smoothers)

    def sweep(i, state):
        x, r, rs, dxs = state
        dx = jax.lax.switch(i, branches, r)
        dxs = dxs.at[i].set(dx)
        x = x + dx

        # the residual after the last smoother isn't needed
        def update(x, r, rs):
            r = rhs - operator.mv(x)
            return r, rs.at[i + 1].set(r)

        r, rs = jax.lax.cond(
            i + 1 < nsmoothers, update, lambda x, r, rs: (r, rs), x, r, rs
        )
        return x, r, rs, dxs

    def body(k, state):
        x0, r = state
        rs = jnp.empty((nsmoothers, rhs.size))
        dxs = jnp.empty((nsmoothers, rhs.size))
        rs = rs.at[0].set(r)
        _, r, rs, dxs = jax.lax.fori_loop(0, nsmoothers, sweep, (x0, r, rs, dxs))

        Ldxs = jax.vmap(L.mv)(dxs)
        dxs = jnp.concatenate([dxs, Ldxs])
        Adxs = jax.vmap(operator.mv)(dxs)
        alpha = jnp.linalg.lstsq(Adxs.T, rs[0])[0]
        x = x0 + dxs.T @ alpha
        # r_new = rhs - A x = rs[0] - Adxs.T @ alpha (free)
        r = rs[0] - Adxs.T @ alpha

        if verbose:
            err = jnp.linalg.norm(r) / jnp.linalg.norm(rhs)
            jax.debug.print(
                "v={k} err: {err:.3e} alpha: {alpha}",
                err=err,
                k=k,
                alpha=alpha,
                ordered=True,
            )

        return x, r

    x, r = jax.lax.fori_loop(0, nsteps, body, (x, r0))
    return x, r


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def krylov2_smooth(x, operator, rhs, smoothers, nsteps=1, verbose=False, r0=None):
    """Apply smoothing operators to operator @ x = rhs.

    Returns (x, r) with r = rhs - operator.mv(x). Pass r0 to skip the initial
    residual mv (e.g., r0=rhs when x is zero).
    """
    if r0 is None:
        r0 = rhs - operator.mv(x)

    branches = _smoother_branches(smoothers)

    def sweep(i, state):
        r, dxs, Adxs = state
        dx = jax.lax.switch(i, branches, r)
        dxs = dxs.at[i].set(dx)
        Adxs = Adxs.at[i].set(operator.mv(dx))
        return r, dxs, Adxs

    def body(k, state):
        x0, r = state
        dxs = jnp.empty((len(smoothers), rhs.size))
        Adxs = jnp.empty((len(smoothers), rhs.size))
        _, dxs, Adxs = jax.lax.fori_loop(0, len(smoothers), sweep, (r, dxs, Adxs))

        alpha = jnp.linalg.lstsq(Adxs.T, r)[0]
        x = x0 + dxs.T @ alpha
        # r_new = rhs - A x = r - Adxs.T @ alpha (free, since Adxs[i] = A dx_i)
        r = r - Adxs.T @ alpha

        if verbose:
            err = jnp.linalg.norm(r) / jnp.linalg.norm(rhs)
            jax.debug.print(
                "v={k} err: {err:.3e} alpha: {alpha}",
                err=err,
                k=k,
                alpha=alpha,
                ordered=True,
            )

        return x, r

    x, r = jax.lax.fori_loop(0, nsteps, body, (x, r0))
    return x, r


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def krylov2s_smooth(x, operator, rhs, smoothers, nsteps=1, verbose=False, r0=None):
    """Apply smoothing operators to operator @ x = rhs.

    Returns (x, r) with r = rhs - operator.mv(x). Pass r0 to skip the initial
    residual mv (e.g., r0=rhs when x is zero).
    """
    L = DKELaplacian(
        operator.field, operator.pitchgrid, operator.speedgrid, operator.species, True
    )

    if r0 is None:
        r0 = rhs - operator.mv(x)

    def body(k, state):
        x0, r = state
        dxs = jnp.empty((len(smoothers), rhs.size))
        x = x0

        for i, Mi in enumerate(smoothers):
            dx = Mi.mv(r)
            dxs = dxs.at[i].set(dx)

        Ldxs = jax.vmap(L.mv)(dxs)
        dxs = jnp.concatenate([dxs, Ldxs])
        Adxs = jax.vmap(operator.mv)(dxs)
        alpha = jnp.linalg.lstsq(Adxs.T, r)[0]
        x = x0 + dxs.T @ alpha
        # r_new = rhs - A x = r - Adxs.T @ alpha (free, since Adxs[i] = A dxs[i])
        r = r - Adxs.T @ alpha

        if verbose:
            err = jnp.linalg.norm(r) / jnp.linalg.norm(rhs)
            jax.debug.print(
                "v={k} err: {err:.3e} alpha: {alpha}",
                err=err,
                k=k,
                alpha=alpha,
                ordered=True,
            )

        return x, r

    x, r = jax.lax.fori_loop(0, nsteps, body, (x, r0))
    return x, r


def _build_interp_matrix(x_src, x_query, method, period):
    """Dense 1-D interpolation matrix.

    Returns ``P`` of shape ``(len(x_query), len(x_src))`` such that
    ``P @ f`` is the interpolant of ``f`` (defined on ``x_src``) evaluated at
    ``x_query``. Built by applying ``interpax.interp1d`` to each column of the
    identity matrix; valid for any linear interpolation method since
    ``interp1d`` is linear in its data argument.
    """
    eye = jnp.eye(len(x_src))
    P_T = jax.vmap(
        lambda col: interpax.interp1d(
            x_query, x_src, col, method=method, period=period, extrap=True
        )
    )(eye)
    return P_T.T


class Prolongation(AbstractYanccOperator):
    """Coarse-to-fine grid prolongation as a linear operator.

    Interpolates a flattened ``(prefix_size, nalpha, ntheta, nzeta)`` array from a
    coarse ``(field, pitchgrid)`` up to a fine one via 1-D interpolation along
    each coordinate axis. ``prefix_size`` absorbs any leading dimensions that
    don't change between levels (e.g. species, speed).

    Parameters
    ----------
    field_coarse, field_fine : Field
        Magnetic field data at the coarse and fine theta/zeta resolutions.
    pitchgrid_coarse, pitchgrid_fine : UniformPitchAngleGrid
        Pitch angle grids at the coarse and fine alpha resolutions.
    prefix_size : int
        Product of leading axes that don't change between levels (e.g.
        ``len(species) * speedgrid.nx``). Defaults to 1.
    method : str
        Interpolation method. Passed to ``interpax.interp1d``.
    """

    field_coarse: Field
    field_fine: Field
    pitchgrid_coarse: UniformPitchAngleGrid
    pitchgrid_fine: UniformPitchAngleGrid
    prefix_size: int = eqx.field(static=True)
    method: str = eqx.field(static=True)
    P_xi: jax.Array
    P_theta: jax.Array
    P_zeta: jax.Array

    def __init__(
        self,
        field_coarse: Field,
        field_fine: Field,
        pitchgrid_coarse: UniformPitchAngleGrid,
        pitchgrid_fine: UniformPitchAngleGrid,
        prefix_size: int = 1,
        method: str = "linear",
    ):
        self.field_coarse = field_coarse
        self.field_fine = field_fine
        self.pitchgrid_coarse = pitchgrid_coarse
        self.pitchgrid_fine = pitchgrid_fine
        self.prefix_size = prefix_size
        self.method = method
        self.P_xi = _build_interp_matrix(
            pitchgrid_coarse.alpha, pitchgrid_fine.alpha, method=method, period=None
        )
        self.P_theta = _build_interp_matrix(
            field_coarse.theta, field_fine.theta, method=method, period=2 * jnp.pi
        )
        self.P_zeta = _build_interp_matrix(
            field_coarse.zeta,
            field_fine.zeta,
            method=method,
            period=2 * jnp.pi / field_coarse.NFP,
        )

    @eqx.filter_jit
    @jax.named_scope("Prolongation.mv")
    def mv(self, vector):
        """Matrix-vector product (coarse -> fine)."""
        nt_c = self.field_coarse.ntheta
        nz_c = self.field_coarse.nzeta
        na_c = self.pitchgrid_coarse.nalpha
        f = vector.reshape((self.prefix_size, na_c, nt_c, nz_c))
        # axes after reshape: (0:prefix, 1:na, 2:nt, 3:nz)
        # Each tensordot brings its axis to 0 and leaves it there; we restore
        # the original axis order at the end.
        f = jnp.moveaxis(f, 1, 0)
        f = jnp.tensordot(self.P_xi, f, axes=1)
        f = jnp.moveaxis(f, 2, 0)
        f = jnp.tensordot(self.P_theta, f, axes=1)
        f = jnp.moveaxis(f, 3, 0)
        f = jnp.tensordot(self.P_zeta, f, axes=1)
        f = jnp.transpose(f, (3, 2, 1, 0))
        return f.flatten()

    def in_structure(self):
        """Pytree structure of expected input."""
        n = (
            self.prefix_size
            * self.pitchgrid_coarse.nalpha
            * self.field_coarse.ntheta
            * self.field_coarse.nzeta
        )
        return jax.ShapeDtypeStruct((n,), dtype=self.field_coarse.Bmag.dtype)

    def out_structure(self):
        """Pytree structure of expected output."""
        n = (
            self.prefix_size
            * self.pitchgrid_fine.nalpha
            * self.field_fine.ntheta
            * self.field_fine.nzeta
        )
        return jax.ShapeDtypeStruct((n,), dtype=self.field_fine.Bmag.dtype)


class Restriction(AbstractYanccOperator):
    """Fine-to-coarse grid restriction as a linear operator.

    Applies the volume-weighted transpose of piecewise-linear (or other)
    interpolation, i.e. ``R = (N_coarse / N_fine) P^T`` per axis, where ``P``
    is the prolongation matrix between adjacent grids.

    Parameters
    ----------
    field_coarse, field_fine : Field
        Magnetic field data at the coarse and fine theta/zeta resolutions.
    pitchgrid_coarse, pitchgrid_fine : UniformPitchAngleGrid
        Pitch angle grids at the coarse and fine alpha resolutions.
    prefix_size : int
        Product of leading axes that don't change between levels (e.g.
        ``len(species) * speedgrid.nx``). Defaults to 1.
    method : str
        Interpolation method that defines the underlying prolongation.
    """

    field_coarse: Field
    field_fine: Field
    pitchgrid_coarse: UniformPitchAngleGrid
    pitchgrid_fine: UniformPitchAngleGrid
    prefix_size: int = eqx.field(static=True)
    method: str = eqx.field(static=True)
    P_xi: jax.Array
    P_theta: jax.Array
    P_zeta: jax.Array
    volume_scale: jax.Array

    def __init__(
        self,
        field_coarse: Field,
        field_fine: Field,
        pitchgrid_coarse: UniformPitchAngleGrid,
        pitchgrid_fine: UniformPitchAngleGrid,
        prefix_size: int = 1,
        method: str = "linear",
    ):
        self.field_coarse = field_coarse
        self.field_fine = field_fine
        self.pitchgrid_coarse = pitchgrid_coarse
        self.pitchgrid_fine = pitchgrid_fine
        self.prefix_size = prefix_size
        self.method = method
        # Store the coarse->fine prolongation matrix; restriction applies its
        # volume-weighted transpose.
        self.P_xi = _build_interp_matrix(
            pitchgrid_coarse.alpha, pitchgrid_fine.alpha, method=method, period=None
        )
        self.P_theta = _build_interp_matrix(
            field_coarse.theta, field_fine.theta, method=method, period=2 * jnp.pi
        )
        self.P_zeta = _build_interp_matrix(
            field_coarse.zeta,
            field_fine.zeta,
            method=method,
            period=2 * jnp.pi / field_coarse.NFP,
        )
        self.volume_scale = jnp.asarray(
            (pitchgrid_coarse.nalpha / pitchgrid_fine.nalpha)
            * (field_coarse.ntheta / field_fine.ntheta)
            * (field_coarse.nzeta / field_fine.nzeta)
        )

    @eqx.filter_jit
    @jax.named_scope("Restriction.mv")
    def mv(self, vector):
        """Matrix-vector product (fine -> coarse)."""
        nt_f = self.field_fine.ntheta
        nz_f = self.field_fine.nzeta
        na_f = self.pitchgrid_fine.nalpha
        f = vector.reshape((self.prefix_size, na_f, nt_f, nz_f))
        # Apply the volume-weighted transpose of each per-axis prolongation.
        f = jnp.moveaxis(f, 1, 0)
        f = jnp.tensordot(self.P_xi, f, axes=([0], [0]))
        f = jnp.moveaxis(f, 2, 0)
        f = jnp.tensordot(self.P_theta, f, axes=([0], [0]))
        f = jnp.moveaxis(f, 3, 0)
        f = jnp.tensordot(self.P_zeta, f, axes=([0], [0]))
        f = f * self.volume_scale
        f = jnp.transpose(f, (3, 2, 1, 0))
        return f.flatten()

    def in_structure(self):
        """Pytree structure of expected input."""
        n = (
            self.prefix_size
            * self.pitchgrid_fine.nalpha
            * self.field_fine.ntheta
            * self.field_fine.nzeta
        )
        return jax.ShapeDtypeStruct((n,), dtype=self.field_fine.Bmag.dtype)

    def out_structure(self):
        """Pytree structure of expected output."""
        n = (
            self.prefix_size
            * self.pitchgrid_coarse.nalpha
            * self.field_coarse.ntheta
            * self.field_coarse.nzeta
        )
        return jax.ShapeDtypeStruct((n,), dtype=self.field_coarse.Bmag.dtype)


def _multigrid_cycle_recursive(
    cycle_index,
    k,
    x,
    operators,
    rhs,
    smoothers,
    prolongations,
    restrictions,
    v1,
    v2,
    smooth_method,
    coarse_opinv,
    coarse_method,
    coarse_weight,
    verbose,
):
    """Apply multigrid cycle for solving operator @ x = rhs

    Parameters
    ----------
    cycle_index : int
        Type of cycle / number of sub-cycles. cycle_index=1 corresponds to a "V" cycle,
        cycle_index=2 is a "W" cycle etc.
    k : int
        Index of starting grid. Generally len(operators) - 1
    x : jax.Array, optional
        Starting guess for solution.
    operators : list[lx.AbstractLinearOperator]
        Operators for each level of discretization, from fine to coarse.
    rhs : jax.Array
        Right hand side vector on finest grid.
    smoothers: list[list[lx.AbstractLinearOperator]]
        Smoothers to apply at each level. Note the smoothing operation is
        smoother @ x, not inv(smoother) @ x.
    prolongations : list[lx.AbstractLinearOperator]
        Coarse->fine prolongation operators between adjacent levels.
        ``prolongations[k]`` maps level ``k`` to level ``k+1``.
    restrictions : list[lx.AbstractLinearOperator]
        Fine->coarse restriction operators between adjacent levels.
        ``restrictions[k]`` maps level ``k+1`` to level ``k``.
    n : int
        Number of cycles to perform.
    v1, v2 : int
        Number of pre- and post- smoothing iterations.
    smooth_method : {"standard", "krylov1", "krylov2", "krylov1s", "krylov2s"}
        Method to use for smoothing.
    coarse_opinv: lx.AbstractLinearOperator
        Precomputed inverse of coarsest grid operator.
    coarse_method : {"standard", "krylov1", "krylov2", "krylov1s", "krylov2s"}
        Method to use for coarse grid corrections.
    verbose : int
        Level of verbosity:
          - 0: no info printed.
          - 1: also print residuals at each multigrid level before and after smoothing.
          - 2: also print residuals within smoothing iterations.

    Returns
    -------
    x : jax.Array
        Updated estimate for solution x.
    """
    Ak = operators[k]
    Mk = smoothers[k]

    smooth = {
        "standard": standard_smooth,
        "adaptive": adpative_smooth,
        "krylov1": krylov1_smooth,
        "krylov1s": krylov1s_smooth,
        "krylov2": krylov2_smooth,
        "krylov2s": krylov2s_smooth,
    }[smooth_method]
    coarse_correction = {
        "standard": standard_coarse_correction,
        "krylov1": krylov1_coarse_correction,
        "krylov1s": krylov1s_coarse_correction,
        "krylov2": krylov2_coarse_correction,
        "krylov2s": krylov2s_coarse_correction,
    }[coarse_method]

    # The cycle at this level is pre-smooth, then cycle_index repetitions of
    # (coarse correction, post-smooth). Both are written as one loop of
    # cycle_index + 1 passes, where every pass smooths and every pass but the first
    # starts with a coarse correction. This gives the smoothers, the operator and
    # the recursion into coarser levels a single call site each: every call site is
    # compiled separately, so separate pre- and post-smoothing calls would compile
    # the smoothers (and everything below this level) twice per level.
    nsteps_pre = jnp.where(v1 > 0, v1, len(operators) - k + jnp.abs(v1))
    nsteps_post = jnp.where(v2 > 0, v2, len(operators) - k + jnp.abs(v2))

    def print_err(n, rk, when):
        err = jnp.linalg.norm(rk) / jnp.linalg.norm(rhs)
        jax.debug.callback(
            lambda n, err: print(
                f"level={k}"
                + (f" {when} presmooth" if n == 0 else f"/{n - 1} {when} postsmooth")
                + f" err: {float(err):.3e}"
            ),
            n,
            err,
            ordered=True,
        )

    def correct(n, x, rk):
        with jax.named_scope(f"restriction level={k}"):
            rkm1 = restrictions[k - 1].mv(rk)
        if k == 1:
            with jax.named_scope("coarse grid solve, level=0"):
                ykm1 = coarse_opinv.mv(rkm1)
        else:
            ykm1 = _multigrid_cycle_recursive(
                cycle_index=cycle_index,
                k=k - 1,
                x=jnp.zeros_like(rkm1),
                operators=operators,
                rhs=rkm1,
                smoothers=smoothers,
                prolongations=prolongations,
                restrictions=restrictions,
                v1=v1,
                v2=v2,
                smooth_method=smooth_method,
                coarse_opinv=coarse_opinv,
                coarse_method=coarse_method,
                coarse_weight=coarse_weight,
                verbose=verbose,
            )
        with jax.named_scope(f"prolongation level={k}"):
            yk = prolongations[k - 1].mv(ykm1)
        with jax.named_scope(f"coarse_correction level={k}"):
            x = coarse_correction(
                x, k, n - 1, Ak, yk, rk, coarse_weight, verbose=max(verbose - 1, 0)
            )
        return x, rhs - Ak.mv(x)

    def body(n, state):
        x, rk = state
        x, rk = jax.lax.cond(n > 0, correct, lambda n, x, rk: (x, rk), n, x, rk)
        if verbose:
            print_err(n, rk, "before")
        nsteps = jnp.where(n == 0, nsteps_pre, nsteps_post)
        with jax.named_scope(f"smooth, level={k}"):
            x, rk = smooth(
                x, Ak, rhs, Mk, nsteps=nsteps, verbose=max(verbose - 1, 0), r0=rk
            )
        if verbose:
            print_err(n, rk, "after")
        return x, rk

    # x is always zero on entry (the top level passes zeros_like(vector) and coarser
    # levels pass zeros_like(rkm1)), so the initial residual is rhs.
    x, _ = jax.lax.fori_loop(0, cycle_index + 1, body, (x, rhs))

    return x


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def standard_coarse_correction(x, k, i, operator, yk, rk, coarse_weight, verbose):
    """Apply coarse grid correction with standard weighting."""
    alpha = coarse_weight
    dx = alpha * yk

    if verbose:
        err = jnp.linalg.norm(dx) / jnp.linalg.norm(x)
        jax.debug.print(
            "level={k}/{i} coarse_correction: {err:.3e}, alpha: {alpha}",
            err=err,
            k=k - 1,
            i=i,
            alpha=alpha,
            ordered=True,
        )

    x += dx
    return x


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def krylov1_coarse_correction(x, k, i, operator, yk, rk, coarse_weight, verbose):
    """Apply coarse grid correction st coarse grid residual is minimized over yk."""
    Ayk = operator.mv(yk)
    alpha = jnp.linalg.lstsq(Ayk[:, None], rk)[0][0]
    dx = coarse_weight * alpha * yk

    if verbose:
        err = jnp.linalg.norm(dx) / jnp.linalg.norm(x)
        jax.debug.print(
            "level={k}/{i} coarse_correction: {err:.3e}, alpha: {alpha}",
            err=err,
            k=k - 1,
            i=i,
            alpha=alpha,
            ordered=True,
        )

    x += dx
    return x


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def krylov1s_coarse_correction(x, k, i, operator, yk, rk, coarse_weight, verbose):
    """Apply coarse grid correction st coarse grid residual is minimized
    over yk, Lyk.
    """
    L = DKELaplacian(
        operator.field, operator.pitchgrid, operator.speedgrid, operator.species, True
    )
    Lyk = L.mv(yk)
    dxs = jnp.array([yk, Lyk])
    Adxs = jax.vmap(operator.mv)(dxs)
    alpha = jnp.linalg.lstsq(Adxs.T, rk)[0]
    dx = coarse_weight * (dxs.T @ alpha)

    if verbose:
        err = jnp.linalg.norm(dx) / jnp.linalg.norm(x)
        jax.debug.print(
            "level={k}/{i} coarse_correction: {err:.3e}, alpha: {alpha}",
            err=err,
            k=k - 1,
            i=i,
            alpha=alpha,
            ordered=True,
        )

    x += dx
    return x


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def krylov2_coarse_correction(x, k, i, operator, yk, rk, coarse_weight, verbose):
    """Apply coarse grid correction st coarse grid residual is minimized
    over yk, rk.
    """
    dxs = jnp.array([yk, rk])
    Adxs = jax.vmap(operator.mv)(dxs)
    alpha = jnp.linalg.lstsq(Adxs.T, rk)[0]
    dx = coarse_weight * (dxs.T @ alpha)

    if verbose:
        err = jnp.linalg.norm(dx) / jnp.linalg.norm(x)
        jax.debug.print(
            "level={k}/{i} coarse_correction: {err:.3e}, alpha: {alpha}",
            err=err,
            k=k - 1,
            i=i,
            alpha=alpha,
            ordered=True,
        )

    x += dx
    return x


@functools.partial(jax.jit, static_argnames=["verbose"])
@jax.named_call
def krylov2s_coarse_correction(x, k, i, operator, yk, rk, coarse_weight, verbose):
    """Apply coarse grid correction st coarse grid residual is minimized
    over yk, rk, Lyk, Lrk.
    """
    L = DKELaplacian(
        operator.field, operator.pitchgrid, operator.speedgrid, operator.species, True
    )
    dxs = jnp.array([yk, rk])
    Ldxs = jax.vmap(L.mv)(dxs)
    dxs = jnp.concatenate([dxs, Ldxs])
    Adxs = jax.vmap(operator.mv)(dxs)
    alpha = jnp.linalg.lstsq(Adxs.T, rk)[0]
    dx = coarse_weight * (dxs.T @ alpha)

    if verbose:
        err = jnp.linalg.norm(dx) / jnp.linalg.norm(x)
        jax.debug.print(
            "level={k}/{i} coarse_correction: {err:.3e}, alpha: {alpha}",
            err=err,
            k=k - 1,
            i=i,
            alpha=alpha,
            ordered=True,
        )

    x += dx
    return x


class MultigridOperator(AbstractYanccOperator):
    """Multigrid cycle as a linear operator.

    Parameters
    ----------
    operators : list[lx.AbstractLinearOperator]
        Operators for each level of discretization, from coarse to fine.
    smoothers: list[list[lx.AbstractLinearOperator]]
        Smoothers to apply at each level. Note the smoothing operation is
        smoother @ x, not inv(smoother) @ x.
    prolongations : list[lx.AbstractLinearOperator]
        Coarse->fine prolongation operators between adjacent levels, length
        ``len(operators) - 1``. ``prolongations[k]`` maps level ``k`` to
        level ``k+1``.
    restrictions : list[lx.AbstractLinearOperator]
        Fine->coarse restriction operators between adjacent levels, length
        ``len(operators) - 1``. ``restrictions[k]`` maps level ``k+1`` to
        level ``k``.
    x0 : jax.Array, optional
        Starting guess for solution. Default is all zero.
    cycle_index : int
        Type of cycle / number of sub-cycles. cycle_index=1 corresponds to a "V" cycle,
        cycle_index=2 is a "W" cycle etc.
    v1, v2 : int
        Number of pre- and post- smoothing iterations.
    smooth_method : {"standard", "krylov1", "krylov2", "krylov1s", "krylov2s"}
        Method to use for smoothing.
    coarse_opinv: lx.AbstractLinearOperator
        Precomputed inverse of coarse grid operator.
    coarse_method : {"standard", "krylov1", "krylov2", "krylov1s", "krylov2s"}
        Method to use for coarse grid corrections.
    verbose : int
        Level of verbosity:
          - 0: no into printed.
          - 1: print residuals at each multigrid level before and after smoothing.
          - 2: also print residuals within smoothing iterations.

    """

    operators: list[lx.AbstractLinearOperator]
    smoothers: list[list[lx.AbstractLinearOperator]]
    prolongations: list[lx.AbstractLinearOperator]
    restrictions: list[lx.AbstractLinearOperator]
    x0: None | jax.Array
    cycle_index: jax.Array
    v1: jax.Array
    v2: jax.Array
    smooth_method: str = eqx.field(static=True)
    coarse_opinv: lx.AbstractLinearOperator
    coarse_method: str = eqx.field(static=True)
    coarse_weight: jax.Array
    verbose: int = eqx.field(static=True)

    def __init__(
        self,
        operators: list[lx.AbstractLinearOperator],
        smoothers: list[list[lx.AbstractLinearOperator]],
        prolongations: list[lx.AbstractLinearOperator],
        restrictions: list[lx.AbstractLinearOperator],
        x0: jax.Array | None = None,
        cycle_index: int | Int[Array, ""] = 1,
        v1: int | Int[Array, ""] = 1,
        v2: int | Int[Array, ""] = 1,
        smooth_method: str = "standard",
        coarse_opinv: lx.AbstractLinearOperator | None = None,
        coarse_method: str = "standard",
        coarse_weight: float | Float[Array, ""] = 1.0,
        verbose: bool | int = False,
    ):
        assert len(prolongations) == len(operators) - 1
        assert len(restrictions) == len(operators) - 1

        self.operators = operators
        self.smoothers = smoothers
        self.prolongations = prolongations
        self.restrictions = restrictions
        self.x0 = x0
        self.cycle_index = jnp.asarray(cycle_index)
        self.v1 = jnp.asarray(v1)
        self.v2 = jnp.asarray(v2)
        self.smooth_method = smooth_method
        if coarse_opinv is None:
            coarse_opinv = DenseLUInverseOperator(operators[0])
        self.coarse_opinv = coarse_opinv
        self.coarse_method = coarse_method
        self.coarse_weight = jnp.asarray(coarse_weight)
        self.verbose = verbose

    @eqx.filter_jit
    @jax.named_scope("MultigridOperator.mv")
    def mv(self, vector):
        """Matrix vector product."""
        # A single grid (e.g. coarse_N >= finest N) has no coarse levels to
        # correct against, so the cycle degenerates to the direct coarse solve.
        if len(self.operators) == 1:
            return self.coarse_opinv.mv(vector)
        x0 = jnp.zeros_like(vector)
        x = _multigrid_cycle_recursive(
            cycle_index=self.cycle_index,
            k=len(self.operators) - 1,
            x=x0,
            operators=self.operators,
            rhs=vector,
            smoothers=self.smoothers,
            prolongations=self.prolongations,
            restrictions=self.restrictions,
            v1=self.v1,
            v2=self.v2,
            smooth_method=self.smooth_method,
            coarse_opinv=self.coarse_opinv,
            coarse_method=self.coarse_method,
            coarse_weight=self.coarse_weight,
            verbose=self.verbose,
        )
        return x

    def as_matrix(self):
        """Materialize the operator as a dense matrix."""
        x = jnp.zeros(self.in_size())
        return jax.jacfwd(self.mv)(x)

    def in_structure(self):
        """Pytree structure of expected input."""
        return self.operators[-1].in_structure()

    def out_structure(self):
        """Pytree structure of expected output."""
        return self.operators[-1].out_structure()

    def transpose(self):
        """Transpose of the operator."""
        opt = [op.transpose() for op in self.operators]
        smt = [[sm.transpose() for sm in smo] for smo in self.smoothers]
        # In the transposed cycle, the coarse->fine direction is the transpose
        # of the original fine->coarse direction, and vice versa.
        prot = [r.transpose() for r in self.restrictions]
        rest = [p.transpose() for p in self.prolongations]
        opit = self.coarse_opinv.transpose()
        return MultigridOperator(
            opt,
            smt,
            prot,
            rest,
            self.x0,
            self.cycle_index,
            self.v1,
            self.v2,
            self.smooth_method,
            opit,
            self.coarse_method,
            self.coarse_weight,
            self.verbose,
        )
