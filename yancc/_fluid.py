"""Galerkin correction of a DKE preconditioner on the fluid subspace."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np

from ._finite_diff import fd_coeffs
from ._linalg import (
    TransposedLinearOperator,
    _block_inverse_factor,
    _block_inverse_solve,
    _bordered_as_matrix,
    _ruiz_scale,
    block_tridiag_periodic_factor,
    block_tridiag_periodic_solve,
)
from ._sharding import _replicate
from .species import _nustar_species


def _fluid_basis(species, speedgrid, pitchgrid):
    """Fluid velocity shapes and conservation moments, both (ns, 3, nx, na).

    The shapes are F, (x^2 - a) F and xi x F for each species' Maxwellian F, with a
    chosen to make the first two orthogonal under the density moment. The moments
    1, x^2 - a and xi x are combined so that moment i of shape j is delta_ij.
    """
    x, xi = speedgrid.x, pitchgrid.xi
    wv = (x**2 * speedgrid.wx)[:, None] * pitchgrid.wxi[None, :]
    one = jnp.ones_like(xi)
    V, Psi = [], []
    for sp in species:
        F = sp(x * sp.v_thermal)
        a = jnp.sum(x**4 * speedgrid.wx * F) / jnp.sum(x**2 * speedgrid.wx * F)
        v = jnp.stack(
            [
                F[:, None] * one,
                ((x**2 - a) * F)[:, None] * one,
                (x * F)[:, None] * xi[None, :],
            ]
        )
        psi = jnp.stack(
            [
                jnp.ones_like(wv),
                (x**2 - a)[:, None] * one,
                x[:, None] * xi[None, :],
            ]
        )
        G = jnp.einsum("ixa,xa,jxa->ij", psi, wv, v)
        V.append(v)
        Psi.append(jnp.einsum("ij,jxa->ixa", jnp.linalg.inv(G), psi * wv))
    return jnp.stack(V), jnp.stack(Psi)


# Collisionality at which a species gets half the fluid correction, and how sharply the
# weight switches between 0 and 1 around it. Below the crossover the fluid moments are
# not slow modes of the operator, and correcting them exactly slows the Krylov solve.
_NUSTAR_CROSSOVER = 20.0
_NUSTAR_POWER = 2.0
# Weights below this are set to 0. At low collisionality the fluid solve has a large
# norm, so even a small weight slows the Krylov solve.
_MIN_WEIGHT = 5e-2


def fluid_weights(species, field, background=(), coulomb_log=None) -> jax.Array:
    """Weight of the fluid correction for each species, from its collisionality.

    Goes smoothly from 0 for collisionless species to 1 for collisional ones, and is
    exactly 0 for species whose weight would be small.

    Parameters
    ----------
    species : list[LocalMaxwellian]
        Species being solved for.
    field : Field
        Magnetic field information.
    background : list[LocalMaxwellian]
        Background species, included in each species' collisionality.
    coulomb_log : float, optional
        Coulomb logarithm override.

    Returns
    -------
    weights : jax.Array, shape (ns,)
    """
    # The fluid moments are Maxwellian weighted averages, carried by particles near the
    # thermal speed, so whether they are slow modes depends on the collisionality at
    # x = 1. Speed nodes far from it are more or less collisional, but hold little of
    # these moments however many of them the grid has.
    nu = _nustar_species(species, field, 1.0, list(background), lnlambda=coulomb_log)
    r = (nu / _NUSTAR_CROSSOVER) ** _NUSTAR_POWER
    w = r / (1 + r)
    return jnp.where(w >= _MIN_WEIGHT, w, 0.0)


def _local_mv(A, f):
    """Terms of the DKE operator that act pointwise on the flux surface."""
    w = A.operator_weights
    return w[0] * A._opx.mv(f) + w[1] * A._opa.mv(f) + A._C._local_mv(f) + w[-1] * f


def _stencil_halfwidth(op):
    """Largest finite difference offset along the surface of a DKE operator."""
    return max(fd_coeffs[1][op.p1].size // 2, fd_coeffs[2][op.p2].size // 2)


def _line_blocks(op, axis, weight, V, Psi):
    """Fluid projection of an operator that couples points along one surface line.

    ``op`` is the theta (``axis="t"``) or zeta (``axis="z"``) advection term of an
    ungauged DKE. Returns ``(ns, nb, nb, n_other, n_line, n_line)`` dense line blocks,
    with rows indexed by the fluid moment and columns by the fluid shape.
    """
    # The term is w times an upwind difference along the line, the backward stencil
    # where w > 0 and the forward one elsewhere. The difference acts on the line
    # coordinate only, so the projection only needs the fluid moments of the positive
    # and negative parts of w, each multiplying its (dense, periodic) stencil matrix.
    w = op._w  # (ns, nx, na, nt, nz)
    wp = jnp.where(w > 0, w, 0.0)
    ap = jnp.einsum("spxa,sixa,sxatz->spitz", Psi, V, wp)
    am = jnp.einsum("spxa,sixa,sxatz->spitz", Psi, V, w - wp)
    if axis == "t":
        blk = jnp.einsum("spitz,tu->spiztu", ap, op._bd) + jnp.einsum(
            "spitz,tu->spiztu", am, op._fd
        )
    else:
        blk = jnp.einsum("spitz,zu->spitzu", ap, op._bd) + jnp.einsum(
            "spitz,zu->spitzu", am, op._fd
        )
    return weight * blk


def _plane_groups(nz, bw):
    """Split periodic zeta planes into consecutive groups of at least ``bw`` planes.

    Returns an (m, g) index array of planes, -1 marking padding. Planes more than
    ``bw`` apart are uncoupled, so with m >= 3 groups only neighbouring groups couple
    and the system is periodic block tridiagonal. Otherwise one group holds every
    plane and the system is solved densely.
    """
    m = nz // max(bw, 1)
    if m < 3:
        return np.arange(nz)[None, :]
    sizes = np.full(m, nz // m)
    sizes[: nz % m] += 1
    groups = -np.ones((m, sizes.max()), dtype=int)
    start = 0
    for k, size in enumerate(sizes):
        groups[k, :size] = np.arange(start, start + size)
        start += size
    return groups


def _theta_layout(nt, h):
    """Chain of poloidal blocks for a periodic stencil of half width ``h``.

    Returns ``(K, p, tail)``: ``K`` blocks of ``p = h`` consecutive points, which
    couple to their neighbours only, and the last ``tail >= h`` points, which also
    couple to the first block around the torus and are solved for through a Schur
    complement. None if the grid is too small for at least 2 blocks.
    """
    p = max(h, 1)
    tail = p + (nt - p) % p
    K = (nt - tail) // p
    return (K, p, tail) if K >= 2 else None


def _ruiz_scale_band(P, cols, iters=5):
    """Row and column equilibration of a periodic block banded matrix.

    ``P[t, o]`` is the dense block coupling point ``cols[t, o]`` into point ``t``.
    Returns ``(r, c)``, both ``(nt, b)``, as _ruiz_scale does for a dense matrix.
    """
    nt, _, b, _ = P.shape
    r = c = jnp.ones((nt, b), dtype=P.dtype)
    absP = jnp.abs(P)
    for _ in range(iters):
        S = r[:, None, :, None] * absP * c[cols][:, :, None, :]
        rmax = S.max(axis=(1, 3))
        cmax = jnp.zeros((nt, b), dtype=P.dtype).at[cols].max(S.max(axis=2))
        r = r * jnp.where(rmax > 0, 1 / jnp.sqrt(rmax), 1.0)
        c = c * jnp.where(cmax > 0, 1 / jnp.sqrt(cmax), 1.0)
    return r, c


class _FluidSolver(eqx.Module):
    """Solver for the Galerkin projection of the bordered DKE onto the fluid space.

    Fluid unknowns are the amplitudes of each species' fluid shapes at every point of
    the flux surface, plus the bordered source unknowns. The projected operator is
    split into a part that is periodic block tridiagonal over groups of zeta planes,
    with a few pinned diagonal entries removing its null space, plus low rank terms
    (sources, constraints, pins and the surface averaged collisional exchange) handled
    through a Schur complement.

    ``basis`` replaces the fluid shapes and moments of ``_fluid_basis`` by other
    ``(ns, nb, nx, na)`` shapes and moments, with moment i of shape j equal to
    delta_ij. ``pins`` are the indices of two shapes of each species that together
    hold its density and energy.
    """

    V: jax.Array
    Psi: jax.Array
    factors: tuple
    Bx: jax.Array
    Cx: jax.Array
    Z: jax.Array
    S_lu: tuple
    groups: tuple = eqx.field(static=True)
    shape: tuple = eqx.field(static=True)
    nborder: int = eqx.field(static=True)
    dense: bool = eqx.field(static=True)
    theta: tuple | None = eqx.field(static=True)

    def __init__(
        self,
        A,
        B,
        C,
        species,
        speedgrid,
        pitchgrid,
        field,
        mesh=None,
        basis=None,
        pins=(0, 1),
        theta_blocks=False,
    ):
        ns, nx = len(species), speedgrid.nx
        na, nt, nz = pitchgrid.nalpha, field.ntheta, field.nzeta
        self.shape = (ns, nx, na, nt, nz)
        self.nborder = B.in_size()
        if basis is None:
            basis = _fluid_basis(species, speedgrid, pitchgrid)
        self.V, self.Psi = basis
        V, Psi = self.V, self.Psi
        nb = V.shape[1]
        w = A.operator_weights

        # projected local terms: the response to a surface constant fluid shape gives
        # the (ns nb, ns nb) block at every point
        def probe(e):
            c = jnp.broadcast_to(e.reshape(ns, nb, 1, 1), (ns, nb, nt, nz))
            return self.restrict(_local_mv(A, self.prolong(c)))

        # (s, i, s', i', t, z) for column (s, i) and row (s', i')
        Kloc = jax.vmap(probe)(jnp.eye(nb * ns)).reshape(ns, nb, ns, nb, nt, nz)
        # line terms: (s, i', i, z, t, t') and (s, i', i, t, z, z')
        Kt = _line_blocks(A._opt, "t", w[2], V, Psi)
        Kz = _line_blocks(A._opz, "z", w[3], V, Psi)
        if mesh is not None:
            Kloc, Kt, Kz = _replicate((Kloc, Kt, Kz), mesh)

        bw = _stencil_halfwidth(A)
        self.theta = _theta_layout(nt, bw) if (theta_blocks and nz == 1) else None
        if self.theta is not None:
            # Poloidal points couple through the advection stencil only, bw points
            # either way around the torus: a block tridiagonal chain of groups of bw
            # points, bordered by the last points.
            K, p, tail = self.theta
            self.groups, self.dense = ((0,),), False
            b1 = ns * nb
            offsets = np.arange(-bw, bw + 1)
            cols = (np.arange(nt)[:, None] + offsets[None, :]) % nt
            tt = np.arange(nt)
            # P[t, o]: (row (s', i'), column (s, i)) block of point cols[t, o] into t
            eye_s = jnp.eye(ns)
            P = jnp.stack(
                [
                    jnp.einsum("sjit,sp->tpjsi", Kt[:, :, :, 0, tt, cols[:, o]], eye_s)
                    for o in range(offsets.size)
                ],
                axis=1,
            ).reshape(nt, offsets.size, b1, b1)
            P = P.at[:, bw].add(
                jnp.einsum("sipjt->tpjsi", Kloc[..., 0]).reshape(nt, b1, b1)
            )
            # pin the density and energy of each species at the first point
            pins = np.array([s * nb + i for s in range(ns) for i in pins])
            tau = jnp.max(jnp.abs(P[0][:, pins, :]), axis=(0, -1))
            P = P.at[0, bw, pins, pins].add(tau)
            N = nt * b1
            P0 = P
            r, c = _ruiz_scale_band(P, cols)
            P = r[:, None, :, None] * P * c[cols][:, :, None, :]

            def pair(tr, tc):
                """Block of point tc into point tr, zero if they are not coupled."""
                o = (tc - tr + nt // 2) % nt - nt // 2
                blk = P[tr, jnp.clip(o, -bw, bw) + bw]
                return jnp.where(jnp.abs(o) <= bw, blk, 0.0)

            def blocks(rows, cols_):
                """Dense matrix of the points ``cols_`` into the points ``rows``."""
                rr, cc = np.repeat(rows, len(cols_)), np.tile(cols_, len(rows))
                out = jax.vmap(pair)(jnp.asarray(rr), jnp.asarray(cc))
                out = out.reshape(len(rows), len(cols_), b1, b1).transpose(0, 2, 1, 3)
                return out.reshape(len(rows) * b1, len(cols_) * b1)

            def chain(shift):
                """(K, p b1, p b1) blocks of group k + shift into group k."""
                kr = np.arange(K)
                kc = np.clip(kr + shift, 0, K - 1)
                rr = np.repeat(kr[:, None] * p + np.arange(p), p, axis=1)
                cc = np.tile(kc[:, None] * p + np.arange(p), (1, p))
                out = jax.vmap(pair)(jnp.asarray(rr.ravel()), jnp.asarray(cc.ravel()))
                out = out.reshape(K, p, p, b1, b1).transpose(0, 1, 3, 2, 4)
                return out.reshape(K, p * b1, p * b1)

            nch = K * p
            head, last = np.arange(nch), np.arange(nch, nt)
            chain_factors = _block_inverse_factor(chain(0), chain(-1), chain(1))
            Ub = blocks(head, last).reshape(K, p * b1, tail * b1)
            Y = _block_inverse_solve(chain_factors, Ub).reshape(nch * b1, tail * b1)
            Vb = blocks(last, head)
            St = blocks(last, last) - Vb @ Y
            St_lu = jax.scipy.linalg.lu_factor(St)
            self.factors = (r, c, chain_factors, Y, Vb, St_lu, P0)
        else:
            groups = _plane_groups(nz, bw if nz > 1 else 1)
            self.groups = tuple(map(tuple, groups.tolist()))
            self.dense = groups.shape[0] == 1
            m, g = groups.shape
            b0 = ns * nb * nt
            eye_s, eye_t = jnp.eye(ns), jnp.eye(nt)

            # in plane blocks (z, s', i', t, s, i, t'), without the zeta term
            Dp = jnp.einsum("sipjtz,tu->zpjtsiu", Kloc, eye_t) + jnp.einsum(
                "sjizth,sp->zpjtsih", Kt, eye_s
            )

            def coupling(zr, zc, pad):
                """(b0, b0) block coupling plane zc into plane zr (-1 for padding)."""
                valid = (zr >= 0) & (zc >= 0)
                zr_, zc_ = jnp.maximum(zr, 0), jnp.maximum(zc, 0)
                blk = jnp.einsum(
                    "sjit,sp,tu->pjtsiu", Kz[:, :, :, :, zr_, zc_], eye_s, eye_t
                )
                blk = blk + jnp.where(zr_ == zc_, 1.0, 0.0) * Dp[zr_]
                blk = blk.reshape(b0, b0)
                return jnp.where(valid, blk, 0.0) + pad * jnp.eye(b0)

            def group_blocks(offsets):
                """(len(offsets), m, g b0, g b0) blocks of group k + offset into k.

                All blocks are built by a single vmapped call, so the block assembly is
                traced once however many groups there are.
                """
                kr = np.tile(np.arange(m), len(offsets))
                kc = (kr + np.repeat(offsets, m)) % m
                rows, cols = groups[kr], groups[kc]  # (nblk, g)
                # padded unknowns are decoupled, with identity rows
                pad = (kr == kc)[:, None, None] * np.eye(g) * (rows < 0)[:, :, None]
                zr = np.repeat(rows, g, axis=1)
                zc = np.tile(cols, (1, g))
                blocks = jax.vmap(coupling)(
                    jnp.asarray(zr.reshape(-1)),
                    jnp.asarray(zc.reshape(-1)),
                    jnp.asarray(pad.reshape(-1)),
                )
                blocks = blocks.reshape(len(offsets), m, g, g, b0, b0)
                return blocks.transpose(0, 1, 2, 4, 3, 5).reshape(
                    len(offsets), m, g * b0, g * b0
                )

            D = group_blocks([0])[0]

            # pin the fluid density and energy of each species at one point, removing
            # the null space of the ungauged operator; the pins are undone in the
            # Schur step
            pins = np.array([s * nb * nt + i * nt for s in range(ns) for i in pins])
            tau = jnp.max(jnp.abs(D[0, pins]), axis=-1)
            D = D.at[0, pins, pins].add(tau)
            N = m * g * b0

            if self.dense:
                r, c = _ruiz_scale(D[0])
                lu = jax.scipy.linalg.lu_factor(r[:, None] * D[0] * c[None, :])
                self.factors = (lu, r, c)
            else:
                self.factors = block_tridiag_periodic_factor(
                    D, group_blocks([-1])[0], group_blocks([1])[0]
                )

        # low rank border: sources/constraints, pins and the surface exchange term
        Bm = B.as_matrix().T.reshape(-1, *self.shape)  # (nb, ns, nx, na, nt, nz)
        Cm = C.as_matrix().reshape(-1, *self.shape)
        Bf = jax.vmap(self.restrict)(Bm.reshape(Bm.shape[0], -1))
        Cf = jnp.einsum("sixa,bsxatz->bsitz", V, Cm)
        pin_vec = jnp.zeros((len(pins), N)).at[jnp.arange(len(pins)), pins].set(1.0)
        Bx = [jax.vmap(self._to_solver)(Bf), -tau[:, None] * pin_vec]
        Cx = [jax.vmap(self._to_solver)(Cf), pin_vec]
        Dx = [jnp.zeros(self.nborder), -jnp.ones(len(pins))]
        if A._C._exchange is not None:
            # The exchange term maps the surface average of the fluid amplitudes through
            # a (ns nb, ns nb) block G0 to the same amplitudes at every point, so it is
            # G0 (1 <.>), of rank nb ns.
            def exchange(e):
                c = jnp.broadcast_to(e.reshape(ns, nb, 1, 1), (ns, nb, nt, nz))
                return self.restrict(A._C._surface_exchange(self.prolong(c)))

            G0 = jax.vmap(exchange)(jnp.eye(nb * ns))[..., 0, 0]
            U = jnp.broadcast_to(
                G0.reshape(nb * ns, ns, nb, 1, 1), (nb * ns, ns, nb, nt, nz)
            )
            Vt = jnp.einsum(
                "ij,tz->ijtz", jnp.eye(nb * ns), A._C._surface_weights
            ).reshape(nb * ns, ns, nb, nt, nz)
            Bx.append(jax.vmap(self._to_solver)(U))
            Cx.append(jax.vmap(self._to_solver)(Vt))
            Dx.append(-jnp.ones(nb * ns))
        elif A._C._exchange_factors is not None:
            # With rotation the exchange term is U <W .>, with isotropic functions U
            # and functionals W that vary on the surface, of rank 4 ns.
            U, W = A._C._exchange_factors
            T0, Ti0 = A._C.CF.Txi[:, 0], A._C.CF.Txi_inv[0]
            Uf = jnp.einsum("sixa,a,ksxtz->ksitz", Psi, T0, U)
            Wf = jnp.einsum("sixa,a,ksxtz,tz->ksitz", V, Ti0, W, A._C._surface_weights)
            Bx.append(jax.vmap(self._to_solver)(Uf))
            Cx.append(jax.vmap(self._to_solver)(Wf))
            Dx.append(-jnp.ones(U.shape[0]))
        self.Bx, self.Cx = jnp.concatenate(Bx), jnp.concatenate(Cx)
        self.Z = jax.vmap(self._solve_sparse)(self.Bx)
        S = jnp.diag(jnp.concatenate(Dx)) - self.Cx @ self.Z.T
        self.S_lu = jax.scipy.linalg.lu_factor(S)

    def prolong(self, c):
        """Fluid amplitudes (ns, nb, nt, nz) to a distribution function."""
        return jnp.einsum("sixa,sitz->sxatz", self.V, c).reshape(-1)

    def restrict(self, f):
        """Distribution function to fluid moments (ns, nb, nt, nz)."""
        return jnp.einsum("sixa,sxatz->sitz", self.Psi, f.reshape(self.shape))

    def _to_solver(self, c):
        """Fluid amplitudes (ns, nb, nt, nz) to solver order (group, plane, s, i, t)."""
        if self.theta is not None:
            # ordered by poloidal point, then species and shape
            return jnp.moveaxis(c[..., 0], -1, 0).reshape(-1)
        groups = np.array(self.groups)
        u = jnp.moveaxis(c, -1, 0)[np.maximum(groups, 0)]  # (m, g, ns, nb, nt)
        u = jnp.where(jnp.asarray(groups >= 0)[..., None, None, None], u, 0.0)
        return u.reshape(-1)

    def _from_solver(self, u):
        """Inverse of _to_solver, dropping padding."""
        ns, _, _, nt, _ = self.shape
        if self.theta is not None:
            c = u.reshape(nt, ns, self.V.shape[1])
            return jnp.moveaxis(c, 0, -1)[..., None]
        z = np.array(self.groups).reshape(-1)
        c = u.reshape(-1, ns, self.V.shape[1], nt)[np.flatnonzero(z >= 0)]
        c = c[np.argsort(z[z >= 0])]
        return jnp.moveaxis(c, 0, -1)

    def _solve_sparse(self, v):
        if self.theta is not None:
            r, c, chain_factors, Y, Vb, St_lu, P0 = self.factors
            K, nt = self.theta[0], self.shape[3]
            nch = Y.shape[0]
            bw = P0.shape[1] // 2
            cols = (np.arange(nt)[:, None] + np.arange(-bw, bw + 1)[None, :]) % nt

            def direct(v):
                v = r.reshape(-1) * v
                y = _block_inverse_solve(chain_factors, v[:nch].reshape(K, -1))
                y = y.reshape(-1)
                xt = jax.scipy.linalg.lu_solve(St_lu, v[nch:] - Vb @ y)
                return c.reshape(-1) * jnp.concatenate([y - Y @ xt, xt])

            def matvec(x):
                return jnp.einsum("toij,toj->ti", P0, x.reshape(nt, -1)[cols]).reshape(
                    -1
                )

            # There is no pivoting between the blocks, which costs accuracy when the
            # leading blocks are poorly conditioned: a step of iterative refinement
            # with the matrix itself recovers it.
            x = direct(v)
            return x + direct(v - matvec(x))
        if self.dense:
            lu, r, c = self.factors
            return c * jax.scipy.linalg.lu_solve(lu, r * v)
        m = len(self.groups)
        return block_tridiag_periodic_solve(self.factors, v.reshape(m, -1)).reshape(-1)

    def solve(self, c, h):
        """Solve the bordered fluid system for rhs (c, h)."""
        u0 = self._solve_sparse(self._to_solver(c))
        rhs = jnp.zeros(self.Bx.shape[0]).at[: self.nborder].set(h)
        z = jax.scipy.linalg.lu_solve(self.S_lu, rhs - self.Cx @ u0)
        u = u0 - self.Z.T @ z
        return self._from_solver(u), z[: self.nborder]


class FluidOperator(lx.AbstractLinearOperator):
    """Galerkin fluid space approximation to the inverse of the bordered DKE.

    Applies ``F = P W K^-1 R``. ``P`` maps fluid density, energy and parallel momentum
    perturbations at every point of the flux surface (and the sources) to distribution
    functions, ``R`` takes the corresponding conservation moments, ``K = R A P``, and
    ``W`` scales the fluid amplitudes and sources of each species by its weight. A
    preconditioner ``M`` for ``A`` is corrected on the fluid space by composing
    ``F + M (I - A F)``.

    Parameters
    ----------
    A : BorderedOperator
        Bordered DKE operator, with an ungauged DKE.
    species, speedgrid, pitchgrid, field
        Discretization of ``A``.
    weights : array-like, optional
        Weight of the fluid correction for each species, between 0 (no correction)
        and 1. Defaults to weights from each species' collisionality.
    background : list of LocalMaxwellian, optional
        Background species, used for the default weights.
    coulomb_log : float, optional
        Coulomb logarithm, used for the default weights.
    basis : tuple of array-like, optional
        Shapes and moments, both ``(ns, nb, nx, na)``, spanning the space of the
        correction in place of the fluid space, with moment i of shape j equal to
        delta_ij.
    pins : tuple of int, optional
        Indices of two shapes of ``basis`` that together hold the density and the
        energy of a species.
    """

    fluid: _FluidSolver
    weights: jax.Array
    structure: jax.ShapeDtypeStruct = eqx.field(static=True)

    def __init__(
        self,
        A,
        species,
        speedgrid,
        pitchgrid,
        field,
        weights=None,
        background=(),
        coulomb_log=None,
        mesh=None,
        basis=None,
        pins=(0, 1),
        theta_blocks=False,
    ):
        if weights is None:
            weights = jax.lax.stop_gradient(
                fluid_weights(species, field, background, coulomb_log)
            )
        self.weights = jnp.asarray(weights)
        assert self.weights.shape == (len(species),)
        self.structure = A.in_structure()
        # The ungauged DKE is singular on the fluid density and energy of each species,
        # and the sources and constraints of the bordered system are what make it
        # invertible, so the fluid projection includes them. This makes F the exact
        # Galerkin inverse of the operator the Krylov solver sees.
        self.fluid = _FluidSolver(
            A.A,
            A.B,
            A.C,
            species,
            speedgrid,
            pitchgrid,
            field,
            mesh=mesh,
            basis=basis,
            pins=pins,
            theta_blocks=theta_blocks,
        )

    def mv(self, vector):
        """Matrix vector product."""
        fluid = self.fluid
        f, h = vector
        # each species has its fluid amplitudes at every point and 2 sources
        wc = self.weights[:, None, None, None]
        wh = jnp.repeat(self.weights, fluid.nborder // self.weights.size)
        c, h = fluid.solve(fluid.restrict(f), h)
        return (fluid.prolong(wc * c), wh * h)

    def as_matrix(self):
        """Materialize the operator as a dense matrix."""
        return _bordered_as_matrix(self)

    def in_structure(self):
        """Pytree structure of expected input."""
        return self.structure

    def out_structure(self):
        """Pytree structure of expected output."""
        return self.structure

    def transpose(self):
        """Transpose of the operator."""
        return TransposedLinearOperator(self)


@lx.is_symmetric.register(FluidOperator)
@lx.is_diagonal.register(FluidOperator)
@lx.is_tridiagonal.register(FluidOperator)
@lx.is_positive_semidefinite.register(FluidOperator)
@lx.is_negative_semidefinite.register(FluidOperator)
def _(operator):
    return False
