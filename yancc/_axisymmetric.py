"""Preconditioner for the DKE in axisymmetric fields."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np

from ._fluid import FluidOperator, _stencil_halfwidth
from ._linalg import (
    BorderedOperator,
    TransposedLinearOperator,
    _bordered_as_matrix,
    block_tridiag_factor,
    block_tridiag_solve,
)
from ._trajectories import DKE


def _moment_basis(A: DKE, moments: int):
    """Legendre modes in pitch at each speed, and the projection onto them.

    Returns shapes and moments, both (ns, nx*moments, nx, na), in the format of the
    fluid basis: shape ``x*moments + l`` is the Legendre mode l at speed node x.
    """
    ns, nx = len(A.species), A.speedgrid.nx
    na = A.pitchgrid.nalpha
    Txi = A._C.CF.Txi[:, :moments]
    Txi_inv = A._C.CF.Txi_inv[:moments]
    eye = jnp.eye(nx)
    V = jnp.einsum("yx,al->ylxa", eye, Txi).reshape(nx * moments, nx, na)
    Psi = jnp.einsum("yx,la->ylxa", eye, Txi_inv).reshape(nx * moments, nx, na)
    shape = (ns, nx * moments, nx, na)
    return jnp.broadcast_to(V, shape), jnp.broadcast_to(Psi, shape)


def _pitch_groups(na, g):
    """Split the pitch nodes into consecutive groups of ``g`` nodes.

    Returns an (m, g) index array of nodes, -1 marking padding. Nodes more than ``g``
    apart are uncoupled, so only neighbouring groups couple.
    """
    m = -(-na // g)
    groups = -np.ones(m * g, dtype=int)
    groups[:na] = np.arange(na)
    return groups.reshape(m, g)


class _PitchThetaSolver(eqx.Module):
    """Solver for the DKE on the (pitch, theta) plane of each species and speed.

    The plane problem keeps the advection in theta and pitch, pitch angle scattering
    and the diagonal of the terms that couple speeds and species. It is block
    tridiagonal over groups of pitch nodes, with dense blocks in theta.
    """

    factors: tuple
    groups: tuple = eqx.field(static=True)
    shape: tuple = eqx.field(static=True)
    inverses: bool = eqx.field(static=True)

    def __init__(self, A: DKE, inverses: bool = False):
        self.inverses = inverses
        ns, nx = len(A.species), A.speedgrid.nx
        na, nt, nz = A.pitchgrid.nalpha, A.field.ntheta, A.field.nzeta
        assert nz == 1
        self.shape = (ns, nx, na, nt, nz)
        w = A.operator_weights
        groups = _pitch_groups(na, _stencil_halfwidth(A))
        self.groups = tuple(map(tuple, groups.tolist()))
        m, g = groups.shape
        valid = jnp.asarray(groups >= 0)
        idx = np.maximum(groups, 0)
        eye_t, eye_g = jnp.eye(nt), jnp.eye(g)

        # theta advection, upwinded by the sign of the wind, and the diagonal of the
        # speed advection, energy scattering and field particle terms: (ns, nx, na,
        # nt, nt)
        wt = A._opt._w[..., 0]
        stencil = jnp.where(wt[..., None] > 0, A._opt._bd, A._opt._fd)
        shift = (
            w[0] * A._opx.diagonal()
            + w[5] * A._C.CE.diagonal()
            + w[6] * A._C.CF.diagonal()
            + w[7]
        ).reshape(ns, nx, na, nt)
        T = w[2] * wt[..., None] * stencil + shift[..., None] * eye_t
        # pitch advection and pitch angle scattering: (ns, nx, nt, na, na)
        P = w[1] * A._opa.block_diagonal("dense", None, "sxtza") + w[
            4
        ] * A._C.CL.block_diagonal("dense", None, "sxtza")
        P = P.reshape(ns, nx, nt, na, na)

        def coupling(T, P, offset):
            """(m, g nt, g nt) blocks coupling group k + offset into group k."""
            rows, cols = idx, np.roll(idx, -offset, axis=0)
            both = valid[:, :, None] & jnp.roll(valid, -offset, axis=0)[:, None, :]
            blk = jnp.einsum(
                "tkij,tu->kitju", P[:, rows[:, :, None], cols[:, None, :]], eye_t
            )
            blk = jnp.where(both[:, :, None, :, None], blk, 0.0)
            if offset == 0:
                # padded unknowns are decoupled, with identity rows
                Tk = jnp.where(valid[:, :, None, None], T[idx], eye_t)
                blk = blk + jnp.einsum("kitu,ij->kitju", Tk, eye_g)
            return blk.reshape(m, g * nt, g * nt)

        def factor(T, P):
            return block_tridiag_factor(
                coupling(T, P, 0), coupling(T, P, -1), coupling(T, P, 1)
            )

        def side(P, offset):
            """(m, nt, g, g) coupling of group k + offset into group k.

            The blocks off the diagonal are diagonal in theta: only the pitch
            operators couple neighbouring groups.
            """
            rows, cols = idx, np.roll(idx, -offset, axis=0)
            both = valid[:, :, None] & jnp.roll(valid, -offset, axis=0)[:, None, :]
            blk = P[:, rows[:, :, None], cols[:, None, :]]  # (nt, m, g, g)
            blk = jnp.where(both[None], blk, 0.0).transpose(1, 0, 2, 3)
            edge = 0 if offset < 0 else m - 1
            return blk.at[edge].set(0.0)

        def factor_inverses(T, P):
            """Explicit inverses of the pivot blocks, for solves by products only."""
            b = g * nt
            D, Lp, Up = coupling(T, P, 0), side(P, -1), side(P, 1)
            # row equilibration, rows ordered (pitch node of the group, theta)
            big = jnp.maximum(
                jnp.max(jnp.abs(Lp), axis=-1), jnp.max(jnp.abs(Up), axis=-1)
            ).transpose(0, 2, 1)
            rowmax = jnp.maximum(jnp.max(jnp.abs(D), axis=-1), big.reshape(m, b))
            s = jnp.where(rowmax == 0, 1.0, 1.0 / rowmax)
            D = D * s[..., None]
            sp = s.reshape(m, g, nt).transpose(0, 2, 1)[..., None]
            Lp, Up = Lp * sp, Up * sp

            def eliminate(c_prev, xs):
                d, lp, up = xs
                lc = jnp.einsum("tij,jtn->itn", lp, c_prev.reshape(g, nt, b))
                inv = jnp.linalg.inv(d - lc.reshape(b, b))
                c = jnp.einsum("nju,uji->niu", inv.reshape(b, g, nt), up)
                c = c.reshape(b, b)
                return c, (inv, c)

            _, (inv, C) = jax.lax.scan(
                eliminate, jnp.zeros((b, b), D.dtype), (D, Lp, Up)
            )
            return inv, Lp, C, s

        self.factors = jax.vmap(factor_inverses if inverses else factor)(
            T.reshape(ns * nx, na, nt, nt), P.reshape(ns * nx, nt, na, na)
        )

    def _solve_inverses(self, factors, r):
        return _solve_inverses_impl(factors, r, len(self.groups[0]), self.shape[3])

    def solve(self, f):
        """Solve the plane problems for a right hand side of the size of f."""
        ns, nx, na, nt, _ = self.shape
        groups = np.array(self.groups)
        m, g = groups.shape
        r = f.reshape(ns * nx, na, nt)[:, np.maximum(groups, 0)]  # (ns nx, m, g, nt)
        r = jnp.where(jnp.asarray(groups >= 0)[:, :, None], r, 0.0)
        r = r.reshape(ns * nx, m, g * nt)
        if self.inverses:
            x = jax.vmap(self._solve_inverses)(self.factors, r)
        else:
            x = jax.vmap(block_tridiag_solve)(self.factors, r)
        x = x.reshape(ns * nx, m * g, nt)[:, np.flatnonzero(groups.reshape(-1) >= 0)]
        return x.reshape(f.shape)


def _solve_inverses_impl(factors, r, g, nt):
    """Forward and backward sweeps of one plane with the inverses of its pivots."""
    inv, Lp, C, s = factors
    m = r.shape[0]
    r = s * r

    def lower(i, y):
        return jnp.einsum("tij,jt->it", Lp[i], y.reshape(g, nt)).reshape(-1)

    ys = [inv[0] @ r[0]]
    for i in range(1, m):
        ys.append(inv[i] @ (r[i] - lower(i, ys[-1])))
    xs = [ys[-1]]
    for i in range(m - 2, -1, -1):
        xs.append(ys[i] - C[i] @ xs[-1])
    return jnp.stack(xs[::-1])


class AxisymmetricPreconditioner(lx.AbstractLinearOperator):
    """Two level preconditioner for the bordered DKE in an axisymmetric field.

    The coarse level is the Galerkin projection of the bordered operator on the first
    Legendre modes in pitch at every poloidal point, speed and species, together with
    the sources. These hold the null space of the collision operator, which the
    constraints remove, and the coupling between speeds and species that dominates at
    high collisionality. The residual of the coarse solution is then corrected by a
    direct solve on the (pitch, theta) plane of each species and speed, with advection
    in theta and pitch, pitch angle scattering and the diagonal of the other terms.

    Parameters
    ----------
    operator : BorderedOperator
        Bordered DKE operator, with an ungauged DKE on a field with ``nzeta=1``.
    moments : int
        Number of Legendre modes in the coarse level. At least 3 are needed: streaming
        and the mirror force leave a parallel flow undetermined until the l=2 mode,
        which carries the viscosity, is kept.
    blocks : bool
        Direct solves made of products of dense blocks only, for GPUs: the coarse
        level is factored as a chain of blocks of poloidal points, with a step of
        iterative refinement, instead of as one dense matrix, and the plane solves
        use explicit inverses of their pivot blocks. Same preconditioner up to
        rounding.
    """

    operator: BorderedOperator
    coarse: FluidOperator
    planes: _PitchThetaSolver
    moments: int = eqx.field(static=True)

    def __init__(
        self, operator: BorderedOperator, moments: int = 4, blocks: bool = False
    ):
        A = operator.A
        assert isinstance(A, DKE)
        if A.field.nzeta != 1:
            raise ValueError(
                "AxisymmetricPreconditioner requires a field with nzeta=1."
            )
        nL = A._C.CF.Txi.shape[1]
        if not 3 <= moments <= nL:
            raise ValueError(f"moments must be between 3 and nL={nL}, got {moments}.")
        self.operator = operator
        self.moments = moments
        self.coarse = FluidOperator(
            operator,
            A.species,
            A.speedgrid,
            A.pitchgrid,
            A.field,
            weights=jnp.ones(len(A.species)),
            basis=_moment_basis(A, moments),
            pins=(0, moments),
            theta_blocks=blocks,
        )
        self.planes = _PitchThetaSolver(A, inverses=blocks)

    def mv(self, vector):
        """Matrix vector product."""
        f, h = self.coarse.mv(vector)
        Af, _ = self.operator.mv((f, h))
        return (f + self.planes.solve(vector[0] - Af), h)

    def print_resolution_summary(self) -> None:
        """Print the sizes of the two levels."""
        A = self.operator.A
        assert isinstance(A, DKE)
        ns, nx = len(A.species), A.speedgrid.nx
        na, nt = A.pitchgrid.nalpha, A.field.ntheta
        jax.debug.print(
            f"Moments: ns={ns:4d}, nx={nx:4d}, nl={self.moments:4d}, nθ={nt:4d}, "
            f"N={ns * nx * self.moments * nt:,d}",
            ordered=True,
        )
        jax.debug.print(
            f"Planes:  ns={ns:4d}, nx={nx:4d}, nα={na:4d}, nθ={nt:4d}, N={na * nt:,d}",
            ordered=True,
        )

    def as_matrix(self):
        """Materialize the operator as a dense matrix."""
        return _bordered_as_matrix(self)

    def in_structure(self):
        """Pytree structure of expected input."""
        return self.operator.in_structure()

    def out_structure(self):
        """Pytree structure of expected output."""
        return self.operator.in_structure()

    def transpose(self):
        """Transpose of the operator."""
        return TransposedLinearOperator(self)


@lx.is_symmetric.register(AxisymmetricPreconditioner)
@lx.is_diagonal.register(AxisymmetricPreconditioner)
@lx.is_tridiagonal.register(AxisymmetricPreconditioner)
@lx.is_positive_semidefinite.register(AxisymmetricPreconditioner)
@lx.is_negative_semidefinite.register(AxisymmetricPreconditioner)
def _(operator):
    return False
