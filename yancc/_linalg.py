"""Linear algebra helpers."""

import abc
import functools
from typing import cast

import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float

from ._sharding import _replicate
from .field import Field
from .velocity_grids import UniformPitchAngleGrid


def _where(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
    # need this bc type checkers are stuuuuuupid
    return jnp.where(a, b, c)


def dense_from_mv(mv, n, chunk=None):
    """Materialize a linear operator by applying it to the columns of the identity.

    Parameters
    ----------
    mv : callable
        Matrix vector product of the operator.
    n : int
        Size of the operator.
    chunk : int, optional
        Number of columns to map over at a time. Default maps over all columns at
        once.
    """
    # Mapping over all n columns at once makes every intermediate array inside the
    # matvec n times larger, so peak memory is set by the working set of the matvec
    # rather than by the n x n result, which for operators with many intermediates
    # is an order of magnitude more. Mapping over chunks of columns bounds the
    # intermediates at chunk x n and gives the same matrix.
    x = jnp.eye(n)
    if chunk is None or chunk >= n:
        return jax.vmap(mv)(x).T
    return jax.lax.map(mv, x, batch_size=chunk).T


def _ruiz_scale(A, iters=5):
    """Row and column equilibration factors for a dense matrix.

    Returns ``(r, c)`` such that ``r[:, None] * A * c[None, :]`` has all row and
    column maxima close to 1.
    """
    # Ruiz iteration: repeatedly divide each row and column by the square root of
    # its largest magnitude entry. Unlike a single row scaling this also balances
    # columns, which matters for multi-species operators where rows and columns of
    # light species are orders of magnitude larger than those of heavy species.
    # Partial pivoting LU has backward error ~eps*max|A|, so without balancing the
    # large entries set an error floor that swamps the directions where the heavy
    # species are nearly singular.
    # The scaled magnitudes are recomputed from A inside each reduction rather than
    # stored, so the elementwise work fuses into the reductions and no n x n
    # temporary exists alongside A. The loop is unrolled because A is used again
    # after scaling: passing it into a while loop makes XLA give the loop its own
    # n x n copy of A.
    r = c = jnp.ones(A.shape[0], dtype=A.dtype)
    for _ in range(iters):
        rmax = jnp.abs(r[:, None] * A * c[None, :]).max(axis=1)
        cmax = jnp.abs(r[:, None] * A * c[None, :]).max(axis=0)
        r = r * _where(rmax > 0, 1 / jnp.sqrt(rmax), jnp.ones_like(rmax))
        c = c * _where(cmax > 0, 1 / jnp.sqrt(cmax), jnp.ones_like(cmax))
    return r, c


def _banded_row_scale(p, q, A, periodic):
    """Row-equilibration factors for a matrix in banded storage.

    Returns ``s`` of shape ``(n,)`` with ``s[i] = 1 / max_j |A[i, j]|`` (and
    ``s[i] = 1`` for an all-zero row). Scaling each dense row ``i`` by ``s[i]``
    pushes the matrix toward unit-magnitude rows, which improves the
    conditioning of the (non-pivoted) elimination without changing the
    solution. For ``periodic=True`` the wrap-around entries are folded into the
    row maxima via the cyclic row index.
    """
    H, n = A.shape
    r_idx = jnp.arange(H)[:, None]
    j_idx = jnp.arange(n)[None, :]
    # Dense row index of each banded entry; entries off the matrix are padding.
    i_linear = j_idx + r_idx - q
    in_band = (i_linear >= 0) & (i_linear < n)
    i_dense = i_linear % n if periodic else jnp.clip(i_linear, 0, n - 1)
    valid = in_band | periodic
    contrib = _where(valid, jnp.abs(A), jnp.zeros_like(A))
    row_max = jnp.zeros(n, dtype=A.dtype).at[i_dense.flatten()].max(contrib.flatten())
    return _where(row_max > 0, 1.0 / row_max, jnp.ones_like(row_max))


def _scale_banded_rows(p, q, A, s, periodic):
    """Scale dense row ``i`` of a banded matrix by ``s[i]`` in banded storage."""
    H, n = A.shape
    r_idx = jnp.arange(H)[:, None]
    j_idx = jnp.arange(n)[None, :]
    i_linear = j_idx + r_idx - q
    i_dense = i_linear % n if periodic else jnp.clip(i_linear, 0, n - 1)
    return A * s[i_dense]


class AbstractYanccOperator(lx.AbstractLinearOperator):
    """Base class for yancc linear operators.

    Subclasses must implement ``mv`` and ``in_structure``. By default the operator
    is square, is materialized by applying it to the columns of the identity, and
    is transposed with ``jax.linear_transpose``.
    """

    def as_matrix(self):
        """Materialize the operator as a dense matrix."""
        return dense_from_mv(self.mv, self.in_size())

    def out_structure(self):
        """Pytree structure of expected output."""
        return self.in_structure()

    def transpose(self) -> lx.AbstractLinearOperator:
        """Transpose of the operator."""
        return TransposedLinearOperator(self)


@lx.is_symmetric.register(AbstractYanccOperator)
@lx.is_diagonal.register(AbstractYanccOperator)
@lx.is_tridiagonal.register(AbstractYanccOperator)
@lx.is_positive_semidefinite.register(AbstractYanccOperator)
@lx.is_negative_semidefinite.register(AbstractYanccOperator)
def _(operator):
    return False


class AbstractDKEOperator(AbstractYanccOperator):
    """Base class for operators acting on a discretized distribution function.

    Operators with ``speedgrid`` and ``species`` act on the full distribution
    function of shape ``(ns, nx, na, nt, nz)``, others act on a single
    ``(species, speed)`` slice of shape ``(na, nt, nz)``, flattened in both cases.
    """

    field: eqx.AbstractVar[Field]
    pitchgrid: eqx.AbstractVar[UniformPitchAngleGrid]

    def in_structure(self):
        """Pytree structure of expected input."""
        n = self.field.ntheta * self.field.nzeta * self.pitchgrid.nalpha
        # MDKE operators may carry a speedgrid for a single speed but never species,
        # so the species determine whether the speed and species axes are present.
        species = getattr(self, "species", None)
        if species is not None:
            n *= getattr(self, "speedgrid").nx * len(species)
        return jax.ShapeDtypeStruct((n,), dtype=self.field.Bmag.dtype)

    @abc.abstractmethod
    def diagonal(self) -> Float[Array, " nf"]:
        """Diagonal of the operator as a 1d array."""

    @abc.abstractmethod
    def abs_row_sum(self) -> Float[Array, " nf"]:
        """L1 norm of each row, sum_j |A_ij|, as a 1d array."""

    @abc.abstractmethod
    def block_diagonal(
        self, fmt="dense", bw=None, axorder: str = "sxatz"
    ) -> Float[Array, "n1 n2 n2"]:
        """Block diagonal of the operator.

        Parameters
        ----------
        fmt : {"dense", "banded"}
            Return the blocks as dense ``(N, M, M)`` matrices, or in banded storage
            as ``(N, 2*bw+1, M)``.
        bw : int, optional
            Lower and upper bandwidth of the banded storage. Defaults to a
            bandwidth that holds all nonzero entries of the blocks.
        axorder : str, optional
            Ordering of the axes, a permutation of "sxatz" (or "atz" for operators
            without species and speed). Blocks are along the last axis, and ordered
            by the remaining axes in the given order. Defaults to "sxatz" (or "atz"),
            giving blocks along zeta.
        """


def _bordered_structure(n1, n2):
    """Structure of a bordered vector, a tuple of parts of size n1 and n2."""
    dtype = jnp.array(1.0).dtype
    return (jax.ShapeDtypeStruct((n1,), dtype), jax.ShapeDtypeStruct((n2,), dtype))


def _bordered_as_matrix(operator):
    """Dense matrix of an operator on bordered vectors, parts concatenated in order."""
    x = jax.tree.map(jnp.zeros_like, operator.in_structure())
    unravel = jax.flatten_util.ravel_pytree(x)[1]

    def mv(v):
        return jax.flatten_util.ravel_pytree(operator.mv(unravel(v)))[0]

    return jax.vmap(mv, out_axes=-1)(jnp.eye(operator.in_size()))


class BorderedOperator(lx.AbstractLinearOperator):
    """Operator for a bordered matrix.

    [A B]
    [C 0]

    Vectors are tuples ``(x1, x2)`` with ``x1`` in the space of ``A`` and ``x2`` of
    size ``B.in_size()`` (input) or ``C.out_size()`` (output).
    """

    A: lx.AbstractLinearOperator
    B: lx.AbstractLinearOperator
    C: lx.AbstractLinearOperator

    def __init__(self, A, B, C):
        assert A.out_size() == B.out_size()
        assert A.in_size() == C.in_size()
        self.A = A
        self.B = B
        self.C = C

    def mv(self, vector):
        """Matrix vector product."""
        # [A B] [X1] = [AX1 + BX2]
        # [C 0] [X2] = [CX1      ]
        # The two parts are kept as separate arrays rather than one concatenated
        # vector, so that when X1 is split across devices its shards stay aligned
        # with those of the operators acting on it.
        X1, X2 = vector
        Y1 = self.A.mv(X1) + self.B.mv(X2)
        Y2 = self.C.mv(X1)
        return (Y1, Y2)

    def as_matrix(self):
        """Materialize the operator as a dense matrix."""
        return _bordered_as_matrix(self)

    def in_structure(self):
        """Pytree structure of expected input."""
        return _bordered_structure(self.A.in_size(), self.B.in_size())

    def out_structure(self):
        """Pytree structure of expected output."""
        return _bordered_structure(self.A.out_size(), self.C.out_size())

    def transpose(self):
        """Transpose of the operator."""
        return BorderedOperator(self.A.T, self.C.T, self.B.T)


class InverseBorderedOperator(lx.AbstractLinearOperator):
    """(Pseudo) Inverse of a bordered matrix, using already inverted A.

    Assumes CA = AB = 0
    """

    Ai: lx.AbstractLinearOperator
    B: lx.AbstractLinearOperator
    C: lx.AbstractLinearOperator
    CBi: lx.AbstractLinearOperator

    def __init__(self, Ai, B, C):
        assert Ai.in_size() == B.out_size()
        assert Ai.out_size() == C.in_size()

        self.CBi = lx.MatrixLinearOperator(
            jnp.linalg.pinv(C.as_matrix() @ B.as_matrix())
        )
        self.Ai = Ai
        self.B = B
        self.C = C

    def mv(self, vector):
        """Matrix vector product."""
        X1, X2 = vector
        cbic_x1 = self.CBi.mv(self.C.mv(X1))
        z11 = X1 - self.B.mv(cbic_x1)
        Az11 = self.Ai.mv(z11)
        z11 = Az11 - self.B.mv(self.CBi.mv(self.C.mv(Az11)))
        z12 = self.B.mv(self.CBi.mv(X2))
        Y1 = z11 + z12
        Y2 = cbic_x1
        return (Y1, Y2)

    def as_matrix(self):
        """Materialize the operator as a dense matrix."""
        return _bordered_as_matrix(self)

    def in_structure(self):
        """Pytree structure of expected input."""
        return _bordered_structure(self.Ai.in_size(), self.B.in_size())

    def out_structure(self):
        """Pytree structure of expected output."""
        return _bordered_structure(self.Ai.out_size(), self.C.out_size())

    def transpose(self):
        """Transpose of the operator."""
        return InverseBorderedOperator(
            self.Ai.T,
            self.C.T,
            self.B.T,
        )


class TransposedLinearOperator(lx.AbstractLinearOperator):
    """Transpose of another linear operator using jax.transpose"""

    operator: lx.AbstractLinearOperator

    def __init__(self, operator):
        self.operator = operator

    def mv(self, vector):
        """Matrix vector product with transposed operator."""
        x = jax.tree.map(jnp.ones_like, self.operator.in_structure())
        return jax.linear_transpose(self.operator.mv, x)(vector)[0]

    def as_matrix(self):
        """Materialize the operator as a dense matrix."""
        return self.operator.as_matrix().T

    def in_structure(self):
        """Pytree structure of expected input."""
        return self.operator.out_structure()

    def out_structure(self):
        """Pytree structure of expected output."""
        return self.operator.in_structure()

    def transpose(self):
        """Transpose of the operator."""
        return self.operator

    def __getattr__(self, attr):
        return getattr(self.operator, attr)


@lx.is_symmetric.register(InverseBorderedOperator)
@lx.is_diagonal.register(InverseBorderedOperator)
@lx.is_tridiagonal.register(InverseBorderedOperator)
@lx.is_positive_semidefinite.register(InverseBorderedOperator)
@lx.is_negative_semidefinite.register(InverseBorderedOperator)
@lx.is_symmetric.register(BorderedOperator)
@lx.is_diagonal.register(BorderedOperator)
@lx.is_tridiagonal.register(BorderedOperator)
@lx.is_positive_semidefinite.register(BorderedOperator)
@lx.is_negative_semidefinite.register(BorderedOperator)
@lx.is_symmetric.register(TransposedLinearOperator)
@lx.is_diagonal.register(TransposedLinearOperator)
@lx.is_tridiagonal.register(TransposedLinearOperator)
@lx.is_positive_semidefinite.register(TransposedLinearOperator)
@lx.is_negative_semidefinite.register(TransposedLinearOperator)
def _(operator):
    return False


def make_dense_tridiag(l, d, u, l0=jnp.array(0.0), un=jnp.array(0.0)):
    """Make a dense matrix from tridiagonals.

    Parameters
    ----------
    l, d, u : jax.Array, shape[N-1], shape[N], shape[N-1]
        lower, main, upper diagonals
    l0, un : float
        cyclic edge values
    """
    out = jnp.diag(d) + jnp.diag(l, k=-1) + jnp.diag(u, k=1)
    out = out.at[0, -1].set(l0).at[-1, 0].set(un)
    return out


@jax.jit
@functools.partial(jnp.vectorize, signature="(m,m),(m)->(m)")
def tridiag_solve_dense(A, b):
    """Solve a (possibly cyclical) tridiagonal system in dense form."""
    d = jnp.diag(A, k=0)
    l = jnp.diag(A, k=-1)
    u = jnp.diag(A, k=1)
    l0 = A[0, -1]
    un = A[-1, 0]
    return tridiag_solve(l, d, u, b, l0, un)


@jax.jit
def tridiag_solve(l, d, u, b, l0=jnp.array(0.0), un=jnp.array(0.0)):
    """Solve a (possibly cyclical) tridiagonal system in banded form.

    Parameters
    ----------
    l, d, u : jax.Array, shape[N-1], shape[N], shape[N-1]
        lower, main, upper diagonals.
    b : jax.Array, shape[N]
        rhs vector.
    l0, un : float
        cyclic edge values.
    """
    return _tridiag_solve_cyclic(l, d, u, b, l0, un)


@functools.partial(jnp.vectorize, signature="(m),(n),(m),(n),(),()->(n)")
def _tridiag_solve_cyclic(l, d, u, b, l0, un):
    gamma = -d[0]
    t = jnp.zeros_like(d).at[0].set(gamma).at[-1].set(un)
    v = jnp.zeros_like(d).at[0].set(1.0).at[-1].set(l0 / gamma)
    d = d.at[0].add(-gamma).at[-1].add(-un * l0 / gamma)
    y = _tridiag_solve(l, d, u, b)
    q = _tridiag_solve(l, d, u, t)
    out = y - q * jnp.dot(v, y) / (1 + jnp.dot(v, q))
    return out


def _tridiag_solve(l, d, u, b, *args):
    l = jnp.pad(l, (1, 0))
    u = jnp.pad(u, (0, 1))
    return jax.lax.linalg.tridiagonal_solve(l, d, u, b[:, None])[:, 0]


# Estimated 1-norm condition number of the factored matrix above which its solve is
# refined. An LU solve is backward stable, but its rounding error is new for every
# right hand side. Along nearly singular directions it is amplified twice, once
# through the size of the solution there and once more through the inverse, so the
# solve is linear only to within that noise. A Krylov method that treats the solve
# as a fixed linear preconditioner, and rebuilds its update with one more
# application instead of storing the preconditioned basis, then has a floor on its
# true residual that its own estimate does not see, and restarts or stalls once that
# floor approaches the tolerance. The size of the noise also depends on how the
# right hand sides project onto the nearly singular directions, so the condition
# number bounds it only loosely: well below this threshold refinement does not
# change convergence, while above it some problems need it and others don't. The
# threshold is set low enough that problems below it don't need refinement, and
# above it refinement is always applied.
_REFINE_COND = 5e12


class DenseLUInverseOperator(lx.AbstractLinearOperator):
    """Inverse of a linear operator, via the LU factorization of its dense matrix.

    Parameters
    ----------
    operator : lx.AbstractLinearOperator
        Operator to invert. Materialized into a dense matrix and factored.
    equilibrate : bool
        Whether to balance the rows and columns of the matrix before factoring it.
        This does not change the inverse, but improves the factorization's accuracy
        for badly scaled matrices.
    refine : int
        Maximum number of steps of iterative refinement against ``operator`` to apply
        after each triangular solve, which improves the accuracy for ill-conditioned
        matrices. Steps only run when the estimated condition number of the matrix
        is large enough for the rounding error of the solve to matter, so a
        well-conditioned matrix pays only for the estimate at construction.
    batch_size : int, optional
        Number of columns of the identity to map ``operator`` over at a time when
        materializing it. Default maps over all columns at once; a smaller batch
        bounds the peak memory of materialization at the cost of a little speed.
    """

    _lu: jax.Array
    _perm: jax.Array
    _r: jax.Array
    _c: jax.Array
    _operator: lx.AbstractLinearOperator
    _needs_refine: jax.Array
    _refine: int = eqx.field(static=True)

    def __init__(
        self,
        operator: lx.AbstractLinearOperator,
        equilibrate: bool = True,
        refine: int = 1,
        batch_size: int | None = None,
    ):
        matrix = dense_from_mv(operator.mv, operator.in_size(), batch_size)
        norm1 = matrix_1norm(matrix)
        if equilibrate:
            r, c = _ruiz_scale(matrix)
            matrix = r[:, None] * matrix * c[None, :]
        else:
            r = c = jnp.ones(matrix.shape[0], dtype=matrix.dtype)
        # Only the factors are kept, not the matrix itself, so the operator holds a
        # single n x n array.
        lu, _, perm = jax.lax.linalg.lu(matrix)
        # The factor is stored exactly as the LU returns it, and every solve reads it
        # directly. When the operator is built and used in the same jitted function
        # XLA keeps it in the column-major layout triangular_solve needs, so it is a
        # single n x n buffer. Any transpose or other reformulation of it gives XLA a
        # separate value to materialize, and the construction-time solves below then
        # hold a second n x n copy alongside the stored one.
        self._lu = jax.lax.stop_gradient(lu)
        self._perm = perm
        self._r = jax.lax.stop_gradient(r)
        self._c = jax.lax.stop_gradient(c)
        self._operator = operator
        self._refine = refine
        if refine:
            # Whether this factorization needs refining depends only on how badly
            # conditioned the matrix is, not on any particular right hand side, so it
            # is decided once here rather than on every matrix-vector product.
            # Deciding it per-``mv`` call from the actual ``vector`` would make ``mv``
            # a nonlinear function of its input (the branch taken would depend on
            # ``vector``), which breaks the operator's transpose.
            inv_norm = _hager_1norm_est(
                self._solve, self._solve_transpose, matrix.shape[0], (), matrix.dtype, 5
            )
            # Negated comparison so that a non-finite estimate (singular factors)
            # also refines.
            self._needs_refine = ~(norm1 * inv_norm <= _REFINE_COND)
        else:
            self._needs_refine = jnp.array(False)

    def _shard(self, mesh):
        # its size is set by the coarsest grid rather than the problem resolution, and
        # the factorization can't be split across devices, so it is kept whole
        return _replicate(self, mesh)

    def mv(self, vector):
        """Matrix vector product."""
        x = self._solve(vector)
        # For badly conditioned matrices the LU solve leaves a residual many orders of
        # magnitude above roundoff, and its size depends on floating point details
        # such as operation order and fusion. That makes the preconditioner, and so
        # the Krylov iteration count, differ between compilations and hardware.
        # Refinement against the operator (whose residual is far more accurate than
        # the solve) removes most of that residual for the cost of one operator
        # product and one more solve per step, so it is only applied when the
        # factorization was flagged as needing it at construction.
        for _ in range(self._refine):
            x = jax.lax.cond(
                self._needs_refine,
                lambda x: x + self._solve(vector - self._operator.mv(x)),
                lambda x: x,
                x,
            )
        return x

    def _solve(self, vector):
        lu = self._lu
        # The factored matrix is diag(r) A diag(c), so A^-1 b = c * (LU)^-1 (r * b),
        # and (diag(r) A diag(c))[perm] = L U.
        b = (self._r * vector)[self._perm, None]
        y = jax.lax.linalg.triangular_solve(
            lu, b, left_side=True, lower=True, unit_diagonal=True
        )
        x = jax.lax.linalg.triangular_solve(lu, y, left_side=True, lower=False)
        return self._c * x[:, 0]

    def _solve_transpose(self, vector):
        lu = self._lu
        # A^-T = diag(r) (LU)^-T P diag(c) with the permutation undone at the end:
        # (diag(r) A diag(c))^T = U^T L^T P.
        y = jax.lax.linalg.triangular_solve(
            lu,
            (self._c * vector)[:, None],
            left_side=True,
            lower=False,
            transpose_a=True,
        )
        z = jax.lax.linalg.triangular_solve(
            lu, y, left_side=True, lower=True, unit_diagonal=True, transpose_a=True
        )
        return self._r * jnp.zeros_like(z[:, 0]).at[self._perm].set(z[:, 0])

    def as_matrix(self):
        """Materialize the operator as a dense matrix."""
        x = jnp.zeros(self.in_size())
        return jax.jacfwd(self.mv)(x)

    def in_structure(self):
        """Pytree structure of expected input."""
        return jax.ShapeDtypeStruct((self._lu.shape[0],), dtype=self._lu.dtype)

    def out_structure(self):
        """Pytree structure of expected output."""
        return jax.ShapeDtypeStruct((self._lu.shape[0],), dtype=self._lu.dtype)

    def transpose(self):
        """Transpose of the operator."""
        return TransposedLinearOperator(self)


@lx.is_symmetric.register(DenseLUInverseOperator)
@lx.is_positive_semidefinite.register(DenseLUInverseOperator)
@lx.is_negative_semidefinite.register(DenseLUInverseOperator)
@lx.is_diagonal.register(DenseLUInverseOperator)
@lx.is_tridiagonal.register(DenseLUInverseOperator)
def _(operator):
    return False


class LowRankUpdateOperator(AbstractYanccOperator):
    """Square linear operator plus a low rank term, ``A + U diag(s) V^T``.

    Parameters
    ----------
    operator : lx.AbstractLinearOperator
        The operator ``A``.
    U, V : jax.Array, shape(n, k)
        Left and right factors of the update.
    s : jax.Array, shape(k,)
        Scale of each rank one term of the update.
    """

    operator: lx.AbstractLinearOperator
    U: jax.Array
    V: jax.Array
    s: jax.Array

    def __init__(self, operator, U, V, s):
        assert U.shape == V.shape == (operator.in_size(), s.size)
        self.operator = operator
        self.U = U
        self.V = V
        self.s = s

    def mv(self, vector):
        """Matrix vector product."""
        return self.operator.mv(vector) + self.U @ (self.s * (self.V.T @ vector))

    def in_structure(self):
        """Pytree structure of expected input."""
        return self.operator.in_structure()


@functools.partial(jax.jit, static_argnames=["p", "q"])
@functools.partial(jnp.vectorize, signature="(m,n)->(n,n)", excluded=(0, 1))
def banded_to_dense(p: int, q: int, A: jax.Array) -> jax.Array:
    """Convert from banded representation to dense.

    Parameters
    ----------
    p, q: int
        Lower and Upper bandwidth.
    A : jax.Array, shape(...,p+q+1, N)
        Matrix in banded storage format.

    Returns
    -------
    A : jax.Array, shape(...,N,N)
        Matrix in dense format.
    """
    H, n = A.shape
    assert n >= max(p, q), "invalid bandwidth"

    # Create coordinate grids for the input banded matrix
    r = jnp.arange(H)[:, None]
    j = jnp.arange(n)[None, :]

    # Calculate the target row indices in the dense matrix
    i = (j + r - q) % n

    # Initialize a dense matrix of zeros and scatter the banded elements.
    M = jnp.zeros((n, n), dtype=A.dtype)
    return M.at[i, j].set(A)


@functools.partial(jax.jit, static_argnames=["p", "q"])
@functools.partial(jnp.vectorize, signature="(n,n)->(m,n)", excluded=(0, 1))
def dense_to_banded(p: int, q: int, A: jax.Array) -> jax.Array:
    """Convert from dense representation to banded.

    Parameters
    ----------
    p, q: int
        Lower and Upper bandwidth.
    A : jax.Array, shape(...,N,N)
        Matrix in dense format.
    periodic : bool
        Whether to include periodic parts of the matrix (ie upper right and lower left
        corners).

    Returns
    -------
    A : jax.Array, shape(...,p+q+1, N)
        Matrix in banded storage format.
    """
    n = A.shape[0]
    assert n >= max(p, q), "invalid bandwidth"
    H = p + q + 1  # Total height of the banded format

    # Create coordinate grids for the output banded matrix
    r = jnp.arange(H)[:, None]
    j = jnp.arange(n)[None, :]

    # Calculate the corresponding row indices in the dense matrix.
    # The modulo % n seamlessly wraps the indices for the periodic corners.
    i = (j + r - q) % n

    # Gather elements natively
    return A[i, j]


@functools.partial(jax.jit, static_argnames=("p", "q", "unroll", "equilibrate"))
@functools.partial(
    jnp.vectorize,
    signature="(m,n)->(m,n),(n)",
    excluded=(0, 1, "unroll", "pivot_tol", "equilibrate"),
)
def lu_factor_banded(p, q, A, *, unroll=None, pivot_tol=0.0, equilibrate=False):
    """LU factorization of banded matrix in banded storage format.

    Note: does not use row pivoting, so may be unstable unless A is diagonally
    dominant. Pass ``pivot_tol > 0`` to clamp tiny pivots away from zero
    ("static pivoting"), which prevents blow-up from near-zero pivots at the
    cost of a slightly inexact factorization (recoverable via iterative
    refinement). For ill-conditioned matrices, row equilibration also helps.

    Parameters
    ----------
    p, q: int
        Lower and Upper bandwidth.
    A : jax.Array, shape(...,p+q+1,N)
        Matrix in banded format.
    pivot_tol : float
        If positive, any pivot with magnitude below ``pivot_tol`` is replaced by
        ``+/- pivot_tol`` (matching its sign) before forming the multipliers.
        Default 0.0 reproduces the unmodified non-pivoted factorization.
    equilibrate : bool
        If True, scale each row to unit max-magnitude before factoring. The
        scaling is stored in the returned tuple and applied automatically by
        ``lu_solve_banded``.

    Returns
    -------
    lu : jax.Array, shape(...,p+q+1,N)
        LU factorized matrix. Upper triangle is U, lower triangle is L (unit diagonal
        is assumed.)
    s : jax.Array, shape(...,N)
        Row-equilibration factors (ones when ``equilibrate=False``).
    """
    n = A.shape[1]
    assert p <= n
    assert q <= n
    assert A.shape[0] == (p + q + 1)

    s = (
        _banded_row_scale(p, q, A, periodic=False)
        if equilibrate
        else jnp.ones(n, dtype=A.dtype)
    )
    if equilibrate:
        A = _scale_banded_rows(p, q, A, s, periodic=False)

    # Pad A along the columns by q.
    # This acts as a safe "run-off" area for fixed-size slices near the right edge.
    A_padded = jnp.pad(A, ((0, 0), (0, q)))

    def kloop(k, A_acc):
        # --- 1. Vectorized L-update ---
        pivot = A_acc[q, k]

        # Static pivoting: clamp |pivot| up to pivot_tol (no-op when pivot_tol=0).
        # The clamped value is written back to the diagonal so the U factor used
        # by lu_solve_banded stays consistent with the multipliers below.
        pivot = _where(
            jnp.abs(pivot) < pivot_tol,
            jnp.where(pivot < 0, -pivot_tol, pivot_tol),
            pivot,
        )
        A_acc = A_acc.at[q, k].set(pivot)

        # Extract L multipliers: shape (p,)
        l_vec = jax.lax.dynamic_slice_in_dim(A_acc[:, k], q + 1, p, axis=0) / pivot

        # Update the L-column
        A_acc = A_acc.at[q + 1 : q + 1 + p, k].set(l_vec)

        # --- 2. Vectorized Rank-1 U-update ---
        # Since q is static and typically small, we unroll the loop in Python.
        # This provides XLA with constant, predictable row slice bounds.
        for j_off in range(1, q + 1):
            target_col = k + j_off

            # U-multiplier for this specific column
            u_val = A_acc[q - j_off, target_col]

            # The static starting row for this column's update
            start_row = q + 1 - j_off

            # Vectorized subtraction for the p elements
            A_acc = A_acc.at[start_row : start_row + p, target_col].add(-l_vec * u_val)

        return A_acc

    # Execute the main loop over pivot columns
    A_padded = jax.lax.fori_loop(0, n - 1, kloop, A_padded, unroll=unroll)

    # Slice back to the original mathematical shape
    return A_padded[:, :n], s


@functools.partial(jax.jit, static_argnames=("p", "q", "unroll", "trans"))
@functools.partial(
    jnp.vectorize, signature="(m,n),(n)->(n)", excluded=(0, 1, "unroll", "trans")
)
def _lu_solve_banded(p, q, lu, b, *, unroll=None, trans=False):
    n = lu.shape[1]
    assert p <= n
    assert q <= n
    assert lu.shape[0] == (p + q + 1)

    if trans:
        # forward: U^T y = b  (pad left by q so row a-q stays in range)
        b_padded = jnp.pad(b, (q, 0))

        def utT_forward(a, acc):
            window = jax.lax.dynamic_slice_in_dim(acc, a, q, axis=0)  # rows a-q .. a-1
            ya = (acc[a + q] - jnp.sum(lu[0:q, a] * window)) / lu[q, a]
            return acc.at[a + q].set(ya)

        y = jax.lax.fori_loop(0, n, utT_forward, b_padded, unroll=unroll)[q:]

        # backward: L^T x = y  (pad right by p so row a+p stays in range)
        y_padded = jnp.pad(y, (0, p))

        def ltT_backward(k, acc):
            a = n - 1 - k
            window = jax.lax.dynamic_slice_in_dim(
                acc, a + 1, p, axis=0
            )  # rows a+1 .. a+p
            xa = acc[a] - jnp.sum(lu[q + 1 : q + 1 + p, a] * window)
            return acc.at[a].set(xa)

        return jax.lax.fori_loop(0, n, ltT_backward, y_padded, unroll=unroll)[:n]

    # ==========================================
    # 1. Forward Substitution: Ly = b
    # ==========================================
    # Pad RIGHT with 'p' zeros to prevent clamping.
    b_padded = jnp.pad(b, (0, p))

    def forward_step(j, b_acc):
        y_j = b_acc[j]
        l_vec = lu[q + 1 : q + 1 + p, j]

        # Grab window of size p starting at j + 1
        window = jax.lax.dynamic_slice_in_dim(b_acc, j + 1, p, axis=0)

        updated_window = window - l_vec * y_j

        return jax.lax.dynamic_update_slice_in_dim(b_acc, updated_window, j + 1, axis=0)

    y_padded = jax.lax.fori_loop(0, n, forward_step, b_padded, unroll=unroll)
    y = y_padded[:n]

    # ==========================================
    # 2. Backward Substitution: Ux = y
    # ==========================================
    # Pad LEFT with 'q' zeros to prevent clamping.
    y_padded_back = jnp.pad(y, (q, 0))

    def backward_step(k, x_acc):
        j = n - 1 - k
        diag_idx = j + q

        xj_val = x_acc[diag_idx] / lu[q, j]
        x_acc = x_acc.at[diag_idx].set(xj_val)

        u_vec = lu[0:q, j]

        # Grab window of size q ending exactly before the diagonal
        window = jax.lax.dynamic_slice_in_dim(x_acc, j, q, axis=0)

        updated_window = window - u_vec * xj_val

        return jax.lax.dynamic_update_slice_in_dim(x_acc, updated_window, j, axis=0)

    x_padded = jax.lax.fori_loop(0, n, backward_step, y_padded_back, unroll=unroll)

    return x_padded[q:]


def lu_solve_banded(p, q, lu_factors, b, *, unroll=None, trans=False):
    """Solve a linear system with a pre-factored banded matrix in banded storage format.

    Note: does not use any pivoting so may be unstable unless A is diagonally dominant.

    Parameters
    ----------
    p, q: int
        Lower and Upper bandwidth.
    lu_factors : tuple of jax.Array
        Output from ``lu_factor_banded``. The row-equilibration scaling stored
        in the tuple is applied to ``b`` automatically.
    b : jax.Array, shape(...,N)
        RHS vector.
    trans : bool
        If True, solve ``A^T x = b`` instead of ``A x = b`` using the same factors.

    Returns
    -------
    x : jax.Array, shape(...,N)
        Solution to linear system.
    """
    lu, s = lu_factors
    if trans:
        # A = S^-1 A_scaled (S = diag(s) is the row equilibration), so
        # A^-T b = S (A_scaled^-T b): scale the output by s, not the input.
        return s * _lu_solve_banded(p, q, lu, b, unroll=unroll, trans=True)
    return _lu_solve_banded(p, q, lu, s * b, unroll=unroll)


@functools.partial(jax.jit, static_argnames=("p", "q", "unroll", "equilibrate"))
@functools.partial(
    jnp.vectorize,
    signature="(m,n),(n)->(n)",
    excluded=(0, 1, "unroll", "pivot_tol", "equilibrate"),
)
def solve_banded(p, q, A, b, *, unroll=None, pivot_tol=0.0, equilibrate=False):
    """Solve a linear system with a banded matrix in banded storage format.

    Note: does not use row pivoting, so may be unstable unless A is diagonally
    dominant. Pass ``equilibrate=True`` and/or ``pivot_tol > 0`` to improve
    robustness on poorly-scaled or nearly-singular matrices.

    Parameters
    ----------
    p, q: int
        Lower and Upper bandwidth.
    A : jax.Array, shape(...,p+q+1,N)
        Matrix in banded format.
    b : jax.Array, shape(...,N)
        RHS vector.
    pivot_tol : float
        If positive, clamp pivots smaller than this in magnitude (see
        ``lu_factor_banded``).
    equilibrate : bool
        If True, scale each row to unit max-magnitude before factoring (and
        scale ``b`` to match). Row scaling does not change the solution but
        improves conditioning of the non-pivoted elimination.

    Returns
    -------
    x : jax.Array, shape(...,N)
        Solution to linear system.
    """
    lu = lu_factor_banded(
        p, q, A, unroll=unroll, pivot_tol=pivot_tol, equilibrate=equilibrate
    )
    return lu_solve_banded(p, q, lu, b, unroll=unroll)


@functools.partial(jax.jit, static_argnames=("p", "q", "unroll", "equilibrate"))
@functools.partial(
    jnp.vectorize,
    signature="(k,n)->(l,n),(n),(n,m),(m,m),(n)",
    excluded=(0, 1, "unroll", "pivot_tol", "equilibrate"),
)
@jax.named_call
def lu_factor_banded_periodic(
    p: int, q: int, A, *, unroll=None, pivot_tol=0.0, equilibrate=False
):
    """LU factorization of periodic banded matrix in dense storage format.

    Note: does not use row pivoting, so may be unstable unless A is diagonally
    dominant. Pass ``equilibrate=True`` and/or ``pivot_tol > 0`` to improve
    robustness on poorly-scaled or nearly-singular matrices.

    Parameters
    ----------
    p, q : int
        Lower and upper bandwidth of A
    A : jax.Array, shape(...,p+q+1,N)
        Matrix in banded format.
    pivot_tol : float
        If positive, clamp pivots smaller than this in magnitude (see
        ``lu_factor_banded``).
    equilibrate : bool
        If True, scale each row to unit max-magnitude before factoring. Row
        scaling does not change the solution but improves conditioning of the
        non-pivoted elimination. The scaling is stored in the returned factors
        and applied automatically by ``lu_solve_banded_periodic``.

    Returns
    -------
    lu : jax.Array, shape(...,N,N)
        LU factorized matrix. Upper triangle is U, lower triangle is L (unit diagonal
        is assumed.)
    piv : jax.Array, shape(...,N)
        Pivots (only used for the small dense fallback).
    BUschur : jax.Array, shape(...,N, 2*r+1)
        Additional matrix for solving the periodic part
    V : jax.Array, shape(...,2*r+1, 2*r+1)
        Additional matrix for solving the periodic part. Only the ``2*r+1``
        wrap-around columns of the capacitance solution are nonzero, so just
        those columns are stored (see ``lu_solve_banded_periodic``).
    s : jax.Array, shape(...,N)
        Row-equilibration factors (ones when ``equilibrate=False``).
    """
    A = jnp.asarray(A)
    r = p + q
    H, n = A.shape
    ones = jnp.ones(n, dtype=A.dtype)
    if r == 0:  # diagonal, trivial
        return (
            A,
            jnp.arange(n).astype(jnp.int32),
            jnp.zeros((n, r)),
            jnp.zeros((r, r)),
            ones,
        )
    if n <= r:
        # below is incorrect, so just use dense solution
        A = banded_to_dense(p, q, A)
        lu, piv = jax.scipy.linalg.lu_factor(A)
        return lu, piv, jnp.zeros((n, r)), jnp.zeros((r, r)), ones

    # ---------------------------------------------------------
    # 1. Isolate the strictly banded part & identify wrap-arounds
    # ---------------------------------------------------------
    r_idx = jnp.arange(H)[:, None]
    j_idx = jnp.arange(n)[None, :]

    # Calculate virtual row indices to find wrap-around elements
    i_linear = j_idx + r_idx - q
    is_wrap = jnp.array((i_linear < 0) | (i_linear >= n))
    i_cyclic = i_linear % n

    # A_band is the strictly banded part (wrap-around elements zeroed out)
    A_band = jnp.where(is_wrap, jnp.array(0.0), A)

    # Row equilibration (no-op when equilibrate=False). Scaling the full-system
    # rows by s scales A_band and the low-rank columns U identically, leaving
    # the capacitance matrix (and hence the solution) unchanged; see
    # lu_solve_banded_periodic, which applies s to the RHS.
    s = _banded_row_scale(p, q, A, periodic=True) if equilibrate else ones
    A_band = _scale_banded_rows(p, q, A_band, s, periodic=True)

    # ---------------------------------------------------------
    # 2. Construct U and V^T for the low-rank update
    # ---------------------------------------------------------
    k_dim = p + q  # Rank of the update

    # Construct U (n x k_dim): Indicator matrix for the cyclic rows
    U = jnp.zeros((n, k_dim), dtype=A.dtype)
    # First q columns map to the bottom-left corner (rows n-q to n-1)
    U = U.at[n - q + jnp.arange(q), jnp.arange(q)].set(1.0)
    # Next p columns map to the top-right corner (rows 0 to p-1)
    U = U.at[jnp.arange(p), q + jnp.arange(p)].set(1.0)
    # Apply the same row scaling to the low-rank columns.
    U = s[:, None] * U

    # Construct V^T (k_dim x n): Contains the actual wrap-around values
    # Map the cyclic rows to the k_dim coordinate space
    k_idx = jnp.where(i_cyclic >= n - q, i_cyclic - (n - q), q + i_cyclic)

    # We use scatter-add to build V^T while keeping static shapes.
    # Non-wrap elements add 0.0 to the 0-th index (harmless).
    safe_k = jnp.where(is_wrap, k_idx, jnp.array(0)).flatten()
    safe_j = jnp.broadcast_to(j_idx, (H, n)).flatten()
    safe_vals = jnp.where(is_wrap, A, jnp.array(0.0)).flatten()

    V_T = jnp.zeros((k_dim, n), dtype=A.dtype)
    V_T = V_T.at[safe_k, safe_j].add(safe_vals)

    lu_factors = lu_factor_banded(p, q, A_band, unroll=unroll, pivot_tol=pivot_tol)
    lu, _ = lu_factors
    # Z = inv(A_band), Z_U = Z@U
    Z_U = lu_solve_banded(p, q, lu_factors, U.T, unroll=unroll).T

    # Compute the capacitance matrix C = I + V^T @ Z_U
    C = jnp.eye(k_dim, dtype=A.dtype) + jnp.matmul(V_T, Z_U)
    # V^T is nonzero only in the wrap-around columns (the first q and last p),
    # so C^{-1} V^T is too. Solve/store just those k_dim columns: the dropped
    # columns contribute nothing to V^T @ b in lu_solve_banded_periodic.
    wrap_cols = jnp.concatenate([jnp.arange(q), n - p + jnp.arange(p)])
    # Solve the small dense system: C @ Y = (V^T restricted to wrap columns)
    Y = jnp.linalg.solve(C, V_T[:, wrap_cols])
    piv = jnp.arange(n)  # dummy pivots for now
    return lu, piv, Z_U, Y, s


@functools.partial(jax.jit, static_argnames=("p", "q", "unroll"))
@jax.named_call
def lu_solve_banded_periodic(p, q, lu, b, *, unroll=None):
    """Solve a periodic banded linear system with matrix pre-factored.

    Note: does not use any pivoting so may be unstable unless A is diagonally dominant.

    Parameters
    ----------
    p, q : int
        Lower and upper bandwidth of A
    lu_info : tuple of jax.Array
        Output from ``lu_factor_banded_periodic``
    b : jax.Array, shape(...,N)
        RHS vector.


    Returns
    -------
    x : jax.Array, shape(...,N)
        Solution to linear system.
    """
    lu, piv, Z_U, Y, s = lu
    return _lu_solve_banded_periodic(p, q, lu, piv, Z_U, Y, s, b, unroll)


@functools.partial(
    jnp.vectorize, signature="(k,n),(n),(n,m),(m,m),(n),(n)->(n)", excluded=(0, 1, 8)
)
def _lu_solve_banded_periodic(p, q, lu, piv, Z_U, Y, s, b, unroll):
    nn = b.shape[-1]
    r = p + q
    if r == 0:  # diagonal
        return b / lu[0]
    if nn <= r:  # use dense method
        return jax.scipy.linalg.lu_solve((lu, piv), b)
    # s applies the row equilibration chosen at factor time (ones if disabled).
    Binvb = _lu_solve_banded(p, q, lu, s * b, unroll=unroll)
    # Y holds only the wrap-around columns of C^{-1} V^T (see factor), so contract
    # against the matching entries of Binvb: the first q and last p.
    wrap_cols = jnp.concatenate([jnp.arange(q), nn - p + jnp.arange(p)])
    return Binvb - Z_U @ (Y @ Binvb[wrap_cols])


@functools.partial(jax.jit, static_argnames=("p", "q", "unroll"))
@functools.partial(jnp.vectorize, signature="(k,n),(n)->(n)", excluded=(0, 1, "unroll"))
def solve_banded_periodic(p, q, A, b, *, unroll=None):
    """Solve a periodic banded linear system.

    Note: does not use any pivoting so may be unstable unless A is diagonally dominant.

    Parameters
    ----------
    p, q : int
        Lower and upper bandwidth of A
    A : jax.Array, shape(...,p+q+1,N)
        Matrix in banded format.
    b : jax.Array, shape(...,N)
        RHS vector.


    Returns
    -------
    x : jax.Array, shape(...,N)
        Solution to linear system.
    """
    lu_schur_v = lu_factor_banded_periodic(p, q, A, unroll=unroll)
    return lu_solve_banded_periodic(p, q, lu_schur_v, b, unroll=unroll)


# ---------------------------------------------------------------------------
# Block cyclic reduction (CR) for banded / block-tridiagonal systems
# ---------------------------------------------------------------------------
# An alternative to the banded LU solvers above. A banded matrix (lower bandwidth
# ``p``, upper bandwidth ``q``) is reinterpreted as block-tridiagonal with block
# size ``b = max(p, q)`` then factored by cyclic reduction.


def _cr_mm(x, y):
    return jnp.einsum("Bmij,Bmjk->Bmik", x, y)


def _cr_mv(x, y):
    return jnp.einsum("Bmij,Bmj->Bmi", x, y)


def _cr_level_maps(M):
    """Static (numpy) index maps for one CR reduction level of M blocks.

    Eliminates odd-indexed blocks, keeps ceil(M/2) even survivors. When M is odd the
    wrap pair (blocks 0 and M-1) become adjacent survivors, so that one coupling passes
    through directly; all others get the Schur update.
    """
    surv = np.arange(0, M, 2)
    elim = np.arange(1, M, 2)
    lp = (surv - 1) % M
    rp = (surv + 1) % M
    left_is_e = lp % 2 == 1
    right_is_e = rp % 2 == 1
    left_epos = np.where(left_is_e, (lp - 1) // 2, 0)
    right_epos = np.where(right_is_e, (rp - 1) // 2, 0)
    sposL = ((elim - 1) % M) // 2
    sposR = ((elim + 1) % M) // 2
    return dict(
        surv=surv,
        elim=elim,
        lp=lp,
        rp=rp,
        left_is_e=left_is_e,
        right_is_e=right_is_e,
        left_epos=left_epos,
        right_epos=right_epos,
        sposL=sposL,
        sposR=sposR,
    )


def _cr_reduce(D, L, U):
    """Core cyclic reduction of a batch of block-tridiagonal matrices.

    D, L, U : (B, m, b, b) (L[:, 0], U[:, m-1] are the periodic wrap corners, zero for
    a non-periodic system). Returns (levels, root_inv), where each level holds the
    factors to reduce the rhs and back-substitute the eliminated blocks, and root_inv
    inverts the final single block.
    """
    levels = []
    M = D.shape[1]
    while M > 1:
        mp = _cr_level_maps(M)
        surv, elim = mp["surv"], mp["elim"]
        le = jnp.asarray(mp["left_is_e"])[None, :, None, None]
        re = jnp.asarray(mp["right_is_e"])[None, :, None, None]
        # gather along the block axis (axis 1); jnp.take keeps pyright happy
        Dinv_E = jnp.linalg.inv(jnp.take(D, elim, axis=1))
        D_p = jnp.take(D, surv, axis=1)
        L_p, U_p = jnp.take(L, surv, axis=1), jnp.take(U, surv, axis=1)
        L_lp, U_lp = jnp.take(L, mp["lp"], axis=1), jnp.take(U, mp["lp"], axis=1)
        L_rp, U_rp = jnp.take(L, mp["rp"], axis=1), jnp.take(U, mp["rp"], axis=1)
        Dinv_l = jnp.take(Dinv_E, mp["left_epos"], axis=1)
        Dinv_r = jnp.take(Dinv_E, mp["right_epos"], axis=1)
        # alpha/beta are zero where the neighbor is a survivor (wrap, odd M)
        alpha = jnp.where(le, _cr_mm(L_p, Dinv_l), 0.0)
        beta = jnp.where(re, _cr_mm(U_p, Dinv_r), 0.0)
        D_new = D_p - _cr_mm(alpha, U_lp) - _cr_mm(beta, L_rp)
        L_new = jnp.where(le, -_cr_mm(alpha, L_lp), L_p)
        U_new = jnp.where(re, -_cr_mm(beta, U_rp), U_p)
        L_E, U_E = jnp.take(L, elim, axis=1), jnp.take(U, elim, axis=1)
        levels.append((alpha, beta, Dinv_E, L_E, U_E, mp))
        D, L, U = D_new, L_new, U_new
        M = len(surv)
    root_inv = jnp.linalg.inv(D + L + U)
    return levels, root_inv


def _cr_forward_solve(levels, root_inv, rhs) -> jax.Array:
    """Apply A^-1 to rhs : (B, m, b) given (levels, root_inv)."""
    saved = []
    b = rhs
    for alpha, beta, _Dinv_E, _L_E, _U_E, mp in levels:
        b_new = (
            jnp.take(b, mp["surv"], axis=1)
            - _cr_mv(alpha, jnp.take(b, mp["lp"], axis=1))
            - _cr_mv(beta, jnp.take(b, mp["rp"], axis=1))
        )
        saved.append(jnp.take(b, mp["elim"], axis=1))
        b = b_new
    x = _cr_mv(root_inv, b)
    for (_alpha, _beta, Dinv_E, L_E, U_E, mp), b_e in zip(
        reversed(levels), reversed(saved)
    ):
        surv, elim = mp["surv"], mp["elim"]
        M = len(surv) + len(elim)
        x_elim = _cr_mv(
            Dinv_E,
            b_e
            - _cr_mv(L_E, jnp.take(x, mp["sposL"], axis=1))
            - _cr_mv(U_E, jnp.take(x, mp["sposR"], axis=1)),
        )
        # surv/elim are disjoint unique indices -> declare it so the scatter is
        # linear-transposable (needed by the trans=True path)
        full = jnp.zeros((x.shape[0], M) + x.shape[2:], x.dtype)
        full = full.at[:, surv].set(x, unique_indices=True)
        full = full.at[:, elim].set(x_elim, unique_indices=True)
        x = full
    return x


def _cr_row_scale(D, L, U):
    """Per-block-row max-magnitude reciprocal (row equilibration), (B, m, b)."""
    rowmax = jnp.maximum(
        jnp.max(jnp.abs(D), axis=-1),
        jnp.maximum(jnp.max(jnp.abs(L), axis=-1), jnp.max(jnp.abs(U), axis=-1)),
    )
    return jnp.where(rowmax == 0, 1.0, 1.0 / rowmax)


@functools.partial(jax.jit, static_argnames=("equilibrate",))
def cr_block_tridiag_factor(D, L, U, *, equilibrate=False):
    """Cyclic-reduction factorization of a batch of block-tridiagonal matrices.

    Parameters
    ----------
    D, L, U : jax.Array, shape (B, m, b, b)
        Diagonal, sub- and super-diagonal blocks. L[:, 0] and U[:, m-1] are
        the periodic wrap corners (pass zeros for a non-periodic system).
    equilibrate : bool
        If True, scale each block row to unit max-magnitude before factoring.
        Exact (row scaling does not change the solution), improves the unpivoted
        elimination on poorly scaled systems. Stored in the factors and applied
        by cr_block_tridiag_solve.

    Returns
    -------
    factors : tuple (levels, root_inv, s)
        levels and root_inv from the reduction; s is the row scaling (B, m, b)
        (ones when equilibrate=False).
    """
    if equilibrate:
        s = _cr_row_scale(D, L, U)
        D, L, U = D * s[..., None], L * s[..., None], U * s[..., None]
    else:
        s = jnp.ones(D.shape[:-1], D.dtype)
    levels, root_inv = _cr_reduce(D, L, U)
    return levels, root_inv, s


@functools.partial(jax.jit, static_argnames=("trans",))
def cr_block_tridiag_solve(factors, b, *, trans=False) -> jax.Array:
    """Solve A x = b (or A^T x = b if trans) from CR factors.

    Parameters
    ----------
    factors : tuple
        Output of cr_block_tridiag_factor.
    b : jax.Array, shape (B, m, b)
    trans : bool
        If True, solve with A^T. Uses the same stored factors.

    Returns
    -------
    x : jax.Array, shape (B, m, b)
    """
    levels, root_inv, s = factors
    if trans:
        # factors are of M = diag(s) A; A^T x = b  =>  x = s * (M^{-T} b)
        (y,) = jax.linear_transpose(
            lambda r: _cr_forward_solve(levels, root_inv, r), b
        )(b)
        return s * y
    return _cr_forward_solve(levels, root_inv, s * b)


def _block_thomas_factor(D, L, U):
    """Block LU factors of a non-periodic block tridiagonal matrix.

    D, L, U have shape (m, b, b), with L[0] and U[m-1] zero. Returns the LU factors of
    the pivot blocks and the blocks C[k] = pivot[k]^-1 U[k] for _block_thomas_solve.
    """
    b = D.shape[-1]

    def eliminate(c_prev, xs):
        d, l, u = xs
        lu = jax.scipy.linalg.lu_factor(d - l @ c_prev)
        c = jax.scipy.linalg.lu_solve(lu, u)
        return c, (lu, c)

    _, (lus, C) = jax.lax.scan(eliminate, jnp.zeros((b, b), D.dtype), (D, L, U))
    return lus, C


def _block_thomas_solve(lus, L, C, r):
    """Solve a non-periodic block tridiagonal system from its block LU factors.

    r has shape (m, b, ...). Forward and back substitution are each one loop, so the
    traced program does not grow with the number of blocks.
    """
    # The rhs is the loop carry, overwritten one block at a time, rather than a
    # scanned input with the solution stacked as scan outputs. jax.linear_transpose
    # can't transpose a scan whose scanned inputs or outputs are linear, and the
    # operators using this solve are transposed that way.
    m = r.shape[0]

    def forward(i, y):
        lu = jax.tree.map(lambda a: a[i], lus)
        prev = jnp.where(i > 0, L[i] @ y[jnp.maximum(i - 1, 0)], 0.0)
        return y.at[i].set(jax.scipy.linalg.lu_solve(lu, y[i] - prev))

    def backward(j, x):
        i = m - 1 - j
        nxt = jnp.where(i < m - 1, C[i] @ x[jnp.minimum(i + 1, m - 1)], 0.0)
        return x.at[i].set(x[i] - nxt)

    y = jax.lax.fori_loop(0, m, forward, r)
    return jax.lax.fori_loop(0, m, backward, y)


def _block_inverse_factor(D, L, U):
    """Factors of a non-periodic block tridiagonal matrix with explicit inverses.

    As _block_thomas_factor, but returns the inverses of the pivot blocks instead of
    their LU factors, so that a solve is matrix products only. Rows are equilibrated.
    Returns ``(inv, L, C, s)`` for _block_inverse_solve.
    """
    m, b, _ = D.shape
    L = L.at[0].set(0.0)
    U = U.at[m - 1].set(0.0)
    s = _cr_row_scale(D[None], L[None], U[None])[0]
    D, L, U = D * s[..., None], L * s[..., None], U * s[..., None]

    def eliminate(c_prev, xs):
        d, l, u = xs
        inv = jnp.linalg.inv(d - l @ c_prev)
        c = inv @ u
        return c, (inv, c)

    _, (inv, C) = jax.lax.scan(eliminate, jnp.zeros((b, b), D.dtype), (D, L, U))
    return inv, L, C, s


def _block_inverse_solve(factors, r):
    """Solve with the factors of _block_inverse_factor; r has shape (m, b, ...).

    The two sweeps are unrolled: each step is one or two matrix products, far cheaper
    on a GPU than the bookkeeping of a loop around them.
    """
    inv, L, C, s = factors
    m = r.shape[0]
    r = s.reshape(s.shape + (1,) * (r.ndim - 2)) * r
    ys = [inv[0] @ r[0]]
    for i in range(1, m):
        ys.append(inv[i] @ (r[i] - L[i] @ ys[-1]))
    xs = [ys[-1]]
    for i in range(m - 2, -1, -1):
        xs.append(ys[i] - C[i] @ xs[-1])
    return jnp.stack(xs[::-1])


@jax.jit
def block_tridiag_factor(D, L, U):
    """Block LU factorization of a block tridiagonal matrix.

    Rows are equilibrated before factoring. Each diagonal block is factored with
    partial pivoting, but there is no pivoting between blocks.

    Parameters
    ----------
    D, L, U : jax.Array, shape (m, b, b)
        Diagonal, sub- and super-diagonal blocks, so that block row k of the matrix
        applied to x is ``L[k] x[k-1] + D[k] x[k] + U[k] x[k+1]``. ``L[0]`` and
        ``U[m-1]`` are ignored.

    Returns
    -------
    factors : tuple
        Factors for block_tridiag_solve.
    """
    m = D.shape[0]
    L = L.at[0].set(0.0)
    U = U.at[m - 1].set(0.0)
    s = _cr_row_scale(D[None], L[None], U[None])[0]
    D, L, U = D * s[..., None], L * s[..., None], U * s[..., None]

    lus, C = _block_thomas_factor(D, L, U)
    return lus, L, C, s


def block_tridiag_solve(factors, r):
    """Solve a block tridiagonal system.

    Parameters
    ----------
    factors : tuple
        Output of block_tridiag_factor.
    r : jax.Array, shape (m, b)
        Right hand side.

    Returns
    -------
    x : jax.Array, shape (m, b)
    """
    lus, L, C, s = factors
    return _block_thomas_solve(lus, L, C, s * r)


@jax.jit
def block_tridiag_periodic_factor(D, L, U):
    """Block LU factorization of a periodic block tridiagonal matrix.

    Rows are equilibrated before factoring. Each diagonal block is factored with
    partial pivoting, but there is no pivoting between blocks.

    Parameters
    ----------
    D, L, U : jax.Array, shape (m, b, b)
        Diagonal, sub- and super-diagonal blocks, so that block row k of the matrix
        applied to x is ``L[k] x[k-1] + D[k] x[k] + U[k] x[k+1]``, with block indices
        taken modulo m. Requires m >= 2.

    Returns
    -------
    factors : tuple
        Factors for block_tridiag_periodic_solve.
    """
    m, b, _ = D.shape
    s = _cr_row_scale(D[None], L[None], U[None])[0]
    D, L, U = D * s[..., None], L * s[..., None], U * s[..., None]
    # The first m - 1 block rows form a non-periodic block tridiagonal system T,
    # coupled to the last block through E (rows 0 and m - 2). The last block is then
    # found from the Schur complement of T.
    n = m - 1
    E = jnp.zeros((n, b, b), D.dtype).at[0].set(L[0]).at[n - 1].add(U[n - 1])
    Lt = L[:n].at[0].set(0.0)
    Ut = U[:n].at[n - 1].set(0.0)

    lus, C = _block_thomas_factor(D[:n], Lt, Ut)
    Y = _block_thomas_solve(lus, Lt, C, E)
    S = D[n] - U[n] @ Y[0] - L[n] @ Y[n - 1]
    return lus, Lt, C, Y, jax.scipy.linalg.lu_factor(S), U[n], L[n], s


def block_tridiag_periodic_solve(factors, r):
    """Solve a periodic block tridiagonal system.

    Parameters
    ----------
    factors : tuple
        Output of block_tridiag_periodic_factor.
    r : jax.Array, shape (m, b)
        Right hand side.

    Returns
    -------
    x : jax.Array, shape (m, b)
    """
    lus, Lt, C, Y, S, U_last, L_last, s = factors
    r = s * r
    y = _block_thomas_solve(lus, Lt, C, r[:-1])
    x_last = jax.scipy.linalg.lu_solve(S, r[-1] - U_last @ y[0] - L_last @ y[-1])
    x = y - jnp.einsum("kij,j->ki", Y, x_last)
    return jnp.concatenate([x, x_last[None]])


def _banded_to_blocks(Ab, b, p, q):
    """Non-periodic banded storage (B, p+q+1, N) -> blocks (B, m, b, b).

    N must be a multiple of the block size b (which must be >= max(p, q) for the result
    to be block-tridiagonal); wrap/out-of-range entries are zeroed so
    L[:, 0] and U[:, m-1] come out zero.
    """
    N = Ab.shape[-1]
    H = p + q
    m = N // b
    k = jnp.arange(m)[:, None, None]
    a = jnp.arange(b)[None, :, None]
    c = jnp.arange(b)[None, None, :]

    def band_get(row, col) -> jax.Array:
        r = row - col + q
        valid = (r >= 0) & (r <= H) & (col >= 0) & (col < N) & (row >= 0) & (row < N)
        val = cast(jax.Array, Ab[:, jnp.clip(r, 0, H), jnp.clip(col, 0, N - 1)])
        return jnp.where(valid[None], val, 0.0)

    row = k * b + a
    D = band_get(row, k * b + c)  # (B, m, b, b), batch-first
    L = band_get(row, (k - 1) * b + c)
    U = band_get(row, (k + 1) * b + c)
    return D, L, U


def banded_to_block_tridiag(A_banded, p=None, q=None):
    """Extract padded non-periodic block-tridiagonal blocks from banded storage.

    Parameters
    ----------
    A_banded : jax.Array, shape (..., p+q+1, N)
        Banded storage (scipy/LAPACK format). The block size is b = max(p, q), the
        smallest that makes the matrix block-tridiagonal.
    p, q : int, optional
        Lower/upper bandwidth. When both are omitted they default to the symmetric
        bw = (H - 1) // 2 inferred from the storage height H = p + q + 1.

    Returns
    -------
    D, L, U : jax.Array, shape (B, m, b, b)
        Block-tridiagonal blocks with B = prod(leading dims) and m = ceil(N / b). If N
        is not a multiple of b the system is padded to m*b with decoupled identity rows
        (exact; L[:, 0]=U[:, m-1]=0).
    """
    *lead, H, N = A_banded.shape
    if p is None and q is None:
        p = q = (H - 1) // 2
    assert p is not None and q is not None, "pass both p and q, or neither"
    assert H == p + q + 1, "storage height must equal p + q + 1"
    b = max(p, q)
    B = int(np.prod(lead)) if lead else 1
    Ab = A_banded.reshape(B, H, N)
    Npad = -(-N // b) * b
    if Npad != N:
        Ab = jnp.zeros((B, H, Npad), Ab.dtype).at[:, :, :N].set(Ab)
        Ab = Ab.at[:, q, N:].set(1.0)  # appended rows are identity (diagonal at r=q)
    return _banded_to_blocks(Ab, b, p, q)


@functools.partial(jax.jit, static_argnames=("p", "q", "equilibrate"))
def cr_banded_factor(A_banded, p=None, q=None, *, equilibrate=False):
    """Cyclic-reduction factor of a non-periodic banded matrix.

    Parameters
    ----------
    A_banded : jax.Array, shape (..., p+q+1, N)
    p, q : int, optional
        Lower/upper bandwidth. Default to the symmetric bw = (H - 1) // 2.
    equilibrate : bool
        Row-equilibrate before factoring (see cr_block_tridiag_factor).

    Returns
    -------
    factors : tuple
        (levels, root_inv, s) from cr_block_tridiag_factor. The block size and padding
        are recovered from array shapes by cr_banded_solve.
    """
    D, L, U = banded_to_block_tridiag(A_banded, p, q)
    return cr_block_tridiag_factor(D, L, U, equilibrate=equilibrate)


@functools.partial(jax.jit, static_argnames=("trans",))
def cr_banded_solve(factors, b, *, trans=False):
    """Solve a non-periodic banded system from cr_banded_factor factors.

    Parameters
    ----------
    factors : tuple
        Output of cr_banded_factor.
    b : jax.Array, shape (..., N)
        RHS (original, unpadded size).
    trans : bool
        Solve with A^T if True.

    Returns
    -------
    x : jax.Array, shape (..., N)
    """
    root_inv = factors[1]
    blk = root_inv.shape[-1]  # block size b, static
    *lead, Nin = b.shape
    B = int(np.prod(lead)) if lead else 1
    Npad = -(-Nin // blk) * blk
    m = Npad // blk
    rhs = b.reshape(B, Nin)
    if Npad != Nin:
        rhs = jnp.zeros((B, Npad), rhs.dtype).at[:, :Nin].set(rhs)
    rhs = rhs.reshape(B, m, blk)  # (B, m, blk), batch-first
    x = cr_block_tridiag_solve(factors, rhs, trans=trans)
    x = cast(jax.Array, x).reshape(B, Npad)[:, :Nin]
    return x.reshape(*lead, Nin) if lead else x.reshape(Nin)


def _cr_wrap_lowrank(A, p, q):
    """Isolate the strictly-banded part and build the wrap low-rank update.

    Mirrors the construction in lu_factor_banded_periodic. A : (B, p+q+1, N) banded
    storage. Returns A_band (wrap zeroed), U : (N, k) indicator, VT : (B, k, N) wrap
    values, and the wrap_cols / wrap_rows index arrays (k = p + q), where
    A_periodic = A_band + U @ VT per batch.
    """
    B, H, N = A.shape
    dtype = A.dtype
    r_idx = jnp.arange(H)[:, None]
    j_idx = jnp.arange(N)[None, :]
    i_linear = j_idx + r_idx - q
    is_wrap = (i_linear < 0) | (i_linear >= N)
    i_cyclic = i_linear % N

    A_band = jnp.where(is_wrap[None], 0.0, A)

    k_dim = p + q
    U = jnp.zeros((N, k_dim), dtype)
    U = U.at[N - q + jnp.arange(q), jnp.arange(q)].set(1.0)  # bottom-left rows
    U = U.at[jnp.arange(p), q + jnp.arange(p)].set(1.0)  # top-right rows

    k_map = jnp.where(i_cyclic >= N - q, i_cyclic - (N - q), q + i_cyclic)
    safe_k = cast(jax.Array, jnp.where(is_wrap, k_map, 0)).reshape(-1)
    safe_j = jnp.broadcast_to(j_idx, (H, N)).reshape(-1)
    vals = cast(jax.Array, jnp.where(is_wrap[None], A, 0.0)).reshape(B, -1)
    VT = jnp.zeros((B, k_dim, N), dtype).at[:, safe_k, safe_j].add(vals)

    # rows carrying a 1 in U (in k-column order), for the transpose correction
    wrap_rows = jnp.concatenate([N - q + jnp.arange(q), jnp.arange(p)])
    # columns of VT that are nonzero (bottom-left cols 0..q-1, top-right N-p..N-1)
    wrap_cols = jnp.concatenate([jnp.arange(q), N - p + jnp.arange(p)])
    return A_band, U, VT, wrap_cols, wrap_rows


def _cr_solve_columns(bf, M, trans=False):
    """Apply A^{-1} (or A^{-T}) to each column of M : (B, N, k)."""
    cols = jnp.moveaxis(M, -1, 0)  # (k, B, N)
    out = jax.vmap(lambda col: cr_banded_solve(bf, col, trans=trans))(cols)
    return jnp.moveaxis(out, 0, -1)  # (B, N, k)


@functools.partial(jax.jit, static_argnames=("p", "q", "equilibrate"))
def cr_banded_periodic_factor(A_banded, p=None, q=None, *, equilibrate=False):
    """Cyclic-reduction factor of a periodic banded matrix.

    Parameters
    ----------
    A_banded : jax.Array, shape (..., p+q+1, N)
    p, q : int, optional
        Lower/upper bandwidth. Default to the symmetric bw = (H - 1) // 2.
    equilibrate : bool
        Row-equilibrate the full periodic system before factoring.

    Returns
    -------
    factors : tuple
        For N > p + q, the 8-tuple (sub, Z_U, Y, Z_Vt, Yt, s, wrap_cols, wrap_rows)
        the non-periodic sub-factors plus the forward/transpose capacitance pieces.
        For N <= p + q (where the wrap corners overlap and the low-rank split is
        invalid) the 2-tuple (lu, piv) of a batched dense LU; cr_banded_periodic_solve
        dispatches on the tuple length.
    """
    *lead, H, N = A_banded.shape
    if p is None and q is None:
        p = q = (H - 1) // 2
    assert p is not None and q is not None, "pass both p and q, or neither"
    assert H == p + q + 1, "storage height must equal p + q + 1"
    B = int(np.prod(lead)) if lead else 1
    A = A_banded.reshape(B, H, N)
    dtype = A.dtype

    if N <= p + q:
        # The rank-(p+q) wrap update needs disjoint top-right and bottom-left
        # indicator rows; they overlap once N <= p + q and the Woodbury correction
        # is then wrong. Fall back to a dense LU exactly as lu_factor_banded_periodic
        # does for n <= p+q. The 2-tuple return signals the dense path to
        # cr_banded_periodic_solve. (N is static, so this is a compile-time branch
        # and large-N factors never carry the dense matrix.)
        A_dense = jax.vmap(lambda M: banded_to_dense(p, q, M))(A)  # (B, N, N)
        return jax.vmap(jax.scipy.linalg.lu_factor)(A_dense)  # (lu, piv)

    # row equilibration of the full periodic system (scales A_band and U alike)
    if equilibrate:
        s = jax.vmap(lambda M: _banded_row_scale(p, q, M, periodic=True))(A)  # (B,N)
    else:
        s = jnp.ones((B, N), dtype)

    A_band, U, VT, wrap_cols, wrap_rows = _cr_wrap_lowrank(A, p, q)
    A_band = jax.vmap(lambda M, sc: _scale_banded_rows(p, q, M, sc, periodic=False))(
        A_band, s
    )
    Us = s[:, :, None] * U[None]  # (B, N, k), row-scaled indicator

    sub = cr_banded_factor(A_band, p, q, equilibrate=False)

    # forward capacitance: C = I + VT @ (M^-1 Us),  Y = C^-1 VT[:, wrap_cols].
    # VT is nonzero only in wrap_cols, so contracting Y against Binvb[wrap_cols]
    # reproduces the full C^-1 VT Binvb (see lu_solve_banded_periodic).
    Z_U = _cr_solve_columns(sub, Us)  # (B, N, k)
    C = jnp.eye(p + q, dtype=dtype)[None] + jnp.einsum("bkn,bnl->bkl", VT, Z_U)
    Y = jnp.linalg.solve(C, VT[:, :, wrap_cols])  # (B, k, len(wrap_cols))

    # transpose capacitance: (diag(s) A_periodic)^T = M^T + V @ Us^T (V = VT^T).
    # The Us wrap values are folded into sel at solve time, so Yt is plain Ct^{-1}.
    V = jnp.swapaxes(VT, -1, -2)  # (B, N, k)
    Z_Vt = _cr_solve_columns(sub, V, trans=True)  # M^{-T} V, (B, N, k)
    Ct = jnp.eye(p + q, dtype=dtype)[None] + jnp.einsum("bnk,bnl->bkl", Us, Z_Vt)
    Yt = jnp.linalg.inv(Ct)  # (B, k, k)

    return sub, Z_U, Y, Z_Vt, Yt, s, wrap_cols, wrap_rows


@functools.partial(jax.jit, static_argnames=("trans",))
def cr_banded_periodic_solve(factors, b, *, trans=False):
    """Solve a periodic banded system from cr_banded_periodic_factor factors.

    Parameters
    ----------
    factors : tuple
        Output of cr_banded_periodic_factor.
    b : jax.Array, shape (..., N)
    trans : bool
        Solve with A^T if True.

    Returns
    -------
    x : jax.Array, shape (..., N)
    """
    *lead, Nin = b.shape
    B = int(np.prod(lead)) if lead else 1
    bflat = b.reshape(B, Nin)

    if len(factors) == 2:
        # dense fallback from cr_banded_periodic_factor (N <= 2*bw); len is static
        lu, piv = factors
        tr = 1 if trans else 0
        x = jax.vmap(lambda a, p_, r: jax.scipy.linalg.lu_solve((a, p_), r, trans=tr))(
            lu, piv, bflat
        )
        return x.reshape(*lead, Nin) if lead else x.reshape(Nin)

    sub, Z_U, Y, Z_Vt, Yt, s, wrap_cols, wrap_rows = factors

    if trans:
        # A^T x = b  =>  x = s * (S^-T b), S = diag(s) A_periodic = M + Us VT
        Mtb = cr_banded_solve(sub, bflat, trans=True).reshape(B, Nin)  # M^-T b
        sel = (s * Mtb)[:, wrap_rows]  # Us^T (M^-T b)
        corr = jnp.einsum("bnk,bk->bn", Z_Vt, jnp.einsum("bkl,bl->bk", Yt, sel))
        x = s * (Mtb - corr)
    else:
        # A x = b  =>  S x = diag(s) b,  x = M^-1(sb) - Z_U (Y (M^-1(sb))[wrap])
        Minvsb = cr_banded_solve(sub, s * bflat).reshape(B, Nin)
        corr = jnp.einsum(
            "bnk,bk->bn", Z_U, jnp.einsum("bkl,bl->bk", Y, Minvsb[:, wrap_cols])
        )
        x = Minvsb - corr

    return x.reshape(*lead, Nin) if lead else x.reshape(Nin)


@functools.partial(jax.jit, static_argnames=("p", "q"))
@functools.partial(jnp.vectorize, signature="(k,n),(n)->(n)", excluded=(0, 1))
def banded_mv(p: int, q: int, A: jax.Array, x: jax.Array) -> jax.Array:
    """Matrix vector product w/ banded matrix.

    Parameters
    ----------
    p, q : int
        Lower and upper bandwidth of A
    A : jax.Array, shape(..., p+q+1, n)
        System matrix in banded storage format.
    x : jax.Array, shape(..., n)
        Vector to multiply

    Returns
    -------
    b : jax.Array, shape(..., n)
        b = A@x
    """
    if A.shape[-1] < (p + q + 1):
        # below isn't correct, just use dense matvec
        return banded_to_dense(p, q, A) @ x
    # Offsets from top row to bottom row: [p, p-1, ..., 0, ..., -q]
    # If p and q were swapped in your specific storage,
    # ensuring p is 'upper' and q is 'lower' here:
    offsets = jnp.arange(q, -p - 1, -1)

    def multiply_row(row_data, offset):
        # 1. Multiply the diagonal row by the vector element-wise
        # 2. Roll the result to align it with the output vector 'b'
        return jnp.roll(row_data * x, -offset)

    # Vectorized across all diagonals
    all_contributions = jax.vmap(multiply_row)(A, offsets)

    return jnp.sum(all_contributions, axis=0)


@functools.partial(jax.jit, static_argnames=["p1", "q1", "p2", "q2"])
@functools.partial(
    jnp.vectorize, signature="(k,n),(l,n)->(m,n),(),()", excluded=(0, 1, 2, 3)
)
def banded_mm(
    p1: int, q1: int, p2: int, q2: int, A: jax.Array, B: jax.Array
) -> tuple[jax.Array, int, int]:
    """Matrix-matrix product w/ banded matrices.

    Parameters
    ----------
    p1, q1 : int
        Lower and upper bandwidth of A
    p2, q2 : int
        Lower and upper bandwidth of B
    A : jax.Array, shape(..., p1+q1+1, n)
        Matrix 1 in banded storage format.
    B : jax.Array, shape(..., p2+q2+1, n)
        Matrix 2 in banded storage format.

    Returns
    -------
    C : jax.Array, shape(..., p1+p2+q1+q2+1, n)
        C = A@B
    p, q : int
        Lower and upper bandwidth of C
    """
    H_A, n = A.shape
    H_B, _ = B.shape
    if n < p1 + q1 + p2 + q2 + 1:
        # below is incorrect, just use dense matmul
        A = banded_to_dense(p1, q1, A)
        B = banded_to_dense(p2, q2, B)
        pc = min(n, p1 + p2)
        qc = min(n, q1 + q2)
        return dense_to_banded(pc, qc, A @ B), pc, qc

    # The output matrix inherently combines the total number of bands
    H_C = H_A + H_B - 1

    # Precompute column indices for the periodic wrap-around.
    # r2_idx represents the row indices of B, j_idx represents the columns.
    r2_idx = jnp.arange(H_B)[:, None]
    j_idx = jnp.arange(n)[None, :]

    # The shift applied to A's columns depends on B's upper bandwidth (q2)
    # and the specific row of B being evaluated (r2).
    col_idx = (j_idx - q2 + r2_idx) % n

    def compute_row(r: jax.Array):
        """Computes the r-th row (diagonal) of the output banded matrix."""
        r2 = jnp.arange(H_B)
        r1 = r - r2

        # Mask out indices where r1 falls outside the valid rows of A
        valid = (r1 >= 0) & (r1 < H_A)
        r1_safe = jnp.where(valid, r1, jnp.array(0))

        # Gather elements from A. col_idx has shape (H_B, n)
        A_vals = A[r1_safe[:, None], col_idx]

        # Element-wise multiply by B and zero out invalid index contributions
        product = jnp.where(valid[:, None], A_vals * B, jnp.array(0.0))

        # Summing over the intermediate dimension (r2) gives the dot product
        return jnp.sum(product, axis=0)

    # Vectorize the computation over every row of the output matrix C
    return jax.vmap(compute_row)(jnp.arange(H_C)), (p1 + p2), (q1 + q2)


@jax.jit
def banded_transpose(p: int, q: int, A: jax.Array) -> tuple[jax.Array, int, int]:
    """Transposes a (periodic) banded matrix in compact format.

    Parameters
    ----------
    p, q : int
        Lower and upper bandwidth of A
    A : jax.Array, shape(..., p+q+1, n)
        Matrix in banded storage format.

    Returns
    -------
    A_T: jax.Array, shape (p + q + 1, n)
        Transpose of A
    p, q : int
        Lower and upper bandwidth of A_T
    """
    H, n = A.shape

    # Set up the grid of output coordinates
    r = jnp.arange(H)[:, None]
    c = jnp.arange(n)[None, :]

    # 1. Flip the rows vertically (H - 1 - r)
    r_A = H - 1 - r

    # 2. Shift the columns horizontally, wrapping around natively with % n
    c_A = (c + r - p) % n

    # Gather elements using advanced indexing
    return A[r_A, c_A], q, p


@jax.jit
def matrix_1norm(A):
    """1-norm ``||A||_1`` (max absolute column sum), per block.

    Works for dense storage ``(..., n, n)`` and banded storage ``(..., p+q+1, n)``:
    in both, matrix column ``j`` is ``A[..., :, j]`` (for banded, the entries of column
    ``j`` are the stored diagonals at column ``j``), so summing ``|.|`` over axis ``-2``
    and maxing over axis ``-1`` gives the maximum absolute column sum.
    """
    return jnp.max(jnp.sum(jnp.abs(A), axis=-2), axis=-1)


def _hager_1norm_est(apply_B, apply_BT, n, lead, dtype, iters):
    """Hager/Higham lower-bound estimate of ``||B||_1`` in a fixed number of iterations.

    Parameters
    ----------
    apply_B, apply_BT : callable
        Map ``(lead..., n) -> (lead..., n)``, applying ``B`` and ``B^T`` per block.
    n : int
        Block dimension.
    lead : tuple
        Batch (block) shape.
    dtype : jnp.dtype
    iters : int
        Number of iterations (LAPACK uses <= 5).
    """
    x = jnp.full(lead + (n,), 1.0 / n, dtype=dtype)

    def body(carry, _):
        x, est = carry
        y = apply_B(x)
        est = jnp.maximum(est, jnp.sum(jnp.abs(y), axis=-1))
        xi = jnp.where(y >= 0, 1.0, -1.0).astype(dtype)
        z = apply_BT(xi)
        j = jnp.argmax(jnp.abs(z), axis=-1)
        x = jax.nn.one_hot(j, n, dtype=dtype)
        return (x, est), None

    (x, est), _ = jax.lax.scan(body, (x, jnp.zeros(lead, dtype)), None, length=iters)

    # b_i = (-1)^i (1 + i/(n-1)) probes cancellation the unit vectors miss
    i = jnp.arange(n, dtype=dtype)
    b = (1.0 + i / max(n - 1, 1)) * (1.0 - 2.0 * (i % 2))
    y = apply_B(jnp.broadcast_to(b, lead + (n,)))
    alt = 2.0 * jnp.sum(jnp.abs(y), axis=-1) / (3.0 * n)
    return jnp.maximum(est, alt)


@functools.partial(jax.jit, static_argnames=["p", "q", "unroll"])
def cond_1norm_banded(p, q, A, lu_factors, *, iters=5, unroll=None):
    """Per-block 1-norm condition estimate for a (non-periodic) banded operator.

    ``||A||_1`` is exact from the banded storage; ``||A^{-1}||_1`` is estimated with a
    fixed-iteration Hager/Higham scheme.

    Parameters
    ----------
    p, q : int
        Lower/upper bandwidth of ``A``.
    A : jax.Array, shape ``(..., p+q+1, n)``
        Original banded-storage matrix (pre-factorization), batched over leading axes.
    lu_factors : tuple
        Factors ``(lu, s)`` from ``lu_factor_banded(p, q, A, ...)``.
    iters : int
        Fixed number of Hager iterations.
    unroll : int or None
        Loop unroll passed to the banded solves.

    Returns
    -------
    cond : jax.Array, shape ``(...)``
        Estimated ``kappa_1`` of each block.
    """
    lead = A.shape[:-2]
    n = A.shape[-1]
    a1 = matrix_1norm(A)

    def apply_B(V):
        return lu_solve_banded(p, q, lu_factors, V, unroll=unroll)

    def apply_BT(V):
        return lu_solve_banded(p, q, lu_factors, V, unroll=unroll, trans=True)

    ainv1 = _hager_1norm_est(apply_B, apply_BT, n, lead, A.dtype, iters)
    return a1 * ainv1


@jax.jit
def cond_1norm_cr(A, cr_factors, *, iters=5):
    """Per-block 1-norm condition estimate for a (non-periodic) banded operator.

    Identical to cond_1norm_banded but drives the Hager/Higham ||A^-1||_1 estimate with
    the cyclic-reduction solves cr_banded_solve instead of the banded LU. ||A||_1
    is exact from the banded storage.

    Parameters
    ----------
    A : jax.Array, shape (..., 2*bw+1, n)
        Original banded-storage matrix (pre-factorization), batched over leading axes.
    cr_factors : tuple
        Factors from cr_banded_factor(A, ...).
    iters : int
        Fixed number of Hager iterations.

    Returns
    -------
    cond : jax.Array, shape (...)
        Estimated ``kappa_1`` of each block.
    """
    lead = A.shape[:-2]
    n = A.shape[-1]
    a1 = matrix_1norm(A)

    def apply_B(V):
        return cr_banded_solve(cr_factors, V)

    def apply_BT(V):
        return cr_banded_solve(cr_factors, V, trans=True)

    ainv1 = _hager_1norm_est(apply_B, apply_BT, n, lead, A.dtype, iters)
    return a1 * ainv1
