"""Generic-ish functions for 1D rootfinding (eg for ambipolar Er)"""

import math
from collections.abc import Callable
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import optimistix
from jaxtyping import Array, PyTree, Scalar
from optimistix import RESULTS, AbstractRootFinder


class _Newton1DStatefullState(eqx.Module):
    y: Scalar
    f: Scalar
    diff: Scalar
    result: RESULTS
    step: Scalar
    aux: PyTree
    oob_count: jax.Array
    clipped: jax.Array
    fprev: Scalar
    xpos: Scalar
    xneg: Scalar
    bisected: jax.Array
    fbest: Scalar
    nstall: jax.Array


class Newton1DStatefull(AbstractRootFinder):
    """Find the root of a 1d function of the form f, new_state = fun(y, old_state)

    Once the evaluated points bracket a root, a step that would leave the bracket is
    replaced by bisection.

    With ``secant=True``, the derivative is estimated from the last two evaluations
    where that is reliable, and computed by forward mode differentiation otherwise.
    """

    ftol: float
    xatol: float
    xrtol: float
    atol: float
    rtol: float
    norm: Callable
    verbose: bool
    kappa: jax.Array
    max_stall: jax.Array
    secant: bool = eqx.field(static=True)

    def __init__(
        self,
        ftol,
        xatol,
        xrtol,
        verbose=False,
        kappa=1e-6,
        max_stall=jnp.inf,
        secant=False,
    ):
        self.ftol = ftol
        self.xatol = xatol
        self.xrtol = xrtol
        self.atol = xatol
        self.rtol = xrtol
        self.norm = optimistix.max_norm
        self.verbose = verbose
        self.kappa = jnp.asarray(kappa)
        self.max_stall = jnp.asarray(max_stall)
        self.secant = secant

    def init(
        self,
        fn,
        y,
        args,
        options,
        f_struct,
        aux_struct,
        tags=frozenset(),
    ):
        """Initialize the solver."""
        del fn, options, tags
        dtype = f_struct.dtype
        assert jax.tree_util.tree_structure(aux_struct) == jax.tree_util.tree_structure(
            args
        )
        return _Newton1DStatefullState(
            y=y,
            f=jnp.array(jnp.inf, dtype=dtype),
            diff=jnp.array(jnp.inf, dtype=dtype),
            result=RESULTS.successful,
            step=jnp.array(0),
            aux=args,
            oob_count=jnp.zeros(2).astype(jnp.int32),
            clipped=jnp.array(False),
            fprev=jnp.array(jnp.inf, dtype=dtype),
            xpos=jnp.array(jnp.nan, dtype=dtype),
            xneg=jnp.array(jnp.nan, dtype=dtype),
            bisected=jnp.array(False),
            fbest=jnp.array(jnp.inf, dtype=dtype),
            nstall=jnp.zeros((), dtype=int),
        )

    def step(
        self,
        fn,
        y: Scalar,
        args: PyTree,
        options: dict[str, Any],
        state: _Newton1DStatefullState,
        tags: frozenset[object] = frozenset(),
    ) -> tuple[Scalar, _Newton1DStatefullState, PyTree]:
        """Take 1 step of the solver to update y and state"""
        del tags, args
        lower = options.get("lower", -jnp.inf)
        upper = options.get("upper", jnp.inf)
        maxstep = options.get("maxstep", jnp.inf)
        roots = options.get("roots", jnp.array([jnp.inf]))
        del options
        # A step that uses up the step budget only records f, so it needs no derivative.
        last = state.step + 1 >= maxstep
        # state.y and state.f are the previous evaluation, and state.fprev the one
        # before it.
        has_prev = jnp.isfinite(state.f) & (state.y != y)
        # A secant through two points is a good estimate of the derivative only while
        # the iteration is converging. It is replaced by the exact derivative at the
        # start, after a step that had to be pulled back into the bounds, and after a
        # step that didn't reduce |f|: the secant then spans a region where the slope
        # changes, and following it can lead the iterates away, most often where two
        # roots are close together.
        progress = jnp.abs(state.f) < jnp.abs(state.fprev)
        use_secant = (
            self.secant & has_prev & ~state.clipped & ~state.bisected & progress
        )

        def exact(y):
            return jax.jvp(
                lambda _y: fn(_y, state.aux), [y], [jnp.ones_like(y)], has_aux=True
            )

        def approximate(y):
            fx, aux = fn(y, state.aux)
            dy = jnp.where(has_prev, y - state.y, 1.0)
            df = jnp.where(has_prev, (fx - state.f) / dy, 0.0)
            return fx, df, aux

        fx, df, aux = jax.lax.cond(use_secant | last, approximate, exact, y)
        # The sign of the derivative sets the step direction while its magnitude is
        # regularized, so a derivative that is exactly zero would otherwise give a
        # step of exactly zero, which the step size test below reads as convergence.
        # Functions that are constant over an interval do occur, for instance a
        # residual normalized by a sum of magnitudes saturates where the terms share
        # a sign, so pick a direction and take the full regularized step, leaving the
        # flat region through the out of bounds handling if it extends to a bound.
        # The newest point on each side of the root: together they bracket it. A point
        # at an already found root is not used, and neither is an interval containing
        # one: deflation cancels a known root only as well as the tolerance it was
        # found with, so a sign changing spike survives there, and bisecting into it
        # walks back to the root already found.
        # Iterates that stop reducing abs(f) are going nowhere: without a bracket to
        # bisect, a step that keeps missing can settle into a cycle and spend the whole
        # budget, which is how a search for a root that isn't there ends up costing as
        # much as one that converges.
        fbest = jnp.minimum(state.fbest, jnp.abs(fx))
        nstall = jnp.where(jnp.abs(fx) < state.fbest, 0, state.nstall + 1)
        at_root = jnp.isclose(y, roots, rtol=self.xrtol, atol=self.xatol).any()
        usable = ~at_root & jnp.isfinite(fx)
        xpos = jnp.where(usable & (fx > 0), y, state.xpos)
        xneg = jnp.where(usable & (fx < 0), y, state.xneg)
        blo = jnp.minimum(xpos, xneg)
        bhi = jnp.maximum(xpos, xneg)
        spans_root = ((roots > blo) & (roots < bhi)).any()
        has_bracket = jnp.isfinite(xpos) & jnp.isfinite(xneg) & ~spans_root
        sign = jnp.where(df == 0, jnp.ones_like(df), jnp.sign(df))
        diff = sign * fx / (jnp.abs(df) + self.kappa)
        new_y = y - diff
        # Once the root is bracketed, a step that leaves the bracket is replaced by its
        # midpoint. Bisection always makes progress, so the iteration can't be led away
        # by a slope that points outside, and the bracket also keeps the iterates within
        # the bounds, leaving the out of bounds handling below for the unbracketed case.
        bisected = has_bracket & ((new_y <= blo) | (new_y >= bhi))
        new_y = cast(jax.Array, jnp.where(bisected, (xpos + xneg) / 2, new_y))
        # The first step that leaves the bounds through a given side is damped to go
        # halfway from the current iterate to that bound. This keeps the Newton
        # direction, which typically overshoots where the function flattens out
        # before a root. If the iterates keep leaving through the same side, the
        # derivative near that bound is pushing outwards, so instead we move the
        # iterates progressively further towards the other bound on each retry to
        # explore the rest of the domain.
        oob_lower = new_y < lower
        oob_upper = new_y > upper
        clipped = oob_lower | oob_upper
        oob = jnp.array([oob_lower, oob_upper])
        oob_count = state.oob_count + oob
        sweep_lower = lower + oob_count[0] * (upper - lower) / (oob_count[0] + 1)
        sweep_upper = upper - oob_count[1] * (upper - lower) / (oob_count[1] + 1)
        new_yc = cast(
            jax.Array,
            jnp.where(
                oob_lower,
                jnp.where(oob_count[0] == 1, y + (lower - y) / 2, sweep_lower),
                new_y,
            ),
        )
        new_yc = cast(
            jax.Array,
            jnp.where(
                oob_upper,
                jnp.where(oob_count[1] == 1, y + (upper - y) / 2, sweep_upper),
                new_yc,
            ),
        )
        diff = y - new_yc
        # without a derivative the step isn't meaningful, so it can't signal convergence
        diff = cast(jax.Array, jnp.where(last & ~use_secant, jnp.inf, diff))
        new_state = _Newton1DStatefullState(
            y=y,
            f=fx,
            diff=diff,
            result=RESULTS.promote(lx.RESULTS.successful),
            step=state.step + 1,
            aux=aux,
            oob_count=oob_count,
            clipped=clipped,
            fprev=state.f,
            xpos=xpos,
            xneg=xneg,
            bisected=bisected,
            fbest=fbest,
            nstall=nstall,
        )
        if self.verbose:
            jax.debug.print(
                "Newton step {i:3d},  x={x: .6e},  xc={xc: .6e},  "
                "df={df: .6e},  f={f: .6e},  oob={oobl:3d},{oobu:3d}",
                i=state.step,
                xc=new_yc,
                x=new_y,
                df=df,
                f=fx,
                oobl=oob_count[0],
                oobu=oob_count[1],
            )
        return new_yc, new_state, aux

    def terminate(
        self,
        fn,
        y: PyTree[Array],
        args: PyTree,
        options: dict[str, Any],
        state: _Newton1DStatefullState,
        tags: frozenset[object] = frozenset(),
    ):
        """Check if we should stop iterating."""
        del fn, args, tags
        # A budget below the maximum number of steps is used to sample a point without
        # committing to a full search from it.
        maxstep = options.get("maxstep", jnp.inf)
        # Compare `f_val` against 0, not against some `f_prev`. This is because
        # we're doing a root-find and know that we're aiming to get close to zero.
        # Note that this does mean that the `rtol` is ignored in f-space, and only
        # `atol` matters.
        y_scale = self.xatol + self.xrtol * jnp.abs(y)
        f_scale = self.ftol
        y_converged = (jnp.abs(state.diff) < y_scale) & ~state.clipped
        f_converged = jnp.abs(state.f) < f_scale
        terminate = y_converged | f_converged

        # Repeatedly stepping out of bounds means there is likely no root in the
        # bounds reachable from here, so give up early rather than bouncing around.
        # A bracketed search can always fall back on bisection, so only the step budget
        # stops it.
        roots = options.get("roots", jnp.array([jnp.inf]))
        blo = jnp.minimum(state.xpos, state.xneg)
        bhi = jnp.maximum(state.xpos, state.xneg)
        has_bracket = (
            jnp.isfinite(blo)
            & jnp.isfinite(bhi)
            & ~((roots > blo) & (roots < bhi)).any()
        )
        diverged = ((state.nstall > self.max_stall) & ~has_bracket) | (
            state.step >= maxstep
        )
        terminate_result = RESULTS.where(
            diverged & ~(y_converged | f_converged),
            RESULTS.nonlinear_divergence,
            RESULTS.successful,
        )
        linsolve_fail = state.result != RESULTS.successful
        result = RESULTS.where(linsolve_fail, state.result, terminate_result)
        terminate = linsolve_fail | terminate | diverged
        return terminate, result

    def postprocess(
        self,
        fn,
        y: PyTree[Array],
        aux: PyTree,
        args: PyTree,
        options: dict[str, Any],
        state: _Newton1DStatefullState,
        tags: frozenset[object],
        result: RESULTS,
    ) -> tuple[PyTree[Array], PyTree, dict[str, Any]]:
        """Do any postprocessing on y, aux."""
        del fn, y, aux, args, options, tags, result
        # The last function value and aux were computed at state.y, before the final
        # update. Return that point so that y, f and aux are all consistent.
        return state.y, state.aux, {}


class _DeflatedFun1D(eqx.Module):
    fn: Callable
    roots: jax.Array
    length: jax.Array

    def regularizer(self, x: jax.Array):
        # Shifted deflation operator, prod_i (L / (x - r_i) + 1). Distances are
        # measured relative to a length scale L of the search domain, so that away
        # from known roots the operator is O(1) regardless of the units of x and the
        # deflated function keeps roughly the magnitude of the original, rather than
        # being driven towards zero (which creates spurious roots) or blowing up.
        # The signed distance is used (rather than |x - r_i| as is common for systems)
        # so that the sign change of the operator cancels the sign change of f at a
        # simple root, keeping the deflated function continuous there. Otherwise it
        # has a jump at each known root that Newton iterations can't cross. The only
        # zero introduced is at x = r_i - L, which is outside the domain when L is the
        # domain width.
        dx = x - self.roots
        mask = jnp.isfinite(dx)
        # evaluating exactly at a known root would give 0 * inf
        tiny = jnp.finfo(dx.dtype).eps * self.length
        dx = jnp.where(mask, jnp.where(dx == 0, tiny, dx), 1.0)
        y: jax.Array = jnp.where(mask, self.length / dx + 1, 1.0)
        return jnp.prod(y)

    def __call__(self, x, *args, **kwargs):
        f, aux = self.fn(x, *args, **kwargs)
        r = self.regularizer(x)
        return r * f, aux


def _insert_history(hx, hf, x, f):
    """Insert (x, f) into sorted history arrays, dropping the least useful point.

    Empty slots are marked by hx = inf. When full, the point dropped is preferably an
    interior point with the same sign as both neighbors (it doesn't bound a sign
    change), with the smallest spacing to its neighbors.
    """
    size = hx.size
    skip = jnp.any(hx == x) | ~jnp.isfinite(f) | ~jnp.isfinite(x)
    ax = jnp.append(hx, x)
    af = jnp.append(hf, f)
    order = jnp.argsort(cast(jax.Array, ax))
    ax, af = cast(jax.Array, ax)[order], cast(jax.Array, af)[order]
    valid = jnp.isfinite(ax)
    idx = jnp.arange(size + 1)
    nvalid = valid.sum()
    interior = (idx > 0) & (idx < nvalid - 1)
    sign = jnp.sign(af)
    redundant = interior & (jnp.roll(sign, 1) == sign) & (jnp.roll(sign, -1) == sign)
    # spacing is only meaningful for interior points, whose neighbors are both valid
    safe_x = jnp.where(valid, ax, 0.0)
    spacing = jnp.minimum(safe_x - jnp.roll(safe_x, 1), jnp.roll(safe_x, -1) - safe_x)
    span = jnp.where(valid, ax, -jnp.inf).max() - jnp.where(valid, ax, jnp.inf).min()
    score = jnp.where(
        ~valid,
        -jnp.inf,
        jnp.where(
            interior,
            jnp.where(redundant, spacing, spacing + 2 * span),
            jnp.inf,
        ),
    )
    drop = jnp.argmin(cast(jax.Array, score))
    take = jnp.arange(size)
    take = jnp.where(take >= drop, take + 1, take)
    return jnp.where(skip, hx, ax[take]), jnp.where(skip, hf, af[take])


# When searching for roots we make a few related assumptions:
# 1. if the user knows where roots are, that information is supplied either as guesses
# or bounds, and we likely won't ever need to resort to blind search.
# 2. Otherwise, the user sets the bounds generously, so that roots are clustered
# relative to the bounds.
# Therefore, when searching blind for a root or sign change, we bias samples towards
# already found roots or the initial guess, while still trying to bisect the largest
# unexplored interval to find sign changes. We use an arcsinh measure, which is linear
# within _SAMPLE_SCALE of the guess/found root (as a fraction of the width of the
# domain) and logarithmic beyond. We also take a mix of the arcsinh distance and the
# standard linear distance according to _SAMPLE_MIX, which keeps the whole domain
# covered, as opposed to arcsinh, which packs samples too strongly towards the guess.
_SAMPLE_SCALE = 1e-3
_SAMPLE_MIX = 0.5


def _sample_coordinate(x, center, length):
    """Coordinate in which intervals are compared when choosing where to sample."""
    d = x - center
    geometric = jnp.arcsinh(d / (_SAMPLE_SCALE * length)) / jnp.arcsinh(
        0.5 / _SAMPLE_SCALE
    )
    return _SAMPLE_MIX * d / length + (1 - _SAMPLE_MIX) * geometric


def _widest_gap(hx, lower, upper, center, length):
    """Midpoint of the widest interval between recorded points, bounds included.

    Sign changes can only reveal an odd number of roots, so a pair of roots close
    together is invisible until a point is recorded between them. Splitting the widest
    unexplored interval, measured in a coordinate that is denser towards ``center``,
    covers the domain in few evaluations while resolving the neighborhood of the center
    most finely.
    """
    xs = jnp.concatenate([hx, jnp.stack([lower, upper])])
    xs = jnp.sort(jnp.where(jnp.isfinite(xs), xs, jnp.inf))
    u = _sample_coordinate(xs, center, length)
    gaps = jnp.diff(u)
    gaps = jnp.where(jnp.isfinite(gaps), gaps, -jnp.inf)
    j = jnp.argmax(cast(jax.Array, gaps))
    # the coordinate is monotonic but not invertible in closed form, so bisect for the
    # point at the middle of the interval in it
    target = (u[j] + u[j + 1]) / 2

    def bisect(_, ab):
        a, b = ab
        m = (a + b) / 2
        below = _sample_coordinate(m, center, length) < target
        return jnp.where(below, m, a), jnp.where(below, b, m)

    a, b = jax.lax.fori_loop(0, 60, bisect, (xs[j], xs[j + 1]))
    return (a + b) / 2


def _best_point(hx, hf, roots, ftol, xrtol, xatol):
    """Recorded point with the smallest abs(f) that isn't at an already found root.

    Where no sign change points at a root, the closest approach to zero recorded so far
    is the best place to search from: it is the one point known to be near a root.
    """
    at_root = jnp.isclose(hx[:, None], roots[None, :], rtol=xrtol, atol=xatol).any(
        axis=1
    )
    usable = jnp.isfinite(hx) & (jnp.abs(hf) >= ftol) & ~at_root
    score = jnp.where(usable, jnp.abs(hf), jnp.inf)
    return hx[jnp.argmin(cast(jax.Array, score))], usable.any()


def _find_bracket(hx, hf, roots, ftol, xrtol, xatol):
    """Find the narrowest interval of sorted history containing an unfound root.

    An interval between adjacent points contains an odd number of unfound roots if
    the sign change of f across it isn't accounted for by the known roots inside it.
    Points with abs(f) < ftol are not used, since their sign is unreliable, and
    neither are points at an already found root: f there is only zero to the tolerance
    of the search, so its sign is arbitrary, and an interval ending at one would
    otherwise look like it held a sign change that no known root explains.
    """
    at_root = jnp.isclose(hx[:, None], roots[None, :], rtol=xrtol, atol=xatol).any(
        axis=1
    )
    usable = jnp.isfinite(hx) & (jnp.abs(hf) >= ftol) & ~at_root
    # compress usable points to the front, keeping them sorted
    order = jnp.argsort(cast(jax.Array, jnp.where(usable, hx, jnp.inf)))
    px, pf, pu = hx[order], hf[order], usable[order]
    a, b, fa, fb = px[:-1], px[1:], pf[:-1], pf[1:]
    valid = pu[:-1] & pu[1:]
    known = jnp.isfinite(roots)
    inside = (
        known[None, :] & (roots[None, :] > a[:, None]) & (roots[None, :] < b[:, None])
    )
    parity = jnp.where(inside.sum(axis=1) % 2 == 0, 1.0, -1.0)
    has_root = valid & (jnp.sign(fa) * jnp.sign(fb) * parity < 0)
    j = jnp.argmin(cast(jax.Array, jnp.where(has_root, b - a, jnp.inf)))
    aj, bj, faj, fbj = a[j], b[j], fa[j], fb[j]
    width = bj - aj
    no_known = inside[j].sum() == 0
    safe_df = jnp.where(fbj != faj, fbj - faj, 1.0)
    falsi = jnp.clip(aj - faj * width / safe_df, aj + 0.1 * width, bj - 0.1 * width)
    start = jnp.where(no_known, falsi, (aj + bj) / 2)
    return has_root.any(), cast(jax.Array, start), aj, bj


@eqx.filter_jit
def deflated_root_scalar(
    fun,
    x0,
    num_roots,
    args=(),
    bounds=(-jnp.inf, jnp.inf),
    ftol=jnp.array(1e-4),
    xatol=jnp.array(0.0),
    xrtol=jnp.array(1e-6),
    maxiter=20,
    max_stall=3,
    probe_steps=1,
    interior_samples=6,
    best_searches=2,
    history_size=None,
    method="secant",
    carry_state=False,
    full_output=False,
    state_filter=None,
    final_state_filter=None,
    verbose: bool | int = False,
):
    """Find multiple roots x where fun(x, args) == 0.

    Roots are found one at a time by a Newton type method, using deflation to avoid
    converging to already found roots. The first searches start from the given guesses,
    one each. The points where fun is evaluated are recorded, and when they show a sign
    change that isn't explained by the known roots, the next search is started inside
    that interval and restricted to it. When no sign change is left to follow, each of
    the bounds in turn is sampled to look for one, rather than searched from, and then
    searched from. A sign change only reveals an odd number of roots, so what can be
    left is a pair that none of the recorded points separates: the widest unexplored
    intervals are then sampled in turn to split it, and finally the recorded point that
    came closest to zero is searched from. The search stops when num_roots roots are
    found, or when all of that is exhausted.

    The function is assumed to be stateful, with the state returned as a second
    output, eg
    f, new_state = fun(x, old_state)

    Parameters
    ----------
    fun : callable
        Function to find the root of. Should have a signature of the form
        fun(x, args)- > float, aux.
    x0 : float or array of float
        Initial guesses, one per search. Searches beyond the number of guesses given
        start from a sign change in the recorded values, or from a bound.
    num_roots : int
        Number of roots to find.
    args : tuple, optional
        Initial state to pass to fun.
    bounds : tuple of float, optional
        Lower and upper bounds for the search.
    ftol : float, optional
        Absolute stopping tolerance on f. Stops when abs(fun(x)) < ftol.
    xatol : float, optional
        Absolute stopping tolerance on change in x. Stops when abs(dx) < xatol.
    xrtol : float, optional
        Relative stopping tolerance on change in x. Stops when abs(dx) < xrtol * abs(x).
    maxiter : int > 0, optional
        Maximum number of iterations per search.
    max_stall : int, optional
        A search is stopped as unsuccessful once this many consecutive iterations fail
        to reduce abs(f) below the smallest value it has reached, which covers both
        iterates that settle into a cycle and iterates pushed against a bound. A search
        whose iterates bracket a root is never stopped this way, since it can always
        fall back on bisection.
    probe_steps : int, optional
        Number of iterations allowed when sampling a bound, which is done to look for
        a sign change rather than to converge to a root.
    interior_samples : int, optional
        Number of points sampled inside the bounds, one per search, once the guesses,
        the sign changes and both bounds are exhausted. Each splits the widest interval
        not yet explored, which is the only way to find a pair of roots that no sign
        change points at. Intervals are measured on a scale that is partly logarithmic
        in the distance from the first guess, so the samples concentrate towards it
        while still covering the whole domain, which suits roots that are close
        together compared to the bounds.
    best_searches : int, optional
        Number of searches started from the recorded point with the smallest abs(f),
        run once the interior samples are used up.
    history_size : int, optional
        Number of evaluated points kept for detecting sign changes. Defaults to enough
        to keep every point evaluated.
    method : {"secant", "newton"}, optional
        How the derivative of fun is found at each iteration. "newton" differentiates
        fun in forward mode at every iteration. "secant" estimates it from the last
        two evaluations while the iteration is making progress, and differentiates fun
        otherwise. It usually needs a similar number of iterations with far fewer
        derivatives, but is less reliable at finding roots that are close together.
    carry_state : bool, optional
        If False, each search starts from ``args``. If True, each search starts from
        the state returned by the previous search, so that information accumulated in
        the state, such as a warm start for an iterative solver, carries over.
    full_output : bool, optional
        If True, also return additional information about the search.
    state_filter : callable, optional
        Function applied to the state returned by fun before it is stored in the
        output, such as to keep only the parts of a large state that are needed
        afterwards. One filtered state is stored for each root, so what it keeps
        costs memory in proportion to ``num_roots``. Default stores the whole state.
    final_state_filter : callable, optional
        Function applied to the last state of the search before it is returned. Only
        one copy of this state is kept, so it can retain parts too large to store for
        every root. Defaults to ``state_filter``.
    verbose : bool, optional
        Whether to print iteration info.

    Returns
    -------
    xk : jax.Array, shape (num_roots,)
        Roots, in the order they were found. Missing roots are set to jnp.inf.
    info : tuple
        Only returned if full_output is True. Contains the number of searches, and for
        each root the success flag, residual of fun at xk, number of iterations, and
        the state returned by fun at xk, passed through ``state_filter``. The last
        element is a tuple containing, for each search (up to ``num_roots + len(x0) +
        4 + interior_samples + best_searches``), whether the search was run, and the
        state the next search would start from, passed through ``final_state_filter``.
        With
        ``carry_state``, that is the state returned by the last evaluation of fun.

    """
    if method not in ("secant", "newton"):
        raise ValueError(f"method must be 'secant' or 'newton', got '{method}'")
    dtype = jnp.asarray(x0, dtype=float).dtype
    starts = jnp.atleast_1d(jnp.asarray(x0, dtype=dtype))
    nguess = starts.size
    lower = jnp.asarray(bounds[0], dtype=dtype)
    upper = jnp.asarray(bounds[1], dtype=dtype)
    width = upper - lower
    length = jnp.where(jnp.isfinite(width), width, 1.0)
    # Searches that only sample a bound don't find roots, so they get their own budget.
    # Guesses likewise: several of them can lead to the same root, and the fallback
    # still needs its full budget afterwards to reach the roots they missed.
    max_searches = num_roots + nguess + 4 + interior_samples + best_searches
    if history_size is None:
        # each search evaluates at most maxiter points in each of its two phases
        history_size = max_searches * 2 * (maxiter + 1)
    center = jnp.clip(starts[0], lower, upper)

    def recorded_fun(x, state):
        user_state, (hx, hf) = state
        f, user_aux = fun(x, user_state)
        hx, hf = _insert_history(
            hx, hf, jax.lax.stop_gradient(x), jax.lax.stop_gradient(f)
        )
        return f, (user_aux, (hx, hf))

    def _invalid(x, n):
        # inf has no integer representation, so integer leaves are filled with zero
        fill = jnp.inf if jnp.issubdtype(x.dtype, jnp.inexact) else 0
        return jnp.repeat(jnp.full_like(x, fill)[None], n, axis=0)

    if state_filter is None:
        state_filter = lambda state: state  # noqa: E731
    if final_state_filter is None:
        final_state_filter = state_filter

    _, aux_struct = jax.eval_shape(fun, starts[0], args)
    filtered_struct = jax.eval_shape(state_filter, aux_struct)
    xs = jnp.full(num_roots, jnp.inf, dtype=dtype)
    fs = jnp.full(num_roots, jnp.inf, dtype=dtype)
    ks = jnp.zeros(num_roots, dtype=int)
    auxs = jax.tree.map(lambda x: _invalid(x, num_roots), filtered_struct)
    searched = jnp.zeros(max_searches, dtype=bool)
    history = (
        jnp.full(history_size, jnp.inf, dtype=dtype),
        jnp.full(history_size, jnp.nan, dtype=dtype),
    )

    solver = Newton1DStatefull(
        ftol,
        xatol,
        xrtol,
        verbose=verbose > 1,
        kappa=1e-6,
        max_stall=max_stall,
        secant=method == "secant",
    )

    def phase(carry, inputs):
        # One Newton solve of fun deflated by the given roots, skipped if the previous
        # phase failed. Deflating by all-inf roots gives the original function.
        x, f, aux, k, ok, diff = carry
        i, p, roots, lo, hi, budget = inputs
        deflated_fun = _DeflatedFun1D(recorded_fun, roots, length)

        # A phase is skipped by giving it no step budget, so the search stops before
        # evaluating fun and returns x and aux as they were. Skipping it with lax.cond
        # instead would pass aux through a branch that returns it unchanged, and XLA
        # may then keep a separate copy of aux for the whole search (it does on GPU),
        # which for a large state such as a Krylov subspace is expensive.
        sol = optimistix.root_find(
            deflated_fun,
            solver,
            y0=x,
            has_aux=True,
            args=aux,
            options={
                "lower": lo,
                "upper": hi,
                "maxstep": jnp.where(ok, budget, 0),
                "roots": roots,
            },
            throw=False,
            max_steps=maxiter,
        )
        x = sol.value
        f = jnp.where(ok, sol.state.f / deflated_fun.regularizer(sol.value), f)
        aux = sol.state.aux
        k = k + sol.stats["num_steps"].astype(k.dtype)
        diff = jnp.where(ok, sol.state.diff, diff)
        ok = ok & (sol.result == RESULTS.successful)
        if verbose > 1:
            jax.debug.print(
                "Search {i:3d}, phase {p:1d}, x={x: .4e}, f={f: .4e}, steps={k:3d}",
                i=i,
                p=p,
                x=x,
                f=f,
                k=k,
                ordered=True,
            )
        return (x, f, aux, k, ok, diff), None

    def condfun(state):
        i, nfound, xs, fs, ks, auxs, history, probed, tried, failed, bracket = state[
            :11
        ]
        nscan, nbest = state[13], state[14]
        exhausted = (
            failed
            & ~bracket
            & probed.all()
            & tried.all()
            & (nscan >= interior_samples)
            & (nbest >= best_searches)
            & (i >= nguess)
        )
        return (i < max_searches) & (nfound < num_roots) & ~exhausted

    def bodyfun(state):
        (
            i,
            nfound,
            xs,
            fs,
            ks,
            auxs,
            history,
            probed,
            tried,
            _,
            _,
            searched,
            search_args,
            nscan,
            nbest,
        ) = state
        has_bracket, bracket_start, bracket_lo, bracket_hi = _find_bracket(
            history[0], history[1], xs, ftol, xrtol, xatol
        )
        # The supplied guesses are used first, one per search. They carry information
        # the search cannot derive for itself, so they come before the bracket that
        # the recorded values may already show.
        use_guess = i < nguess
        # Without a sign change to follow, each bound is first sampled with a small
        # step budget: that records f there, which is often all that is needed to
        # bracket a root, and costs a fraction of a search that has nothing to
        # converge to. A sign change can only reveal an odd number of roots though, so
        # a bound whose sample brackets nothing is searched from afterwards, which is
        # the only way to reach a pair of roots that the recorded signs can't see.
        loose = ~use_guess & ~has_bracket
        use_bracket = ~use_guess & has_bracket
        probe_lower = loose & ~probed[0]
        probe_upper = loose & probed[0] & ~probed[1]
        probing = probe_lower | probe_upper
        use_lower = loose & ~probing & ~tried[0]
        use_upper = loose & ~probing & tried[0] & ~tried[1]
        # Once both bounds have been searched from, what is left is a root pair that no
        # sign change can point at. Splitting the widest unexplored interval records a
        # point inside it, which brackets both of its roots, and costs one evaluation
        # rather than a whole search.
        sampling = loose & ~probing & tried.all() & (nscan < interior_samples)
        # With the domain sampled and still no sign change to follow, the recorded point
        # that came closest to zero is the one place known to be near a root, so it is
        # the best start left for a full search.
        best_start, have_best = _best_point(
            history[0], history[1], xs, ftol, xrtol, xatol
        )
        from_best = (
            loose
            & ~probing
            & ~sampling
            & tried.all()
            & have_best
            & (nbest < best_searches)
        )
        at_lower = probe_lower | use_lower
        at_upper = probe_upper | use_upper
        guess = starts[jnp.clip(i, 0, nguess - 1)]
        # the cases are mutually exclusive, so these are alternatives, not overrides
        start = cast(jax.Array, guess)
        start = cast(jax.Array, jnp.where(from_best, best_start, start))
        gap = _widest_gap(history[0], lower, upper, center, length)
        start = cast(jax.Array, jnp.where(sampling, gap, start))
        start = cast(jax.Array, jnp.where(at_upper, upper, start))
        start = cast(jax.Array, jnp.where(at_lower, lower, start))
        start = cast(jax.Array, jnp.where(use_bracket, bracket_start, start))
        lo = cast(jax.Array, jnp.where(use_bracket, bracket_lo, lower))
        hi = cast(jax.Array, jnp.where(use_bracket, bracket_hi, upper))
        probed = probed | jnp.array([probe_lower, probe_upper])
        tried = tried | jnp.array([use_lower, use_upper])
        budget = jnp.where(probing | sampling, probe_steps, maxiter)

        # Once deflation finds a root we use that as a warm start for a search with
        # the un-deflated function, to avoid returning spurious roots created by
        # deflation. Both phases run through a single scan so that fun is only traced
        # (and compiled) once. First pass deflates out found roots, second pass deflates
        # inf roots (ie, no deflation)
        roots = jnp.stack([xs, jnp.full_like(xs, jnp.inf)])
        carry = (
            start,
            jnp.asarray(jnp.inf, dtype=dtype),
            (search_args, history),
            jnp.zeros((), dtype=ks.dtype),
            jnp.array(True),
            jnp.asarray(jnp.inf, dtype=dtype),
        )
        (x, f, (aux, history), k, ok, diff), _ = jax.lax.scan(
            phase,
            carry,
            (
                jnp.full(2, i),
                jnp.arange(2),
                roots,
                jnp.full(2, lo),
                jnp.full(2, hi),
                jnp.full(2, budget),
            ),
        )

        # if we converged to a previously found root we consider that a failure.
        # Usually this means deflation found a spurious root, and the refinement
        # brought us to one we've already seen. Convergence can stop on the function
        # value alone, before the step shrinks to xrtol, so two searches landing on
        # the same root can differ in x by as much as ftol divided by the local
        # slope, which the last step and function value of the refinement estimate.
        slope = jnp.abs(f) / jnp.maximum(jnp.abs(diff), jnp.finfo(dtype).tiny)
        dedup_atol = xatol + 3 * ftol / jnp.maximum(slope, jnp.finfo(dtype).tiny)
        status = (
            ok & ~jnp.isclose(cast(jax.Array, x), xs, rtol=xrtol, atol=dedup_atol).any()
        )

        xs = jnp.where(status, xs.at[nfound].set(x), xs)
        fs = jnp.where(status, fs.at[nfound].set(f), fs)
        ks = jnp.where(status, ks.at[nfound].set(k), ks)
        auxs = jax.tree.map(
            lambda x, y: jnp.where(status, x.at[nfound].set(y), x),
            auxs,
            state_filter(aux),
        )
        searched = searched.at[i].set(True)
        if verbose:
            jax.debug.print(
                "Search {i:3d}: start={x0: .4e}, bounds=({lo: .4e},{hi: .4e}), "
                "success={s}, x={x: .4e}, f={f: .4e}, steps={k:3d}",
                i=i,
                x0=start,
                lo=lo,
                hi=hi,
                s=status,
                x=x,
                f=f,
                k=k,
                ordered=True,
            )
        has_bracket, *_ = _find_bracket(history[0], history[1], xs, ftol, xrtol, xatol)
        return (
            i + 1,
            nfound + status,
            xs,
            fs,
            ks,
            auxs,
            history,
            probed,
            tried,
            ~status,
            has_bracket,
            searched,
            aux if carry_state else search_args,
            nscan + sampling,
            nbest + from_best,
        )

    # bounds that are infinite can't be used as starting points
    tried = ~jnp.isfinite(jnp.array([lower, upper]))
    state = (
        0,
        0,
        xs,
        fs,
        ks,
        auxs,
        history,
        tried,
        tried,
        jnp.array(False),
        jnp.array(False),
        searched,
        args,
        jnp.array(0),
        jnp.array(0),
    )
    state = eqx.internal.while_loop(
        condfun, bodyfun, state, max_steps=max_searches, kind="bounded"
    )
    i, _, xs, fs, ks, auxs, *_, searched, final_state, _, _ = state
    if full_output:
        final_state = final_state_filter(final_state)
        return xs, (i, jnp.isfinite(xs), fs, ks, auxs, (searched, final_state))

    return xs


# Settings of the AAA root finder. Positions are measured in a coordinate t in [-1, 1],
# uniform in asinh(x / s), where s is _AAA_SCALE times the largest bound. Structure in
# the radial current scales with its distance from Er = 0 where the ExB drift vanishes,
# so this resolves that region finely with bounds much wider than the roots' spread.
_AAA_SCALE = 1e-3
# Number of points of the uniform grid in t on which the model is searched for zeros,
# poles and dips. Its cells, 2 / (_AAA_GRID_SIZE - 1) wide, set the narrowest feature of
# the model that can be seen.
_AAA_GRID_SIZE = 2048
# The fit only has to be as accurate as a converged sample is close to zero, and must
# not follow noise below that level, so the tolerance of the fit is a multiple of ftol.
_AAA_FIT_FACTOR = 3.0
# A model that predicts a new sample within this relative error is considered correct.
_AAA_MODEL_RTOL = 0.3
# Dips of the model smaller than this fraction of the largest |f| may hide a root pair.
_AAA_NEAR_MISS = 0.1
# Converged samples closer than this are the same root. Distances in t are a fixed
# fraction of the search interval in the warped coordinate, so this is a relative
# distance in x away from x = 0 (about 1.5% of |x|) and an absolute one close to it
# (about 1.5e-5 times the larger bound). Two roots that are closer than this, as when a
# pair is about to merge, are not told apart.
_AAA_ROOT_DIST = 2e-3
# Sign changes narrower than this in t have nothing left to resolve. It is far below
# the width that a tolerance ftol on a residual of order one can resolve, so that ftol
# is what limits the search.
_AAA_MIN_WIDTH = 2e-8
# Bisection steps that locate a zero of the model within a grid cell to _AAA_MIN_WIDTH.
_AAA_BISECTIONS = math.ceil(math.log2(2 / (_AAA_GRID_SIZE - 1) / _AAA_MIN_WIDTH))
# Regularizes the gap score so that small |f| at the ends of a gap doesn't dominate it.
_AAA_GAP_FLOOR = 0.1
# A model zero with a pole closer than this is a Froissart doublet, an artifact of the
# fit rather than a feature of the function.
_AAA_DOUBLET_DIST = 1e-3
# Priorities of the candidates for the next sample, highest first.
_AAA_P_EXPLORE, _AAA_P_BRACKET, _AAA_P_ZERO, _AAA_P_DIP = 4.0, 3.0, 2.0, 1.0


def _rational_eval(y, t, f, w, S):
    """Barycentric rational with support t[S], values f[S], weights w[S], at y."""
    d = y[..., None] - t
    exact = (d == 0) & S
    C = jnp.where(S & ~exact, 1 / jnp.where(S & ~exact, d, 1.0), 0.0)
    num = C @ (w * f)
    den = C @ w
    r = num / jnp.where(den == 0, 1.0, den)
    fe = jnp.sum(jnp.where(exact, f, 0.0), axis=-1)
    return jnp.where(exact.any(axis=-1), fe, r)


def _aaa_fit(t, f, valid, tol):
    """Greedy AAA fit of the valid entries of (t, f).

    Returns the support mask and the weights, which are zero off the support. Stops when
    the error at the samples off the support is below tol, or the least squares problem
    would no longer be overdetermined, which keeps the support to at most half the
    samples.
    """
    # The fit can have poles between the samples. Excluding them, by returning the last
    # iterate of the greedy fit without one, makes the model a worse predictor of the
    # function, since an iterate that has no poles fits the samples less well and what
    # the model gets wrong is then searched for in vain. The poles are dealt with where
    # the model is used, by discarding the zeros that sit next to one.
    dt = t[:, None] - t[None, :]
    df = f[:, None] - f[None, :]
    L = df / jnp.where(dt == 0, 1.0, dt)
    mean = jnp.sum(jnp.where(valid, f, 0.0)) / jnp.maximum(valid.sum(), 1)

    def cond(carry):
        return carry[3]

    def body(carry):
        S, w, R, _ = carry
        err = jnp.where(valid & ~S, jnp.abs(f - R), -1.0)
        j = jnp.argmax(cast(jax.Array, err))
        Sn = S.at[j].set(True)
        rows = valid & ~Sn
        accept = (err[j] > tol) & (rows.sum() >= Sn.sum())
        A = jnp.where(rows[:, None] & Sn[None, :], L, 0.0)
        # Columns off the support get a singular value above every one of the support
        # block, so that the smallest singular vector lies on the support.
        lam = jnp.linalg.norm(A) + 1.0
        Aaug = jnp.concatenate([A, jnp.diag(jnp.where(Sn, 0.0, lam))], axis=0)
        _, _, Vh = jnp.linalg.svd(Aaug, full_matrices=False)
        wn = jnp.where(Sn, Vh[-1], 0.0)
        Rn = _rational_eval(t, t, f, wn, Sn)
        S, w, R = jax.tree.map(
            lambda a, b: jnp.where(accept, a, b), (Sn, wn, Rn), (S, w, R)
        )
        return S, w, R, accept

    N = t.shape[0]
    init = (jnp.zeros(N, bool), jnp.zeros(N), jnp.full(N, mean), jnp.array(True))
    S, w, _, _ = jax.lax.while_loop(cond, body, init)
    return S, w


def _model_features(tg, rg, model):
    """Zeros and dips of a model with values rg on the uniform grid tg.

    Zeros are sign changes that aren't poles, located by bisection. Dips are local
    minima of the absolute value that don't reach zero, along with the width of the
    pair of complex zeros they stand for.
    """
    fa = rg[:-1]
    cross = rg[:-1] * rg[1:] < 0

    # The zeros are located by bisection on the model rather than from the eigenvalues
    # of the barycentric form. This stays on the accelerator for the whole search,
    # where a nonsymmetric eigenvalue problem is solved on the host, and costs
    # negligibly compared to one evaluation of the function being searched.

    def step(_, ab):
        a, b, fa = ab
        m = 0.5 * (a + b)
        fm = model(m)
        left = fa * fm <= 0
        return jnp.where(left, a, m), jnp.where(left, m, b), jnp.where(left, fa, fm)

    a, b, _ = jax.lax.fori_loop(0, _AAA_BISECTIONS, step, (tg[:-1], tg[1:], fa))
    z = 0.5 * (a + b)
    # through a zero the magnitude shrinks towards the crossing, through a pole it grows
    is_zero = cross & (
        jnp.abs(model(z)) <= jnp.minimum(jnp.abs(rg[:-1]), jnp.abs(rg[1:]))
    )
    ar = jnp.abs(rg)
    r0, r1, r2 = rg[:-2], rg[1:-1], rg[2:]
    # A dip is a grid minimum of |r| that doesn't cross zero, which is how a pair of
    # roots too close to separate looks to the model. The dip is located by a parabola
    # through the minimum and its two neighbours, with vertex xd and value rd. Lowering
    # the vertex to zero would give zeros at xd +- half, the half width of the pair the
    # dip may hide.
    dip = (ar[1:-1] < ar[:-2]) & (ar[1:-1] <= ar[2:]) & (r0 * r1 > 0) & (r1 * r2 > 0)
    h = tg[1] - tg[0]
    c2 = (r0 - 2 * r1 + r2) / h**2
    c1 = (r2 - r0) / (2 * h)
    off = jnp.clip(-c1 / jnp.where(c2 == 0, 1.0, c2), -h, h)
    xd = tg[1:-1] + off
    rd = r1 + c1 * off + 0.5 * c2 * off**2
    half = jnp.sqrt(jnp.abs(2 * rd / jnp.where(c2 == 0, 1e-300, c2)))
    return z, is_zero, xd, rd, half, dip


def _aaa_candidates(t, F, valid, bad, trusted, ftol, tgrid):
    """Fit the samples and rate every point worth sampling next.

    Returns the model, the candidate points and their priorities, with zero for a
    candidate that isn't needed.
    """
    nmax, ngrid = t.size, tgrid.size
    ttol, cdist = _AAA_MIN_WIDTH, _AAA_ROOT_DIST
    Fmax = jnp.max(jnp.where(valid, jnp.abs(F), 0.0))
    fs = jnp.maximum(Fmax, ftol)
    S, w = _aaa_fit(t, F / fs, valid, _AAA_FIT_FACTOR * ftol / fs)

    def model(y):
        return fs * _rational_eval(y, t, F / fs, w, S)

    rg = model(tgrid)
    z, is_zero, xd, rd, half, dip = _model_features(tgrid, rg, model)
    # a pole is a sign change that isn't a zero, or a value well above anything sampled,
    # which is what a complex pole close to the real axis looks like
    polecell = (rg[:-1] * rg[1:] < 0) & ~is_zero
    polecell |= (jnp.abs(rg[:-1]) > 2 * Fmax) | (jnp.abs(rg[1:]) > 2 * Fmax)
    k = jnp.ceil(_AAA_DOUBLET_DIST * (ngrid - 1) / 2).astype(int)
    count = jnp.concatenate([jnp.zeros(1, int), jnp.cumsum(polecell)])
    i = jnp.arange(ngrid - 1)
    near_pole = (
        count[jnp.minimum(i + k + 1, ngrid - 1)] - count[jnp.maximum(i - k, 0)] > 0
    )
    is_zero = is_zero & ~near_pole
    conv = valid & (jnp.abs(F) < ftol)
    order = jnp.argsort(cast(jax.Array, jnp.where(valid, t, jnp.inf)))
    ts, Fs, vs = t[order], F[order], valid[order]

    def gap_at(y):
        j = jnp.clip(jnp.searchsorted(ts, y), 1, nmax - 1)
        return jnp.where(j < valid.sum(), ts[j] - ts[j - 1], 0.0)

    a, b = ts[:-1], ts[1:]
    fa, fb = Fs[:-1], Fs[1:]
    pv = vs[:-1] & vs[1:]
    # sign changes between neighboring samples, at the model's zero inside if it has one
    brk = pv & (fa * fb < 0) & (b - a > 2 * ttol)
    brk &= (jnp.abs(fa) >= ftol) & (jnp.abs(fb) >= ftol)
    inside = is_zero[None, :] & (z[None, :] > a[:, None]) & (z[None, :] < b[:, None])
    zin = z[jnp.argmax(inside, axis=1)]
    falsi = a - fa * (b - a) / jnp.where(fb == fa, 1.0, fb - fa)
    falsi = jnp.clip(falsi, a + 0.1 * (b - a), b - 0.1 * (b - a))
    p_brk = jnp.where(inside.any(axis=1), zin, falsi)
    # model zeros without a converged sample next to them
    dz = jnp.abs(z[:, None] - t[None, :])
    near_conv = ((dz <= cdist) & conv[None, :]).any(axis=1)
    near_any = ((dz <= ttol) & valid[None, :]).any(axis=1)
    zc = is_zero & ~near_conv & ~near_any
    # Between two consecutive samples that haven't converged there must be an odd number
    # of converged roots if their signs differ and an even number if they agree. A
    # mismatch means a root that hasn't been found, even when every sample next to it
    # converged onto a neighboring root, so that no sign change between neighboring
    # samples shows it.
    idx = jnp.arange(nmax)
    csv = vs & (jnp.abs(Fs) < ftol)
    ncv = vs & ~csv
    prevc = jnp.concatenate([jnp.array([False]), csv[:-1]])
    dprv = jnp.concatenate([jnp.array([jnp.inf]), jnp.diff(ts)])
    G = jnp.cumsum(csv & ~(prevc & (dprv <= cdist)))
    last_nc = jax.lax.cummax(jnp.where(ncv, idx, -1))
    prev_nc = jnp.concatenate([jnp.array([-1]), last_nc[:-1]])
    i0 = jnp.maximum(prev_nc, 0)
    between = G - G[i0]
    viol = ncv & (prev_nc >= 0) & (between > 0)
    viol &= (Fs[i0] * Fs > 0) == (between % 2 == 1)
    viol &= ts - ts[i0] > 2 * ttol
    # a model zero in between that isn't a known root, otherwise the widest gap
    inz = (is_zero & ~near_conv)[None, :]
    inz = inz & (z[None, :] > ts[i0][:, None]) & (z[None, :] < ts[:, None])
    gfull = jnp.concatenate([jnp.where(pv, b - a, -1.0), jnp.array([-1.0])])
    M = (idx[None, :] >= i0[:, None]) & (idx[None, :] < idx[:, None])
    ms = jnp.argmax(jnp.where(M, gfull[None, :], -1.0), axis=1)
    p_par = jnp.where(
        inz.any(axis=1),
        z[jnp.argmax(inz, axis=1)],
        0.5 * (ts[ms] + ts[jnp.minimum(ms + 1, nmax - 1)]),
    )
    # Unresolved dips that come close to zero. A dip right next to a sample is resolved
    # whatever its curvature: a sharp dip has a tiny half width, and would otherwise be
    # sampled again and again.
    dsamp = jnp.min(
        jnp.where(valid[None, :], jnp.abs(xd[:, None] - t[None, :]), jnp.inf), axis=1
    )
    dc = dip & (jnp.abs(rd) < _AAA_NEAR_MISS * Fmax) & (jax.vmap(gap_at)(xd) > 2 * half)
    dc &= dsamp > cdist
    # while the model isn't trusted, the gap most likely to hide a root is explored
    aF = jnp.abs(Fs)
    gaps = jnp.where(pv, b - a, 0.0)
    score = jnp.where(
        pv & (gaps > cdist),
        gaps / (jnp.minimum(aF[:-1], aF[1:]) + _AAA_GAP_FLOOR * Fmax),
        0.0,
    )
    best_gap = jnp.arange(nmax - 1) == jnp.argmax(score)
    cands = jnp.concatenate([p_brk, z, xd, p_par, 0.5 * (a + b)])
    pri = jnp.concatenate(
        [
            jnp.where(brk, _AAA_P_BRACKET, 0.0),
            jnp.where(zc, _AAA_P_ZERO, 0.0),
            jnp.where(dc, _AAA_P_DIP, 0.0),
            jnp.where(viol, _AAA_P_BRACKET, 0.0),
            jnp.where(~trusted & best_gap & (score > 0), _AAA_P_EXPLORE, 0.0),
        ]
    )
    # a point where the function can't be evaluated would only be proposed again
    near_bad = ((jnp.abs(cands[:, None] - t[None, :]) <= cdist) & bad[None, :]).any(1)
    return model, cands, jnp.where(near_bad, 0.0, pri)


@eqx.filter_jit
def _aaa_design(n, tz, has_zero):
    """Initial sample positions in t, n points from -1 to 1.

    If has_zero, the interior point nearest tz (the position of x = 0) is moved onto it.
    """
    k0 = jnp.arange(n)
    design = -jnp.cos(jnp.pi * k0 / (n - 1))
    interior = (k0 > 0) & (k0 < n - 1)
    jz = jnp.argmin(jnp.where(interior, jnp.abs(design - tz), jnp.inf))
    return jnp.where(has_zero, design.at[jz].set(tz), design)


def aaa_root_scalar(
    fun,
    x0,
    num_roots,
    bounds,
    args=(),
    ftol=1e-4,
    maxevals=96,
    batch_size=4,
    init_points=7,
    ntrust=2,
    full_output=False,
    state_filter=None,
    final_state_filter=None,
    verbose: bool | int = False,
):
    """Find multiple roots x where fun(x, args) == 0 from a rational approximation.

    All the values of fun evaluated so far are fitted with an AAA rational approximant,
    which says where to evaluate next: at sign changes, at zeros of the approximant, at
    near misses that could hide a pair of roots, and in the widest gaps until the
    approximant has predicted new samples correctly. No derivatives of fun are used. The
    search stops when num_roots roots are found or nothing is left to check.

    The function is assumed to be stateful, with the state returned as a second
    output, eg
    f, new_state = fun(x, old_state)

    The state is carried from each evaluation to the next. The result can't be
    differentiated.

    Parameters
    ----------
    fun : callable
        Function to find the root of. Should have a signature of the form
        fun(x, args)- > float, aux.
    x0 : float or array of float
        Points to evaluate first, in addition to the initial design.
    num_roots : int
        Maximum number of roots to find.
    bounds : tuple of float
        Lower and upper bounds for the search. Must be finite.
    args : tuple, optional
        Initial state to pass to fun.
    ftol : float, optional
        Absolute stopping tolerance on f. A point is a root when abs(fun(x)) < ftol.
        This should not be smaller than the error in the values of fun.
    maxevals : int, optional
        Maximum number of evaluations of fun.
    batch_size : int, optional
        Number of points added between successive fits.
    init_points : int, optional
        Number of points in the initial design.
    ntrust : int, optional
        Number of consecutive batches that must predict their exploratory sample
        correctly before the gaps between samples are no longer explored.
    full_output : bool, optional
        If True, also return additional information about the search.
    state_filter : callable, optional
        Function applied to the state returned by fun before it is stored in the
        output, such as to keep only the parts of a large state that are needed
        afterwards. One filtered state is stored for each root, so what it keeps
        costs memory in proportion to ``num_roots``. Default stores the whole state.
    final_state_filter : callable, optional
        Function applied to the last state of the search before it is returned. Only
        one copy of this state is kept, so it can retain parts too large to store for
        every root. Defaults to ``state_filter``.
    verbose : bool, optional
        Whether to print info about each evaluation.

    Returns
    -------
    xk : jax.Array, shape (num_roots,)
        Roots, in the order they were found. Missing roots are set to jnp.inf.
    info : tuple
        Only returned if full_output is True. Contains the number of evaluations, and
        for each root the success flag, residual of fun at xk, number of evaluations
        since the previous root, and the state returned by fun at xk, passed through
        ``state_filter``. The last element is a tuple containing the points evaluated
        and the values of fun there (each of size ``maxevals``, padded with inf and
        nan), and the state returned by the last evaluation of fun, passed through
        ``final_state_filter``.

    """
    if init_points < 3:
        raise ValueError(f"init_points must be at least 3, got {init_points}")
    if maxevals < init_points + jnp.size(x0):
        raise ValueError("maxevals must cover the initial design and the guesses")
    dtype = jnp.asarray(x0, dtype=float).dtype
    lower = jnp.asarray(bounds[0], dtype=dtype)
    upper = jnp.asarray(bounds[1], dtype=dtype)
    starts = jnp.clip(jnp.atleast_1d(jnp.asarray(x0, dtype=dtype)), lower, upper)
    cdist = _AAA_ROOT_DIST
    if state_filter is None:
        state_filter = lambda state: state  # noqa: E731
    if final_state_filter is None:
        final_state_filter = state_filter

    sx = _AAA_SCALE * jnp.maximum(jnp.abs(lower), jnp.abs(upper))
    ulo, uhi = jnp.arcsinh(lower / sx), jnp.arcsinh(upper / sx)
    uc, uh = 0.5 * (ulo + uhi), 0.5 * (uhi - ulo)

    def to_x(t):
        return jnp.clip(sx * jnp.sinh(uc + uh * t), lower, upper)

    tgrid = jnp.linspace(-1.0, 1.0, _AAA_GRID_SIZE, dtype=dtype)

    # Chebyshev design in t. Roots of opposite sign straddle x = 0, where the structure
    # is finest, so the design contains x = 0 itself, in place of the nearest interior
    # point. Guesses come first and replace any design point they are on top of.
    tz = -uc / uh
    design = _aaa_design(init_points, tz, (lower < 0) & (upper > 0))
    queued = jnp.concatenate([(jnp.arcsinh(starts / sx) - uc) / uh, design])
    earlier = jnp.tril(jnp.ones((queued.size, queued.size), bool), -1)
    dup = ((jnp.abs(queued[:, None] - queued[None, :]) <= cdist) & earlier).any(axis=1)
    queued = queued[jnp.argsort(dup)]
    nqueue = max(queued.size, batch_size)
    tq = jnp.zeros(nqueue, dtype=dtype).at[: queued.size].set(queued)
    kq = jnp.zeros(nqueue, dtype=dtype)
    pq = jnp.zeros(nqueue, dtype=dtype)

    def _invalid(x, n):
        # inf has no integer representation, so integer leaves are filled with zero
        fill = jnp.inf if jnp.issubdtype(x.dtype, jnp.inexact) else 0
        return jnp.repeat(jnp.full_like(x, fill)[None], n, axis=0)

    _, aux_struct = jax.eval_shape(fun, starts[0], args)
    filtered_struct = jax.eval_shape(state_filter, aux_struct)
    samples = (
        jnp.zeros(maxevals, dtype=dtype),
        jnp.zeros(maxevals, dtype=dtype),
        jnp.zeros(maxevals, dtype=bool),
        jnp.zeros(maxevals, dtype=bool),
    )
    roots = (
        jnp.full(num_roots, jnp.inf, dtype=dtype),
        jnp.full(num_roots, jnp.inf, dtype=dtype),
        jnp.zeros(num_roots, dtype=int),
        jax.tree.map(lambda x: _invalid(x, num_roots), filtered_struct),
        jnp.array(0),
        jnp.array(0),
    )

    def condfun(carry):
        *_, n, done = carry
        return ~done & (n < maxevals)

    def refill(t, F, valid, bad, trust, gap_ok, any_gap, n):
        # A batch adds trust if it explored and predicted every exploratory sample, and
        # a mispredicted one resets it. Samples next to roots and dips say nothing about
        # the model away from what is already known, so they aren't judged.
        trust = jnp.where(gap_ok, trust + any_gap, 0)
        model, cands, pri = _aaa_candidates(
            t, F, valid, bad, trust >= ntrust, ftol, tgrid
        )

        def pick(i, carry):
            key, sel_t, sel_p = carry
            j = jnp.argmax(cast(jax.Array, key))
            ok = jnp.isfinite(key[j])
            tj = jnp.clip(cands[j], -1.0, 1.0)
            sel_t = sel_t.at[i].set(tj)
            sel_p = sel_p.at[i].set(jnp.where(ok, pri[j], 0.0))
            # keep the batch spread out
            key = jnp.where(ok & (jnp.abs(cands - tj) <= cdist), -jnp.inf, key)
            return key, sel_t, sel_p

        key = jnp.where(pri > 0, pri, -jnp.inf)
        init = (key, jnp.zeros(batch_size, dtype), jnp.zeros(batch_size, dtype))
        _, tn, pn = jax.lax.fori_loop(0, batch_size, pick, init)
        count = (pn > 0).sum()
        tq = jnp.zeros(nqueue, dtype=dtype).at[:batch_size].set(tn)
        kq = jnp.zeros(nqueue, dtype=dtype).at[:batch_size].set(pn)
        pq = jnp.zeros(nqueue, dtype=dtype).at[:batch_size].set(model(tn))
        queue = (tq, kq, pq, jnp.array(0), jnp.minimum(count, maxevals - n))
        return queue, trust, jnp.array(True), jnp.array(False), count == 0

    def bodyfun(carry):
        samples, queue, (trust, gap_ok, any_gap), roots, state, n, _ = carry
        t, F, valid, bad = samples
        tq, kq, pq, qi, ql = queue
        xs, fs, ks, auxs, nfound, last = roots
        tn = tq[qi]
        x = to_x(tn)
        f, state = fun(x, state)
        good = jnp.isfinite(f)

        converged = valid & (jnp.abs(F) < ftol)
        new = (
            good & (jnp.abs(f) < ftol) & ~((jnp.abs(t - tn) <= cdist) & converged).any()
        )
        xs = cast(jax.Array, jnp.where(new, xs.at[nfound].set(x), xs))
        fs = cast(jax.Array, jnp.where(new, fs.at[nfound].set(f), fs))
        ks = cast(jax.Array, jnp.where(new, ks.at[nfound].set(n + 1 - last), ks))
        auxs = jax.tree.map(
            lambda a, b: jnp.where(new, a.at[nfound].set(b), a),
            auxs,
            state_filter(state),
        )
        last = jnp.where(new, n + 1, last)
        nfound = nfound + new

        t = t.at[n].set(tn)
        F = F.at[n].set(jnp.where(good, f, 0.0))
        valid = valid.at[n].set(good)
        bad = bad.at[n].set(~good)
        n = n + 1
        predicted = jnp.abs(pq[qi] - f) <= jnp.maximum(
            _AAA_MODEL_RTOL * jnp.abs(f), ftol
        )
        is_gap = good & (kq[qi] == _AAA_P_EXPLORE)
        gap_ok = gap_ok & (predicted | ~is_gap)
        any_gap = any_gap | is_gap
        qi = qi + 1
        if verbose:
            jax.debug.print(
                "Evaluation {n:3d}: x={x: .4e}, f={f: .4e}, new root={new}",
                n=n,
                x=x,
                f=f,
                new=new,
                ordered=True,
            )

        finished = nfound >= num_roots
        queue = (tq, kq, pq, qi, ql)
        # the fit doesn't touch the state of fun, so only samples pass through the cond
        queue, trust, gap_ok, any_gap, empty = jax.lax.cond(
            (qi >= ql) & ~finished,
            lambda: refill(t, F, valid, bad, trust, gap_ok, any_gap, n),
            lambda: (queue, trust, gap_ok, any_gap, jnp.array(False)),
        )
        done = finished | empty
        roots = (xs, fs, ks, auxs, nfound, last)
        return (
            (t, F, valid, bad),
            queue,
            (trust, gap_ok, any_gap),
            roots,
            state,
            n,
            done,
        )

    carry = (
        samples,
        (tq, kq, pq, jnp.array(0), (~dup).sum()),
        (jnp.array(0), jnp.array(True), jnp.array(False)),
        roots,
        args,
        jnp.array(0),
        jnp.array(False),
    )
    carry = jax.lax.while_loop(condfun, bodyfun, carry)
    (t, F, valid, _), _, _, (xs, fs, ks, auxs, _, _), state, n, _ = carry
    xs = eqx.internal.nondifferentiable(
        xs, msg="Roots found with the AAA method can't be differentiated"
    )
    if full_output:
        xall = jnp.where(valid, to_x(t), jnp.inf)
        fall = jnp.where(valid, F, jnp.nan)
        searches = ((xall, fall), final_state_filter(state))
        return xs, (n, jnp.isfinite(xs), fs, ks, auxs, searches)

    return xs
