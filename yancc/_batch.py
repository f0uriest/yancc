"""Many independent solves of the DKE at once."""

from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .field import Field
from .rotation import Rotation
from .solve import solve_dke
from .species import LocalMaxwellian
from .velocity_grids import MaxwellSpeedGrid, UniformPitchAngleGrid

_FLUXES = ("<particle_flux>", "<heat_flux>", "<V||B>", "<J||B>")
_ROTATING_FLUXES = ("<angular_momentum_flux>", "<energy_flux>")
_INFO = ("niter", "nmv", "res", "success")
# Fraction of the free memory of the device that the default batch size plans to use.
_MEMORY_FRACTION = 0.5


def _stack(cases):
    """Stack a sequence of pytrees of the same structure along a new leading axis."""
    try:
        return jax.tree.map(lambda *x: jnp.stack([jnp.asarray(a) for a in x]), *cases)
    except ValueError as err:
        raise ValueError(
            "The cases of a batch must have the same structure and array shapes: "
            + str(err)
        ) from err


def _as_batch(x, kind, ndim):
    """Stack a sequence of cases, and return the number of cases or None.

    ``ndim(x)`` is the number of dimensions of a leaf of ``x`` that is a scalar for a
    single case.
    """
    if x is None:
        return None, None
    if isinstance(x, (list, tuple)) and len(x) > 0 and isinstance(x[0], kind):
        x = _stack(x)
    n = ndim(x)
    if n == 0:
        return x, None
    if n != 1:
        raise ValueError("Batched inputs must have one leading batch dimension.")
    return x, int(jax.tree.leaves(x)[0].shape[0])


def _species_batch(species):
    """Species of a batch as one list of LocalMaxwellian with batched leaves."""
    if species is None:
        return None, None
    species = list(species)
    if len(species) > 0 and isinstance(species[0], (list, tuple)):
        # one list of species for each case
        if len({len(sp) for sp in species}) != 1:
            raise ValueError("Every case of a batch must have the same species.")
        species = [_stack(sp) for sp in zip(*species)]
    sizes = {int(sp.temperature.shape[0]) for sp in species if sp.temperature.ndim}
    if any(sp.temperature.ndim > 1 for sp in species) or len(sizes) > 1:
        raise ValueError("Batched species must have one leading batch dimension.")
    if len(sizes) == 0:
        return species, None
    # species given for a single case are shared by all cases
    (nb,) = sizes
    species = [
        sp
        if sp.temperature.ndim
        else jax.tree.map(lambda a: jnp.broadcast_to(a, (nb, *a.shape)), sp)
        for sp in species
    ]
    return species, nb


@eqx.filter_jit
def _solve_chunk(batched, shared, grids, outputs, options):
    """Solve the cases of one chunk and reduce them to the requested outputs."""

    def one(case):
        args = {**shared, **case}
        sol, info = solve_dke(
            args["field"],
            grids[0],
            grids[1],
            args["species"],
            args["Erho"],
            args["EparB"],
            args["background"],
            rotation=args["rotation"],
            **options,
        )
        out = {key: (sol.f1 if key == "f1" else sol.get(key)) for key in outputs}
        return out, {key: info[key] for key in _INFO}

    return jax.vmap(one)(batched)


def _bytes_per_case(field, pitchgrid, speedgrid, ns, options) -> int:
    """Estimate of the memory that one case of a batch takes during the solve."""
    nx, na, nt = speedgrid.nx, pitchgrid.nalpha, field.ntheta * field.nzeta
    N = ns * nx * na * nt
    m, k = options.get("m", 150), options.get("k", 10)
    # flexible Krylov bases, recycled subspace, operator data and work vectors
    krylov = (2 * (m + 1) + 2 * k + 40) * N
    if options.get("preconditioner") == "axisymmetric":
        axisymmetric_options = options.get("axisymmetric_options") or {}
        moments = axisymmetric_options.get("moments", 4)
        blocks = axisymmetric_options.get("blocks")
        if blocks is None:
            blocks = jax.devices()[0].platform != "cpu"
        g = 2 if options.get("p1", "4z") != "4d" else 4
        groups, b = -(-na // g), g * nt
        nc = ns * nx * moments
        if blocks:
            # the Krylov basis is not flexible
            krylov = (m + 1 + 2 * k + 40) * N
            # inverses of the pivot blocks and the blocks above them, and as much
            # again while they are being factored
            planes = ns * nx * groups * 5 * b**2
            # chain of blocks of g poloidal points, its border and the matrix itself
            coarse = (3 * (nt // g) * g**2 + 30 * nt) * nc**2
        else:
            # block tridiagonal factors of the planes: 3 blocks of (g nt)^2 per group
            planes = ns * nx * groups * 3 * b**2
            # dense matrix of the coarse level, its factors and their workspace
            coarse = 4 * (nc * nt) ** 2
    else:
        coarse_N = (options.get("multigrid_options") or {}).get("coarse_N", 8000)
        planes, coarse = 30 * N, 4 * coarse_N**2
    return 8 * int(krylov + planes + coarse)


def _default_batch_size(ncases, bytes_per_case) -> int:
    device = jax.devices()[0]
    if device.platform == "cpu":
        return ncases
    try:
        stats = device.memory_stats()
        free = stats["bytes_limit"] - stats["bytes_in_use"]
    except (TypeError, KeyError):  # pragma: no cover
        return ncases
    return int(np.clip(_MEMORY_FRACTION * free // bytes_per_case, 1, ncases))


def solve_dke_batch(  # noqa: C901
    field: Field | Sequence[Field],
    pitchgrid: UniformPitchAngleGrid,
    speedgrid: MaxwellSpeedGrid,
    species: list[LocalMaxwellian] | Sequence[list[LocalMaxwellian]],
    Erho: Any,
    EparB: Any = 0.0,
    background: list[LocalMaxwellian] | Sequence[list[LocalMaxwellian]] | None = None,
    rotation: Rotation | Sequence[Rotation] | None = None,
    outputs: Sequence[str] | None = None,
    batch_size: int | None = None,
    retry_options: dict | None = None,
    verbose: bool = False,
    **options,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Solve the drift kinetic equation for many independent cases at once.

    The cases are solved together with ``jax.vmap`` over :func:`~yancc.solve_dke`, in
    chunks that fit in the memory of the device, and only the requested outputs are
    kept. This is the way to compute many flux surfaces or many plasmas on a GPU, eg
    to build a database: a single solve gains little from a GPU.

    Every input can be given for each case or once for all cases. An input for each
    case is either a sequence with one entry per case, or a single object whose array
    leaves have a leading batch dimension (as ``jax.vmap`` expects). The grids, the
    number of species and all options are common to the batch, and the fields of all
    cases must have the same resolution and the same optional members.

    Parameters
    ----------
    field : Field or sequence of Field
        Magnetic field information.
    pitchgrid : UniformPitchAngleGrid
        Pitch angle grid data.
    speedgrid : MaxwellSpeedGrid
        Speed grid data.
    species : list[LocalMaxwellian] or sequence of list[LocalMaxwellian]
        Species information.
    Erho : float or array, shape(ncases)
        Radial electric field, Erho = -∂Φ /∂ρ, in Volts.
    EparB : float or array, shape(ncases)
        <E||B>, flux surface average of parallel electric field times B.
    background : list[LocalMaxwellian] or sequence of them, optional
        Background species of the collision operator.
    rotation : Rotation or sequence of Rotation, optional
        Toroidal rotation of the plasma.
    outputs : sequence of str, optional
        Names of the quantities to return, as understood by
        :meth:`~yancc.DKESolution.get`, or ``"f1"`` for the distribution function.
        Default is the particle and heat fluxes, the parallel flows and the bootstrap
        current, and with ``rotation`` the angular momentum and energy fluxes too.
    batch_size : int, optional
        Number of cases solved at once. Default is every case on a CPU, and on a GPU
        as many as are estimated to fit in half of its free memory. Each batch size
        is compiled once; a last incomplete chunk is padded and not recompiled.
    retry_options : dict, optional
        Options of :func:`~yancc.solve_dke` that replace ``options`` in a second solve
        of the cases that did not converge or gave non-finite outputs, eg a larger
        ``maxiter`` or the default preconditioner.
    verbose : bool
        Print a line for each chunk.
    **options
        Other options of :func:`~yancc.solve_dke`, common to all cases. The default
        ``preconditioner`` is ``"axisymmetric"`` and the default stencil ``p1`` is
        ``"4z"`` when the fields are axisymmetric. With the axisymmetric
        preconditioner the default size of the Krylov space is ``m=24``, as it
        converges in few iterations and a larger space only costs memory and time.

    Returns
    -------
    results : dict of ndarray
        The requested outputs, with a leading dimension over the cases.
    info : dict of ndarray, shape(ncases)
        ``"niter"``, ``"nmv"``, ``"res"`` and ``"success"`` of each case as in
        :func:`~yancc.solve_dke`, where ``"success"`` is also False for non-finite
        outputs, and ``"retried"``, whether the case was solved a second time.

    """
    for key in ("M", "B", "C", "U", "f1", "potentials", "mesh", "throw"):
        if key in options:
            raise ValueError(f"solve_dke_batch does not support the option '{key}'.")

    fields, nb_field = _as_batch(field, Field, lambda f: jnp.ndim(f.rho))
    rotations, nb_rot = _as_batch(rotation, Rotation, lambda r: jnp.ndim(r.omega))
    all_species, nb_species = _species_batch(species)
    backgrounds, nb_background = _species_batch(background)
    assert isinstance(fields, Field) and all_species is not None
    Erho, EparB = jnp.asarray(Erho, dtype=float), jnp.asarray(EparB, dtype=float)
    if Erho.ndim > 1 or EparB.ndim > 1:
        raise ValueError("Erho and EparB must be scalars or have shape (ncases,).")
    inputs = {
        "field": (fields, nb_field),
        "species": (all_species, nb_species),
        "Erho": (Erho, Erho.shape[0] if Erho.ndim else None),
        "EparB": (EparB, EparB.shape[0] if EparB.ndim else None),
        "background": (backgrounds, nb_background),
        "rotation": (rotations, nb_rot),
    }
    sizes = {n for _, n in inputs.values() if n is not None}
    if len(sizes) == 0:
        raise ValueError("No input of solve_dke_batch has a batch dimension.")
    if len(sizes) > 1:
        raise ValueError(f"Inputs have different numbers of cases: {sorted(sizes)}.")
    (ncases,) = sizes
    batched = {key: x for key, (x, n) in inputs.items() if n is not None}
    shared = {key: x for key, (x, n) in inputs.items() if n is None}

    tokamak = fields.nzeta == 1
    options = dict(options)
    options.setdefault("preconditioner", "axisymmetric" if tokamak else "multigrid")
    if options["preconditioner"] == "axisymmetric":
        options.setdefault("p1", "4z")
        options.setdefault("m", 24)
    if outputs is None:
        outputs = _FLUXES + (_ROTATING_FLUXES if rotations is not None else ())
    outputs = tuple(outputs)
    grids = (pitchgrid, speedgrid)

    if batch_size is None:
        batch_size = _default_batch_size(
            ncases,
            _bytes_per_case(fields, pitchgrid, speedgrid, len(all_species), options),
        )
    batch_size = int(min(batch_size, ncases))
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    def run(cases, size, options):
        """Solve the cases with these indices, ``size`` at a time."""
        out, info = [], []
        for start in range(0, len(cases), size):
            idx = cases[start : start + size]
            # pad with the last case, so that every chunk has the compiled shape
            pad = np.concatenate([idx, np.full(size - len(idx), idx[-1])])
            chunk = jax.tree.map(lambda a: a[pad], batched)
            o, i = _solve_chunk(chunk, shared, grids, outputs, options)
            o, i = jax.tree.map(lambda a: np.asarray(a)[: len(idx)], (o, i))
            out.append(o)
            info.append(i)
            if verbose:
                print(
                    f"solve_dke_batch: cases {start + len(idx)}/{len(cases)}, "
                    f"converged {int(i['success'].sum())}/{len(idx)}, "
                    f"largest nmv {int(i['nmv'].max())}",
                    flush=True,
                )
        return jax.tree.map(lambda *a: np.concatenate(a), *zip(out, info))

    results, info = run(np.arange(ncases), batch_size, options)

    def good(results, info):
        finite = np.ones(len(info["success"]), dtype=bool)
        for value in results.values():
            finite &= np.isfinite(value.reshape(len(finite), -1)).all(axis=1)
        return info["success"] & finite

    info["success"] = good(results, info)
    info["retried"] = np.zeros(ncases, dtype=bool)
    failed = np.flatnonzero(~info["success"])
    if retry_options is not None and len(failed) > 0:
        again = {**options, **retry_options}
        results2, info2 = run(failed, min(batch_size, len(failed)), again)
        info2["success"] = good(results2, info2)
        for key in results:
            results[key][failed] = results2[key]
        for key in _INFO:
            info[key][failed] = info2[key]
        info["retried"][failed] = True
    return results, info
