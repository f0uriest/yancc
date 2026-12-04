"""Tests for solving many cases at once."""

import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import yancc
from yancc import MaxwellSpeedGrid, Rotation, UniformPitchAngleGrid, solve_dke_batch
from yancc._batch import _bytes_per_case, _default_batch_size, _stack
from yancc.field import Field
from yancc.solve import solve_dke

from .test_rotation import mach_omega, miller_field, rotating_species

_KEYS = ("<particle_flux>", "<heat_flux>", "<V||B>", "<J||B>")


def _tokamak(eps):
    theta = np.linspace(0, 2 * np.pi, 11, endpoint=False)[:, None]
    return Field.from_boozer(
        rho=0.5,
        Bmag=2.5 * (1 - eps * np.cos(theta)) + 0.05 * np.sin(2 * theta),
        I=0.0,
        G=14.4,
        iota=-0.88356,
        Psi=-2.0004,
        R_major=5.4832,
        a_minor=0.5211,
        NFP=1,
    )


def _check(results, info, singles, rtol=1e-8):
    assert info["success"].all()
    for i, (sol, sinfo) in enumerate(singles):
        assert info["nmv"][i] == sinfo["nmv"]
        for key, value in results.items():
            np.testing.assert_allclose(
                value[i], sol.get(key), rtol=rtol, atol=0, err_msg=key
            )


def test_solve_dke_batch(pitchgrid, speedgrid, species2):
    """A batch gives the solutions of its cases, also in chunks with padding."""
    if os.environ.get("CI"):
        jax.clear_caches()
    fields = [_tokamak(eps) for eps in (0.05, 0.1, 0.2)]
    Erho = np.array([-1e3, 0.0, 2e3])
    opts: dict[str, Any] = dict(rtol=1e-10)
    singles = [
        solve_dke(
            f,
            pitchgrid,
            speedgrid,
            species2,
            E,
            p1="4z",
            preconditioner="axisymmetric",
            **opts,
        )
        for f, E in zip(fields, Erho)
    ]

    # fields and Erho for each case, species shared; one chunk
    results, info = solve_dke_batch(
        fields, pitchgrid, speedgrid, species2, Erho, **opts
    )
    assert set(results) == set(_KEYS)
    assert not info["retried"].any()
    _check(results, info, singles)

    # chunks of two: the last chunk is padded
    results2, info2 = solve_dke_batch(
        fields, pitchgrid, speedgrid, species2, Erho, batch_size=2, verbose=True, **opts
    )
    _check(results2, info2, singles)

    # stacked inputs, as jax.vmap takes them, and other outputs
    stacked = jax.tree.map(lambda *a: jnp.stack(a), *fields)
    species = [[sp for sp in species2]] * 3
    results3, info3 = solve_dke_batch(
        stacked,
        pitchgrid,
        speedgrid,
        species,
        Erho,
        outputs=("<heat_flux>", "f1"),
        **opts,
    )
    assert results3["f1"].shape == (3, *singles[0][0].f1.shape)
    np.testing.assert_allclose(
        results3["<heat_flux>"], results["<heat_flux>"], rtol=1e-9
    )
    for i, (sol, _) in enumerate(singles):
        np.testing.assert_allclose(
            results3["f1"][i], sol.f1, rtol=0, atol=1e-9 * np.abs(sol.f1).max()
        )


@pytest.mark.parametrize("blocks", [False, True])
def test_solve_dke_batch_rotation(blocks):
    """Batch over rotations and species of a rotating plasma, field shared."""
    if os.environ.get("CI"):
        jax.clear_caches()
    # enough poloidal points for the chain of blocks of the coarse level
    field = miller_field(11 if blocks else 9)
    pitchgrid, speedgrid = UniformPitchAngleGrid(11), MaxwellSpeedGrid(4)
    species = [rotating_species(T=T) for T in (1e3, 2e3)]
    rotations = [
        Rotation(mach_omega(m), s * mach_omega(m)) for m, s in ((0.5, -2), (1, 0))
    ]
    opts: dict[str, Any] = dict(
        rtol=1e-10, coulomb_log=16.0, axisymmetric_options={"blocks": blocks}
    )
    singles = [
        solve_dke(
            field,
            pitchgrid,
            speedgrid,
            sp,
            0.0,
            preconditioner="axisymmetric",
            rotation=r,
            **opts,
        )
        for sp, r in zip(species, rotations)
    ]
    results, info = solve_dke_batch(
        field, pitchgrid, speedgrid, species, 0.0, rotation=rotations, **opts
    )
    assert "<angular_momentum_flux>" in results and "<energy_flux>" in results
    _check(results, info, singles)


def test_solve_dke_batch_failures(pitchgrid, speedgrid, species2):
    """A failing case is flagged and does not change the others; retries."""
    if os.environ.get("CI"):
        jax.clear_caches()
    field = _tokamak(0.1)
    Erho = np.array([-1e3, np.nan, 2e3])
    opts: dict[str, Any] = dict(rtol=1e-10)
    results, info = solve_dke_batch(field, pitchgrid, speedgrid, species2, Erho, **opts)
    np.testing.assert_array_equal(info["success"], [True, False, True])
    for i in (0, 2):
        sol, sinfo = solve_dke(
            field, pitchgrid, speedgrid, species2, Erho[i], p1="4z",
            preconditioner="axisymmetric", **opts,
        )  # fmt: skip
        assert info["nmv"][i] == sinfo["nmv"]
        for key in _KEYS:
            np.testing.assert_allclose(results[key][i], sol.get(key), rtol=1e-8)

    # too small a Krylov space for every case, then a second solve with a larger one
    Erho = np.array([-1e3, 2e3])
    small: dict[str, Any] = dict(rtol=1e-10, m=2, k=1, maxiter=1)
    _, info = solve_dke_batch(field, pitchgrid, speedgrid, species2, Erho, **small)
    assert not info["success"].any() and not info["retried"].any()
    results2, info2 = solve_dke_batch(
        field, pitchgrid, speedgrid, species2, Erho,
        retry_options={"m": 40, "k": 10, "maxiter": 10}, **small,
    )  # fmt: skip
    assert info2["success"].all() and info2["retried"].all()
    for key in _KEYS:
        np.testing.assert_allclose(results2[key], results[key][[0, 2]], rtol=1e-7)


def test_solve_dke_batch_errors(field, pitchgrid, speedgrid, species1, species2):
    """Inputs that do not form a batch are rejected."""
    tok = _tokamak(0.1)
    grids = (pitchgrid, speedgrid)
    with pytest.raises(ValueError, match="batch dimension"):
        solve_dke_batch(tok, *grids, species2, 1e3)
    with pytest.raises(ValueError, match="different numbers of cases"):
        solve_dke_batch([tok, tok], *grids, species2, np.zeros(3))
    with pytest.raises(ValueError, match="same species"):
        solve_dke_batch(tok, *grids, [species1, species2], 1e3)
    with pytest.raises(ValueError, match="same structure"):
        solve_dke_batch([tok, field], *grids, species2, 1e3)
    with pytest.raises(ValueError, match="does not support"):
        solve_dke_batch(tok, *grids, species2, np.zeros(2), throw=True)
    with pytest.raises(ValueError, match="batch_size"):
        solve_dke_batch(tok, *grids, species2, np.zeros(2), batch_size=0)
    with pytest.raises(ValueError, match="scalars or have shape"):
        solve_dke_batch(tok, *grids, species2, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="one leading batch dimension"):
        rotation = Rotation(np.zeros((2, 2)), np.zeros((2, 2)))
        solve_dke_batch(tok, *grids, species2, np.zeros(2), rotation=rotation)
    with pytest.raises(ValueError, match="one leading batch dimension"):
        uneven = [_stack([sp] * n) for sp, n in zip(species2, (2, 3))]
        solve_dke_batch(tok, *grids, uneven, np.zeros(2))


def test_batch_size_estimate(pitchgrid, speedgrid):
    """The memory estimate grows with the Krylov space; a CPU takes every case."""
    tok = _tokamak(0.1)
    small = _bytes_per_case(
        tok, pitchgrid, speedgrid, 2, {"preconditioner": "axisymmetric", "m": 10}
    )
    large = _bytes_per_case(
        tok, pitchgrid, speedgrid, 2, {"preconditioner": "axisymmetric"}
    )
    assert 0 < small < large
    assert _bytes_per_case(tok, pitchgrid, speedgrid, 2, {}) > 0
    if jax.devices()[0].platform == "cpu":
        assert _default_batch_size(7, large) == 7
    else:
        assert 1 <= _default_batch_size(7, large) <= 7


def test_batch_size_from_device_memory(monkeypatch):
    """On an accelerator the chunk is sized from the free memory of the device."""

    class Device:
        platform = "gpu"

        def memory_stats(self):
            return {"bytes_limit": 100, "bytes_in_use": 20}

    monkeypatch.setattr(jax, "devices", lambda: [Device()])
    # half of the 80 free bytes is planned for
    assert _default_batch_size(7, 10) == 4
    assert _default_batch_size(3, 10) == 3
    assert _default_batch_size(7, 1000) == 1


def test_vmap_solve_dke_derivatives(pitchgrid, speedgrid):
    """Derivatives of a batch of solves, with jax.vmap directly."""
    if os.environ.get("CI"):
        jax.clear_caches()
    tok = _tokamak(0.1)

    def fluxes(inputs):
        n, T, dn, dT, Er = inputs
        species = [yancc.species.LocalMaxwellian(yancc.species.Hydrogen, T, n, dT, dn)]
        sol, _ = solve_dke(
            tok, pitchgrid, speedgrid, species, Er, p1="4z", rtol=1e-12,
            preconditioner="axisymmetric",
        )  # fmt: skip
        return sol.get("<heat_flux>")

    inputs = jnp.array([[1e19, 1e3, -1e19, -1e3, 1e3], [2e19, 2e3, -1e19, -3e3, -1e3]])
    J = jax.vmap(jax.jacfwd(fluxes))(inputs)
    for i in range(2):
        np.testing.assert_allclose(J[i], jax.jacfwd(fluxes)(inputs[i]), rtol=1e-8)
