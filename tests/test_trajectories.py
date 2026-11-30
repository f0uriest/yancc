"""Tests for MDKE operators."""

import jax.numpy as jnp
import numpy as np
import pytest

import yancc._trajectories as trajectories
import yancc._trajectories_scipy as trajectories_scipy
from yancc._collisions import (
    EnergyScattering,
    FieldPartCD,
    FieldPartCG,
    FieldPartCH,
    FieldParticleScattering,
    FokkerPlanckLandau,
    MDKEPitchAngleScattering,
    PitchAngleScattering,
    RosenbluthPotentials,
)
from yancc._linalg import banded_to_dense
from yancc._misc import radial_ExB_drift
from yancc.field import Field
from yancc.species import (
    _JOULE_PER_EV,
    Electron,
    GlobalMaxwellian,
    Hydrogen,
    _Estar,
    _nustar,
)
from yancc.velocity_grids import MaxwellSpeedGrid, UniformPitchAngleGrid


def to_axorder(A, sizes, axorder):
    """Permute a matrix from the canonical (s, x, a, t, z) or (a, t, z) layout."""
    canon = "sxatz" if len(axorder) == 5 else "atz"
    idx = np.arange(A.shape[0]).reshape([sizes[c] for c in canon])
    idx = idx.transpose([canon.index(c) for c in axorder]).flatten()
    return np.asarray(A)[idx][:, idx]


def extract_blocks(a, m):
    """Get diagonal blocks from a of size m."""
    return np.array(
        [a[i * m : (i + 1) * m, i * m : (i + 1) * m] for i in range(a.shape[0] // m)]
    )


@pytest.mark.parametrize("p1", ["1a", "4b"])
@pytest.mark.parametrize("p2", [2, 4])
@pytest.mark.parametrize("erhohat", [1e-3, 1e3])
@pytest.mark.parametrize("nuhat", [1e-3, 1e3])
@pytest.mark.parametrize("gauge", [True, False])
def test_scipy_operators(p1, p2, erhohat, nuhat, gauge, field, pitchgrid):
    """Test that scipy sparse matrices are the same as jax jacobians."""
    A1 = trajectories_scipy.mdke(field, pitchgrid, erhohat, nuhat, p1, p2, gauge=gauge)
    A2 = trajectories.MDKE(field, pitchgrid, erhohat, nuhat, p1, p2, gauge=gauge)
    A1 = A1.toarray()
    np.testing.assert_allclose(A1, A2.as_matrix(), atol=1e-12 * np.abs(A1).max())


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_speed(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    Erho = np.array(1e3)

    f = trajectories.DKESpeed(field, pitchgrid, speedgrid, species2, Erho, gauge=gauge)
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("p1", ["2d", "4d"])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_theta(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2, p1
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    Erho = np.array(1e3)

    f = trajectories.DKETheta(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        p1=p1,
        gauge=gauge,
    )
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal("dense", axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("p1", ["2d", "4d"])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_zeta(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2, p1
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    Erho = np.array(1e3)

    f = trajectories.DKEZeta(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        p1=p1,
        gauge=gauge,
    )
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("p1", ["2d", "4d"])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_pitch(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2, p1
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    Erho = np.array(1e3)

    f = trajectories.DKEPitch(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        p1=p1,
        gauge=gauge,
    )
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("p2", [2, 4])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_pitch_angle_scattering(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2, p2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }

    f = PitchAngleScattering(field, pitchgrid, speedgrid, species2, p2=p2, gauge=gauge)
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_energy_scattering(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }

    f = EnergyScattering(field, pitchgrid, speedgrid, species2, gauge=gauge)
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_CD(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    f = FieldPartCD(field, pitchgrid, speedgrid, species2, potentials2, gauge=gauge)
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_CG(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    f = FieldPartCG(field, pitchgrid, speedgrid, species2, potentials2, gauge=gauge)
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_CH(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    f = FieldPartCH(field, pitchgrid, speedgrid, species2, potentials2, gauge=gauge)
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_CF(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    f = FieldParticleScattering(
        field, pitchgrid, speedgrid, species2, potentials2, gauge=gauge
    )
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    bw = sizes[axorder[-1]] // 2
    D = f.block_diagonal("banded", bw, axorder)
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_FokkerPlanck(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    f = FokkerPlanckLandau(
        field,
        pitchgrid,
        speedgrid,
        species2,
        [],
        potentials2,
        gauge=gauge,
        operator_weights=jnp.linspace(1, 2, 3),
    )
    A = f.as_matrix()
    # The diagonal and blocks are those of the local terms, while A also holds the
    # surface averaged exchange, which couples every point of the surface. Its share,
    # relative to the largest entry of A, is about 1.3e-6 on the diagonal and 1.4e-4
    # in the blocks for these grids.
    atol_diag = 1e-5 * np.abs(A).max()
    atol = 1e-3 * np.abs(A).max()
    np.testing.assert_allclose(
        np.diag(A), f.diagonal(), atol=atol_diag, err_msg=axorder
    )
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    bw = sizes[axorder[-1]] // 2
    D = f.block_diagonal("banded", bw, axorder)
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["sxatz", "sxazt", "sxtza", "satzx", "xatzs"])
def test_diagonals_dke_full(
    gauge, axorder, field, pitchgrid, speedgrid, species2, potentials2
):
    sizes = {
        "s": len(species2),
        "x": speedgrid.nx,
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    Erho = np.array(1e3)

    f = trajectories.DKE(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        potentials=potentials2,
        p1="2d",
        p2=4,
        gauge=gauge,
        operator_weights=jnp.linspace(1, 5, 8),
    )
    A = f.as_matrix()
    # The diagonal and blocks are those of the local terms, while A also holds the
    # surface averaged exchange of the collision operator, which couples every point
    # of the surface. Its share, relative to the largest entry of A, is about 2e-8 on
    # the diagonal and 3e-6 in the blocks for these grids.
    atol_diag = 2e-7 * np.abs(A).max()
    atol = 3e-5 * np.abs(A).max()
    np.testing.assert_allclose(
        np.diag(A), f.diagonal(), atol=atol_diag, err_msg=axorder
    )
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    bw = sizes[axorder[-1]] // 2
    D = f.block_diagonal("banded", bw, axorder)
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)

    # if we drop the field term it should have bandwidth 4 for our usual stencils
    f = trajectories.DKE(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        potentials=potentials2,
        p1="2d",
        p2=4,
        gauge=gauge,
        operator_weights=jnp.ones(8).at[-2:].set(0),
    )
    A = f.as_matrix()
    atol_diag = 2e-7 * np.abs(A).max()
    atol = 3e-5 * np.abs(A).max()
    np.testing.assert_allclose(
        np.diag(A), f.diagonal(), atol=atol_diag, err_msg=axorder
    )
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    bw = min(4, sizes[axorder[-1]] // 2)
    D = f.block_diagonal("banded", bw, axorder)
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)
    D = f.block_diagonal("banded", axorder=axorder)  # auto-compute bw from FD stencil
    bw_auto = D.shape[1] // 2
    D = banded_to_dense(bw_auto, bw_auto, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


def _species_at_density(n0):
    """Two-species (H, e) set with peak density ``n0`` [m^-3]."""
    return [
        GlobalMaxwellian(
            Hydrogen,
            lambda x: 6.60e4 * (1 - x**2),
            lambda x, n0=n0: n0 * (1 - x**4),
        ).localize(0.5),
        GlobalMaxwellian(
            Electron,
            lambda x: 2.00e4 * (1 - x**2),
            lambda x, n0=n0: n0 * (1 - x**4),
        ).localize(0.5),
    ]


@pytest.mark.parametrize("op_attr", ["_opx", "_opa", "_opt", "_opz"])
def test_abs_row_sum_trajectory_exact(
    op_attr, field, pitchgrid, speedgrid, species2, potentials2
):
    """Each derivative operator's abs_row_sum matches |A| @ 1 exactly."""
    Erho = np.array(1e3)
    dke = trajectories.DKE(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        potentials=potentials2,
        p1="2d",
        p2=4,
    )
    op = getattr(dke, op_attr)
    A = np.asarray(op.as_matrix())
    exact = np.abs(A).sum(axis=1)
    np.testing.assert_allclose(op.abs_row_sum(), exact, rtol=1e-10, atol=1e-8)


@pytest.mark.parametrize("gauge", [False, True])
def test_abs_row_sum_collision_exact(
    gauge, field, pitchgrid, speedgrid, species2, potentials2
):
    """Collision operators' abs_row_sum matches |C| @ 1 exactly."""
    C = FokkerPlanckLandau(
        field,
        pitchgrid,
        speedgrid,
        species2,
        [],
        potentials2,
        4,
        gauge=gauge,
        operator_weights=jnp.array([1.0, 2.0, 3.0]),
    )
    args = (field, pitchgrid, speedgrid, species2, potentials2, gauge)
    ops = [C, C.CL, C.CE, C.CF, FieldPartCD(*args), FieldPartCG(*args)]
    ops += [FieldPartCH(*args)]
    for op in ops:
        A = np.asarray(op.as_matrix())
        exact = np.abs(A).sum(axis=1)
        np.testing.assert_allclose(
            op.abs_row_sum(), exact, rtol=1e-9, atol=1e-7, err_msg=type(op).__name__
        )


# Span regimes where advection (~Erho) and collisions (~density) dominate in turn,
# so the upper bound is exercised when terms are both balanced and lopsided.
@pytest.mark.parametrize("Erho", [1e1, 1e3, 1e5])
@pytest.mark.parametrize("n0", [5e18, 5e20])
def test_abs_row_sum_dke_upper_bound(Erho, n0, field, pitchgrid, speedgrid):
    """DKE.abs_row_sum is a valid (and reasonably tight) upper bound on |A| @ 1."""
    species = _species_at_density(n0)
    potentials = RosenbluthPotentials(speedgrid, species)
    dke = trajectories.DKE(
        field,
        pitchgrid,
        speedgrid,
        species,
        np.array(Erho),
        potentials=potentials,
        p1="2d",
        p2=4,
        operator_weights=jnp.linspace(1, 5, 8),
    )
    A = np.asarray(dke.as_matrix())
    exact = np.abs(A).sum(axis=1)
    ub = np.asarray(dke.abs_row_sum())

    # it must actually be an upper bound (allow tiny fp slack)
    np.testing.assert_array_less(exact * (1 - 1e-7), ub)

    estars = [_Estar(spec, field, Erho) for spec in species]
    nustars = [_nustar(spec, field) for spec in species]

    ratio = ub / np.where(exact == 0, 1.0, exact)
    print(
        f"\nE*={estars} nu*={nustars}  tightness: "
        f"max {ratio.max():.3f}x, mean {ratio.mean():.3f}x  (N={exact.size})"
    )
    np.testing.assert_allclose(ratio, 1, atol=0.05)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("p1", ["2d", "4d"])
@pytest.mark.parametrize("axorder", ["atz", "zat", "tza"])
def test_diagonals_mdke_theta(gauge, axorder, field, pitchgrid, p1):
    sizes = {
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    erhohat = np.array(1e3)

    f = trajectories.MDKETheta(
        field,
        pitchgrid,
        erhohat,
        p1=p1,
        gauge=gauge,
    )
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("p1", ["2d", "4d"])
@pytest.mark.parametrize("axorder", ["atz", "zat", "tza"])
def test_diagonals_mdke_zeta(gauge, axorder, field, pitchgrid, p1):
    sizes = {
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    erhohat = np.array(1e3)

    f = trajectories.MDKEZeta(
        field,
        pitchgrid,
        erhohat,
        p1=p1,
        gauge=gauge,
    )
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("p1", ["2d", "4d"])
@pytest.mark.parametrize("axorder", ["atz", "zat", "tza"])
def test_diagonals_mdke_pitch(gauge, axorder, field, pitchgrid, p1):
    sizes = {
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    erhohat = np.array(1e3)

    f = trajectories.MDKEPitch(
        field,
        pitchgrid,
        erhohat,
        p1=p1,
        gauge=gauge,
    )
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("p2", [2, 4])
@pytest.mark.parametrize("axorder", ["atz", "zat", "tza"])
def test_diagonals_mdke_pitch_angle_scattering(gauge, axorder, field, pitchgrid, p2):
    sizes = {
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    nuhat = np.array(1e-3)

    f = MDKEPitchAngleScattering(field, pitchgrid, nuhat, p2=p2, gauge=gauge)
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("axorder", ["atz", "zat", "tza"])
def test_diagonals_mdke_full(gauge, axorder, field, pitchgrid):
    sizes = {
        "a": pitchgrid.nalpha,
        "t": field.ntheta,
        "z": field.nzeta,
    }
    erhohat = np.array(1e3)
    nuhat = np.array(1e-3)

    f = trajectories.MDKE(
        field,
        pitchgrid,
        erhohat,
        nuhat,
        p1="2d",
        p2=4,
        gauge=gauge,
    )
    A = f.as_matrix()
    atol = 1e-12 * np.abs(A).max()
    np.testing.assert_allclose(np.diag(A), f.diagonal(), atol=atol, err_msg=axorder)
    B = extract_blocks(to_axorder(A, sizes, axorder), sizes[axorder[-1]])
    np.testing.assert_allclose(
        B, f.block_diagonal(axorder=axorder), atol=atol, err_msg=axorder
    )
    D = f.block_diagonal("banded", axorder=axorder)
    bw = D.shape[1] // 2
    D = banded_to_dense(bw, bw, D)
    np.testing.assert_allclose(B, D, atol=atol, err_msg=axorder)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("op_attr", ["_opa", "_opt", "_opz", "_opp"])
def test_abs_row_sum_mdke_op_exact(op_attr, gauge, field, pitchgrid):
    """Each MDKE leaf operator's abs_row_sum matches |A| @ 1 exactly."""
    erhohat = np.array(1e3)
    nuhat = np.array(1e-3)
    mdke = trajectories.MDKE(
        field, pitchgrid, erhohat, nuhat, p1="2d", p2=4, gauge=gauge
    )
    op = getattr(mdke, op_attr)
    A = np.asarray(op.as_matrix())
    exact = np.abs(A).sum(axis=1)
    np.testing.assert_allclose(op.abs_row_sum(), exact, rtol=1e-10, atol=1e-8)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("erhohat", [0, 1e-3, 1e-1])
@pytest.mark.parametrize("nuhat", [1e-5, 1e-3, 1e-1, 1e1])
def test_abs_row_sum_mdke_upper_bound(erhohat, nuhat, gauge, field, pitchgrid):
    """MDKE.abs_row_sum is a valid (and reasonably tight) upper bound on |A| @ 1."""
    mdke = trajectories.MDKE(
        field,
        pitchgrid,
        np.array(erhohat),
        np.array(nuhat),
        p1="2d",
        p2=4,
        gauge=gauge,
    )
    A = np.asarray(mdke.as_matrix())
    exact = np.abs(A).sum(axis=1)
    ub = np.asarray(mdke.abs_row_sum())

    # it must actually be an upper bound (allow tiny fp slack)
    np.testing.assert_array_less(exact * (1 - 1e-7), ub)

    ratio = ub / np.where(exact == 0, 1.0, exact)
    print(
        f"\nerhohat={erhohat:.0e} nuhat={nuhat:.0e}  tightness: "
        f"max {ratio.max():.3f}x, mean {ratio.mean():.3f}x  (N={exact.size})"
    )
    np.testing.assert_allclose(ratio, 1, atol=0.05)


@pytest.mark.parametrize("gauge", [True, False])
@pytest.mark.parametrize("weight", [0, 1])
def test_background_species(field, pitchgrid, speedgrid, species2, gauge, weight):
    """Test that background species are included correctly."""
    # first we get the full 2 species DKE operator
    operator_weights = jnp.ones(8).at[-1].set(0).at[-2].set(weight)
    Erho = jnp.array(1e3)
    Aboth = trajectories.DKE(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        gauge=gauge,
        operator_weights=operator_weights,
    )
    # then single species w/ other as background
    Ai = trajectories.DKE(
        field,
        pitchgrid,
        speedgrid,
        [species2[0]],
        Erho,
        [species2[1]],
        gauge=gauge,
        operator_weights=operator_weights,
    )
    Ae = trajectories.DKE(
        field,
        pitchgrid,
        speedgrid,
        [species2[1]],
        Erho,
        [species2[0]],
        gauge=gauge,
        operator_weights=operator_weights,
    )
    Aboth = Aboth.as_matrix()
    Ai = Ai.as_matrix()
    Ae = Ae.as_matrix()
    # the diagonal blocks of the full operator should be the same as the single species
    # operators with the background included
    n = Aboth.shape[0] // 2
    Aboth_i = Aboth[:n, :n]
    Aboth_e = Aboth[n:, n:]
    np.testing.assert_allclose(Ai, Aboth_i)
    np.testing.assert_allclose(Ae, Aboth_e)


# ---------------------------------------------------------------------------
# operator protocol sweep: out_structure / in_structure / transpose
# ---------------------------------------------------------------------------


def _check_transpose_protocol(op):
    """Square in/out structures; transpose materializes/acts as the matrix transpose."""
    assert op.out_structure() == op.in_structure()
    opT = op.transpose()
    assert opT.in_structure() == op.out_structure()
    assert opT.out_structure() == op.in_structure()
    M = op.as_matrix()
    # TransposedLinearOperator.as_matrix is defined as operator.as_matrix().T
    np.testing.assert_allclose(opT.as_matrix(), M.T)
    # the transpose action (via jax.linear_transpose) matches M.T @ v
    rng = np.random.default_rng(0)
    v = jnp.asarray(rng.standard_normal(M.shape[0]))
    ref = M.T @ v
    np.testing.assert_allclose(
        opT.mv(v), ref, rtol=1e-6, atol=1e-6 * np.max(np.abs(np.asarray(ref)))
    )


@pytest.mark.parametrize("cls", ["MDKETheta", "MDKEZeta", "MDKEPitch"])
def test_mdke_operator_transpose_protocol(cls, field, pitchgrid):
    op = getattr(trajectories, cls)(field, pitchgrid, np.array(1e3))
    _check_transpose_protocol(op)


def test_dke_Phi1_collisionless_invariant(species2):
    """Collisionless DKE with Phi_1 annihilates functions of total energy and mu.

    With no radial electric field the trajectories conserve the total energy
    W = m v^2 / 2 + q Phi_1 and the magnetic moment mu, so streaming, mirror force
    and the parallel electric field from Phi_1 must cancel on any f(W, mu), up to
    the same discretization error as without Phi_1. Also checks the radial ExB drift
    against the magnetic drift sign convention.
    """
    nt, nz, NFP = 21, 21, 5
    theta = np.linspace(0, 2 * np.pi, nt, endpoint=False)[:, None]
    zeta = np.linspace(0, 2 * np.pi / NFP, nz, endpoint=False)[None, :]
    Bmag = (
        2.5
        + 0.25 * np.cos(NFP * zeta)
        - 0.11 * np.cos(theta - NFP * zeta)
        - 0.05 * np.cos(theta)
    )
    field = Field.from_boozer(
        rho=0.5, Bmag=Bmag, I=0.3, G=14.4, iota=-0.88, Psi=-2.0, NFP=NFP
    )
    pitchgrid = UniformPitchAngleGrid(33)
    speedgrid = MaxwellSpeedGrid(4)
    Phi1 = 3e3 * (np.cos(theta) + 0.5 * np.sin(theta - NFP * zeta))

    qs = np.array([sp.species.charge for sp in species2])[:, None, None, None, None]
    Ts = np.array([sp.temperature for sp in species2])[:, None, None, None, None]
    x = speedgrid.x[None, :, None, None, None]
    xi = pitchgrid.xi[None, None, :, None, None]
    shape = (len(species2), speedgrid.nx, pitchgrid.nalpha, nt, nz)

    def residual(Phi1_f, Phi1_winds):
        """Max |L f| relative to the largest term, for f = exp(-W/T) * mu."""
        f = (
            np.exp(-(x**2) - qs * Phi1_f / (Ts * _JOULE_PER_EV))
            * x**2
            * (1 - xi**2)
            / field.Bmag
        )
        f = np.broadcast_to(f, shape).flatten()
        args = (field, pitchgrid, speedgrid, species2, np.array(0.0))
        ops = [
            trajectories.DKETheta(*args),
            trajectories.DKEZeta(*args),
            trajectories.DKEPitch(*args, Phi1=Phi1_winds),
            trajectories.DKESpeed(*args, Phi1=Phi1_winds),
        ]
        terms = [op.mv(f) for op in ops]
        return np.abs(sum(terms)).max() / max(np.abs(t).max() for t in terms)

    baseline = residual(np.zeros_like(Phi1), None)
    with_Phi1 = residual(Phi1, Phi1)
    without_Epar = residual(Phi1, None)
    assert with_Phi1 < 1.5 * baseline
    assert without_Epar > 1e2 * with_Phi1

    # v_E . grad(rho) with Phi_1 = B has the same geometric factor as the magnetic drift
    np.testing.assert_allclose(
        radial_ExB_drift(field, field.Bmag),
        -field.BxgradrhodotgradB / field.Bmag**2,
        atol=1e-12 * np.abs(field.BxgradrhodotgradB / field.Bmag**2).max(),
    )


@pytest.mark.parametrize("cls", ["DKETheta", "DKEZeta", "DKEPitch", "DKESpeed"])
def test_dke_operator_transpose_protocol(cls, field, pitchgrid, speedgrid, species2):
    op = getattr(trajectories, cls)(
        field, pitchgrid, speedgrid, species2, np.array(1e3)
    )
    _check_transpose_protocol(op)
