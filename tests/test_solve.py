"""Regression tests comparing yancc to monkes/sfincs etc."""

import json
import os
import subprocess
import sys
import time

import interpax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import elementary_charge, proton_mass

import yancc
from yancc._preconditioner import DKEMPreconditioner
from yancc._trajectories import MDKE
from yancc.field import Field
from yancc.solve import solve_dke, solve_dke_ambipolar, solve_mdke
from yancc.species import _JOULE_PER_EV, LocalMaxwellian
from yancc.velocity_grids import MaxwellSpeedGrid, UniformPitchAngleGrid


def _read_monkes_dat(path):
    data = np.loadtxt(path, skiprows=1)
    nuhat = data[:, 0]
    erhat = data[:, 1]
    nt = data[:, 2].astype(int)
    nz = data[:, 3].astype(int)
    nl = data[:, 4].astype(int)
    d11 = data[:, 5]
    d31 = data[:, 6]
    d13 = data[:, 7]
    d33 = data[:, 8]
    d33s = data[:, 9]
    walltime = data[:, 10]
    cputime = data[:, 11]

    data = {
        "nuhat": nuhat,
        "erhat": erhat,
        "nt": nt,
        "nz": nz,
        "nl": nl,
        "D11": d11,
        "D31": d31,
        "D13": d13,
        "D33": d33,
        "D33_spitzer": d33s,
        "wall time": walltime,
        "cpu time": cputime,
    }
    return data


# idx are chosen to have nu~1e-2-1e0, er~0,1e-3
# this is a reasonable range for testing at low resolution
@pytest.mark.parametrize("idx", [15, 20, 25, 51, 56, 61])
def test_solve_mdke_w7x_eim(idx):
    if os.environ.get("CI"):
        jax.clear_caches()
    config = {
        "dat_path": "tests/data/monkes_Monoenergetic_Database_w7x_eim.dat",
        "booz_path": "tests/data/boozmn_wout_w7x_eim.nc",
        "s": 0.200,
        "K11": 3.6462,
        "K13": 1.9095,
        "K31": 1.9095,
        "K33": 1.0,
        "B0": 2.43114357927517,
    }
    data_fortran = _read_monkes_dat(config["dat_path"])

    nt = 17
    nz = 33
    nl = 65
    field = Field.from_booz_xform(
        config["booz_path"], np.sqrt(config["s"]), nt, nz, cutoff=1e-5
    )
    # MONKES takes the magnitude of the Boozer Jacobian B_zeta + iota B_theta, which for
    # a field pointing along -zeta reverses B^theta, B^zeta and the Jacobian but keeps
    # the covariant components. Its coefficients are then those of the field in the
    # file with the opposite radial electric field and opposite signs of D13 and D31.
    sign = float(jnp.sign(field.G + field.iota * field.I))
    pitchgrid = UniformPitchAngleGrid(nl)

    erhat = data_fortran["erhat"][idx]
    nuhat = data_fortran["nuhat"][idx]
    print(f"Running i={idx}, nuhat={nuhat:.3e}, erhat={erhat:.3e}")
    t1 = time.perf_counter()
    sol, info = jax.block_until_ready(
        solve_mdke(
            field,
            pitchgrid,
            sign * erhat * field.a_minor,
            nuhat,
            verbose=2,
            multigrid_options={"coarse_N": 1000},
        )
    )
    t2 = time.perf_counter()
    print(f"Took {t2 - t1:.3e} s")
    Dij = sol.get("Dij_DKES")

    D11_yancc = Dij[0, 0]
    D31_yancc = sign * Dij[2, 0]
    D13_yancc = sign * Dij[0, 2]
    D33_yancc = Dij[2, 2]
    np.testing.assert_allclose(
        D11_yancc,
        data_fortran["D11"][idx],
        rtol=5e-2,
        err_msg=f"i={idx}, nuhat={nuhat:.3e}, erhat={erhat:.3e}",
    )
    np.testing.assert_allclose(
        D31_yancc,
        data_fortran["D31"][idx],
        rtol=5e-2,
        atol=1e-4,  # these can be near zero
        err_msg=f"i={idx}, nuhat={nuhat:.3e}, erhat={erhat:.3e}",
    )
    np.testing.assert_allclose(
        D13_yancc,
        data_fortran["D13"][idx],
        rtol=5e-2,
        atol=1e-4,  # these can be near zero
        err_msg=f"i={idx}, nuhat={nuhat:.3e}, erhat={erhat:.3e}",
    )
    np.testing.assert_allclose(
        D33_yancc,
        data_fortran["D33"][idx],
        rtol=5e-2,
        err_msg=f"i={idx}, nuhat={nuhat:.3e}, erhat={erhat:.3e}",
    )

    # also check onsager symmetry
    np.testing.assert_allclose(
        D31_yancc,
        -D13_yancc,
        rtol=1e-2,
        atol=1e-4,  # these can be near zero
        err_msg=f"i={idx}, nuhat={nuhat:.3e}, erhat={erhat:.3e}",
    )


@pytest.mark.parametrize("nuhat", [1e-2, 1e1])
@pytest.mark.parametrize("erhohat", [0.0, 1e-3])
def test_solve_field_types(nuhat, erhohat):
    """Test solving the MDKE with the same physical field in different coordinates."""
    if os.environ.get("CI"):
        jax.clear_caches()
    # desc imports its submodules lazily, so import one that needs jax to check
    # that the installed desc is compatible
    pytest.importorskip("desc.equilibrium")
    pytest.importorskip("gvec")
    import desc.io  # pyright: ignore[reportMissingImports]

    eq = desc.io.load("tests/data/NCSX_output.h5")[-1]

    nt = 17
    nz = 37
    rho = 0.5

    field1 = Field.from_desc(eq, rho, nt, nz)
    field2 = Field.from_vmec("tests/data/wout_NCSX.nc", rho, nt, nz)
    field3 = Field.from_booz_xform("tests/data/boozmn_wout_NCSX.nc", rho, nt, nz)
    field4 = Field.from_ipp_bc("tests/data/NCSX.bc", rho, nt, nz)
    field5 = Field.from_gvec("tests/data/gvec_NCSX", rho, nt, nz)
    pitchgrid = UniformPitchAngleGrid(73)

    sol1, info1 = solve_mdke(field1, pitchgrid, erhohat, nuhat, verbose=True)
    sol2, info2 = solve_mdke(field2, pitchgrid, erhohat, nuhat, verbose=True)
    sol3, info3 = solve_mdke(field3, pitchgrid, erhohat, nuhat, verbose=True)
    sol4, info4 = solve_mdke(field4, pitchgrid, erhohat, nuhat, verbose=True)
    sol5, info5 = solve_mdke(field5, pitchgrid, erhohat, nuhat, verbose=True)

    D1 = sol1.get("Dij")
    D2 = sol2.get("Dij")
    D3 = sol3.get("Dij")
    D4 = sol4.get("Dij")
    D5 = sol5.get("Dij")

    np.testing.assert_allclose(D1[0, 0], D2[0, 0], rtol=1e-2, atol=0)
    np.testing.assert_allclose(D1[0, 0], D3[0, 0], rtol=2e-2, atol=0)
    np.testing.assert_allclose(D1[0, 0], D4[0, 0], rtol=2e-2, atol=0)
    # the GVEC field uses different angles, with a different discretization error
    # on this surface grid, which is a few percent at high collisionality
    np.testing.assert_allclose(D1[0, 0], D5[0, 0], rtol=5e-2, atol=0)

    np.testing.assert_allclose(D1[0, 2], D2[0, 2], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(D1[0, 2], D3[0, 2], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(D1[0, 2], D4[0, 2], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(D1[0, 2], D5[0, 2], rtol=1e-2, atol=1e-2)

    np.testing.assert_allclose(D1[2, 0], D2[2, 0], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(D1[2, 0], D3[2, 0], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(D1[2, 0], D4[2, 0], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(D1[2, 0], D5[2, 0], rtol=1e-2, atol=1e-2)

    np.testing.assert_allclose(D1[2, 2], D2[2, 2], rtol=1e-2, atol=0)
    np.testing.assert_allclose(D1[2, 2], D3[2, 2], rtol=1e-2, atol=0)
    np.testing.assert_allclose(D1[2, 2], D4[2, 2], rtol=1e-2, atol=0)
    np.testing.assert_allclose(D1[2, 2], D5[2, 2], rtol=1e-2, atol=0)


@pytest.mark.parametrize("idx", [0, 10, 20])
def test_solve_dke_ncsx_2species(idx):
    """Test solving 2-species (electron + hydrogen) DKE vs sfincs."""
    if os.environ.get("CI"):
        jax.clear_caches()
    rho = 0.5
    # electron (species 1) and hydrogen (species 2), both with:
    # n = 1.5e20 / m^3     # noqa E800
    # T = 0.8 keV
    # dn/dr = -0.4e20 / m^4
    # dT/dr = -2.0 keV/m
    # full Fokker-Planck collision operator with full trajectories.
    # The collisionality was set using ln(Lambda) = 17.
    # NOTE: na/nt/nz are deliberately even here to regression-test that even
    # angular/pitch resolutions are supported (odd is not required).
    nt = 16
    nz = 30
    na = 62
    nx = 6
    field = Field.from_vmec("tests/data/wout_NCSX.nc", rho, nt, nz)
    pitchgrid = UniformPitchAngleGrid(na)
    speedgrid = MaxwellSpeedGrid(nx)
    species = [
        LocalMaxwellian(
            yancc.species.Electron,
            0.8e3,
            1.5e20,
            -2e3 * field.a_minor,
            -0.4e20 * field.a_minor,
        ),
        LocalMaxwellian(
            yancc.species.Hydrogen,
            0.8e3,
            1.5e20,
            -2e3 * field.a_minor,
            -0.4e20 * field.a_minor,
        ),
    ]

    path = "tests/data/20260528-01_sfincs_yancc_benchmark_NCSX_2species_Er_scan.txt"
    sfincs_raw = np.loadtxt(path, skiprows=1)
    sfincs_data = {
        "Er": sfincs_raw[:, 0],
        "FSABFlow_electron": sfincs_raw[:, 1],
        "FSABFlow_H": sfincs_raw[:, 2],
        "particleFlux_electron": sfincs_raw[:, 3] / field.a_minor,
        "particleFlux_H": sfincs_raw[:, 4] / field.a_minor,
        "heatFlux_electron": sfincs_raw[:, 5] / field.a_minor,
        "heatFlux_H": sfincs_raw[:, 6] / field.a_minor,
    }

    Er = sfincs_data["Er"][idx]
    print("Er:", Er)

    t0 = time.perf_counter()
    sol, info = solve_dke(
        field,
        pitchgrid,
        speedgrid,
        species,
        Erho=Er * field.a_minor * 1000,  # Er in kV/m
        coulomb_log=17,
        verbose=2,
        rtol=1e-5,
        multigrid_options={"max_grids": 3, "coarse_N": 2000},
    )
    t1 = time.perf_counter()
    print("TIME:", t1 - t0)

    # tolerances could be tighter with higher resolution, but this isn't meant to be
    # a real benchmark, just a quick check for dumb mistakes. These qtys pass though
    # zero so we use an atol set to the average magnitude, so roughly rtol=5%
    np.testing.assert_allclose(
        sol.get("FSABFlow_sfincs")[0],
        sfincs_data["FSABFlow_electron"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["FSABFlow_electron"]))),
    )
    np.testing.assert_allclose(
        sol.get("FSABFlow_sfincs")[1],
        sfincs_data["FSABFlow_H"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["FSABFlow_H"]))),
    )
    np.testing.assert_allclose(
        sol.get("particleFlux_vm_rN_sfincs")[0],
        sfincs_data["particleFlux_electron"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["particleFlux_electron"]))),
    )
    np.testing.assert_allclose(
        sol.get("particleFlux_vm_rN_sfincs")[1],
        sfincs_data["particleFlux_H"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["particleFlux_H"]))),
    )
    np.testing.assert_allclose(
        sol.get("heatFlux_vm_rN_sfincs")[0],
        sfincs_data["heatFlux_electron"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["heatFlux_electron"]))),
    )
    np.testing.assert_allclose(
        sol.get("heatFlux_vm_rN_sfincs")[1],
        sfincs_data["heatFlux_H"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["heatFlux_H"]))),
    )


@pytest.mark.parametrize("idx", [0, 10, 20])
def test_solve_dke_ncsx_1species(idx):
    """Test solving DKE vs sfincs."""
    if os.environ.get("CI"):
        jax.clear_caches()
    rho = 0.5
    # hydrogen ion charge and mass (no electrons)
    # n = 1.5e20 / m^3     # noqa: ERA001
    # T = 0.8 keV
    # dn/dr = -0.4e20 / m^4
    # dT/dr = -2.0 keV/m
    # full Fokker-Planck collision operator with full trajectories.
    # The collisionality was set using ln(Lambda) = 17.
    # note that increasing this resolution slightly will get reduce errors w/ sfincs
    # to < 1% but we need this to run with limited time/memory on github CI
    nt = 15
    nz = 31
    na = 61
    nx = 6
    field = Field.from_vmec("tests/data/wout_NCSX.nc", rho, nt, nz)
    pitchgrid = UniformPitchAngleGrid(na)
    speedgrid = MaxwellSpeedGrid(nx)
    species = [
        LocalMaxwellian(
            yancc.species.Hydrogen,
            0.8e3,
            1.5e20,
            -2e3 * field.a_minor,
            -0.4e20 * field.a_minor,
        )
    ]

    path = "tests/data/20251212-01_sfincs_yancc_benchmark_NCSX_1species_Er_scan.txt"
    sfincs_data = np.loadtxt(path, skiprows=1)
    sfincs_data = {
        "Er": sfincs_data[:, 0],
        "FSABFlow": sfincs_data[:, 1],
        "particleFlux_vm_rN": sfincs_data[:, 2] / field.a_minor,
        "heatFlux_vm_rN": sfincs_data[:, 3] / field.a_minor,
        "energy_source": sfincs_data[:, 4],
    }

    Er = sfincs_data["Er"][idx]
    print("Er:", Er)

    t0 = time.perf_counter()
    sol, info = solve_dke(
        field,
        pitchgrid,
        speedgrid,
        species,
        Erho=Er * field.a_minor * 1000,  # Er in kV/m
        coulomb_log=17,
        verbose=2,
        rtol=1e-5,
        multigrid_options={"max_grids": 3, "coarse_N": 2000},
    )
    t1 = time.perf_counter()
    print("TIME:", t1 - t0)

    # tolerances could be tighter with higher resolution, but this isn't meant to be
    # a real benchmark, just a quick check for dumb mistakes. These qtys pass though
    # zero so we use an atol set to the average magnitude, so roughly rtol=5%
    np.testing.assert_allclose(
        sol.get("FSABFlow_sfincs"),
        sfincs_data["FSABFlow"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["FSABFlow"]))),
    )
    np.testing.assert_allclose(
        sol.get("particleFlux_vm_rN_sfincs"),
        sfincs_data["particleFlux_vm_rN"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["particleFlux_vm_rN"]))),
    )
    np.testing.assert_allclose(
        sol.get("heatFlux_vm_rN_sfincs"),
        sfincs_data["heatFlux_vm_rN"][idx],
        atol=5e-2 * float(np.mean(np.abs(sfincs_data["heatFlux_vm_rN"]))),
    )
    # Check the remaining SFINCS-normalization outputs by inverting their
    # normalization and comparing to the raw physical quantity. These use the
    # default kwargs from yancc.solution: Tbar=1 keV, mbar=proton, nbar=1e20,
    # Bbar=1, Rbar=1.
    Tbar = 1e3 * _JOULE_PER_EV
    mbar = proton_mass
    nbar = 1e20
    Bbar = 1.0
    Rbar = 1.0
    vbar = np.sqrt(2 * Tbar / mbar)
    density = np.array([sp.density for sp in species])

    # J|| = sum_s q_s n_s V||_s
    qs = np.array([sp.species.charge for sp in species])
    Vpar = np.asarray(sol.get("V||"))
    Jpar_expected = (qs[:, None, None] * density[:, None, None] * Vpar).sum(axis=0)
    np.testing.assert_allclose(sol.get("J||"), Jpar_expected, rtol=1e-10)

    # flow_sfincs = V|| * n_s / (nbar * vbar)
    np.testing.assert_allclose(
        sol.get("flow_sfincs") * (nbar * vbar) / density[:, None, None],
        Vpar,
        rtol=1e-10,
    )

    # FSABjHat_sfincs = <J||B> / (e * nbar * vbar * Bbar)
    np.testing.assert_allclose(
        sol.get("FSABjHat_sfincs") * (elementary_charge * nbar * vbar * Bbar),
        sol.get("<J||B>"),
        rtol=1e-10,
    )

    # j_rN_sfincs = J_rho * Rbar / (e * nbar * vbar)  # noqa: ERA001
    np.testing.assert_allclose(
        sol.get("j_rN_sfincs") * (elementary_charge * nbar * vbar) / Rbar,
        sol.get("J_rho"),
        rtol=1e-10,
    )

    # jHat_sfincs = J|| / (e * nbar * vbar)
    np.testing.assert_allclose(
        sol.get("jHat_sfincs") * (elementary_charge * nbar * vbar),
        sol.get("J||"),
        rtol=1e-10,
    )


def test_solve_dke_ncsx_with_dkem_preconditioner():
    """Solve the NCSX problem using DKEMPreconditioner (monoenergetic per-x
    preconditioner stack) passed in via the M= kwarg, and check it converges
    to the same answer as the default DKEPreconditioner.
    """
    if os.environ.get("CI"):
        jax.clear_caches()
    rho = 0.5
    nt = 15
    nz = 31
    na = 61
    nx = 6
    field = Field.from_vmec("tests/data/wout_NCSX.nc", rho, nt, nz)
    pitchgrid = UniformPitchAngleGrid(na)
    speedgrid = MaxwellSpeedGrid(nx)
    species = [
        LocalMaxwellian(
            yancc.species.Hydrogen,
            0.8e3,
            1.5e20,
            -2e3 * field.a_minor,
            -0.4e20 * field.a_minor,
        )
    ]
    C_scale = 17 / yancc.species._coulomb_logarithm(species[0], species[0])
    operator_weights = jnp.ones(8).at[-4:].set(C_scale).at[-1:].set(0)

    path = "tests/data/20251212-01_sfincs_yancc_benchmark_NCSX_1species_Er_scan.txt"
    sfincs_data = np.loadtxt(path, skiprows=1)
    Er = sfincs_data[10, 0]  # one Er value, midrange
    Erho = Er * field.a_minor * 1000

    M = DKEMPreconditioner(
        field=field,
        pitchgrid=pitchgrid,
        speedgrid=speedgrid,
        species=species,
        Erho=Erho,
        max_grids=3,
        coarse_N=2000,
    )

    sol_dkem, info_dkem = solve_dke(
        field,
        pitchgrid,
        speedgrid,
        species,
        Erho=Erho,
        operator_weights=operator_weights,
        verbose=1,
        rtol=1e-5,
        M=M,
    )
    assert info_dkem["success"]

    # Cross-check against the default DKEPreconditioner result.
    sol_default, info_default = solve_dke(
        field,
        pitchgrid,
        speedgrid,
        species,
        Erho=Erho,
        operator_weights=operator_weights,
        verbose=1,
        rtol=1e-5,
        multigrid_options={"max_grids": 3, "coarse_N": 2000},
    )
    assert info_default["success"]

    for qty in ("<particle_flux>", "<heat_flux>", "<V||B>"):
        a = sol_dkem.get(qty)
        b = sol_default.get(qty)
        np.testing.assert_allclose(a, b, rtol=5e-3, atol=5e-3 * float(np.abs(b).max()))


def _jvp_1_arg(fun, x0, argnum, rel_step, abs_step):
    xh = x0.copy().at[argnum].add(abs_step + rel_step * abs(x0[argnum]))
    xl = x0.copy().at[argnum].add(-abs_step - rel_step * abs(x0[argnum]))
    h = xh[argnum] - xl[argnum]
    fh = fun(xh)
    fl = fun(xl)
    return (fh - fl) / h


def test_solve_dke_multispecies_warm_start(field, species2):
    """Two-species solve, then a warm-started re-solve reusing the subspace U and f1.

    Low resolution and maxiter=2 - this exercises the multi-species operator-weight
    path and the U/f1 recycling branches, not convergence/accuracy.
    """
    if os.environ.get("CI"):
        jax.clear_caches()
    pitchgrid = UniformPitchAngleGrid(7)
    speedgrid = MaxwellSpeedGrid(2)
    Erho = 100.0

    sol, info = solve_dke(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        maxiter=2,
        rtol=1e-12,
        verbose=2,
    )
    size = len(species2) * speedgrid.nx * pitchgrid.nalpha * field.ntheta * field.nzeta
    f1 = np.asarray(sol.f1).reshape(-1)
    assert f1.size == size
    U = info["U"]
    assert U[0].shape[0] == size
    assert U[1].shape[0] == 2 * len(species2)

    # warm-start: feed back the recycled Krylov subspace U and the previous iterate,
    # U as a single stacked array as well as (f, sources) parts are accepted. Also
    # split over a (single device) mesh, which applies all the sharding constraints
    # without changing the result.
    mesh = jax.make_mesh(
        (1, 1), ("species", "speed"), axis_types=(jax.sharding.AxisType.Auto,) * 2
    )
    sol2, info2 = solve_dke(
        field,
        pitchgrid,
        speedgrid,
        species2,
        Erho,
        maxiter=2,
        rtol=1e-12,
        verbose=2,
        U=jnp.concatenate(U),
        f1=sol.f1_krylov,
        mesh=mesh,
    )
    np.testing.assert_allclose(sol.f1, sol2.f1, atol=1e-12, rtol=1e-8)
    assert info2["nmv"] < info["nmv"]


# The mesh uses 4 of 8 CPU devices. XLA's CPU runtime has a thread per device or per
# core, whichever is more, and when a mesh spans every one of those threads they can
# all block in collectives waiting on a device that never gets to run. Spare devices
# keep threads free.
_MULTIDEVICE_PREAMBLE = """
import json, sys
import jax
jax.config.update("jax_num_cpu_devices", 8)
jax.config.update("jax_enable_x64", True)
import numpy as np
sys.path.insert(0, sys.argv[1])
import conftest
from yancc import (
    MaxwellSpeedGrid, UniformPitchAngleGrid, solve_dke, solve_dke_ambipolar
)

field = conftest.field.__wrapped__()
species = conftest.species2.__wrapped__()
mesh = jax.make_mesh(
    (2, 2),
    ("species", "speed"),
    axis_types=(jax.sharding.AxisType.Auto,) * 2,
    devices=jax.devices()[:4],
)
"""

_MULTIDEVICE_SCRIPT = (
    _MULTIDEVICE_PREAMBLE
    + """
pitchgrid, speedgrid = UniformPitchAngleGrid(7), MaxwellSpeedGrid(2)
sol0, info0 = solve_dke(field, pitchgrid, speedgrid, species, 100.0, rtol=1e-10)
sol1, info1 = solve_dke(
    field, pitchgrid, speedgrid, species, 100.0, rtol=1e-10, mesh=mesh
)

# ambipolar root search around the ion root, with the preconditioner built on the mesh
# once and reused for every solve. Fewer speeds don't resolve that root.
Escale = float(field.a_minor * species[0].v_thermal * field.Bmag_fsa)
bounds = (-4e-2 * Escale, -2e-2 * Escale)
amb = [
    solve_dke_ambipolar(
        field, pitchgrid, MaxwellSpeedGrid(4), species, 1, bounds=bounds,
        reuse_preconditioner=True, mesh=m,
    )
    for m in (None, mesh)
]

print(json.dumps({
    "nmv": [int(info0["nmv"]), int(info1["nmv"])],
    "amb_Erho": [float(a[0][0]) for a in amb],
    "amb_nmv": [int(a[2]["nmv_total"]) for a in amb],
    "amb_success": [bool(a[2]["success"][0]) for a in amb],
    "amb_f1_shard": amb[1][1][0].f1.addressable_shards[0].data.size
    / amb[1][1][0].f1.size,
    "f1_diff": float(np.abs(sol1.f1 - sol0.f1).max() / np.abs(sol0.f1).max()),
    "ndevices": len(sol1.f1.sharding.device_set),
    "f1_shard": sol1.f1.addressable_shards[0].data.size / sol1.f1.size,
    "U_shard": info1["U"][0].addressable_shards[0].data.size / info1["U"][0].size,
}))
"""
)

_MULTIDEVICE_MEMORY_SCRIPT = (
    _MULTIDEVICE_PREAMBLE
    + """
# compiled but not run, at a resolution where the fine grids rather than the
# replicated coarse direct solve dominate memory
field = field.resample(21, 53)
pitchgrid, speedgrid = UniformPitchAngleGrid(49), MaxwellSpeedGrid(8)


def temp_bytes(mesh):
    def f1():
        sol, _ = solve_dke(
            field, pitchgrid, speedgrid, species, 100.0, mesh=mesh,
            multigrid_options={"coarse_N": 1000},
        )
        return sol.f1

    return jax.jit(f1).lower().compile().memory_analysis().temp_size_in_bytes


print(json.dumps({"temp_ratio": temp_bytes(mesh) / temp_bytes(None)}))
"""
)


def _run_multidevice(script):
    """Run a script on many CPU devices in a fresh process, returning its JSON output.

    The number of CPU devices is fixed when JAX starts, so these run in a separate
    process to leave the rest of the tests on a single device.
    """
    tests = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    # run against the same yancc as this process
    root = os.path.dirname(os.path.dirname(os.path.abspath(yancc.__file__)))
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])

    # Despite the spare devices, XLA's CPU runtime may still deadlock in a collective
    # and abort the process once its rendezvous timeout expires. That is independent of
    # the script, so such an abort is retried.
    def run():
        return subprocess.run(
            [sys.executable, "-c", script, tests],
            env=env,
            capture_output=True,
            text=True,
        )

    out = run()
    for _ in range(2):
        if out.returncode == 0 or "rendezvous" not in out.stderr:
            break
        out = run()
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_solve_dke_mesh_multidevice():
    """Solves split across 4 CPU devices match unsplit ones.

    Covers solve_dke and solve_dke_ambipolar.
    """
    res = _run_multidevice(_MULTIDEVICE_SCRIPT)
    assert res["nmv"][0] == res["nmv"][1]
    assert all(res["amb_success"])
    assert res["amb_nmv"][0] == res["amb_nmv"][1]
    np.testing.assert_allclose(res["amb_Erho"][0], res["amb_Erho"][1], rtol=1e-10)
    assert res["amb_f1_shard"] == 0.25
    assert res["f1_diff"] < 1e-10
    # split by species and speed, so each device holds a quarter of f1 and of U
    assert res["ndevices"] == 4
    assert res["f1_shard"] == 0.25
    assert res["U_shard"] == 0.25


def test_solve_dke_mesh_memory():
    """A solve split across 4 CPU devices needs about a quarter of the memory each."""
    res = _run_multidevice(_MULTIDEVICE_MEMORY_SCRIPT)
    # ideally 1/4, plus the coarse direct solve and fluid blocks, which every device
    # holds whole
    assert res["temp_ratio"] < 0.35


def test_solve_dke_mesh_validation(field, pitchgrid, speedgrid, species2):
    """Meshes that can't split the problem evenly by species and speed are rejected.

    Validation only needs the mesh shape, so a single device repeated stands in for
    several.
    """
    Auto = jax.sharding.AxisType.Auto

    def mesh(shape, names, types=None):
        devices = np.array(jax.devices()[:1] * int(np.prod(shape))).reshape(shape)
        types = (Auto,) * len(names) if types is None else types
        return jax.sharding.Mesh(devices, names, axis_types=types)

    ns, nx = len(species2), speedgrid.nx
    bad = [
        (jax.devices()[0], "must be a jax.sharding.Mesh"),
        (mesh((1,), ("pitch",)), "unknown axis names"),
        (mesh((1,), ("species",), (jax.sharding.AxisType.Explicit,)), "Auto"),
        (mesh((ns + 1,), ("species",)), "doesn't divide the number of species"),
        (mesh((ns, nx + 1), ("species", "speed")), "doesn't divide the number of"),
        (mesh((nx,), ("speed",)), "one device per species"),
    ]
    for m, match in bad:
        with pytest.raises((ValueError, TypeError), match=match):
            solve_dke(field, pitchgrid, speedgrid, species2, 1e3, mesh=m)


def test_solve_dke_derivatives(field, pitchgrid, speedgrid):
    # these are super low res, just to test jax logic, not physical correctness
    if os.environ.get("CI"):
        jax.clear_caches()

    def foo(inputs):
        n, T, dn, dT, Er = inputs
        species = [yancc.species.LocalMaxwellian(yancc.species.Hydrogen, T, n, dT, dn)]
        sol, info = solve_dke(
            field, pitchgrid, speedgrid, species, Er, verbose=2, rtol=1e-12
        )
        return jnp.array(
            [sol.get("<particle_flux>"), sol.get("<heat_flux>"), sol.get("<V||B>")]
        ).squeeze()

    n = 1e19
    T = 1e3
    dn = -1e19
    dT = -1e3
    Er = 1e3
    inputs = jnp.array([n, T, dn, dT, Er])
    Jfd = jnp.array([_jvp_1_arg(foo, inputs, i, 1e-3, 0.0) for i in range(len(inputs))])
    Jf = jax.jacfwd(foo)(inputs)
    Jr = jax.jacrev(foo)(inputs)
    np.testing.assert_allclose(Jr, Jf, rtol=1e-10)
    np.testing.assert_allclose(Jr, Jfd.T, rtol=1e-6)
    np.testing.assert_allclose(Jf, Jfd.T, rtol=1e-6)


def test_solve_dke_ambipolar(field, pitchgrid, speedgrid, species2):
    """Deflated ambipolar root search with a reused preconditioner.

    Asks for more roots than exist in the bracket, so it also exercises the
    not-found branch. Low resolution, not a physics check.
    """
    if os.environ.get("CI"):
        jax.clear_caches()
    # bracket around the ion root, in Erho [V], from bounds in E*
    Escale = float(field.a_minor * species2[0].v_thermal * field.Bmag_fsa)
    bounds = (-4e-2 * Escale, -2e-2 * Escale)
    with pytest.raises(RuntimeError, match="lower < upper"):
        solve_dke_ambipolar(
            field, pitchgrid, speedgrid, species2, 1, bounds=(bounds[1], bounds[0])
        )
    with pytest.raises(RuntimeError, match="finite"):
        solve_dke_ambipolar(
            field, pitchgrid, speedgrid, species2, 1, bounds=(bounds[0], np.inf)
        )
    # outside the default bounds, E* = +-0.1
    with pytest.raises(RuntimeError, match="within bounds"):
        solve_dke_ambipolar(field, pitchgrid, speedgrid, species2, 1, Erho0=Escale)
    with pytest.raises(ValueError):
        solve_dke_ambipolar(
            field, pitchgrid, speedgrid, species2, 1, bounds=bounds, U=jnp.zeros(1)
        )
    with pytest.raises(ValueError):
        solve_dke_ambipolar(
            field,
            pitchgrid,
            speedgrid,
            species2,
            1,
            bounds=bounds,
            scale="foo",  # pyright: ignore[reportArgumentType]
        )
    with pytest.raises(RuntimeError, match="positive"):
        solve_dke_ambipolar(
            field, pitchgrid, speedgrid, species2, 1, bounds=bounds, scale=0.0
        )
    with pytest.raises(AssertionError):
        solve_dke_ambipolar(
            field, pitchgrid, speedgrid, species2, 1, bounds=bounds, method="bisect"
        )
    with pytest.raises(ValueError):
        solve_dke_ambipolar(
            field,
            pitchgrid,
            speedgrid,
            species2,
            1,
            bounds=bounds,
            root_options={"verbose": 1},
        )

    Erho, sols, info = solve_dke_ambipolar(
        field,
        pitchgrid,
        speedgrid,
        species2,
        2,
        bounds=bounds,
        reuse_preconditioner=True,
        verbose=1,
        root_options={"method": "secant", "max_stall": 5},
    )
    assert info["success"][0]
    assert not info["success"][1]
    assert bounds[0] <= Erho[0] <= bounds[1]
    assert np.isinf(Erho[1])
    assert np.all(np.isnan(sols[1].f1))

    qs = np.array([sp.species.charge for sp in species2])
    currents = qs * sols[0].get("<particle_flux>")
    # returned solution is the one the reported residual was computed from, and the
    # automatic scale is the size of the current at the initial guess
    np.testing.assert_allclose(
        currents.sum() / info["scale"], info["residual"][0], rtol=1e-8
    )
    # the cost of each root excludes the solves before it, which are all in the total
    assert 0 < info["nmv"].sum() <= info["nmv_total"]
    assert abs(currents.sum()) < 1e-4 * info["scale"]

    # independent, tightly converged solve at the returned root. The radial current is
    # a small difference of the species currents, so the Krylov tolerance of the search
    # limits how close to ambipolar the root is to more than ftol
    sol, _ = solve_dke(
        field, pitchgrid, speedgrid, species2, Erho[0], rtol=1e-8, maxiter=20
    )
    currents = qs * sol.get("<particle_flux>")
    assert abs(currents.sum()) < 5e-4 * np.abs(currents).sum()
    np.testing.assert_allclose(
        sols[0].get("<particle_flux>"), sol.get("<particle_flux>"), rtol=2e-4
    )

    # the rational approximation finds the same root
    Erho_aaa, sols_aaa, info_aaa = solve_dke_ambipolar(
        field,
        pitchgrid,
        speedgrid,
        species2,
        2,
        bounds=bounds,
        reuse_preconditioner=True,
        root_options={"method": "aaa"},
    )
    assert info_aaa["success"][0]
    assert not info_aaa["success"][1]
    assert np.isinf(Erho_aaa[1])
    currents = qs * sols_aaa[0].get("<particle_flux>")
    np.testing.assert_allclose(
        currents.sum() / info_aaa["scale"], info_aaa["residual"][0], rtol=1e-8
    )
    assert abs(currents.sum()) < 1e-4 * info_aaa["scale"]
    np.testing.assert_allclose(Erho_aaa[0], Erho[0], rtol=1e-2)
    assert 0 < info_aaa["nmv"].sum() <= info_aaa["nmv_total"]


def test_solve_dke_ambipolar_auto_method(field, pitchgrid, speedgrid, species2):
    """The default automatic method picks the finder from the number of roots requested.

    Options that only one finder accepts show which one was called, and are rejected
    before any solve is done.
    """
    for num_roots, option in [(1, {"maxevals": 5}), (2, {"max_stall": 5})]:
        with pytest.raises(TypeError, match=next(iter(option))):
            solve_dke_ambipolar(
                field,
                pitchgrid,
                speedgrid,
                species2,
                num_roots,
                scale=1.0,
                root_options=option,
            )


def _ambipolar_root_and_flux(field, pitchgrid, speedgrid):
    """Function of ln T0 (ion temperature scale) and root finding method, returning the
    ambipolar Erho and ion particle flux there, for a single root with tight tolerances.
    """

    def species(lnT):
        T0 = 6.60e4 * jnp.exp(lnT)
        return [
            yancc.species.GlobalMaxwellian(
                yancc.species.Hydrogen,
                lambda x: T0 * (1 - x**2),
                lambda x: 5e19 * (1 - x**4),
            ).localize(0.5),
            yancc.species.GlobalMaxwellian(
                yancc.species.Electron,
                lambda x: 2.00e4 * (1 - x**2),
                lambda x: 5e19 * (1 - x**4),
            ).localize(0.5),
        ]

    Escale = float(field.a_minor * species(0.0)[0].v_thermal * field.Bmag_fsa)

    def foo(lnT, method):
        Erho, sols, _ = solve_dke_ambipolar(
            field,
            pitchgrid,
            speedgrid,
            species(lnT),
            1,
            bounds=(-4e-2 * Escale, -2e-2 * Escale),
            root_options={"method": method, "ftol": 1e-7},
            rtol=1e-9,
            maxiter=40,
        )
        return jnp.stack([Erho[0], sols[0].get("<particle_flux>")[0]])

    return foo


def test_solve_dke_ambipolar_derivatives(field, pitchgrid, speedgrid):
    """Roots and fluxes differentiate correctly in forward and reverse mode.

    Finite differences are of the converged search, so they check that the derivatives
    of the root and the solution at it include how the root moves. The derivatives
    don't depend on how the root was found, so each search method is only run in one
    mode, covering both modes and both types of search.
    """
    if os.environ.get("CI"):
        jax.clear_caches()
    foo = _ambipolar_root_and_flux(field, pitchgrid, speedgrid)
    h = 1e-3
    x = jnp.array(0.0)
    Jfd = (foo(x + h, "aaa") - foo(x - h, "aaa")) / (2 * h)
    Jf = jax.jacfwd(foo)(x, "aaa")
    Jr = jax.jacrev(foo)(x, "secant")
    np.testing.assert_allclose(Jf, Jfd, rtol=2e-3)
    np.testing.assert_allclose(Jr, Jf, rtol=1e-4)


def test_solve_dke_ambipolar_second_derivatives(field, pitchgrid, speedgrid):
    """Forward over reverse second derivatives of the root and flux, for both finders.

    The reference is a finite difference of the reverse mode first derivative, which
    is limited by the step to a few parts in a thousand. The two finders find the same
    root, so their second derivatives must agree much more closely than that.
    """
    if os.environ.get("CI"):
        jax.clear_caches()
    foo = _ambipolar_root_and_flux(field, pitchgrid, speedgrid)
    x = jnp.array(0.0)
    h = 1e-2
    first = jax.jacrev(foo)
    Hfd = (first(x + h, "aaa") - first(x - h, "aaa")) / (2 * h)
    H = {method: jax.jacfwd(jax.jacrev(foo))(x, method) for method in ("aaa", "secant")}
    np.testing.assert_allclose(H["aaa"], Hfd, rtol=1e-2)
    np.testing.assert_allclose(H["secant"], H["aaa"], rtol=1e-4)


def test_solve_dke_coulomb_log_override(field, pitchgrid, speedgrid):
    """coulomb_log kwarg: fixed value changes result; matches computed when equal."""
    if os.environ.get("CI"):
        jax.clear_caches()
    species = [LocalMaxwellian(yancc.species.Hydrogen, 1e3, 1e19, -1e3, -1e19)]

    computed_ln = float(yancc.species._coulomb_logarithm(species[0], species[0]))
    fixed_ln = computed_ln * 2

    sol_default, _ = solve_dke(field, pitchgrid, speedgrid, species, 0.0, rtol=1e-10)
    sol_fixed, _ = solve_dke(
        field, pitchgrid, speedgrid, species, 0.0, rtol=1e-10, coulomb_log=fixed_ln
    )
    sol_matching, _ = solve_dke(
        field, pitchgrid, speedgrid, species, 0.0, rtol=1e-10, coulomb_log=computed_ln
    )

    flux_default = float(sol_default.get("<particle_flux>")[0])
    flux_fixed = float(sol_fixed.get("<particle_flux>")[0])
    flux_matching = float(sol_matching.get("<particle_flux>")[0])

    # a doubled lnLambda changes the collisionality, so fluxes should differ
    assert abs(flux_fixed - flux_default) > 1e-3 * abs(flux_default)
    # setting coulomb_log to the computed value should reproduce the default
    np.testing.assert_allclose(flux_matching, flux_default, rtol=1e-6)


def test_solve_mdke_tokamak_axisymmetric():
    """Axisymmetric (tokamak) MDKE: nzeta=1 reproduces a zeta-resolved solve.

    A tokamak field is independent of zeta, so the toroidal derivative drops
    (d/dzeta == 0) and a single toroidal point (nzeta=1) must reproduce the
    transport coefficients computed on a zeta-resolved grid.
    """
    if os.environ.get("CI"):
        jax.clear_caches()
    wout = "tests/data/wout_DSHAPE.nc"  # axisymmetric tokamak, NFP=1
    pitchgrid = UniformPitchAngleGrid(31)
    nuhat = 1e-1
    erhohat = 0.0

    field_axi = Field.from_vmec(wout, 0.5, 11, 1)
    # nzeta=5 is the smallest zeta-resolved grid the default p1="4d" stencil allows
    field_res = Field.from_vmec(wout, 0.5, 11, 5)
    assert field_axi.nzeta == 1
    # the field really is axisymmetric: no toroidal variation of |B|
    np.testing.assert_allclose(field_axi.dBdz, 0.0, atol=1e-12)

    sol_axi, info_axi = solve_mdke(field_axi, pitchgrid, erhohat, nuhat)
    sol_res, _ = solve_mdke(field_res, pitchgrid, erhohat, nuhat)
    assert bool(info_axi["success1"]) and bool(info_axi["success2"])

    Dij_axi = sol_axi.get("Dij_DKES")
    Dij_res = sol_res.get("Dij_DKES")
    # nzeta=1 must match the zeta-resolved solve to solver tolerance
    np.testing.assert_allclose(Dij_axi, Dij_res, rtol=1e-3, atol=1e-5)

    # Onsager symmetry D31 = -D13
    np.testing.assert_allclose(Dij_axi[2, 0], -Dij_axi[0, 2], rtol=1e-2, atol=1e-4)

    # each stored (na, nt, nz) solution component solves its own drive term
    A = MDKE(field_axi, pitchgrid, erhohat, nuhat, gauge=True)
    for i in range(3):
        np.testing.assert_allclose(
            A.mv(sol_axi.f[i].flatten()),
            sol_axi.rhs[i].flatten(),
            atol=1e-4 * float(np.linalg.norm(sol_axi.rhs[i])),
        )


def test_solve_dke_tokamak_axisymmetric():
    """Axisymmetric (tokamak) DKE: nzeta=1 reproduces a zeta-resolved solve.

    As for the MDKE, a tokamak field is zeta-independent so d/dzeta == 0 and a
    single toroidal point must reproduce the fluxes from a zeta-resolved grid.
    """
    if os.environ.get("CI"):
        jax.clear_caches()
    wout = "tests/data/wout_DSHAPE.nc"  # axisymmetric tokamak, NFP=1
    pitchgrid = UniformPitchAngleGrid(31)
    speedgrid = MaxwellSpeedGrid(5)

    def solve(nz):
        field = Field.from_vmec(wout, 0.5, 15, nz)
        species = [
            LocalMaxwellian(
                yancc.species.Hydrogen,
                0.8e3,
                1.5e20,
                -2e3 * field.a_minor,
                -0.4e20 * field.a_minor,
            )
        ]
        C_scale = 17 / yancc.species._coulomb_logarithm(species[0], species[0])
        operator_weights = jnp.ones(8).at[-4:].set(C_scale).at[-1:].set(0)
        sol, info = solve_dke(
            field,
            pitchgrid,
            speedgrid,
            species,
            Erho=0.0,
            operator_weights=operator_weights,
            rtol=1e-6,
            # coarse_N > N_total for nzeta=1 tests 1 level case (direct solve, no mg)
            multigrid_options={"max_grids": 3, "coarse_N": 3000},
            verbose=2,
        )
        fluxes = np.array(
            [
                sol.get("particleFlux_vm_rN_sfincs"),
                sol.get("heatFlux_vm_rN_sfincs"),
                sol.get("FSABFlow_sfincs"),
            ]
        ).squeeze()
        return fluxes, info

    # nzeta=5 is the smallest zeta-resolved grid the default p1="4d" stencil allows
    fluxes_axi, info_axi = solve(1)
    fluxes_res, _ = solve(5)
    assert bool(info_axi["success"])

    assert np.all(np.isfinite(fluxes_axi))
    # heat flux (component 1) is outward (down-gradient) for these profiles
    assert fluxes_axi[1] > 0
    # nzeta=1 must match the zeta-resolved solve to solver tolerance
    np.testing.assert_allclose(fluxes_axi, fluxes_res, rtol=5e-3, atol=1e-8)


# these indices are rho=0.8, 0.9, so collisionality isn't too low
@pytest.mark.parametrize("ir", [15, 17])
def test_solve_dke_dshape_2species(ir):
    """Test solving DKE vs sfincs for DSHAPE tokamak."""
    if os.environ.get("CI"):
        jax.clear_caches()
    sfincs_path = (
        "tests/data/20260528-01-013_tokamak_radialScan_ntheta71_nxi160_"
        "nx24_tol1e-6_results.txt"
    )
    data = np.loadtxt(sfincs_path, delimiter="\t", skiprows=1)

    with open(sfincs_path) as f:
        headers = f.readlines()[0].split("\t")

    headers = [h.lstrip().strip("\n") for h in headers]

    sfincs_data = {head: dat for head, dat in zip(headers, data.T)}
    rho, unique_idx = np.unique(sfincs_data["rN"], return_index=True)
    r = rho[ir]

    ne = interpax.CubicSpline(
        sfincs_data["rN"][unique_idx], 1e20 * sfincs_data["nHats_electron"][unique_idx]
    )
    ni = interpax.CubicSpline(
        sfincs_data["rN"][unique_idx], 1e20 * sfincs_data["nHats_ion"][unique_idx]
    )
    Te = interpax.CubicSpline(
        sfincs_data["rN"][unique_idx], 1e3 * sfincs_data["THats_electron"][unique_idx]
    )
    Ti = interpax.CubicSpline(
        sfincs_data["rN"][unique_idx], 1e3 * sfincs_data["THats_ion"][unique_idx]
    )

    ions = yancc.species.GlobalMaxwellian(yancc.species.Hydrogen, Ti, ni)
    electrons = yancc.species.GlobalMaxwellian(yancc.species.Electron, Te, ne)

    nt0 = 71
    nz0 = 1
    na0 = 81
    nx0 = 12
    nL0 = 8
    pitchgrid0 = yancc.velocity_grids.UniformPitchAngleGrid(na0)
    speedgrid0 = yancc.velocity_grids.MaxwellSpeedGrid(nx0)

    vmec_path = "tests/data/wout_DSHAPE.nc"

    field = yancc.field.Field.from_vmec(vmec_path, r, nt0, nz0)
    species = [electrons.localize(r), ions.localize(r)]

    sol, info = yancc.solve.solve_dke(
        field,
        pitchgrid0,
        speedgrid0,
        species,
        Erho=sfincs_data["Er"][ir] * 1000 * field.a_minor,
        verbose=2,
        multigrid_options={"coarse_N": 2000, "max_grids": 3},
        nL=nL0,
        rtol=1e-6,
        coulomb_log=17,
    )
    assert info["success"]

    np.testing.assert_allclose(
        sol.get("FSABFlow_sfincs")[0],
        sfincs_data["FSABFlow_electron"][ir],
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        sol.get("FSABFlow_sfincs")[1],
        sfincs_data["FSABFlow_ion"][ir],
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        sol.get("particleFlux_vm_rN_sfincs")[0] * field.a_minor,
        sfincs_data["particleFlux_vm_rHat_electron"][ir],
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        sol.get("particleFlux_vm_rN_sfincs")[1] * field.a_minor,
        sfincs_data["particleFlux_vm_rHat_ion"][ir],
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        sol.get("heatFlux_vm_rN_sfincs")[0] * field.a_minor,
        sfincs_data["heatFlux_vm_rHat_electron"][ir],
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        sol.get("heatFlux_vm_rN_sfincs")[1] * field.a_minor,
        sfincs_data["heatFlux_vm_rHat_ion"][ir],
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        sol.get("FSABjHat_sfincs"),
        sfincs_data["FSABjHat"][ir],
        rtol=2e-2,
    )
