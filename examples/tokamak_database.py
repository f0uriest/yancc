"""Database of neoclassical fluxes of rotating tokamak plasmas, for training surrogates.

Samples Miller local equilibria and D + C + e plasmas, solves them in batches with
``yancc.solve_dke_batch`` and writes one ``.npz`` file of inputs, fluxes and solver
status for every ``--chunk`` cases. Files that exist are skipped, so an interrupted
run continues where it stopped, and several processes (eg one for each GPU, each
with its own ``--shard``) can fill the same directory.

    python tokamak_database.py --ncases 100000 --out db --shard 0 --nshards 4
"""

import argparse
import pathlib

import numpy as np
from scipy.constants import elementary_charge

import yancc

Carbon = yancc.Species(12, 6)
# name: (lower, upper) of the uniformly sampled inputs
RANGES = {
    "r_over_a": (0.1, 0.9),
    "R0_over_a": (1.3, 3.5),
    "q": (1.0, 6.0),
    "kappa": (1.0, 2.2),
    "delta": (-0.2, 0.5),
    "log10_ne": (18.7, 20.0),  # m^-3
    "log10_T": (2.0, 3.7),  # eV
    "Ti_over_Te": (0.5, 2.0),
    "a_over_Ln": (0.0, 3.0),
    "a_over_LTi": (0.0, 6.0),
    "a_over_LTe": (0.0, 6.0),
    "Zeff": (1.0, 3.0),
    "mach": (0.0, 1.0),  # of deuterium, on the magnetic axis
    "shear": (-3.0, 3.0),  # (a/omega) domega/dr
}


def miller_field(ntheta, r, R0, q, kappa, delta, a=1.0, Bunit=2.0):
    """Field of a Miller local equilibrium, R = R0 + r cos(θ + asin(δ) sin θ)."""
    theta = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    x = np.arcsin(delta)
    arg = theta + x * np.sin(theta)
    R, R_r = R0 + r * np.cos(arg), np.cos(arg)
    R_t = -r * np.sin(arg) * (1 + x * np.cos(theta))
    Z_r, Z_t = kappa * np.sin(theta), kappa * r * np.cos(theta)
    jac = R_r * Z_t - R_t * Z_r
    dl = np.hypot(R_t, Z_t)
    F = r * Bunit / np.mean(jac / R)
    Bp = r * Bunit / q * dl / jac / R
    return yancc.Field(
        rho=r / a,
        B_sup_t=(Bp / dl)[:, None],
        B_sup_z=(-F / R**2)[:, None],
        B_sub_t=(Bp * dl)[:, None],
        B_sub_z=(-F * np.ones(ntheta))[:, None],
        Bmag=np.hypot(Bp, F / R)[:, None],
        sqrtg=(-a * R * jac)[:, None],
        iota=-1 / q,
        R_major=R0,
        a_minor=a,
        R=R[:, None],
        dRdrho=(a * R_r)[:, None],
    )


def make_case(x, ntheta):
    """Field, species and rotation of one sample of the inputs."""
    field = miller_field(
        ntheta, x["r_over_a"], x["R0_over_a"], x["q"], x["kappa"], x["delta"]
    )
    ne, Te = 10 ** x["log10_ne"], 10 ** x["log10_T"]
    Ti = x["Ti_over_Te"] * Te
    nC = ne * (x["Zeff"] - 1) / 30
    nD = ne - 6 * nC
    dn, dTi, dTe = -x["a_over_Ln"], -x["a_over_LTi"] * Ti, -x["a_over_LTe"] * Te
    species = [
        yancc.LocalMaxwellian(yancc.Deuterium, Ti, nD, dTi, dn * nD),
        yancc.LocalMaxwellian(Carbon, Ti, nC, dTi, dn * nC),
        yancc.LocalMaxwellian(yancc.Electron, Te, ne, dTe, dn * ne),
    ]
    vth = np.sqrt(2 * Ti * elementary_charge / yancc.Deuterium.mass)
    omega = x["mach"] * vth / x["R0_over_a"]
    return field, species, yancc.Rotation(omega, x["shear"] * omega)


def main():
    """Fill the database."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--ncases", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=256, help="cases per file")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("database"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--nalpha", type=int, default=65)
    parser.add_argument("--ntheta", type=int, default=41)
    parser.add_argument("--nx", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--rtol", type=float, default=1e-6)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pitchgrid = yancc.UniformPitchAngleGrid(args.nalpha)
    speedgrid = yancc.MaxwellSpeedGrid(args.nx)
    nchunks = -(-args.ncases // args.chunk)
    for chunk in range(args.shard, nchunks, args.nshards):
        path = args.out / f"part_{chunk:06d}.npz"
        if path.exists():
            continue
        # each file has its own stream of samples, whatever the order they are made in
        rng = np.random.default_rng([args.seed, chunk])
        n = min(args.chunk, args.ncases - chunk * args.chunk)
        inputs = {k: rng.uniform(lo, hi, n) for k, (lo, hi) in RANGES.items()}
        cases = [
            make_case({k: v[i] for k, v in inputs.items()}, args.ntheta)
            for i in range(n)
        ]
        fields, species, rotations = (list(c) for c in zip(*cases))
        results, info = yancc.solve_dke_batch(
            fields,
            pitchgrid,
            speedgrid,
            species,
            0.0,
            rotation=rotations,
            batch_size=args.batch_size,
            rtol=args.rtol,
            retry_options={"m": 150, "maxiter": 20},
        )
        tmp = path.with_suffix(".tmp.npz")
        data: dict[str, np.ndarray] = {**inputs, **results, **info}
        np.savez(tmp, **data)  # pyright: ignore[reportArgumentType]
        tmp.rename(path)
        print(f"{path}: {int(info['success'].sum())}/{n} converged", flush=True)


if __name__ == "__main__":
    main()
