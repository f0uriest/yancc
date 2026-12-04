"""Magnetic field data structures."""

import functools
import os
from typing import Any

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Float, Int
from scipy.constants import mu_0


class _FieldSource(eqx.Enumeration):
    """Provenance of a Field's data (which constructor built it)."""

    unknown = "unknown"
    manual = "manual"
    desc = "desc"
    vmec = "vmec"
    booz_xform = "booz_xform"
    ipp_bc = "ipp_bc"
    boozer = "boozer"
    gvec = "gvec"


# labels indexed by the integer code, for display of a (possibly traced) source
_FIELD_SOURCE_NAMES: tuple[str, ...] = tuple(_FieldSource._index_to_message)


class Field(eqx.Module):
    """Magnetic field on a flux surface.

    Field is given as 2D arrays uniformly spaced in poloidal and toroidal angles,
    which must be right handed with zeta increasing counter-clockwise about the Z axis.
    The radial coordinate is assumed to be rho = sqrt(normalized toroidal flux)

    Parameters
    ----------
    rho : float
        Normalized surface label = sqrt(s).
    B_sup_t : jax.Array, shape(ntheta, nzeta)
        B^theta, contravariant poloidal component of field.
    B_sup_z : jax.Array, shape(ntheta, nzeta)
        B^zeta, contravariant toroidal component of field.
    B_sub_t : jax.Array, shape(ntheta, nzeta)
        B_theta, covariant poloidal component of field.
    B_sub_z : jax.Array, shape(ntheta, nzeta)
        B_zeta, covariant toroidal component of field.
    Bmag : jax.Array, shape(ntheta, nzeta)
        Magnetic field magnitude.
    sqrtg : jax.Array, shape(ntheta, nzeta)
        Coordinate jacobian determinant from (rho, theta, zeta) to (R, phi, Z). Units
        of m^3
    Psi : float, optional
        Total toroidal flux within the LCFS (in Webers, not divided by 2pi).
        If None, recovered from the field as π<sqrtg B^ζ>/rho.
    iota : float, optional
        Rotational transform. If None, recovered exactly as the flux-derivative ratio
        <sqrtg B^θ>/<sqrtg B^ζ>.
    R_major : float, optional
        Major radius. If None, estimated as abs(G)/B0.
    a_minor : float, optional
        Minor radius. If None, estimated as sqrt(<sqrtg>/(R_major*rho)).
    NFP : int
        Number of field periods.
    dBdt, dBdz : jax.Array, shape(ntheta, nzeta), optional
        Derivative of Bmag with respect to theta/zeta. Default is to compute with fft.
    B0 : float, optional
        Characteristic scale for magnetic field. Default is surface average of B.
    g_sup_rr : jax.Array, shape(ntheta, nzeta), optional
        Contravariant radial metric element g^rr = grad(rho)·grad(rho), in units of
        1/m^2. Only needed for outputs that depend on the real space geometry of
        the surface, such as classical transport.
    R : jax.Array, shape(ntheta, nzeta), optional
        Major radius of the points on the surface, in m. Only needed for a rotating
        plasma and for the flux of toroidal angular momentum.
    dRdrho : jax.Array, shape(ntheta, nzeta), optional
        Derivative of R with respect to rho at fixed theta, zeta. Only needed for a
        rotating plasma.
    """

    rho: Float[Array, ""]
    theta: Float[Array, "ntheta "]
    zeta: Float[Array, "nzeta "]
    wtheta: Float[Array, "ntheta "]
    wzeta: Float[Array, "nzeta "]
    B_sup_t: Float[Array, "ntheta nzeta"]
    B_sup_z: Float[Array, "ntheta nzeta"]
    B_sub_t: Float[Array, "ntheta nzeta"]
    B_sub_z: Float[Array, "ntheta nzeta"]
    sqrtg: Float[Array, "ntheta nzeta"]
    Bmag: Float[Array, "ntheta nzeta"]
    bdotgradB: Float[Array, "ntheta nzeta"]
    BxgradrhodotgradB: Float[Array, "ntheta nzeta"]
    dBdt: Float[Array, "ntheta nzeta"]
    dBdz: Float[Array, "ntheta nzeta"]
    g_sup_rr: Float[Array, "ntheta nzeta"] | None
    R: Float[Array, "ntheta nzeta"] | None
    dRdrho: Float[Array, "ntheta nzeta"] | None
    Bmag_fsa: Float[Array, ""]
    B2mag_fsa: Float[Array, ""]
    psi_r: Float[Array, ""]
    psi_rho: Float[Array, ""]
    Psi: Float[Array, ""]
    R_major: Float[Array, ""]
    a_minor: Float[Array, ""]
    iota: Float[Array, ""]
    B0: Float[Array, ""]
    I: Float[Array, ""]
    G: Float[Array, ""]
    ntheta: int = eqx.field(static=True)
    nzeta: int = eqx.field(static=True)
    NFP: Int[Array, ""]
    source: _FieldSource

    def __init__(
        self,
        rho: Float[ArrayLike, ""],
        B_sup_t: Float[ArrayLike, "ntheta nzeta"],
        B_sup_z: Float[ArrayLike, "ntheta nzeta"],
        B_sub_t: Float[ArrayLike, "ntheta nzeta"],
        B_sub_z: Float[ArrayLike, "ntheta nzeta"],
        Bmag: Float[ArrayLike, "ntheta nzeta"],
        sqrtg: Float[ArrayLike, "ntheta nzeta"],
        Psi: Float[ArrayLike, ""] | None = None,
        iota: Float[ArrayLike, ""] | None = None,
        R_major: Float[ArrayLike, ""] | None = None,
        a_minor: Float[ArrayLike, ""] | None = None,
        NFP: Int[ArrayLike, ""] = 1,
        *,
        dBdt: Float[ArrayLike, "ntheta nzeta"] | None = None,
        dBdz: Float[ArrayLike, "ntheta nzeta"] | None = None,
        B0: Float[ArrayLike, ""] | None = None,
        g_sup_rr: Float[ArrayLike, "ntheta nzeta"] | None = None,
        R: Float[ArrayLike, "ntheta nzeta"] | None = None,
        dRdrho: Float[ArrayLike, "ntheta nzeta"] | None = None,
        source: _FieldSource = _FieldSource.manual,
    ):
        self.source = source
        self.rho = jnp.asarray(rho)
        self.NFP = jnp.asarray(NFP)
        self.B_sup_t = jnp.asarray(B_sup_t)
        self.B_sup_z = jnp.asarray(B_sup_z)
        self.B_sub_t = jnp.asarray(B_sub_t)
        self.B_sub_z = jnp.asarray(B_sub_z)
        self.sqrtg = jnp.asarray(sqrtg)
        self.Bmag = jnp.asarray(Bmag)
        self.ntheta = self.sqrtg.shape[0]
        self.nzeta = self.sqrtg.shape[1]
        if dBdt is None:
            dBdt = self._dfdt(self.Bmag)
        if dBdz is None:
            dBdz = self._dfdz(self.Bmag)
        self.dBdt = jnp.asarray(dBdt)
        self.dBdz = jnp.asarray(dBdz)
        self.g_sup_rr = None if g_sup_rr is None else jnp.asarray(g_sup_rr)
        self.R = None if R is None else jnp.asarray(R)
        self.dRdrho = None if dRdrho is None else jnp.asarray(dRdrho)
        if B0 is None:
            B0 = self.Bmag.mean()
        self.B0 = jnp.asarray(B0)
        self.bdotgradB = (
            self.B_sup_t * self.dBdt + self.B_sup_z * self.dBdz
        ) / self.Bmag
        self.BxgradrhodotgradB = (
            self.B_sub_z * self.dBdt - self.B_sub_t * self.dBdz
        ) / self.sqrtg
        self.Bmag_fsa = self.flux_surface_average(self.Bmag)
        self.B2mag_fsa = self.flux_surface_average(self.Bmag**2)
        self.I = self.B_sub_t.mean()
        self.G = self.B_sub_z.mean()
        # Psi, iota, R_major and a_minor don't enter the solve (only diagnostics,
        # printing and output scaling), so recover them from the field geometry
        # when not supplied. Psi and iota come out (essentially) exactly since
        # they are flux integrals of sqrtg·B^ζ, sqrtg·B^θ; R_major/a_minor are
        # order-few-percent circular-torus estimates.
        if Psi is None:
            # π<sqrtg B^ζ>/rho: dΨ_tor/dρ = ∮ sqrtg B^ζ dθ with Ψ_tor(ρ) = Ψρ²
            Psi = jnp.pi * (self.sqrtg * self.B_sup_z).mean() / self.rho
        if iota is None:
            # ι = Ψ_pol'/Ψ_tor' = <sqrtg B^θ>/<sqrtg B^ζ>
            iota = (self.sqrtg * self.B_sup_t).mean() / (
                self.sqrtg * self.B_sup_z
            ).mean()
        if R_major is None:
            # <B_sub_z> = G ≈ R <B_tor>
            R_major = jnp.abs(self.G) / self.B0
        if a_minor is None:
            # (ρ,θ,ζ) volume element dV = sqrtg dρ dθ dζ with V ≈ 2π²R (ρ a)²
            a_minor = jnp.sqrt(jnp.abs(self.sqrtg).mean() / (R_major * self.rho))
        self.Psi = jnp.asarray(Psi)
        self.iota = jnp.asarray(iota)
        self.R_major = jnp.asarray(R_major)
        self.a_minor = jnp.asarray(a_minor)
        self.psi_rho = jnp.asarray(self.Psi / np.pi * self.rho)
        self.psi_r = self.psi_rho / self.a_minor
        self.theta = jnp.linspace(0, 2 * np.pi, self.ntheta, endpoint=False)
        self.zeta = jnp.linspace(0, 2 * np.pi / NFP, self.nzeta, endpoint=False)
        self.wtheta = jnp.diff(self.theta, append=jnp.array([2 * jnp.pi]))
        self.wzeta = jnp.diff(self.zeta, append=jnp.array([2 * jnp.pi / self.NFP]))

    @classmethod
    def from_desc(
        cls,
        eq,
        rho: Float[ArrayLike, ""],
        ntheta: int,
        nzeta: int,
    ) -> "Field":
        """Construct Field from DESC equilibrium.

        The angles of the Field are the DESC angles, which are right handed with zeta
        increasing counter-clockwise about the Z axis.

        Parameters
        ----------
        eq : desc.equilibrium.Equilibrium
            DESC Equilibrium.
        rho : float
            Normalized surface label = sqrt(s).
        ntheta, nzeta : int
            Number of points on a surface in poloidal and toroidal directions.
        """
        from desc.grid import Grid, QuadratureGrid  # pyright: ignore

        def surface_grid(M, N):
            # jitable so that rho may be traced
            theta = jnp.linspace(0, 2 * np.pi, M, endpoint=False)
            zeta = jnp.linspace(0, 2 * np.pi / eq.NFP, N, endpoint=False)
            return Grid.create_meshgrid([rho, theta, zeta], NFP=eq.NFP, jitable=True)

        # Volume and flux surface quantities are computed on full resolution grids,
        # and flux surface quantities are passed as seed data to the final grid, so
        # that DESC doesn't need to construct its own (non-jitable) grids internally.
        vol_grid = QuadratureGrid(eq.L_grid, eq.M_grid, eq.N_grid, eq.NFP)
        vol_data = eq.compute(["a", "R0"], grid=vol_grid)

        fsa_grid = surface_grid(2 * eq.M_grid + 1, 2 * eq.N_grid + 1)
        fsa_data = eq.compute(["iota"], grid=fsa_grid, override_grid=False)

        grid = surface_grid(ntheta, nzeta)
        seed = {"iota": jnp.broadcast_to(fsa_data["iota"][0], (grid.num_nodes,))}

        keys = [
            "B^theta",
            "B^zeta",
            "B_theta",
            "B_zeta",
            "|B|",
            "|B|_t",
            "|B|_z",
            "sqrt(g)",
            "|grad(rho)|",
            "R",
            "R_r",
            "iota",
        ]
        desc_data = eq.compute(keys, grid=grid, data=seed, override_grid=False)

        data = {
            "B_sup_t": desc_data["B^theta"],
            "B_sup_z": desc_data["B^zeta"],
            "B_sub_t": desc_data["B_theta"],
            "B_sub_z": desc_data["B_zeta"],
            "Bmag": desc_data["|B|"],
            "dBdt": desc_data["|B|_t"],
            "dBdz": desc_data["|B|_z"],
            "sqrtg": desc_data["sqrt(g)"],
            "g_sup_rr": desc_data["|grad(rho)|"] ** 2,
            "R": desc_data["R"],
            "dRdrho": desc_data["R_r"],
        }

        data = {
            key: val.reshape((ntheta, nzeta), order="F") for key, val in data.items()
        }

        data["Psi"] = eq.Psi
        data["a_minor"] = vol_data["a"]
        data["R_major"] = vol_data["R0"]
        data["iota"] = desc_data["iota"][0]

        return cls(
            rho=rho,
            **data,
            NFP=eq.NFP,
            source=_FieldSource.desc,
        )

    @classmethod
    def from_vmec(
        cls,
        wout: str | os.PathLike,
        rho: Float[ArrayLike, ""],
        ntheta: int,
        nzeta: int,
    ) -> "Field":
        """Construct Field from VMEC equilibrium.

        The angles of the Field are right handed with zeta increasing counter-clockwise
        about the Z axis, and the field is the one in the file. zeta is the VMEC
        toroidal angle, which is the cylindrical angle. When the VMEC angles are left
        handed (the usual case, signgs = -1) the poloidal angle runs opposite to the
        VMEC one, theta = -theta_VMEC, so that point ``i`` of the theta grid is at
        theta_VMEC = -theta[i] (mod 2π). Functions on the surface given in VMEC angles,
        such as output from another code that uses them, then have to be reflected in
        theta to be used with this Field.

        Parameters
        ----------
        wout : path-like
            Path to vmec wout file.
        rho : float
            Normalized surface label = sqrt(s).
        ntheta, nzeta : int
            Number of points on a surface in poloidal and toroidal directions.
        """
        from netCDF4 import Dataset

        s = rho**2
        file = Dataset(wout, mode="r")

        ns = file.variables["ns"][:].filled()
        nfp = file.variables["nfp"][:].filled()
        theta = jnp.linspace(0, 2 * np.pi, ntheta, endpoint=False)
        zeta = jnp.linspace(0, 2 * np.pi / nfp, nzeta, endpoint=False)
        assert "bmns" not in file.variables, "non-symmetric vmec not supported"

        s_full = jnp.linspace(0, 1, ns)
        hs = 1 / (ns - 1)
        s_half = s_full[0:-1] + hs / 2

        a_minor = file.variables["Aminor_p"][:].filled()
        R_major = file.variables["Rmajor_p"][:].filled()
        g_mnc = file.variables["gmnc"][:].filled()
        b_mnc = file.variables["bmnc"][:].filled()
        bsupu_mnc = file.variables["bsupumnc"][:].filled()
        bsupv_mnc = file.variables["bsupvmnc"][:].filled()
        bsubu_mnc = file.variables["bsubumnc"][:].filled()
        bsubv_mnc = file.variables["bsubvmnc"][:].filled()
        r_mnc = file.variables["rmnc"][:].filled()
        z_mns = file.variables["zmns"][:].filled()

        nfp = file.variables["nfp"][:].filled()
        iota = file.variables["iotaf"][:].filled()
        phi = file.variables["phi"][:].filled()[-1]  # total flux

        # assuming the field is only over a single flux surface s
        g_mnc = interpax.interp1d(s, s_half, g_mnc[1:, :], extrap=True)
        b_mnc = interpax.interp1d(s, s_half, b_mnc[1:, :], extrap=True)
        bsupu_mnc = interpax.interp1d(s, s_half, bsupu_mnc[1:, :], extrap=True)
        bsupv_mnc = interpax.interp1d(s, s_half, bsupv_mnc[1:, :], extrap=True)
        bsubu_mnc = interpax.interp1d(s, s_half, bsubu_mnc[1:, :], extrap=True)
        bsubv_mnc = interpax.interp1d(s, s_half, bsubv_mnc[1:, :], extrap=True)
        iota = interpax.interp1d(s, s_full, iota, extrap=True)
        # dR/drho = 2 rho dR/ds
        r_mnc_r = (
            2 * rho * interpax.interp1d(s, s_full, r_mnc, derivative=1, extrap=True)
        )
        r_mnc = interpax.interp1d(s, s_full, r_mnc, extrap=True)
        z_mns = interpax.interp1d(s, s_full, z_mns, extrap=True)

        # the vmec toroidal angle is the cylindrical angle
        xm_geo = file.variables["xm"][:].filled()
        xn_geo = file.variables["xn"][:].filled()
        z = zeta[None, :]

        def geometry(t, h):
            # derivatives with respect to theta pick up the factor h from reversing it
            R = _vmec_eval(t, z, r_mnc, 0, xm_geo, xn_geo)
            R_t = h * _vmec_eval(t, z, r_mnc, 0, xm_geo, xn_geo, dt=1)
            R_z = _vmec_eval(t, z, r_mnc, 0, xm_geo, xn_geo, dz=1)
            Z = _vmec_eval(t, z, 0, z_mns, xm_geo, xn_geo)
            Z_t = h * _vmec_eval(t, z, 0, z_mns, xm_geo, xn_geo, dt=1)
            Z_z = _vmec_eval(t, z, 0, z_mns, xm_geo, xn_geo, dz=1)
            return R, R_t, R_z, Z, Z_t, Z_z

        # vmec angles can have either orientation, the poloidal angle is reversed
        # where needed to make them right handed
        h = _handedness(
            *geometry(theta[:, None], 1.0), jnp.zeros_like(theta[:, None]), 1.0
        )
        t = _right_handed_theta(h, theta)[:, None]
        R, R_t, R_z, Z, Z_t, Z_z = geometry(t, h)
        # covariant basis vectors in the orthonormal (R, phi, Z) basis
        e_t = jnp.stack([R_t, jnp.zeros_like(R), Z_t], axis=-1)
        e_z = jnp.stack([R_z, R, Z_z], axis=-1)
        e_t_x_e_z_sq = jnp.sum(jnp.cross(e_t, e_z) ** 2, axis=-1)

        xm = file.variables["xm_nyq"][:].filled()
        xn = file.variables["xn_nyq"][:].filled()

        sqrtg = _vmec_eval(t, z, g_mnc, 0, xm, xn)
        Bmag = _vmec_eval(t, z, b_mnc, 0, xm, xn)
        B_sub_t = _vmec_eval(t, z, bsubu_mnc, 0, xm, xn)
        B_sub_z = _vmec_eval(t, z, bsubv_mnc, 0, xm, xn)
        B_sup_t = _vmec_eval(t, z, bsupu_mnc, 0, xm, xn)
        B_sup_z = _vmec_eval(t, z, bsupv_mnc, 0, xm, xn)

        B0 = jnp.abs(b_mnc).max()
        dBdt = _vmec_eval(t, z, b_mnc, 0, xm, xn, dt=1)
        dBdz = _vmec_eval(t, z, b_mnc, 0, xm, xn, dz=1)

        # reversing theta reverses the Jacobian, the poloidal components of B and the
        # rotational transform
        sqrtg *= h
        B_sub_t *= h
        B_sup_t *= h
        dBdt *= h
        iota *= h
        # in right handed coordinates the toroidal flux has the sign of B^zeta
        phi = jnp.sign((sqrtg * B_sup_z).mean()) * jnp.abs(phi)

        data = {}
        data["sqrtg"] = sqrtg * 2 * rho
        data["g_sup_rr"] = e_t_x_e_z_sq / data["sqrtg"] ** 2
        data["R"] = R
        data["dRdrho"] = _vmec_eval(t, z, r_mnc_r, 0, xm_geo, xn_geo)
        data["Bmag"] = Bmag
        data["dBdt"] = dBdt
        data["dBdz"] = dBdz
        data["B_sub_t"] = B_sub_t
        data["B_sub_z"] = B_sub_z
        data["B_sup_t"] = B_sup_t
        data["B_sup_z"] = B_sup_z
        data["Psi"] = phi
        data["iota"] = iota
        data["B0"] = B0
        data["R_major"] = R_major
        data["a_minor"] = a_minor

        return cls(rho=rho, **data, NFP=nfp, source=_FieldSource.vmec)

    @classmethod
    def from_gvec(
        cls,
        state,
        rho: Float[ArrayLike, ""],
        ntheta: int,
        nzeta: int,
    ) -> "Field":
        """Construct Field from GVEC equilibrium.

        The angles of the Field are right handed with zeta increasing counter-clockwise
        about the Z axis, and the field is the one in the GVEC equilibrium. The GVEC
        angles are right handed, and when the GVEC toroidal angle runs opposite to the
        cylindrical angle both angles are reversed, (theta, zeta) = (-theta_GVEC,
        -zeta_GVEC). Otherwise the GVEC angles are used as they are.

        Parameters
        ----------
        state : gvec.State or path-like
            GVEC State, or path to a GVEC run directory, in which case the latest
            state found there is used.
        rho : float
            Normalized surface label = sqrt(s).
        ntheta, nzeta : int
            Number of points on a surface in poloidal and toroidal directions.
        """
        import gvec  # pyright: ignore[reportMissingImports]

        if not isinstance(state, gvec.State):
            state = gvec.find_state(state)
        nfp = int(state.nfp)

        # Minor and major radius from the volume and the toroidally averaged
        # cross-section area A, as a = sqrt(A/pi), R = V/(2 pi A), matching the
        # definitions used by VMEC and DESC.
        # Using the RZ cross-section area defined as A = 1/(2 pi) int 1/R dV
        vol = gvec.evaluate(
            state, "pos", "Jac", "V", "Phi_edge", rho="int", theta="int", zeta="int"
        )
        R = np.sqrt(vol.pos.sel(xyz="x") ** 2 + vol.pos.sel(xyz="y") ** 2)
        area = gvec.volume_integral(vol.Jac / R).item() / (2 * np.pi)
        a_minor = np.sqrt(area / np.pi)
        R_major = vol.V.item() / (2 * np.pi * area)
        # GVEC's toroidal flux profile is the flux divided by 2pi
        Phi_edge = vol.Phi_edge.item()
        # GVEC's toroidal angle need not follow the cylindrical angle phi. Orient it
        # so that phi increases with zeta on average, as in the other constructors.
        # Reversing zeta alone would make the coordinates left handed, so theta is
        # reversed too, ie (theta, zeta) -> (-theta, -zeta).
        geo = gvec.evaluate(state, "pos", "e_zeta", rho=[0.5], theta="int", zeta="int")
        x, y = geo.pos.sel(xyz="x"), geo.pos.sel(xyz="y")
        dx, dy = geo.e_zeta.sel(xyz="x"), geo.e_zeta.sel(xyz="y")
        orientation = np.sign(float(((x * dy - y * dx) / (x**2 + y**2)).mean()))

        surface_keys = ("B_sup_t", "B_sup_z", "B_sub_t", "B_sub_z", "Bmag")
        surface_keys += ("dBdt", "dBdz", "sqrtg", "g_sup_rr")
        dtype = jnp.result_type(float)
        shapes = {k: jax.ShapeDtypeStruct((ntheta, nzeta), dtype) for k in surface_keys}
        shapes["iota"] = jax.ShapeDtypeStruct((), dtype)

        def _eval(r):
            out = _gvec_surface(
                state, float(r), Phi_edge, ntheta, nzeta, nfp, orientation
            )
            return {k: np.asarray(v, dtype=dtype) for k, v in out.items()}

        # GVEC evaluates in compiled Fortran, so a callback keeps this jittable
        # in rho like the other constructors.
        data = jax.pure_callback(
            _eval, shapes, jnp.asarray(rho, dtype=dtype), vmap_method="sequential"
        )

        return cls(
            rho=rho,
            **data,
            Psi=2 * np.pi * Phi_edge * orientation,
            R_major=R_major,
            a_minor=a_minor,
            NFP=nfp,
            source=_FieldSource.gvec,
        )

    @classmethod
    def from_booz_xform(
        cls,
        booz: str | os.PathLike,
        rho: Float[ArrayLike, ""],
        ntheta: int,
        nzeta: int,
        cutoff: Float[ArrayLike, ""] = 0.0,
    ) -> "Field":
        """Construct Field from BOOZ_XFORM file.

        The angles of the Field are right handed with zeta increasing counter-clockwise
        about the Z axis, and the field is the one in the file. zeta is the Boozer
        toroidal angle of the file, which increases with the cylindrical angle, and when
        the Boozer angles of the file are left handed the poloidal angle runs opposite
        to the one in the file, theta = -theta_file.

        Parameters
        ----------
        booz : path-like
            Path to booz_xform wout file.
        rho : float
            Normalized surface label = sqrt(s).
        ntheta, nzeta : int
            Number of points on a surface in poloidal and toroidal directions.
        cutoff : float
            Modes with abs(b_mn) < cutoff * abs(b_00) will be excluded.
        """
        from netCDF4 import Dataset

        s = rho**2
        file = Dataset(booz, mode="r")
        assert not bool(file.variables["lasym__logical__"][:].filled()), (
            "non-symmetric booz-xform not supported"
        )

        ns = file.variables["ns_b"][:].filled()
        nfp = file.variables["nfp_b"][:].filled()

        s_full = np.linspace(0, 1, ns)
        hs = 1 / (ns - 1)
        s_half = s_full[:-1] + hs / 2

        aspect = file.variables["aspect_b"][:].filled()
        b_mnc = file.variables["bmnc_b"][:].filled()
        g_mnc = file.variables["gmn_b"][:].filled()
        r_mnc = file.variables["rmnc_b"][:].filled()
        z_mns = file.variables["zmns_b"][:].filled()
        p_mns = file.variables["pmns_b"][:].filled()
        nfp = int(file.variables["nfp_b"][:].filled())
        iota = file.variables["iota_b"][:].filled()
        buco = file.variables["buco_b"][:].filled()  # (AKA Boozer I)
        bvco = file.variables["bvco_b"][:].filled()  # (AKA Boozer G)
        jlist = file.variables["jlist"][:].filled()
        Psi = file.variables["phi_b"][:].filled()[-1]

        xm = file.variables["ixm_b"][:].filled()
        xn = file.variables["ixn_b"][:].filled()

        # need to do volume integrals to get R0 to match desc/vmec. The sign of the
        # Jacobian and of the flux depend on the orientation of the angles and the
        # direction of the field, the volume is the magnitude.
        V = jnp.abs(jnp.sum(g_mnc[:, 0] * (Psi / 2 / jnp.pi * hs))) * 4 * jnp.pi**2

        R0 = ((V * aspect**2) / (2 * jnp.pi**2)) ** (1 / 3)
        a_minor = R0 / aspect

        # jlist = 2 + indices of half grid where boozer transform was computed
        b_mnc = interpax.interp1d(s, s_half[jlist - 2], b_mnc, extrap=True)
        # dR/drho = 2 rho dR/ds
        r_mnc_r = (
            2
            * rho
            * interpax.interp1d(s, s_half[jlist - 2], r_mnc, derivative=1, extrap=True)
        )
        r_mnc = interpax.interp1d(s, s_half[jlist - 2], r_mnc, extrap=True)
        z_mns = interpax.interp1d(s, s_half[jlist - 2], z_mns, extrap=True)
        p_mns = interpax.interp1d(s, s_half[jlist - 2], p_mns, extrap=True)
        # profiles are on half grid, but with an extra 0 at the beginning bc
        # the world is awful.
        buco = interpax.interp1d(s, s_half, buco[1:], extrap=True)
        bvco = interpax.interp1d(s, s_half, bvco[1:], extrap=True)
        iota = interpax.interp1d(s, s_half, iota[1:], extrap=True)
        B0 = jnp.abs(b_mnc).max()
        mask = jnp.abs(b_mnc) > cutoff * B0
        # buco, bvco and iota are B_theta, B_zeta and the rotational transform in the
        # booz_xform angles, which can have either orientation, and the cylindrical
        # angle is phi = zeta_B + p
        return _boozer_field(
            rho=rho,
            nfp=nfp,
            ntheta=ntheta,
            nzeta=nzeta,
            b_mnc=b_mnc * mask,
            r_mnc=r_mnc,
            r_mnc_r=r_mnc_r,
            z_mns=z_mns,
            dphi_mns=p_mns,
            xm=xm,
            xn=xn,
            I=buco,
            G=bvco,
            iota=iota,
            Psi=Psi,
            a_minor=a_minor,
            R_major=R0,
            B0=B0,
            source=_FieldSource.booz_xform,
        )

    @classmethod
    def from_ipp_bc(
        cls,
        path: str | os.PathLike,
        rho: Float[ArrayLike, ""],
        ntheta: int,
        nzeta: int,
        cutoff: Float[ArrayLike, ""] = 0.0,
    ) -> "Field":
        """Construct Field from IPP format bc file.

        The angles of the Field are right handed with zeta increasing counter-clockwise
        about the Z axis, and the field is the one in the file. zeta is the Boozer
        toroidal angle of the file, which increases with the cylindrical angle, and when
        the Boozer angles of the file are left handed the poloidal angle runs opposite
        to the one in the file, theta = -theta_file.

        Parameters
        ----------
        path : path-like
            Path to input bc file.
        rho : float
            Normalized surface label = sqrt(s).
        ntheta, nzeta : int
            Number of points on a surface in poloidal and toroidal directions.
        cutoff : float
            Modes with abs(b_mn) < cutoff * abs(b_00) will be excluded.
        """
        s = rho**2
        data = _read_bc(path)
        nfp = data["nfp"]

        s_grid = data["s"]

        R0 = data["Rvol"]
        a_minor = data["avol"]

        b_mnc = interpax.interp1d(s, s_grid, data["Bmn"], extrap=True)
        I = interpax.interp1d(s, s_grid, data["I"], extrap=True)
        G = interpax.interp1d(s, s_grid, data["G"], extrap=True)
        iota = interpax.interp1d(s, s_grid, data["iota"], extrap=True)
        # dR/drho = 2 rho dR/ds
        r_mnc_r = (
            2
            * rho
            * interpax.interp1d(s, s_grid, data["Rmn"], derivative=1, extrap=True)
        )
        r_mnc_r = r_mnc_r.flatten()
        r_mnc = interpax.interp1d(s, s_grid, data["Rmn"], extrap=True).flatten()
        z_mns = interpax.interp1d(s, s_grid, data["Zmn"], extrap=True).flatten()
        nu_mns = interpax.interp1d(s, s_grid, data["numn"], extrap=True).flatten()

        xm, xn = np.meshgrid(data["m"], data["n"], indexing="ij")
        xm, xn = xm.flatten(), xn.flatten()

        B0 = jnp.abs(b_mnc).max()
        mask = jnp.abs(b_mnc) > cutoff * B0

        b_mnc = b_mnc.flatten()
        mask = mask.flatten()
        # In the angles of the file, the poloidal and toroidal currents I, G give the
        # covariant components of B with a minus sign, B_theta = -I and B_zeta = -G,
        # and iota is the rotational transform (checked against from_vmec for the same
        # equilibrium in tests/test_field.py). nu = (phi_B - phi) * nfp / 2pi, with phi
        # the cylindrical angle.
        return _boozer_field(
            rho=rho,
            nfp=nfp,
            ntheta=ntheta,
            nzeta=nzeta,
            b_mnc=b_mnc * mask,
            r_mnc=r_mnc,
            r_mnc_r=r_mnc_r,
            z_mns=z_mns,
            dphi_mns=-2 * np.pi / nfp * nu_mns,
            xm=xm,
            xn=xn,
            I=-I,
            G=-G,
            iota=iota,
            Psi=data["Psi"],
            a_minor=a_minor,
            R_major=R0,
            B0=B0,
            source=_FieldSource.ipp_bc,
        )

    @classmethod
    def from_boozer(
        cls,
        rho: Float[ArrayLike, ""],
        Bmag: Float[ArrayLike, "ntheta nzeta"],
        I: Float[ArrayLike, ""],
        G: Float[ArrayLike, ""],
        iota: Float[ArrayLike, ""],
        Psi: Float[ArrayLike, ""],
        R_major: Float[ArrayLike, ""] | None = None,
        a_minor: Float[ArrayLike, ""] | None = None,
        NFP: Int[ArrayLike, ""] = 1,
        *,
        dBdt: Float[ArrayLike, "ntheta nzeta"] | None = None,
        dBdz: Float[ArrayLike, "ntheta nzeta"] | None = None,
        B0: Float[ArrayLike, ""] | None = None,
        g_sup_rr: Float[ArrayLike, "ntheta nzeta"] | None = None,
        R: Float[ArrayLike, "ntheta nzeta"] | None = None,
        dRdrho: Float[ArrayLike, "ntheta nzeta"] | None = None,
        source: _FieldSource = _FieldSource.boozer,
    ) -> "Field":
        """Construct a field in Boozer coordinates.

        The Boozer angles must be right handed with zeta increasing counter-clockwise
        about the Z axis, as for the other constructors.

        Parameters
        ----------
        rho : float
            Normalized surface label = sqrt(s).
        Bmag : jax.Array, shape(ntheta, nzeta)
            Magnetic field magnitude in uniformly spaced Boozer angles.
        I, G : float
            Boozer toroidal and poloidal currents, in T*m.
        iota : float
            Rotational transform.
        Psi : float
            Total flux through LCFS in webers.
        R_major : float, optional
            Major radius. If None, estimated as abs(G)/B0.
        a_minor : float, optional
            Minor radius. If None, estimated as sqrt(<sqrtg>/(R_major*rho)).
        NFP : int
            Number of field periods.
        dBdt, dBdz : jax.Array, shape(ntheta, nzeta), optional
            Derivative of Bmag with respect to theta/zeta. Default is to compute with
            fft.
        B0 : float, optional
            Characteristic scale for magnetic field. Default is surface average of B.
        g_sup_rr : jax.Array, shape(ntheta, nzeta), optional
            Contravariant radial metric element g^rr = grad(rho)·grad(rho), in units of
            1/m^2.
        R : jax.Array, shape(ntheta, nzeta), optional
            Major radius of the points on the surface, in m.
        dRdrho : jax.Array, shape(ntheta, nzeta), optional
            Derivative of R with respect to rho at fixed Boozer angles.
        """
        data = {}
        data["sqrtg"] = _boozer_sqrtg(rho, Bmag, I, G, iota, Psi)
        sqrtg = (G + iota * I) / Bmag**2
        data["Bmag"] = Bmag
        data["dBdt"] = dBdt
        data["dBdz"] = dBdz
        data["B_sub_t"] = I * jnp.ones_like(Bmag)
        data["B_sub_z"] = G * jnp.ones_like(Bmag)
        data["B_sup_t"] = iota / sqrtg
        data["B_sup_z"] = 1 / sqrtg
        data["Psi"] = Psi
        data["iota"] = iota
        data["B0"] = B0
        data["R_major"] = R_major
        data["a_minor"] = a_minor
        data["g_sup_rr"] = g_sup_rr
        data["R"] = R
        data["dRdrho"] = dRdrho
        return cls(rho=rho, **data, NFP=NFP, source=source)

    @functools.partial(jnp.vectorize, signature="(m,n)->()", excluded=[0])
    def flux_surface_average(self, f: Float[Array, "ntheta nzeta"]) -> Float[Array, ""]:
        """Compute flux surface average of f."""
        f = f.reshape((self.ntheta, self.nzeta))
        g = f * self.sqrtg
        return g.mean() / self.sqrtg.mean()

    @functools.partial(jnp.vectorize, signature="(m,n)->(m,n)", excluded=[0])
    def _dfdt(self, f: Float[Array, "ntheta nzeta"]) -> Float[Array, "ntheta nzeta"]:
        g = jnp.fft.fft(f, axis=0)
        k = jnp.fft.fftfreq(self.ntheta, 1 / self.ntheta)
        df = jnp.fft.ifft(1j * k[:, None] * g, axis=0)
        return df.real

    @functools.partial(jnp.vectorize, signature="(m,n)->(m,n)", excluded=[0])
    def _dfdz(self, f: Float[Array, "ntheta nzeta"]) -> Float[Array, "ntheta nzeta"]:
        g = jnp.fft.fft(f, axis=1)
        k = jnp.fft.fftfreq(self.nzeta, 1 / self.nzeta) * self.NFP
        df = jnp.fft.ifft(1j * k[None, :] * g, axis=1)
        return df.real

    def resample(self, ntheta: int, nzeta: int) -> "Field":
        """Resample field to a higher resolution."""
        if ntheta == self.ntheta and nzeta == self.nzeta:
            return self

        keys = [
            "B_sup_t",
            "B_sup_z",
            "B_sub_t",
            "B_sub_z",
            "sqrtg",
            "Bmag",
            "dBdt",
            "dBdz",
        ]
        out = {}
        if self.g_sup_rr is not None:
            keys.append("g_sup_rr")
        if self.R is not None:
            keys.append("R")
        if self.dRdrho is not None:
            keys.append("dRdrho")
        for key in keys:
            out[key] = interpax.fft_interp2d(getattr(self, key), ntheta, nzeta)
        return Field(
            rho=self.rho,
            **out,
            Psi=self.Psi,
            B0=self.B0,
            iota=self.iota,
            R_major=self.R_major,
            a_minor=self.a_minor,
            NFP=self.NFP,
            source=self.source,
        )


def _gvec_surface(state, rho, Phi_edge, ntheta, nzeta, nfp, orientation):
    """Evaluate the surface data for Field.from_gvec on one surface, as numpy arrays.

    For orientation = -1 the data is given in coordinates (-theta, -zeta) relative to
    GVEC's own angles.
    """
    import gvec  # pyright: ignore[reportMissingImports]
    from scipy.optimize import brentq

    # GVEC's radial label rho_g is set by an arbitrary toroidal flux profile
    # Phi(rho_g), so find the surface where Phi/Phi_edge = rho^2.
    def resid(r):
        return state.evaluate_profile("Phi", np.array([r]))[0] / Phi_edge - rho**2

    rho_g = brentq(resid, 0.0, 1.0, xtol=1e-15, rtol=4 * np.finfo(float).eps)

    theta = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    zeta = np.linspace(0, 2 * np.pi / nfp, nzeta, endpoint=False)
    keys = ("mod_B", "dmod_B_dt", "dmod_B_dz", "Jac", "B", "B_contra_t", "B_contra_z")
    keys += ("e_theta", "e_zeta", "grad_rho", "dPhi_dr", "iota")
    # reversing both angles leaves the Jacobian and grad(rho) unchanged and flips
    # the sign of the angular components and derivatives
    theta_g = np.mod(orientation * theta, 2 * np.pi)
    zeta_g = np.mod(orientation * zeta, 2 * np.pi / nfp)
    ev = gvec.evaluate(state, *keys, rho=[rho_g], theta=theta_g, zeta=zeta_g)
    ev = ev.isel(rad=0)

    # d(rho_g)/d(rho), with Phi = Phi_edge rho^2
    drho = 2 * rho * Phi_edge / float(ev.dPhi_dr)
    return {
        "B_sup_t": orientation * ev.B_contra_t.values,
        "B_sup_z": orientation * ev.B_contra_z.values,
        "B_sub_t": orientation * (ev.B * ev.e_theta).sum("xyz").values,
        "B_sub_z": orientation * (ev.B * ev.e_zeta).sum("xyz").values,
        "Bmag": ev.mod_B.values,
        "dBdt": orientation * ev.dmod_B_dt.values,
        "dBdz": orientation * ev.dmod_B_dz.values,
        "sqrtg": ev.Jac.values * drho,
        "g_sup_rr": (ev.grad_rho**2).sum("xyz").values / drho**2,
        "iota": np.asarray(ev.iota.values),
    }


def _boozer_sqrtg(rho, Bmag, I, G, iota, Psi):
    """Jacobian of (rho, theta_B, zeta_B) coordinates."""
    return (G + iota * I) / Bmag**2 * Psi * rho / np.pi


def _handedness(R, R_t, R_z, Z, Z_t, Z_z, phi_t, phi_z):
    """Orientation of (rho, theta, zeta) on a surface, +1 if right handed, else -1.

    Inputs are the cylindrical coordinates R, Z of the surface on a (theta, zeta) grid
    and their derivatives, with phi_t, phi_z the derivatives of the cylindrical angle.
    """
    # e_theta x e_zeta is normal to the surface, and points outward exactly when
    # (rho, theta, zeta) is right handed, because rho increases outward. The flux of
    # the position vector through a closed surface is 3 times the volume it encloses,
    # so it is positive for the outward normal. Vectors are in the right handed
    # orthonormal (R, phi, Z) basis.
    e_t = jnp.stack([R_t, R * phi_t, Z_t], axis=-1)
    e_z = jnp.stack([R_z, R * phi_z, Z_z], axis=-1)
    normal = jnp.cross(e_t, e_z)
    return jnp.sign((R * normal[..., 0] + Z * normal[..., 2]).sum())


def _right_handed_theta(h, theta):
    """Angles to sample a series in theta at so that the result is right handed.

    With ``h = -1`` the poloidal angle is reversed, so the grid point theta is at
    -theta in the original angle.
    """
    return jnp.where(h > 0, theta, 2 * np.pi - theta)


def _boozer_field(
    rho,
    nfp,
    ntheta,
    nzeta,
    b_mnc,
    r_mnc,
    r_mnc_r,
    z_mns,
    dphi_mns,
    xm,
    xn,
    I,
    G,
    iota,
    Psi,
    a_minor,
    R_major,
    B0,
    source,
):
    """Field from Boozer data in the angles of the source, made right handed.

    Series are of the form sum c cos(m theta - n zeta) + s sin(m theta - n zeta) in the
    source angles, with the cylindrical angle phi = zeta + sum dphi sin(m theta - n
    zeta). I and G are the covariant poloidal and toroidal components of B and iota the
    rotational transform, all in the source angles. Only the magnitude of the toroidal
    flux Psi is used: its sign follows from the direction of the field. r_mnc_r is the
    derivative of r_mnc with respect to rho.
    """
    theta = jnp.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    zeta = jnp.linspace(0, 2 * np.pi / nfp, nzeta, endpoint=False)
    z = zeta[None, :]

    def geometry(t, h):
        # derivatives with respect to theta pick up the factor h from reversing it
        R = _vmec_eval(t, z, r_mnc, 0, xm, xn)
        R_t = h * _vmec_eval(t, z, r_mnc, 0, xm, xn, dt=1)
        R_z = _vmec_eval(t, z, r_mnc, 0, xm, xn, dz=1)
        Z = _vmec_eval(t, z, 0, z_mns, xm, xn)
        Z_t = h * _vmec_eval(t, z, 0, z_mns, xm, xn, dt=1)
        Z_z = _vmec_eval(t, z, 0, z_mns, xm, xn, dz=1)
        phi_t = h * _vmec_eval(t, z, 0, dphi_mns, xm, xn, dt=1)
        phi_z = 1 + _vmec_eval(t, z, 0, dphi_mns, xm, xn, dz=1)
        return R, R_t, R_z, Z, Z_t, Z_z, phi_t, phi_z

    h = _handedness(*geometry(theta[:, None], 1.0))
    t = _right_handed_theta(h, theta)[:, None]
    Bmag = _vmec_eval(t, z, b_mnc, 0, xm, xn)
    dBdt = h * _vmec_eval(t, z, b_mnc, 0, xm, xn, dt=1)
    dBdz = _vmec_eval(t, z, b_mnc, 0, xm, xn, dz=1)
    R, R_t, R_z, Z, Z_t, Z_z, phi_t, phi_z = geometry(t, h)
    # reversing theta reverses the poloidal covariant component and the rotational
    # transform, and leaves the toroidal component unchanged
    I = h * I
    iota = h * iota
    # in right handed coordinates the toroidal flux has the sign of B^zeta
    Psi = jnp.sign(G + iota * I) * jnp.abs(Psi)
    e_t = jnp.stack([R_t, R * phi_t, Z_t], axis=-1)
    e_z = jnp.stack([R_z, R * phi_z, Z_z], axis=-1)
    e_t_x_e_z_sq = jnp.sum(jnp.cross(e_t, e_z) ** 2, axis=-1)
    sqrtg = _boozer_sqrtg(rho, Bmag, I, G, iota, Psi)
    return Field.from_boozer(
        rho=rho,
        Bmag=Bmag,
        I=I,
        G=G,
        iota=iota,
        Psi=Psi,
        a_minor=a_minor,
        R_major=R_major,
        NFP=nfp,
        dBdt=dBdt,
        dBdz=dBdz,
        B0=B0,
        g_sup_rr=e_t_x_e_z_sq / sqrtg**2,
        R=R,
        dRdrho=_vmec_eval(t, z, r_mnc_r, 0, xm, xn),
        source=source,
    )


def _vmec_eval(
    t: ArrayLike,
    z: ArrayLike,
    xc: ArrayLike,
    xs: ArrayLike,
    m: ArrayLike,
    n: ArrayLike,
    dt: ArrayLike = 0,
    dz: ArrayLike = 0,
) -> Array:
    """Evaluate a vmec style double-fourier series.

    eg sum_mn xc*cos(m*t-n*z) + xs*sin(m*t-n*z)

    Parameters
    ----------
    t, z : float, jax.Array
        theta, zeta coordinates to evaluate at.
    xc, xs : jax.Array
        Cosine, sine coefficients of double fourier series.
    m, n : jax.Array
        Poloidal and toroidal mode numbers.

    Returns
    -------
    x : float, jax.Array
        Evaluated quantity at t, z.
    """
    xc, xs, m, n, dt, dz = jnp.atleast_1d(xc, xs, m, n, dt, dz)
    xc, xs, m, n, dt, dz = jnp.broadcast_arrays(xc, xs, m, n, dt, dz)
    return _vmec_eval_single(t, z, xc, xs, m, n, dt, dz)


@functools.partial(jnp.vectorize, signature="(),(),(n),(n),(n),(n),(n),(n)->()")
def _vmec_eval_single(t, z, xc, xs, m, n, dt, dz):
    arg = m * t - n * z
    arg += dt * jnp.pi / 2
    arg -= dz * jnp.pi / 2
    xc *= m**dt
    xc *= n**dz
    xs *= m**dt
    xs *= n**dz
    c = (xc * jnp.cos(arg)).sum()
    s = (xs * jnp.sin(arg)).sum()
    return c + s


def _strip_comments(lines):
    lines = lines.copy()
    idxs = []
    for i, line in enumerate(lines):
        if line.startswith("CC"):
            idxs.append(i)
    for i in idxs[::-1]:  # iterate backwards here so we don't mess up idxs as we delete
        del lines[i]
    return lines


def _read_globals(lines):
    assert lines[0].strip().startswith("m0b"), (
        "Error in reading global parameters of bc file"
    )
    lines = lines.copy()
    dat = np.genfromtxt(lines[:2], skip_header=1)
    data = {}
    data["M"] = int(dat[0])
    data["N"] = int(dat[1])
    data["ns"] = int(dat[2])
    data["nfp"] = int(dat[3])
    data["Psi"] = float(dat[4])
    data["a"] = float(dat[5])
    data["R"] = float(dat[6])
    data["avol"] = data["a"]
    data["Rvol"] = data["R"]
    if len(dat) > 7:
        data["avol"] = float(dat[7])
        data["Rvol"] = float(dat[8])
    return data, lines[2:]


def _split_by_surface(lines):
    lines = lines.copy()
    assert lines[0].replace(" ", "").startswith("siota")

    blocks = []
    thisblock = []
    for line in lines:
        if line.replace(" ", "").startswith("siota"):
            # start of new block
            if len(thisblock):
                blocks.append(thisblock)
            thisblock = [line]
        else:
            thisblock.append(line)
    if len(thisblock):
        blocks.append(thisblock)
    for block in blocks:
        assert len(block) > 0
        assert block[0].replace(" ", "").startswith("siota")
    return blocks


def _parse_surface(block):
    surf_dat = np.genfromtxt(block[:3], skip_header=2)
    surf_data = {}
    surf_data["s"] = surf_dat[0]
    surf_data["iota"] = surf_dat[1]
    surf_data["G"] = surf_dat[2]
    surf_data["I"] = surf_dat[3]
    surf_data["pprime"] = surf_dat[4]
    surf_data["dV/ds"] = surf_dat[5]

    surf_dat = np.genfromtxt(block[3:], skip_header=1)
    surf_data["m"] = surf_dat[:, 0].astype(int)
    surf_data["n"] = surf_dat[:, 1].astype(int)
    surf_data["Rmn"] = surf_dat[:, 2]
    surf_data["Zmn"] = surf_dat[:, 3]
    surf_data["numn"] = surf_dat[:, 4]
    surf_data["Bmn"] = surf_dat[:, 5]
    return surf_data


def _combine_surf_data(surf_data, global_data):
    assert len(surf_data) == global_data["ns"]

    all_data = {
        "s": np.zeros(global_data["ns"]),
        "iota": np.zeros(global_data["ns"]),
        "I": np.zeros(global_data["ns"]),
        "G": np.zeros(global_data["ns"]),
        "pprime": np.zeros(global_data["ns"]),
        "dV/ds": np.zeros(global_data["ns"]),
        "m": np.arange(0, global_data["M"] + 1),
        "n": np.fft.ifftshift(np.arange(-global_data["N"], global_data["N"] + 1))
        * global_data["nfp"],
        "Bmn": np.zeros(
            (global_data["ns"], global_data["M"] + 1, 2 * global_data["N"] + 1)
        ),
        "Rmn": np.zeros(
            (global_data["ns"], global_data["M"] + 1, 2 * global_data["N"] + 1)
        ),
        "Zmn": np.zeros(
            (global_data["ns"], global_data["M"] + 1, 2 * global_data["N"] + 1)
        ),
        "numn": np.zeros(
            (global_data["ns"], global_data["M"] + 1, 2 * global_data["N"] + 1)
        ),
    }
    for i, surf in enumerate(surf_data):
        all_data["s"][i] = surf["s"]
        all_data["iota"][i] = surf["iota"]
        all_data["I"][i] = surf["I"]
        all_data["G"][i] = surf["G"]
        all_data["pprime"][i] = surf["pprime"]
        all_data["dV/ds"][i] = surf["dV/ds"]
        all_data["Bmn"][i][surf["m"], surf["n"]] = surf["Bmn"]
        all_data["Rmn"][i][surf["m"], surf["n"]] = surf["Rmn"]
        all_data["Zmn"][i][surf["m"], surf["n"]] = surf["Zmn"]
        all_data["numn"][i][surf["m"], surf["n"]] = surf["numn"]

    # ensure its sorted in case we screwed something up
    idx = np.argsort(all_data["s"])
    all_data["s"] = all_data["s"][idx]
    all_data["iota"] = all_data["iota"][idx]
    all_data["I"] = all_data["I"][idx] * mu_0 / (2 * np.pi)
    all_data["G"] = all_data["G"][idx] * mu_0 / (2 * np.pi) * global_data["nfp"]
    all_data["Bmn"] = all_data["Bmn"][idx]
    all_data["Rmn"] = all_data["Rmn"][idx]
    all_data["Zmn"] = all_data["Zmn"][idx]
    all_data["numn"] = all_data["numn"][idx]

    all_data.update(global_data)
    return all_data


def _read_bc(path: str | os.PathLike) -> dict[str, Any]:
    """Read an IPP boozer.bc file as a dict of global scalars and per-surface arrays."""
    lines = open(path).readlines()
    lines = _strip_comments(lines)
    global_data, lines = _read_globals(lines)
    surf_data = _split_by_surface(lines)
    surf_data = [_parse_surface(block) for block in surf_data]
    all_data = _combine_surf_data(surf_data, global_data)
    return all_data
