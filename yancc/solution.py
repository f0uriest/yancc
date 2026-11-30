"""Solution objects and computation of output moments."""

import re
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import elementary_charge, epsilon_0, proton_mass

from ._misc import _d3v, _dr, radial_ExB_drift, radial_magnetic_drift
from .field import Field
from .species import (
    _JOULE_PER_EV,
    LocalMaxwellian,
    _coulomb_logarithm,
    _species_pairs,
)
from .velocity_grids import UniformPitchAngleGrid, _AbstractSpeedGrid

_MDKE_OUTPUTS = {}
_DKE_OUTPUTS = {}

_DKE_DEFAULT_OUTPUT_QTYS = (
    "<heat_flux>",
    "<particle_flux>",
    "<V||B>",
    "<J||B>",
    "J_rho",
)

_SUPERSCRIPT_DIGITS = str.maketrans("0123456789-+=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁼⁽⁾")


def _clean_units(s: str) -> str:
    r"""Render a LaTeX units string from ``_DKE_OUTPUTS`` as plain unicode.

    For example ``"kg \\cdot m^{-1} \\cdot s^{-3} = W \\cdot m^{-3}"`` becomes
    ``"kg·m⁻¹·s⁻³ = W·m⁻³"``. Returns the empty string for ``"None"`` or empty
    input.
    """
    if not s or s == "None":
        return ""
    out = s.replace("\\cdot", "·")
    out = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", out)
    out = re.sub(
        r"\^\{([^}]*)\}",
        lambda m: m.group(1).translate(_SUPERSCRIPT_DIGITS),
        out,
    )
    out = re.sub(
        r"\^(-?\d)",
        lambda m: m.group(1).translate(_SUPERSCRIPT_DIGITS),
        out,
    )
    out = re.sub(r"\s*·\s*", "·", out)
    return out.strip()


def _register_mdke_output(
    name: str,
    label: str,
    units: str,
    description: str,
    dim: tuple[int | str, ...],
) -> Callable[[Callable], Callable]:
    """Decorator to wrap a function and add it to the list of things we can compute.

    Parameters
    ----------
    name : str
        Name of the quantity. This will be used as the key used to compute the
        quantity in `get` and its name in the data dictionary.
    label : str
        Title of the quantity in LaTeX format.
    units : str
        Units of the quantity in LaTeX format.
    description : str
        Description of the quantity.
    dim : tuple of int or str
        Shape of the output array, as sizes or names of grid dimensions.
    """

    def _decorator(func):
        d = {
            "label": label,
            "units": units,
            "description": description,
            "fun": func,
            "dim": dim,
        }
        _MDKE_OUTPUTS[name] = d
        return func

    return _decorator


def _register_dke_output(
    name: str,
    label: str,
    units: str,
    description: str,
    dim: tuple[int | str, ...],
) -> Callable[[Callable], Callable]:
    """Decorator to wrap a function and add it to the list of things we can compute.

    Parameters
    ----------
    name : str
        Name of the quantity. This will be used as the key used to compute the
        quantity in `get` and its name in the data dictionary.
    label : str
        Title of the quantity in LaTeX format.
    units : str
        Units of the quantity in LaTeX format.
    description : str
        Description of the quantity.
    dim : tuple of int or str
        Shape of the output array, as sizes or names of grid dimensions.
    """

    def _decorator(func):
        d = {
            "label": label,
            "units": units,
            "description": description,
            "fun": func,
            "dim": dim,
        }
        _DKE_OUTPUTS[name] = d
        return func

    return _decorator


class DKESolution(eqx.Module):
    """Solution to Drift Kinetic Equation.

    Attributes
    ----------
    F0 : jax.Array, shape (ns, nx, 1, 1, 1)
        Maxwellian background distribution, broadcastable against ``f1``.
    f1 : jax.Array, shape (ns, nx, na, nt, nz)
        Perturbation solved for by the DKE.
    rhs : jax.Array, shape (ns, nx, na, nt, nz)
        Drive terms for DKE
    field : Field
        Magnetic field information.
    pitchgrid : UniformPitchAngleGrid
        Pitch angle grid data.
    speedgrid : AbstractSpeedGrid
        Grid of coordinates in speed.
    species : list[LocalMaxwellian]
        Species being considered
    Erho : float
        Radial electric field, Erho = -∂Φ /∂ρ, in Volts
    EparB : float
        <E||B>, flux surface average of parallel electric field times B.
    background : list[LocalMaxwellian]
        Additional background species to include in the collision operator without
        solving for df.
    Phi1 : jax.Array, shape (nt, nz) or None
        Variation of the electrostatic potential on the surface imposed in the DKE,
        in Volts, or None if the DKE was solved without it.
    f : jax.Array, shape (ns, nx, na, nt, nz)
        Full distribution function ``F0 * exp(-q Φ₁ / T) + f1``, with the Boltzmann
        factor only when Phi1 is imposed. Computed on access.
    f1_krylov : tuple of jax.Array
        Distribution function and source terms as seen by the Krylov solver, as a
        tuple of ``f1`` flattened, shape (ns*nx*na*nt*nz,), and the (particle, heat)
        source of each species, shape (2*ns,). Computed on access.
    """

    F0: jax.Array
    f1: jax.Array
    rhs: jax.Array
    field: Field
    pitchgrid: UniformPitchAngleGrid
    speedgrid: _AbstractSpeedGrid
    species: list[LocalMaxwellian]
    Erho: jax.Array
    EparB: jax.Array
    background: list[LocalMaxwellian]
    Phi1: jax.Array | None
    _particle_source: jax.Array
    _heat_source: jax.Array

    def __init__(
        self,
        F0: jax.Array,
        f1: jax.Array,
        rhs: jax.Array,
        field: Field,
        pitchgrid: UniformPitchAngleGrid,
        speedgrid: _AbstractSpeedGrid,
        species: list[LocalMaxwellian],
        Erho: jax.Array,
        EparB: jax.Array,
        background: list[LocalMaxwellian],
        Phi1: jax.Array | None = None,
    ):
        ns = len(species)
        shape = (ns, speedgrid.nx, pitchgrid.nalpha, field.ntheta, field.nzeta)
        N = np.prod(shape)
        if isinstance(f1, (tuple, list)):
            # (f1, sources) parts, as used by the Krylov solver
            f1, sources = f1
        else:
            f1 = f1.flatten()
            sources = f1[N:] if f1.size == N + 2 * ns else None
            f1 = f1[:N] if f1.size == N + 2 * ns else f1
        if f1.size != N or (sources is not None and sources.size != 2 * ns):
            raise ValueError("got wrong size for f1")
        f1 = f1.reshape(shape)
        if sources is None:
            particle_source = jnp.full(ns, jnp.nan)
            heat_source = jnp.full(ns, jnp.nan)
        else:
            # one (particle, heat) pair per species, matching DKESources columns
            sources = sources.reshape((ns, 2))
            particle_source = sources[:, 0]
            heat_source = sources[:, 1]

        self.F0 = jnp.asarray(F0).reshape(ns, speedgrid.nx, 1, 1, 1)
        self.f1 = f1
        self.rhs = rhs.flatten()[:N].reshape(shape)
        self._particle_source = particle_source
        self._heat_source = heat_source
        self.field = field
        self.pitchgrid = pitchgrid
        self.speedgrid = speedgrid
        self.species = species
        self.background = background
        self.Erho = Erho
        self.EparB = EparB
        self.Phi1 = None if Phi1 is None else jnp.asarray(Phi1)

    @property
    def f(self) -> jax.Array:
        """Full distribution function ``F0 * exp(-q Φ₁ / T) + f1``."""
        if self.Phi1 is None:
            return self.F0 + self.f1
        return self.F0 * _boltzmann_factor(self)[:, None, None] + self.f1

    @property
    def f1_krylov(self) -> tuple[jax.Array, jax.Array]:
        """Distribution function and source terms, as seen by krylov solver."""
        f1 = self.f1.flatten()
        sources = jnp.stack([self._particle_source, self._heat_source], axis=1)
        sources = jnp.nan_to_num(sources, nan=0.0).flatten()
        return (f1, sources)

    def get(self, qty: str, **kwargs) -> jax.Array:
        """Compute desired moments of the solution.

        Parameters
        ----------
        qty : str
            Quantity to compute, one of ``qtys_list()``.

        Returns
        -------
        qty : jax.Array
            Desired output quantity as an array.

        """
        assert qty in _DKE_OUTPUTS.keys()
        return _DKE_OUTPUTS[qty]["fun"](self, **kwargs)

    def qtys_list(self) -> list[str]:
        """List of all computable output quantities."""
        return list(_DKE_OUTPUTS.keys())

    def print_summary(self, qtys: tuple[str, ...] = _DKE_DEFAULT_OUTPUT_QTYS) -> None:
        """Print headline output moments with units.

        Per-species quantities (shape ``(ns,)``) render as
        ``[ v0 v1 ... ] (per species, units)``; scalar quantities (sums over
        species, e.g. ``<J||B>`` and ``J_rho``) render as ``v (units)``.
        """
        ns = len(self.species)
        width = max(len(q) for q in qtys)
        for qty in qtys:
            vals = self.get(qty)
            units = _clean_units(_DKE_OUTPUTS[qty].get("units", ""))
            if jnp.ndim(vals) == 0:
                suffix = f" ({units})" if units else ""
                s = f"{qty:<{width}s}: " + "{: .3e}" + suffix
                jax.debug.print(s, vals, ordered=True)
            else:
                suffix = f" (per species, {units})" if units else " (per species)"
                s = f"{qty:<{width}s}: [" + "{: .3e} " * ns + "]" + suffix
                jax.debug.print(s, *vals, ordered=True)


class MDKESolution(eqx.Module):
    """Solution to Monoenergetic Drift Kinetic Equation.

    Attributes
    ----------
    f : jax.Array, shape (3, na, nt, nz)
        Solution of the MDKE for each drive term
    rhs : jax.Array, shape (3, na, nt, nz)
        Drive terms for MDKE
    field : Field
        Magnetic field information.
    pitchgrid : UniformPitchAngleGrid
        Pitch angle grid data.
    erhohat : float
        Monoenergetic electric field, Erho/v = -∂Φ /∂ρ /v in units of V*s/m.
    nuhat : float
        Monoenergetic collisionality, ν/v in units of 1/m.
    """

    f: jax.Array
    rhs: jax.Array
    field: Field
    pitchgrid: UniformPitchAngleGrid
    nuhat: jax.Array
    erhohat: jax.Array

    def __init__(
        self,
        f: jax.Array,
        rhs: jax.Array,
        field: Field,
        pitchgrid: UniformPitchAngleGrid,
        nuhat: jax.Array,
        erhohat: jax.Array,
    ):
        self.f = f.reshape(3, pitchgrid.nalpha, field.ntheta, field.nzeta)
        self.rhs = rhs.reshape(3, pitchgrid.nalpha, field.ntheta, field.nzeta)
        self.field = field
        self.pitchgrid = pitchgrid
        self.nuhat = nuhat
        self.erhohat = erhohat

    def get(self, qty: str, **kwargs) -> jax.Array:
        """Compute desired moments of the solution.

        Parameters
        ----------
        qty : str
            Quantity to compute. Currently only "Dij" is supported, to return the
            monoenergetic transport coefficients.

        Returns
        -------
        qty : jax.Array
            Desired output quantity as an array.

        """
        # this is kind of a dummy API for now, but future proofing to if we want
        # to compute more output qtys, rather than keep adding to a dict and possibly
        # computing a lot of wasted stuff we do it on the fly as needed.
        assert qty in _MDKE_OUTPUTS.keys()
        return _MDKE_OUTPUTS[qty]["fun"](self, **kwargs)

    def qtys_list(self) -> list[str]:
        """List of all computable output quantities."""
        return list(_MDKE_OUTPUTS.keys())


@_register_mdke_output(
    name="Dij",
    label="$D_{ij}$",
    units="\\mathrm{Various}",
    description="Monoenergetic transport coefficient matrix",
    dim=(3, 3),
)
def _mdke_Dij(sol, normalization=None, **kwargs):
    """Monoenergetic transport coefficients."""
    f = sol.f.reshape((3, -1))
    s = sol.rhs.reshape((3, -1))
    na, nt, nz = (
        sol.pitchgrid.nalpha,
        sol.field.ntheta,
        sol.field.nzeta,
    )
    sf = s[:, None] * f[None, :]  # shape (3,3,N)
    Dij_itz = sf.reshape((3, 3, na, nt, nz))
    Dij_i = sol.field.flux_surface_average(Dij_itz)  # shape (3,3,na)
    Dij = jnp.sum(Dij_i * sol.pitchgrid.wxi, axis=-1)  # shape (3,3)
    return Dij


@_register_mdke_output(
    name="Dij_DKES",
    label="$D_{ij,DKES}$",
    units="\\mathrm{Various}",
    description="Monoenergetic transport coefficient matrix, scaled to match DKES.",
    dim=(3, 3),
)
def _mdke_Dij_dkes(sol, **kwargs):
    """Monoenergetic transport coefficients."""
    Dij = sol.get("Dij")
    sgn = jnp.sign(sol.field.Psi)
    a = sol.field.a_minor
    sa = sgn * a
    B0 = sol.field.B0
    scale = jnp.array(
        [
            [a**2, sa, sa / B0],
            [sa, sa, sa / B0],
            [sa / B0, sa / B0, 1 / B0**2],
        ]
    )
    return Dij * scale


@_register_dke_output(
    name="<particle_flux>",
    label="\\Gamma = \\langle \\int d^3v f_s \\mathbf{v}_m \\cdot "
    "\\nabla \\rho \\rangle",
    units="m^{-3} \\cdot s^{-1}",
    description="Particle flux for each species",
    dim=("ns",),
)
def _dke_particle_flux(sol, **kwargs):
    d3v = _d3v(sol.speedgrid, sol.pitchgrid, sol.species)[..., None, None]
    dr = _dr(sol.field)[None, None, None]
    dr = dr / dr.sum()

    radial_drift = radial_magnetic_drift(
        sol.field, sol.speedgrid, sol.pitchgrid, sol.species
    )

    particle_flux = sol.f * radial_drift * d3v * dr
    particle_flux = particle_flux.sum(axis=(-4, -3, -2, -1))
    return particle_flux


@_register_dke_output(
    name="<heat_flux>",
    label="Q = \\langle \\int d^3v 1/2 m v^2 f_s \\mathbf{v}_m "
    "\\cdot \\nabla \\rho \\rangle",
    units="kg \\cdot m^{-1} \\cdot s^{-3} = W \\cdot m^{-3}",
    description="Heat flux for each species",
    dim=("ns",),
)
def _dke_heat_flux(sol, **kwargs):
    vth = jnp.array([sp.v_thermal for sp in sol.species])[:, None, None, None, None]
    ms = jnp.array([sp.species.mass for sp in sol.species])[:, None, None, None, None]
    x = sol.speedgrid.x[None, :, None, None, None]
    v = vth * x
    d3v = _d3v(sol.speedgrid, sol.pitchgrid, sol.species)[..., None, None]
    dr = _dr(sol.field)[None, None, None]
    dr = dr / dr.sum()

    radial_drift = radial_magnetic_drift(
        sol.field, sol.speedgrid, sol.pitchgrid, sol.species
    )
    heat_flux = 1 / 2 * sol.f * ms * v**2 * radial_drift * d3v * dr
    heat_flux = heat_flux.sum(axis=(-4, -3, -2, -1))
    return heat_flux


def _ExB_flux(sol, weight):
    """Flux surface average of the velocity moment weight * f * v_E . grad(rho)."""
    ns = len(sol.species)
    if sol.Phi1 is None:
        return jnp.zeros(ns)
    vE = radial_ExB_drift(sol.field, sol.Phi1)
    dr = _dr(sol.field)
    dr = dr / dr.sum()
    return (_velocity_moment(sol, sol.f, weight) * vE * dr).sum(axis=(-2, -1))


@_register_dke_output(
    name="<particle_flux_vE>",
    label="\\Gamma_E = \\langle \\int d^3v f_s \\mathbf{v}_E \\cdot "
    "\\nabla \\rho \\rangle",
    units="m^{-3} \\cdot s^{-1}",
    description="Particle flux for each species from the radial ExB drift in the "
    "imposed Phi_1. Zero if the DKE was solved without Phi_1.",
    dim=("ns",),
)
def _dke_particle_flux_vE(sol, **kwargs):
    return _ExB_flux(sol, 1.0)


@_register_dke_output(
    name="<heat_flux_vE>",
    label="Q_E = \\langle \\int d^3v 1/2 m v^2 f_s \\mathbf{v}_E "
    "\\cdot \\nabla \\rho \\rangle",
    units="kg \\cdot m^{-1} \\cdot s^{-3} = W \\cdot m^{-3}",
    description="Heat flux for each species from the radial ExB drift in the "
    "imposed Phi_1. Zero if the DKE was solved without Phi_1.",
    dim=("ns",),
)
def _dke_heat_flux_vE(sol, **kwargs):
    return _ExB_flux(sol, 3 / 2 * _pressure_weight(sol))


@_register_dke_output(
    name="<momentum_flux>",
    label="\\langle \\int d^3v m_s v_{||} B f_s \\mathbf{v}_m \\cdot "
    "\\nabla \\rho \\rangle",
    units="kg \\cdot T \\cdot m^{-2} \\cdot s^{-2}",
    description="Flux of parallel momentum times field strength for each species",
    dim=("ns",),
)
def _dke_momentum_flux(sol, **kwargs):
    vth = jnp.array([sp.v_thermal for sp in sol.species])[:, None, None, None, None]
    ms = jnp.array([sp.species.mass for sp in sol.species])[:, None, None, None, None]
    xi = sol.pitchgrid.xi[None, None, :, None, None]
    x = sol.speedgrid.x[None, :, None, None, None]
    vpar = x * vth * xi
    d3v = _d3v(sol.speedgrid, sol.pitchgrid, sol.species)[..., None, None]
    dr = _dr(sol.field)[None, None, None]
    dr = dr / dr.sum()

    radial_drift = radial_magnetic_drift(
        sol.field, sol.speedgrid, sol.pitchgrid, sol.species
    )
    momentum_flux = ms * vpar * sol.field.Bmag * sol.f * radial_drift * d3v * dr
    momentum_flux = momentum_flux.sum(axis=(-4, -3, -2, -1))
    return momentum_flux


@_register_dke_output(
    name="V||",
    label="V_{||} = 1/n_s \\int d^3v v_{||} f_s",
    units="m \\cdot s^{-1}",
    description="Parallel flow on surface for each species.",
    dim=("ns", "nt", "nz"),
)
def _dke_Vpar(sol, **kwargs):
    vth = jnp.array([sp.v_thermal for sp in sol.species])[:, None, None, None, None]
    ns = jnp.array([sp.density for sp in sol.species])[:, None, None, None, None]
    xi = sol.pitchgrid.xi[None, None, :, None, None]
    x = sol.speedgrid.x[None, :, None, None, None]
    vpar = x * vth * xi
    d3v = _d3v(sol.speedgrid, sol.pitchgrid, sol.species)[..., None, None]
    dr = _dr(sol.field)[None, None, None]
    dr = dr / dr.sum()

    Vpar = 1 / ns * vpar * sol.f * d3v
    Vpar = Vpar.sum(axis=(1, 2))
    return Vpar


@_register_dke_output(
    name="<V||B>",
    label="V_{||} B = 1/n_s \\langle B \\int d^3v v_{||} f_s \\rangle",
    units="T \\cdot m \\cdot s^{-1}",
    description="Flux surface average field*parallel velocity for each species,",
    dim=("ns",),
)
def _dke_VparB(sol, **kwargs):
    dr = _dr(sol.field)
    dr = dr / dr.sum()
    Vpar = sol.get("V||")
    BVpar = sol.field.Bmag[:, :] * Vpar * dr
    BVpar = BVpar.sum(axis=(-2, -1))
    return BVpar


def _perpendicular_rotation(sol):
    """Coefficient of B x grad(rho) / B^2 in the perpendicular flow, shape (ns, nt, nz).

    The perpendicular (diamagnetic and ExB) flow is
    V_perp = B x grad(rho) / B^2 * (1/(q n) dp/drho + dPhi/drho).
    """
    # The density is a pseudo-density times the Boltzmann factor in Phi_1. The
    # radial derivative of Phi_1 enters both the Boltzmann factor and the ExB
    # drift, and cancels between them.
    qs = jnp.array([sp.species.charge for sp in sol.species])[:, None, None]
    Ts = jnp.array([sp.temperature for sp in sol.species])[:, None, None]
    dTs = jnp.array([sp.dTdrho for sp in sol.species])[:, None, None]
    ns = jnp.array([sp.density for sp in sol.species])[:, None, None]
    dns = jnp.array([sp.dndrho for sp in sol.species])[:, None, None]
    Ts, dTs = Ts * _JOULE_PER_EV, dTs * _JOULE_PER_EV
    Phi1 = sol.get("Phi_1")
    return Ts / qs * dns / ns + (1 + qs * Phi1 / Ts) * dTs / qs - sol.Erho


@_register_dke_output(
    name="Vperp",
    label="V_{\\perp} = \\frac{|\\nabla \\rho|}{B} \\left(\\frac{1}{q_s n_s} "
    "\\frac{\\partial p_s}{\\partial \\rho} + \\frac{\\partial \\Phi}"
    "{\\partial \\rho}\\right)",
    units="m \\cdot s^{-1}",
    description="Perpendicular (diamagnetic and ExB) flow on surface for each "
    "species, along b x grad(rho), including Phi_1. Requires Field.g_sup_rr.",
    dim=("ns", "nt", "nz"),
)
def _dke_Vperp(sol, **kwargs):
    if sol.field.g_sup_rr is None:
        raise ValueError(
            "Vperp requires Field.g_sup_rr, which is not available for this field."
        )
    return jnp.sqrt(sol.field.g_sup_rr) / sol.field.Bmag * _perpendicular_rotation(sol)


@_register_dke_output(
    name="V^theta",
    label="V^{\\theta} = V_{||} B^{\\theta} / B + \\mathbf{V}_{\\perp} \\cdot "
    "\\nabla \\theta",
    units="s^{-1}",
    description="Contravariant poloidal component of the total flow for each "
    "species, including Phi_1.",
    dim=("ns", "nt", "nz"),
)
def _dke_V_theta(sol, **kwargs):
    field = sol.field
    # (B x grad(rho)) . grad(theta) = B_zeta / sqrt(g)
    Vperp = field.B_sub_z / (field.Bmag**2 * field.sqrtg) * _perpendicular_rotation(sol)
    return sol.get("V||") * field.B_sup_t / field.Bmag + Vperp


@_register_dke_output(
    name="V^zeta",
    label="V^{\\zeta} = V_{||} B^{\\zeta} / B + \\mathbf{V}_{\\perp} \\cdot "
    "\\nabla \\zeta",
    units="s^{-1}",
    description="Contravariant toroidal component of the total flow for each "
    "species, including Phi_1.",
    dim=("ns", "nt", "nz"),
)
def _dke_V_zeta(sol, **kwargs):
    field = sol.field
    # (B x grad(rho)) . grad(zeta) = -B_theta / sqrt(g)
    Vperp = (
        -field.B_sub_t / (field.Bmag**2 * field.sqrtg) * _perpendicular_rotation(sol)
    )
    return sol.get("V||") * field.B_sup_z / field.Bmag + Vperp


@_register_dke_output(
    name="<J||B>",
    label="J_{||}B = \\sum_s q_s/n_s \\langle B \\int d^3v v_{||} f_s \\rangle",
    units="A \\cdot T \\cdot m^{-3}",
    description="Bootstrap current",
    dim=(),
)
def _dke_bootstrap_current(sol, **kwargs):
    ns = jnp.array([sp.density for sp in sol.species])
    qs = jnp.array([sp.species.charge for sp in sol.species])
    BVpar = sol.get("<V||B>")
    bootstrap_current = ns * qs * BVpar
    bootstrap_current = bootstrap_current.sum(axis=(-1))
    return bootstrap_current


@_register_dke_output(
    name="J_rho",
    label="J_{\\rho} = \\sum_s q_s \\Gamma_s",
    units="A \\cdot m^{-3}",
    description="Radial current",
    dim=(),
)
def _dke_radial_current(sol, **kwargs):
    qs = jnp.array([sp.species.charge for sp in sol.species])
    particle_flux = sol.get("<particle_flux>")
    radial_current = particle_flux * qs
    radial_current = radial_current.sum(axis=(-1))
    return radial_current


@_register_dke_output(
    name="J||",
    label="J_{||} = \\sum_s q_s V_{||,s}",
    units="A \\cdot m^{-3}",
    description="Parallel current",
    dim=("nt", "nz"),
)
def _dke_parallel_current(sol, **kwargs):
    ns = jnp.array([sp.density for sp in sol.species])[:, None, None]
    qs = jnp.array([sp.species.charge for sp in sol.species])[:, None, None]
    Vpar = sol.get("V||")
    Jpar = qs * ns * Vpar
    Jpar = Jpar.sum(axis=(-3))
    return Jpar


def _velocity_moment(sol, f, weight):
    """Integrate weight * f over velocity space at each point on the surface."""
    d3v = _d3v(sol.speedgrid, sol.pitchgrid, sol.species)[..., None, None]
    return (weight * f * d3v).sum(axis=(1, 2))


def _pressure_weight(sol):
    vth = jnp.array([sp.v_thermal for sp in sol.species])[:, None, None, None, None]
    ms = jnp.array([sp.species.mass for sp in sol.species])[:, None, None, None, None]
    x = sol.speedgrid.x[None, :, None, None, None]
    return ms * (vth * x) ** 2 / 3


def _boltzmann_factor(sol):
    """Boltzmann response exp(-q_s Phi_1 / T_s), shape (ns, nt, nz)."""
    qs = jnp.array([sp.species.charge for sp in sol.species])[:, None, None]
    Ts = jnp.array([sp.temperature for sp in sol.species])[:, None, None]
    return jnp.exp(-qs * sol.get("Phi_1") / (Ts * _JOULE_PER_EV))


@_register_dke_output(
    name="n1",
    label="\\delta n_s = \\int d^3v f_{s1}",
    units="m^{-3}",
    description="Density perturbation on surface for each species.",
    dim=("ns", "nt", "nz"),
)
def _dke_density_perturbation(sol, **kwargs):
    return _velocity_moment(sol, sol.f1, 1.0)


@_register_dke_output(
    name="n",
    label="n_s = e^{-q_s \\Phi_1 / T_s} \\int d^3v F_{s0} + \\delta n_s",
    units="m^{-3}",
    description="Total density on surface for each species, including the "
    "Boltzmann response to Phi_1.",
    dim=("ns", "nt", "nz"),
)
def _dke_density(sol, **kwargs):
    n0 = _velocity_moment(sol, sol.F0, 1.0)
    return _boltzmann_factor(sol) * n0 + sol.get("n1")


@_register_dke_output(
    name="p1",
    label="\\delta p_s = \\int d^3v 1/3 m_s v^2 f_{s1}",
    units="kg \\cdot m^{-1} \\cdot s^{-2} = Pa",
    description="Pressure perturbation on surface for each species.",
    dim=("ns", "nt", "nz"),
)
def _dke_pressure_perturbation(sol, **kwargs):
    return _velocity_moment(sol, sol.f1, _pressure_weight(sol))


@_register_dke_output(
    name="p",
    label="p_s = e^{-q_s \\Phi_1 / T_s} \\int d^3v 1/3 m_s v^2 F_{s0} + \\delta p_s",
    units="kg \\cdot m^{-1} \\cdot s^{-2} = Pa",
    description="Total pressure on surface for each species, including the "
    "Boltzmann response to Phi_1.",
    dim=("ns", "nt", "nz"),
)
def _dke_pressure(sol, **kwargs):
    p0 = _velocity_moment(sol, sol.F0, _pressure_weight(sol))
    return _boltzmann_factor(sol) * p0 + sol.get("p1")


@_register_dke_output(
    name="Phi_1",
    label="\\Phi_1 = \\sum_s q_s \\delta n_s / \\sum_s (q_s^2 n_s / T_s)",
    units="V",
    description="Variation of electrostatic potential on surface. This is the "
    "imposed Phi_1 if the DKE was solved with one, otherwise the estimate from "
    "quasi-neutrality, with zero flux surface average.",
    dim=("nt", "nz"),
)
def _dke_Phi1(sol, **kwargs):
    if sol.Phi1 is not None:
        return sol.Phi1
    # Quasi-neutrality with a linearized Boltzmann response to Phi_1 from every
    # species, including background species which have no kinetic perturbation.
    # The flux surface average of Phi_1 is absorbed into the equilibrium potential,
    # so only the variation of the charge density on the surface is kept.
    qs = jnp.array([sp.species.charge for sp in sol.species])[:, None, None]
    charge = (qs * sol.get("n1")).sum(axis=0)
    charge = charge - sol.field.flux_surface_average(charge)
    shielding = sum(
        sp.species.charge**2 * sp.density / (sp.temperature * _JOULE_PER_EV)
        for sp in list(sol.species) + list(sol.background)
    )
    return charge / shielding


def _classical_fluxes(sol, coulomb_log=None):
    """Classical particle and heat fluxes for each species.

    Friction is evaluated with the Braginskii matrix elements for collisions with
    all species, including background species. Species densities are the
    pseudo-densities of Maxwell-Boltzmann distributions in Phi_1.
    """
    # Eqs. (3.9)-(3.10) of S. Buller et al., J. Plasma Phys. 85, 175850401 (2019),
    # using the linearized Fokker-Planck operator for arbitrary masses and
    # temperatures. The gyrophase dependent part of f_1 that carries
    # the classical flux is -rho.grad(F_0), set by the gradients of the
    # Maxwellians alone, so the friction is independent of the drift kinetic
    # solution. That function lies exactly in the span of the first two Laguerre
    # polynomials, so the Braginskii matrix elements give the friction exactly.
    if sol.field.g_sup_rr is None:
        raise ValueError(
            "Classical fluxes require Field.g_sup_rr, which is not available "
            "for this field."
        )
    g = sol.field.g_sup_rr / sol.field.Bmag**2
    Phi1 = sol.get("Phi_1")

    def fluxes_ab(a, b):
        ma, qa, na = a.species.mass, a.species.charge, a.density
        mb, qb, nb = b.species.mass, b.species.charge, b.density
        Ta = a.temperature * _JOULE_PER_EV
        Tb = b.temperature * _JOULE_PER_EV
        dTa = a.dTdrho * _JOULE_PER_EV
        dTb = b.dTdrho * _JOULE_PER_EV
        lnlambda = _coulomb_logarithm(a, b) if coulomb_log is None else coulomb_log
        xab2 = ma * Tb / (mb * Ta)
        norm = (1 + xab2) ** 2.5
        M00 = -(1 + ma / mb) * (1 + xab2) / norm
        M01 = -1.5 * (1 + ma / mb) / norm
        M11 = -(13 + 16 * xab2 + 30 * xab2**2) / 4 / norm
        N11 = 27 * ma / (4 * mb) / norm
        # Boltzmann factors of both species weight the friction on the surface.
        # The radial derivative of the variation in the Boltzmann factor gives
        # the extra Phi_1 * dlnT term.
        weight = jnp.exp(-(qa / Ta + qb / Tb) * Phi1)
        geometry1 = sol.field.flux_surface_average(g * weight)
        geometry2 = sol.field.flux_surface_average(g * weight * Phi1)
        dp = Ta * a.dndrho / (na * qa) - Tb * b.dndrho / (nb * qb)
        dlnT = dTa / Ta - dTb / Tb
        coeff = lnlambda * qa * qb**2 * na * nb
        Gamma = coeff * (
            geometry1 * M00 * dp
            + geometry2 * M00 * dlnT
            + geometry1 * (M00 - M01) * dTa / qa
            - geometry1 * (M00 - xab2 * M01) * dTb / qb
        )
        q = coeff * (
            geometry1 * M01 * dp
            + geometry2 * M01 * dlnT
            + geometry1 * (M01 - M11) * dTa / qa
            - geometry1 * (M01 + N11) * dTb / qb
        )
        return Gamma, q

    Gamma, q = _species_pairs(
        fluxes_ab, list(sol.species), list(sol.species) + list(sol.background)
    )
    Gamma, q = Gamma.sum(axis=1), q.sum(axis=1)
    ma = jnp.array([sp.species.mass for sp in sol.species])
    Ta = jnp.array([sp.temperature for sp in sol.species]) * _JOULE_PER_EV
    prefactor = (
        4 * jnp.sqrt(2 * jnp.pi) * jnp.sqrt(ma) / (3 * (4 * jnp.pi * epsilon_0) ** 2)
    ) / Ta**1.5
    Gamma = prefactor * Gamma
    # total energy flux Q = q + 5/2 T Gamma, matching <heat_flux>
    Q = -prefactor * Ta * q + 2.5 * Ta * Gamma
    return Gamma, Q


@_register_dke_output(
    name="<classical_particle_flux>",
    label="\\Gamma^{C} = \\frac{1}{q_s} \\langle \\frac{\\mathbf{B} \\times "
    "\\nabla \\rho}{B^2} \\cdot \\mathbf{R}_s \\rangle",
    units="m^{-3} \\cdot s^{-1}",
    description="Classical particle flux for each species, including Phi_1. "
    "Requires Field.g_sup_rr. Accepts coulomb_log to override the Coulomb "
    "logarithm.",
    dim=("ns",),
)
def _dke_classical_particle_flux(sol, coulomb_log=None, **kwargs):
    return _classical_fluxes(sol, coulomb_log)[0]


@_register_dke_output(
    name="<classical_heat_flux>",
    label="Q^{C} = \\frac{1}{q_s} \\langle \\frac{\\mathbf{B} \\times "
    "\\nabla \\rho}{B^2} \\cdot \\mathbf{G}_s \\rangle",
    units="kg \\cdot m^{-1} \\cdot s^{-3} = W \\cdot m^{-3}",
    description="Classical heat flux for each species, including Phi_1. "
    "Requires Field.g_sup_rr. Accepts coulomb_log to override the Coulomb "
    "logarithm.",
    dim=("ns",),
)
def _dke_classical_heat_flux(sol, coulomb_log=None, **kwargs):
    return _classical_fluxes(sol, coulomb_log)[1]


@_register_dke_output(
    name="particle_source",
    label="S_p",
    units="s^{-1}",
    description="Particle source for solvability of DKE.",
    dim=("ns",),
)
def _dke_particle_source(sol, **kwargs):
    return sol._particle_source


@_register_dke_output(
    name="heat_source",
    label="S_h",
    units="s^{-1}",
    description="Heat source for solvability of DKE.",
    dim=("ns",),
)
def _dke_heat_source(sol, **kwargs):
    return sol._heat_source


@_register_dke_output(
    name="particleFlux_vm_rN_sfincs",
    label="\\mathrm{particleFlux\\_vm\\_rN}",
    units="None",
    description="Particle flux in sfincs normalization.",
    dim=("ns",),
)
def _dke_particleFlux_vm_rN_sfincs(sol, **kwargs):
    Rbar = kwargs.get("Rbar", 1.0)
    mbar = kwargs.get("mbar", 1.0)
    Tbar = kwargs.get("Tbar", 1e3)
    nbar = kwargs.get("nbar", 1e20)
    mbar *= proton_mass
    Tbar *= _JOULE_PER_EV
    vbar = jnp.sqrt(2 * Tbar / mbar)
    return sol.get("<particle_flux>") * Rbar / (nbar * vbar)


@_register_dke_output(
    name="heatFlux_vm_rN_sfincs",
    label="\\mathrm{heatFlux\\_vm\\_rN}",
    units="None",
    description="Heat flux in sfincs normalization.",
    dim=("ns",),
)
def _dke_heatFlux_vm_rN_sfincs(sol, **kwargs):
    Rbar = kwargs.get("Rbar", 1.0)
    mbar = kwargs.get("mbar", 1.0)
    Tbar = kwargs.get("Tbar", 1e3)
    nbar = kwargs.get("nbar", 1e20)
    mbar *= proton_mass
    Tbar *= _JOULE_PER_EV
    vbar = jnp.sqrt(2 * Tbar / mbar)
    return sol.get("<heat_flux>") * Rbar / (nbar * vbar**3 * mbar)


@_register_dke_output(
    name="flow_sfincs",
    label="\\mathrm{flow}",
    units="None",
    description="Parallel flow in sfincs normalization.",
    dim=("ns", "nt", "nz"),
)
def _dke_flow_sfincs(sol, **kwargs):
    density = jnp.array([sp.density for sp in sol.species])
    mbar = kwargs.get("mbar", 1.0)
    Tbar = kwargs.get("Tbar", 1e3)
    nbar = kwargs.get("nbar", 1e20)
    mbar *= proton_mass
    Tbar *= _JOULE_PER_EV
    vbar = jnp.sqrt(2 * Tbar / mbar)
    return sol.get("V||") * density[:, None, None] / (nbar * vbar)


@_register_dke_output(
    name="FSABFlow_sfincs",
    label="\\mathrm{FSABFlow}",
    units="None",
    description="Flux surface average field*parallel velocity in sfincs normalization.",
    dim=("ns",),
)
def _dke_FSABFlow_sfincs(sol, **kwargs):
    density = jnp.array([sp.density for sp in sol.species])
    mbar = kwargs.get("mbar", 1.0)
    Tbar = kwargs.get("Tbar", 1e3)
    nbar = kwargs.get("nbar", 1e20)
    Bbar = kwargs.get("Bbar", 1.0)
    mbar *= proton_mass
    Tbar *= _JOULE_PER_EV
    vbar = jnp.sqrt(2 * Tbar / mbar)
    return sol.get("<V||B>") / (vbar * Bbar) * density / nbar


@_register_dke_output(
    name="FSABjHat_sfincs",
    label="\\mathrm{FSABjHat}",
    units="None",
    description="Bootstrap current in sfincs normalization.",
    dim=(),
)
def _dke_FSABjHat_sfincs(sol, **kwargs):
    mbar = kwargs.get("mbar", 1.0)
    Tbar = kwargs.get("Tbar", 1e3)
    nbar = kwargs.get("nbar", 1e20)
    Bbar = kwargs.get("Bbar", 1.0)
    mbar *= proton_mass
    Tbar *= _JOULE_PER_EV
    vbar = jnp.sqrt(2 * Tbar / mbar)
    return sol.get("<J||B>") / (elementary_charge * nbar * vbar * Bbar)


@_register_dke_output(
    name="j_rN_sfincs",
    label="\\mathrm{j_rN}",
    units="None",
    description="Radial current in sfincs normalization.",
    dim=(),
)
def _dke_j_rN_sfincs(sol, **kwargs):
    mbar = kwargs.get("mbar", 1.0)
    Tbar = kwargs.get("Tbar", 1e3)
    nbar = kwargs.get("nbar", 1e20)
    Rbar = kwargs.get("Rbar", 1.0)
    mbar *= proton_mass
    Tbar *= _JOULE_PER_EV
    vbar = jnp.sqrt(2 * Tbar / mbar)
    return sol.get("J_rho") * Rbar / (elementary_charge * nbar * vbar)


@_register_dke_output(
    name="jHat_sfincs",
    label="\\mathrm{jHat}",
    units="None",
    description="Parallel current in sfincs normalization.",
    dim=("nt", "nz"),
)
def _dke_jHat_sfincs(sol, **kwargs):
    mbar = kwargs.get("mbar", 1.0)
    Tbar = kwargs.get("Tbar", 1e3)
    nbar = kwargs.get("nbar", 1e20)
    mbar *= proton_mass
    Tbar *= _JOULE_PER_EV
    vbar = jnp.sqrt(2 * Tbar / mbar)
    return sol.get("J||") / (elementary_charge * nbar * vbar)
