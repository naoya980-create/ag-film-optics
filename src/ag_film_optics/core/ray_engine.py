"""モンテカルロ結合エンジン（内部 / 表面 / 両方）。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from ag_film_optics.core.angular import AngularProfile, ReflectionMetrics, bin_angular_profile, reflection_metrics
from ag_film_optics.core.haze import HazeResult, directions_to_haze
from ag_film_optics.core.mie import MixtureMie, build_mixture, lognormal_diameters, monodisperse
from ag_film_optics.core.surface import SurfaceField, build_surface_field, sample_surface_rays
from ag_film_optics.core.volume import VolumeOptics, build_volume_optics, mc_volume_transmit, rotate_direction
from ag_film_optics.fileio.heightmap_vertscan import HeightMap
from ag_film_optics.units import DEFAULT_WAVELENGTH_UM


class ScatterMode(str, Enum):
    INTERNAL = "internal"
    SURFACE = "surface"
    BOTH = "both"


@dataclass
class MaterialParams:
    n_m: float = 1.50
    n_p: float = 1.55
    diameter_um: float = 2.0
    size_distribution: str = "mono"  # mono | lognormal
    lognormal_sigma: float = 0.3
    phi: float = 0.05
    ag_thickness_um: float = 5.0
    wavelength_um: float = DEFAULT_WAVELENGTH_UM


@dataclass
class EngineResult:
    mode: str
    haze: HazeResult
    angular_T: AngularProfile
    angular_R: AngularProfile | None
    reflection: ReflectionMetrics | None
    volume: VolumeOptics | None
    surface_rms_slope: float | None
    n_rays: int
    seed: int


def _make_mixture(mat: MaterialParams) -> MixtureMie:
    if mat.size_distribution == "lognormal":
        d, w = lognormal_diameters(mat.diameter_um, mat.lognormal_sigma)
    else:
        d, w = monodisperse(mat.diameter_um)
    return build_mixture(d, w, mat.n_m, mat.n_p, mat.wavelength_um)


def run_internal(
    mat: MaterialParams,
    n_rays: int,
    rng: np.random.Generator,
    *,
    seed: int = 0,
) -> EngineResult:
    mix = _make_mixture(mat)
    vol = build_volume_optics(mix, mat.phi, mat.ag_thickness_um)
    # ballistic analytic
    ball = vol.ballistic_T
    dirs, w, _ = mc_volume_transmit(vol, n_rays, rng)
    # scale MC weights so expected scattered transmittance ~ (1 - ball) * albedo-ish;
    # for haze ratio, relative weights suffice if we treat each MC ray as unit and
    # ballistic separately. Normalize scattered contribution to estimated mean weight.
    if len(w) > 0:
        # each of n_rays attempts; transmitted scattered weight sum / n_rays is fraction
        scale = 1.0  # weights already absolute per-attempt
        w = w * scale
        # convert to absolute powers relative to 1 incident
        # dirs come from n_rays trials; sum(w)/n_rays ≈ scattered T
        abs_w = w / n_rays
    else:
        abs_w = w
    haze = directions_to_haze(dirs, abs_w, ballistic_power=ball)
    # for angular, include ballistic as delta at 0
    if ball > 0:
        dirs_plot = np.vstack([dirs, np.array([[0.0, 0.0, 1.0]])]) if len(dirs) else np.array([[0.0, 0.0, 1.0]])
        w_plot = np.concatenate([abs_w, [ball]]) if len(abs_w) else np.array([ball])
    else:
        dirs_plot, w_plot = dirs, abs_w
    ang = bin_angular_profile(dirs_plot, w_plot, mode="transmission", incident_power=1.0)
    return EngineResult(
        mode="internal",
        haze=haze,
        angular_T=ang,
        angular_R=None,
        reflection=None,
        volume=vol,
        surface_rms_slope=None,
        n_rays=n_rays,
        seed=seed,
    )


def run_surface(
    mat: MaterialParams,
    field: SurfaceField,
    n_rays: int,
    rng: np.random.Generator,
    *,
    incident_T_deg: float = 0.0,
    incident_R_deg: float = 45.0,
) -> EngineResult:
    # transmission through rough interface then flat exit (no volume)
    dirs_in, w_in, kinds = sample_surface_rays(
        field, n_rays, rng, n_film=mat.n_m, incident_deg=incident_T_deg, transmission=True
    )
    # only transmitted into film; exit to air assuming flat back + parallel
    # approximate: Snell out from film to air with normal +z
    from ag_film_optics.core.surface import refract_reflect

    out_dirs = []
    out_w = []
    for d, ww, k in zip(dirs_in, w_in, kinds):
        if k != 1:
            continue
        refr, _, R, T = refract_reflect(d, np.array([0.0, 0.0, 1.0]), mat.n_m, 1.0)
        if refr is not None:
            out_dirs.append(refr)
            out_w.append(ww * T)
    dirs_T = np.asarray(out_dirs) if out_dirs else np.zeros((0, 3))
    w_T = np.asarray(out_w, dtype=float) / n_rays if out_w else np.zeros(0)
    haze = directions_to_haze(dirs_T, w_T, ballistic_power=0.0)
    ang_T = bin_angular_profile(dirs_T, w_T, mode="transmission")

    dirs_R, w_R, _ = sample_surface_rays(
        field, n_rays, rng, n_film=mat.n_m, incident_deg=incident_R_deg, transmission=False
    )
    w_R = w_R / n_rays
    ang_R = bin_angular_profile(dirs_R, w_R, mode="reflection")
    refl = reflection_metrics(dirs_R, w_R, specular_deg=incident_R_deg)
    return EngineResult(
        mode="surface",
        haze=haze,
        angular_T=ang_T,
        angular_R=ang_R,
        reflection=refl,
        volume=None,
        surface_rms_slope=field.rms_slope,
        n_rays=n_rays,
        seed=0,
    )


def run_both(
    mat: MaterialParams,
    field: SurfaceField,
    n_rays: int,
    rng: np.random.Generator,
    *,
    incident_T_deg: float = 0.0,
    incident_R_deg: float = 45.0,
) -> EngineResult:
    mix = _make_mixture(mat)
    vol = build_volume_optics(mix, mat.phi, mat.ag_thickness_um)
    from ag_film_optics.core.surface import refract_reflect

    # enter through rough surface
    dirs_in, w_in, kinds = sample_surface_rays(
        field, n_rays, rng, n_film=mat.n_m, incident_deg=incident_T_deg, transmission=True
    )
    out_dirs = []
    out_w = []
    n_entered = 0
    for d, ww, k in zip(dirs_in, w_in, kinds):
        if k != 1:
            continue
        n_entered += 1
        # propagate in volume along this direction (simplified slab along z)
        # ballistic path length = thickness / cosθ_z
        cz = max(abs(d[2]), 1e-6)
        path = vol.thickness_um / cz
        tau = vol.mu_ext_um_inv * path
        ball = np.exp(-tau)
        # ballistic exit
        refr, _, R, T = refract_reflect(d, np.array([0.0, 0.0, 1.0]), mat.n_m, 1.0)
        if refr is not None:
            out_dirs.append(refr)
            out_w.append(ww * ball * T)
        # one-scatter approx for remaining
        if vol.mu_sca_um_inv > 0 and rng.random() < (1.0 - ball):
            mu = float(vol.mixture.sample_mu(rng, 1)[0])
            d2 = rotate_direction(d, mu, rng)
            if d2[2] > 0:
                refr2, _, _, T2 = refract_reflect(d2, np.array([0.0, 0.0, 1.0]), mat.n_m, 1.0)
                if refr2 is not None:
                    out_dirs.append(refr2)
                    out_w.append(ww * (1.0 - ball) * T2)

    dirs_T = np.asarray(out_dirs) if out_dirs else np.zeros((0, 3))
    w_T = np.asarray(out_w, dtype=float) / max(n_rays, 1)
    haze = directions_to_haze(dirs_T, w_T, ballistic_power=0.0)
    # ballistic already folded into out_w; haze uses all
    ang_T = bin_angular_profile(dirs_T, w_T, mode="transmission")

    dirs_R, w_R, _ = sample_surface_rays(
        field, n_rays, rng, n_film=mat.n_m, incident_deg=incident_R_deg, transmission=False
    )
    w_R = w_R / n_rays
    ang_R = bin_angular_profile(dirs_R, w_R, mode="reflection")
    refl = reflection_metrics(dirs_R, w_R, specular_deg=incident_R_deg)
    return EngineResult(
        mode="both",
        haze=haze,
        angular_T=ang_T,
        angular_R=ang_R,
        reflection=refl,
        volume=vol,
        surface_rms_slope=field.rms_slope,
        n_rays=n_rays,
        seed=0,
    )


def run_engine(
    mode: ScatterMode | str,
    mat: MaterialParams,
    *,
    height: HeightMap | None = None,
    sg_window: int = 11,
    n_rays: int = 20_000,
    seed: int = 0,
    incident_T_deg: float = 0.0,
    incident_R_deg: float = 45.0,
) -> EngineResult:
    rng = np.random.default_rng(seed)
    mode = ScatterMode(mode)
    field = build_surface_field(height, sg_window=sg_window) if height is not None else None
    if mode == ScatterMode.INTERNAL:
        return run_internal(mat, n_rays, rng, seed=seed)
    if field is None:
        raise ValueError("height map required for surface/both modes")
    if mode == ScatterMode.SURFACE:
        return run_surface(mat, field, n_rays, rng, incident_T_deg=incident_T_deg, incident_R_deg=incident_R_deg)
    return run_both(mat, field, n_rays, rng, incident_T_deg=incident_T_deg, incident_R_deg=incident_R_deg)
