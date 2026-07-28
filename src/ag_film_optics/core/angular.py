"""変角プロファイル集計・反射ヘイズ・60°光沢。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ag_film_optics.units import HAZE_CUTOFF_RAD, rad2deg


@dataclass
class AngularProfile:
    angles_deg: NDArray[np.floating]
    intensity: NDArray[np.floating]
    normalization: str  # "peak" | "incident"
    plane: str  # "in-plane"
    mode: str  # "transmission" | "reflection"


@dataclass
class ReflectionMetrics:
    reflection_haze_pct: float
    gloss_60_relative: float
    note: str


def bin_angular_profile(
    dirs: NDArray,
    weights: NDArray,
    *,
    mode: str = "transmission",
    n_bins: int = 181,
    angle_max_deg: float = 90.0,
    normalization: str = "peak",
    incident_power: float = 1.0,
) -> AngularProfile:
    """面内（xz）への投影角でヒストグラム。"""
    if len(dirs) == 0:
        ang = np.linspace(-angle_max_deg, angle_max_deg, n_bins)
        return AngularProfile(ang, np.zeros_like(ang), normalization, "in-plane", mode)

    d = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    # signed angle from +z in xz plane using atan2(x, z)
    angles = np.arctan2(d[:, 0], d[:, 2])
    # for reflection about surface, use angle from specular later; here raw
    edges = np.linspace(-np.deg2rad(angle_max_deg), np.deg2rad(angle_max_deg), n_bins + 1)
    hist, _ = np.histogram(angles, bins=edges, weights=weights)
    centers = rad2deg(0.5 * (edges[:-1] + edges[1:]))
    inten = hist.astype(float)
    if normalization == "peak" and inten.max() > 0:
        inten = inten / inten.max()
    elif normalization == "incident" and incident_power > 0:
        inten = inten / incident_power
    return AngularProfile(centers, inten, normalization, "in-plane", mode)


def reflection_metrics(
    dirs: NDArray,
    weights: NDArray,
    *,
    specular_deg: float = 45.0,
    gloss_aperture_deg: float = 0.9,
) -> ReflectionMetrics:
    """反射ヘイズ（拡散反射 / 全反射）と相対 60° 光沢。

    光沢は正反射方向 ±aperture 内の強度を、理想鏡面（全反射が正反射に集中）に対する比として返す。
    """
    if len(dirs) == 0:
        return ReflectionMetrics(0.0, 0.0, "no rays")

    d = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    # expected specular in xz: for incidence θ, specular at -θ from normal in reflection half-space
    # with our sample_surface_rays reflection, specular ≈ [-sin θ, 0, cos θ] for flat
    th = np.deg2rad(specular_deg)
    spec = np.array([-np.sin(th), 0.0, np.cos(th)])
    cosang = d @ spec
    ang = np.arccos(np.clip(cosang, -1.0, 1.0))
    w = np.asarray(weights, dtype=float)
    total = float(w.sum())
    diffuse = float(w[ang > HAZE_CUTOFF_RAD].sum())
    rhaze = 100.0 * diffuse / total if total > 0 else 0.0
    gloss_w = float(w[ang <= np.deg2rad(gloss_aperture_deg)].sum())
    gloss = gloss_w / total if total > 0 else 0.0
    return ReflectionMetrics(
        reflection_haze_pct=rhaze,
        gloss_60_relative=gloss,
        note="60° gloss is relative (specular aperture fraction); not absolute GU",
    )
