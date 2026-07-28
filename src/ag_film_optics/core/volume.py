"""内部伝播・光学深さ・バリスティック分離。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ag_film_optics.core.mie import MixtureMie


@dataclass(frozen=True)
class VolumeOptics:
    """体積分率 φ と粒径分布から光学深さを決める。"""

    phi: float  # volume fraction
    thickness_um: float
    mixture: MixtureMie
    number_density_um3: float
    mu_sca_um_inv: float
    mu_ext_um_inv: float
    tau_ext: float
    tau_sca: float
    ballistic_T: float  # exp(-τ_ext)

    @property
    def high_loading_warning(self) -> bool:
        return self.phi > 0.10


def number_density_from_phi(phi: float, diameters_um: NDArray, weights: NDArray) -> float:
    """個数密度 N = φ / ⟨V⟩（weights は個数分率）。"""
    w = weights / weights.sum()
    mean_vol = float(np.sum(w * (4.0 / 3.0) * np.pi * (diameters_um / 2.0) ** 3))
    if mean_vol <= 0:
        raise ValueError("mean particle volume must be positive")
    return phi / mean_vol


def build_volume_optics(
    mixture: MixtureMie,
    phi: float,
    thickness_um: float,
) -> VolumeOptics:
    if phi < 0 or phi >= 1:
        raise ValueError("volume fraction phi must be in [0, 1)")
    if thickness_um < 0:
        raise ValueError("thickness must be non-negative")
    N = number_density_from_phi(phi, mixture.diameters_um, mixture.weights) if phi > 0 else 0.0
    mu_sca = N * mixture.sigma_sca_um2
    mu_ext = N * mixture.sigma_ext_um2
    tau_ext = mu_ext * thickness_um
    tau_sca = mu_sca * thickness_um
    return VolumeOptics(
        phi=phi,
        thickness_um=thickness_um,
        mixture=mixture,
        number_density_um3=N,
        mu_sca_um_inv=mu_sca,
        mu_ext_um_inv=mu_ext,
        tau_ext=tau_ext,
        tau_sca=tau_sca,
        ballistic_T=float(np.exp(-tau_ext)),
    )


def rotate_direction(dir_xyz: NDArray, mu: float, rng: np.random.Generator) -> NDArray:
    """散乱角 μ=cosθ と一様方位で方向ベクトルを回転。dir は単位ベクトル (..., 3)。"""
    d = np.asarray(dir_xyz, dtype=float)
    single = d.ndim == 1
    if single:
        d = d[None, :]
    n = d.shape[0]
    mu = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    sin_t = np.sqrt(np.clip(1.0 - mu**2, 0.0, 1.0))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    cos_p, sin_p = np.cos(phi), np.sin(phi)

    # build orthonormal basis around d
    out = np.empty_like(d)
    for i in range(n):
        u = d[i]
        if abs(u[2]) < 0.999999:
            a = np.array([-u[1], u[0], 0.0])
        else:
            a = np.array([1.0, 0.0, 0.0])
        a = a / np.linalg.norm(a)
        b = np.cross(u, a)
        out[i] = mu[i] * u + sin_t[i] * (cos_p[i] * a + sin_p[i] * b)
        out[i] /= np.linalg.norm(out[i])
    return out[0] if single else out


def mc_volume_transmit(
    vol: VolumeOptics,
    n_rays: int,
    rng: np.random.Generator,
    *,
    incident_dir: NDArray | None = None,
) -> tuple[NDArray, NDArray, float]:
    """散乱成分のみの MC（バリスティックは含めない）。

    Returns
    -------
    dirs : (n_exit, 3) 出射方向（+z 透過側）
    weights : (n_exit,)
    scattered_fraction_estimate : MC が担う散乱透過の相対重み規約用
    """
    if vol.tau_ext <= 0 or n_rays <= 0:
        return np.zeros((0, 3)), np.zeros(0), 0.0

    # 入射は膜内 +z
    if incident_dir is None:
        d0 = np.array([0.0, 0.0, 1.0])
    else:
        d0 = np.asarray(incident_dir, dtype=float)
        d0 = d0 / np.linalg.norm(d0)

    # 各レイは「少なくとも1回散乱」した寄与を追跡するため、
    # 自由行程サンプリングで層を通過させる。重みは散乱アルベド。
    albedo = vol.mu_sca_um_inv / vol.mu_ext_um_inv if vol.mu_ext_um_inv > 0 else 0.0
    dirs_out: list[NDArray] = []
    w_out: list[float] = []

    for _ in range(n_rays):
        z = 0.0
        direction = d0.copy()
        weight = 1.0
        scattered = False
        for _step in range(64):
            if vol.mu_ext_um_inv <= 0:
                break
            # free path
            s = -np.log(rng.random()) / vol.mu_ext_um_inv
            z_next = z + s * direction[2]
            if direction[2] > 0 and z_next >= vol.thickness_um:
                # exit transmitted
                if scattered:
                    dirs_out.append(direction.copy())
                    w_out.append(weight)
                break
            if direction[2] < 0 and z_next <= 0.0:
                # exit back (internal reflection not modeled here)
                break
            # interact
            z = float(np.clip(z_next, 0.0, vol.thickness_um))
            if rng.random() > albedo:
                break  # absorbed
            weight *= 1.0  # albedo already accepted
            scattered = True
            mu = float(vol.mixture.sample_mu(rng, 1)[0])
            direction = rotate_direction(direction, mu, rng)

    if not dirs_out:
        return np.zeros((0, 3)), np.zeros(0), 0.0
    return np.asarray(dirs_out), np.asarray(w_out, dtype=float), float(np.sum(w_out) / n_rays)
