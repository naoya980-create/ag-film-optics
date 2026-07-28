"""高さマップ → 平滑化微分による法線・Fresnel / Snell レイ屈折。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_coeffs

from ag_film_optics.fileio.heightmap_vertscan import HeightMap


@dataclass
class SurfaceField:
    height: HeightMap
    dzdx: NDArray[np.floating]
    dzdy: NDArray[np.floating]
    normals: NDArray[np.floating]  # (ny, nx, 3) pointing toward air (+z-ish)
    rms_slope: float
    valid_mask: NDArray[np.bool_]
    sg_window: int


def _odd_window(n: int, size: int) -> int:
    w = max(3, int(n))
    if w % 2 == 0:
        w += 1
    w = min(w, size if size % 2 == 1 else size - 1)
    return max(3, w)


def smoothed_gradients(
    z: NDArray[np.floating],
    dx: float,
    dy: float,
    window: int = 11,
    polyorder: int = 2,
) -> tuple[NDArray, NDArray]:
    """Savitzky–Golay 平滑化微分で ∂z/∂x, ∂z/∂y。"""
    ny, nx = z.shape
    wx = _odd_window(window, nx)
    wy = _odd_window(window, ny)
    polyorder = min(polyorder, wx - 1, wy - 1)

    # NaN: temporarily fill with nanmean for filtering, then mask later
    zf = z.copy()
    fill = np.nanmean(zf) if np.isfinite(zf).any() else 0.0
    bad = ~np.isfinite(zf)
    zf[bad] = fill

    cx = savgol_coeffs(wx, polyorder, deriv=1, delta=dx, use="dot")
    cy = savgol_coeffs(wy, polyorder, deriv=1, delta=dy, use="dot")

    dzdx = np.apply_along_axis(lambda row: np.convolve(row, cx, mode="same"), 1, zf)
    dzdy = np.apply_along_axis(lambda col: np.convolve(col, cy, mode="same"), 0, zf)
    return dzdx, dzdy


def build_surface_field(height: HeightMap, sg_window: int = 11) -> SurfaceField:
    z = height.z_um
    valid = np.isfinite(z)
    dzdx, dzdy = smoothed_gradients(z, height.dx_um, height.dy_um, window=sg_window)
    # normal n ~ (-zx, -zy, 1), pointing toward +z (air)
    normals = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.clip(norms, 1e-30, None)
    slope2 = dzdx**2 + dzdy**2
    rms = float(np.sqrt(np.nanmean(slope2[valid]))) if valid.any() else 0.0
    return SurfaceField(
        height=height,
        dzdx=dzdx,
        dzdy=dzdy,
        normals=normals,
        rms_slope=rms,
        valid_mask=valid,
        sg_window=sg_window,
    )


def fresnel_rt(
    cos_i: float,
    n1: float,
    n2: float,
) -> tuple[float, float, float, bool]:
    """非偏光反射率 R・透過率 T・屈折角の cos・全反射フラグ。

    エネルギー流束規約: R + T = 1（透過側は屈折による断面補正込み）。
    """
    cos_i = float(np.clip(cos_i, -1.0, 1.0))
    # ensure cos_i is from normal side: use absolute for interface formulas
    ci = abs(cos_i)
    sin_i2 = max(0.0, 1.0 - ci * ci)
    eta = n1 / n2
    sin_t2 = eta * eta * sin_i2
    if sin_t2 > 1.0:
        return 1.0, 0.0, 0.0, True
    ct = float(np.sqrt(1.0 - sin_t2))
    # s / p amplitude
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    R = 0.5 * (rs * rs + rp * rp)
    # transmittance (power)
    T = 1.0 - R
    return float(R), float(T), ct, False


def refract_reflect(
    incident: NDArray,
    normal: NDArray,
    n1: float,
    n2: float,
) -> tuple[NDArray | None, NDArray, float, float]:
    """入射単位ベクトル・法線から屈折／反射方向。

    Returns refracted (or None if TIR), reflected, R, T.
    """
    i = incident / np.linalg.norm(incident)
    n = normal / np.linalg.norm(normal)
    # ensure normal faces against incident
    cos_i = -float(np.dot(i, n))
    if cos_i < 0:
        n = -n
        cos_i = -cos_i
    R, T, ct, tir = fresnel_rt(cos_i, n1, n2)
    reflected = i + 2.0 * cos_i * n
    reflected /= np.linalg.norm(reflected)
    if tir:
        return None, reflected, R, 0.0
    # Snell refracted
    eta = n1 / n2
    refracted = eta * i + (eta * cos_i - ct) * n
    refracted /= np.linalg.norm(refracted)
    return refracted, reflected, R, T


def sample_surface_rays(
    field: SurfaceField,
    n_rays: int,
    rng: np.random.Generator,
    *,
    n_air: float = 1.0,
    n_film: float,
    incident_deg: float = 0.0,
    transmission: bool = True,
) -> tuple[NDArray, NDArray, NDArray]:
    """平面波入射をランダム位置で表面と交差させ、出射方向を返す。

    Returns dirs (N,3), weights (N,), kinds (N,) with 0=refl 1=trans.
    """
    ny, nx = field.height.ny, field.height.nx
    valid_idx = np.argwhere(field.valid_mask)
    if len(valid_idx) == 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=int)

    # incident in xz plane
    th = np.deg2rad(incident_deg)
    # from air toward film: +z into film for transmission geometry
    inc_air = np.array([np.sin(th), 0.0, np.cos(th)])
    dirs = []
    weights = []
    kinds = []
    pick = rng.integers(0, len(valid_idx), size=n_rays)
    for k in pick:
        iy, ix = valid_idx[k]
        nrm = field.normals[iy, ix]
        if transmission:
            refr, refl, R, T = refract_reflect(inc_air, nrm, n_air, n_film)
            # Russian roulette between R/T
            if refr is None or rng.random() < R:
                dirs.append(refl)
                weights.append(1.0)
                kinds.append(0)
            else:
                dirs.append(refr)
                weights.append(1.0)
                kinds.append(1)
        else:
            # reflection mode: stay in air
            _, refl, R, T = refract_reflect(inc_air, nrm, n_air, n_film)
            dirs.append(refl)
            weights.append(R)
            kinds.append(0)
    return np.asarray(dirs), np.asarray(weights, dtype=float), np.asarray(kinds, dtype=int)


def gradient_psd(
    field: SurfaceField,
) -> tuple[NDArray, NDArray]:
    """勾配 PSD（1D 半径平均の簡易版）。freq [1/µm], PSD。"""
    gx = np.where(field.valid_mask, field.dzdx, 0.0)
    gy = np.where(field.valid_mask, field.dzdy, 0.0)
    g = gx + 1j * gy
    G = np.fft.fftshift(np.fft.fft2(g))
    psd2 = (np.abs(G) ** 2) / g.size
    ny, nx = g.shape
    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=field.height.dx_um))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, d=field.height.dy_um))
    FX, FY = np.meshgrid(fx, fy)
    fr = np.sqrt(FX**2 + FY**2)
    rmax = min(fx.max(), fy.max())
    bins = np.linspace(0, rmax, 64)
    centers = 0.5 * (bins[:-1] + bins[1:])
    vals = np.zeros(len(centers))
    for i in range(len(centers)):
        m = (fr >= bins[i]) & (fr < bins[i + 1])
        if m.any():
            vals[i] = float(psd2[m].mean())
    return centers, vals
