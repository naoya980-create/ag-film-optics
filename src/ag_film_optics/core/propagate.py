"""帯域制限角スペクトル伝搬（タイル分割・ガードバンド）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class PropagatorGrid:
    dx_um: float
    dy_um: float
    nx: int
    ny: int
    wavelength_um: float
    n_medium: float
    dtype: np.dtype = np.dtype(np.complex64)

    @property
    def k0(self) -> float:
        return 2.0 * np.pi / self.wavelength_um

    @property
    def k(self) -> float:
        return self.n_medium * self.k0


def angular_spectrum_transfer(
    grid: PropagatorGrid,
    z_um: float,
    *,
    bandlimited: bool = True,
) -> NDArray:
    """H(fx,fy) = exp(i kz z), kz = sqrt(k^2 - kx^2 - ky^2)。"""
    fx = np.fft.fftfreq(grid.nx, d=grid.dx_um)
    fy = np.fft.fftfreq(grid.ny, d=grid.dy_um)
    FX, FY = np.meshgrid(fx, fy)
    kx = 2 * np.pi * FX
    ky = 2 * np.pi * FY
    k = grid.k
    k_rho2 = kx**2 + ky**2
    kz2 = k**2 - k_rho2
    # evanescent: attenuate
    kz = np.sqrt(kz2.astype(np.complex128))
    H = np.exp(1j * kz * z_um)
    if bandlimited and abs(z_um) > 0:
        # Matsushima-style: limit to propagating + anti-alias band
        # critical frequency roughly: f_max ≈ 1/(dx + |z| * something); use propagating only
        mask = k_rho2 <= k**2
        # additional: |z| * tan(theta) sampling — simple: keep where |fx| < 1/(2dx) already
        H = np.where(mask, H, 0.0)
    return H.astype(grid.dtype, copy=False)


def propagate_asm(
    field: NDArray,
    grid: PropagatorGrid,
    z_um: float,
    *,
    bandlimited: bool = True,
) -> NDArray:
    """単一フィールドを距離 z_um 伝搬（+z）。z_um < 0 で逆伝搬。"""
    H = angular_spectrum_transfer(grid, z_um, bandlimited=bandlimited)
    F = np.fft.fft2(field.astype(grid.dtype, copy=False))
    return np.fft.ifft2(F * H)


def guard_band_px(z_um: float, dx_um: float, na_max: float = 0.5) -> int:
    """伝搬距離と最大回折角からガードバンド幅（画素）を推定。"""
    spread = abs(z_um) * np.tan(np.arcsin(min(na_max, 0.99)))
    return int(np.ceil(spread / dx_um)) + 2


@dataclass
class TileStats:
    count: int = 0
    sum: float = 0.0
    sumsq: float = 0.0

    def update(self, img: NDArray) -> None:
        x = np.asarray(img, dtype=float).ravel()
        self.count += int(x.size)
        self.sum += float(x.sum())
        self.sumsq += float(np.dot(x, x))

    def merge(self, other: "TileStats") -> "TileStats":
        return TileStats(self.count + other.count, self.sum + other.sum, self.sumsq + other.sumsq)

    @property
    def mean(self) -> float:
        return self.sum / self.count if self.count else 0.0

    @property
    def std(self) -> float:
        if self.count < 2:
            return 0.0
        mu = self.mean
        var = max(0.0, self.sumsq / self.count - mu * mu)
        return float(np.sqrt(var))

    @property
    def contrast_pct(self) -> float:
        mu = self.mean
        return 100.0 * self.std / mu if mu > 0 else 0.0


def split_tiles(
    ny: int,
    nx: int,
    tile: int,
    guard: int,
) -> list[tuple[slice, slice, slice, slice]]:
    """Return list of (src_y, src_x, core_y_in_tile, core_x_in_tile) for valid core regions."""
    tiles = []
    for y0 in range(0, ny, tile):
        for x0 in range(0, nx, tile):
            y1 = min(ny, y0 + tile)
            x1 = min(nx, x0 + tile)
            ys0 = max(0, y0 - guard)
            xs0 = max(0, x0 - guard)
            ys1 = min(ny, y1 + guard)
            xs1 = min(nx, x1 + guard)
            # core offset within padded tile
            cy0 = y0 - ys0
            cx0 = x0 - xs0
            cy1 = cy0 + (y1 - y0)
            cx1 = cx0 + (x1 - x0)
            tiles.append((slice(ys0, ys1), slice(xs0, xs1), slice(cy0, cy1), slice(cx0, cx1)))
    return tiles
