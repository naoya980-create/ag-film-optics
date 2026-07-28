"""位相スクリーン＋仮想カメラ＋ぎらつき指標（JIS C 1006 相当）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, zoom

from ag_film_optics.core.propagate import PropagatorGrid, TileStats, propagate_asm
from ag_film_optics.fileio.heightmap_vertscan import HeightMap
from ag_film_optics.units import DEFAULT_WAVELENGTH_UM


@dataclass
class MaskParams:
    pitch_um: float = 100.0
    open_fraction: float = 0.7
    distance_um: float = 700.0
    n_stack: float = 1.5
    custom_mask: NDArray[np.floating] | None = None


@dataclass
class CameraParams:
    pixel_ratio: int = 6
    pupil_na: float = 0.05
    apply_pixel_lpf: bool = True
    lpf_cycles_per_pitch: float = 0.5  # <1 removes mask fundamental / pixel shape


@dataclass
class SparkleResult:
    contrast_pct: float
    sparkle_value_ref: float
    mean: float
    std: float
    image: NDArray[np.floating]
    equiv_f_number: float
    equiv_working_distance_um: float
    n_realizations: int
    pixel_ratio: int
    pupil_na: float
    lpf_applied: bool
    note: str


def make_square_mask(
    ny: int,
    nx: int,
    dx_um: float,
    dy_um: float,
    pitch_um: float,
    open_fraction: float,
) -> NDArray[np.floating]:
    y = (np.arange(ny) * dy_um) % pitch_um
    x = (np.arange(nx) * dx_um) % pitch_um
    YY, XX = np.meshgrid(y, x, indexing="ij")
    half = 0.5 * open_fraction * pitch_um
    cx = 0.5 * pitch_um
    cy = 0.5 * pitch_um
    return ((np.abs(XX - cx) <= half) & (np.abs(YY - cy) <= half)).astype(np.float64)


def phase_screen(z_um: NDArray, n_binder: float, wavelength_um: float) -> NDArray:
    h = np.nan_to_num(z_um, nan=0.0)
    phi = 2.0 * np.pi * (n_binder - 1.0) * h / wavelength_um
    return np.exp(1j * phi)


def pupil_filter(ny: int, nx: int, dx_um: float, dy_um: float, na: float, wavelength_um: float) -> NDArray:
    fx = np.fft.fftfreq(nx, d=dx_um)
    fy = np.fft.fftfreq(ny, d=dy_um)
    FX, FY = np.meshgrid(fx, fy)
    f_cut = na / wavelength_um
    return ((FX**2 + FY**2) <= f_cut**2).astype(np.float64)


def lowpass_pixel_shape(
    img: NDArray,
    pitch_um: float,
    dx_um: float,
    dy_um: float,
    cycles_per_pitch: float,
) -> NDArray:
    ny, nx = img.shape
    fx = np.fft.fftfreq(nx, d=dx_um)
    fy = np.fft.fftfreq(ny, d=dy_um)
    FX, FY = np.meshgrid(fx, fy)
    f_cut = cycles_per_pitch / pitch_um
    H = ((FX**2 + FY**2) <= f_cut**2).astype(np.float64)
    return np.fft.ifft2(np.fft.fft2(img) * H).real


def bin_to_camera(img: NDArray, pitch_um: float, dx_um: float, dy_um: float, pixel_ratio: int) -> NDArray:
    px_um = pitch_um / pixel_ratio
    return zoom(img, (dy_um / px_um, dx_um / px_um), order=1)


def equivalent_optics(pixel_ratio: int, pupil_na: float, pitch_um: float) -> tuple[float, float]:
    f_number = 1.0 / (2.0 * max(pupil_na, 1e-6))
    wd = pitch_um * f_number * pixel_ratio
    return float(f_number), float(wd)


def _random_aperture_phases(
    amp: NDArray,
    pitch_um: float,
    dx: float,
    dy: float,
    rng: np.random.Generator,
) -> NDArray:
    ny, nx = amp.shape
    phase = np.zeros((ny, nx), dtype=np.float64)
    py = max(1, int(round(pitch_um / dy)))
    px = max(1, int(round(pitch_um / dx)))
    for iy in range(0, ny, py):
        for ix in range(0, nx, px):
            phase[iy : iy + py, ix : ix + px] = rng.uniform(0, 2 * np.pi)
    return phase


def simulate_sparkle(
    height: HeightMap,
    mask: MaskParams,
    camera: CameraParams,
    *,
    n_binder: float = 1.50,
    wavelength_um: float = DEFAULT_WAVELENGTH_UM,
    n_realizations: int = 8,
    seed: int = 0,
    blur_sigma_px: float = 0.0,
    progress_cb=None,
) -> SparkleResult:
    rng = np.random.default_rng(seed)
    z = height.z_um
    ny, nx = z.shape
    dx, dy = height.dx_um, height.dy_um

    if mask.custom_mask is not None:
        amp0 = np.asarray(mask.custom_mask, dtype=float)
        if amp0.shape != z.shape:
            amp0 = zoom(amp0, (ny / amp0.shape[0], nx / amp0.shape[1]), order=0)
    else:
        amp0 = make_square_mask(ny, nx, dx, dy, mask.pitch_um, mask.open_fraction)

    screen = phase_screen(z, n_binder, wavelength_um).astype(np.complex64)
    grid = PropagatorGrid(dx, dy, nx, ny, wavelength_um, mask.n_stack, dtype=np.dtype(np.complex64))
    P = pupil_filter(ny, nx, dx, dy, camera.pupil_na, wavelength_um)
    d = mask.distance_um

    acc = np.zeros((ny, nx), dtype=np.float64)
    for r in range(n_realizations):
        if progress_cb:
            progress_cb(r, n_realizations)
        phase = _random_aperture_phases(amp0, mask.pitch_um, dx, dy, rng)
        field = (amp0 * np.exp(1j * phase)).astype(np.complex64)
        u = propagate_asm(field, grid, d)
        u = u * screen
        u = np.fft.ifft2(np.fft.fft2(u) * P)
        u = propagate_asm(u, grid, -d)
        inten = (u.real**2 + u.imag**2).astype(np.float64)
        if blur_sigma_px > 0:
            inten = gaussian_filter(inten, blur_sigma_px)
        acc += inten

    mean_I = acc / max(n_realizations, 1)
    if camera.apply_pixel_lpf:
        mean_I = lowpass_pixel_shape(mean_I, mask.pitch_um, dx, dy, camera.lpf_cycles_per_pitch)

    cam_img = bin_to_camera(mean_I, mask.pitch_um, dx, dy, camera.pixel_ratio)
    stats = TileStats()
    stats.update(cam_img)
    fnum, wd = equivalent_optics(camera.pixel_ratio, camera.pupil_na, mask.pitch_um)
    return SparkleResult(
        contrast_pct=stats.contrast_pct,
        sparkle_value_ref=stats.std,
        mean=stats.mean,
        std=stats.std,
        image=cam_img,
        equiv_f_number=fnum,
        equiv_working_distance_um=wd,
        n_realizations=n_realizations,
        pixel_ratio=camera.pixel_ratio,
        pupil_na=camera.pupil_na,
        lpf_applied=camera.apply_pixel_lpf,
        note=(
            "Primary metric is sparkle contrast σ/μ×100%. "
            "sparkle_value_ref is scale-dependent and not for absolute comparison. "
            "Pixel ratio is SMS-1000 operational practice, not a JIS requirement."
        ),
    )
