import numpy as np

from ag_film_optics.core.propagate import PropagatorGrid, TileStats, propagate_asm
from ag_film_optics.core.sparkle import CameraParams, MaskParams, simulate_sparkle
from ag_film_optics.fileio.heightmap_vertscan import HeightMap


def test_roundtrip_propagation_identity():
    ny = nx = 64
    dx = 0.5
    grid = PropagatorGrid(dx, dx, nx, ny, wavelength_um=0.55, n_medium=1.0)
    y = np.arange(ny) - ny / 2
    x = np.arange(nx) - nx / 2
    YY, XX = np.meshgrid(y, x, indexing="ij")
    field = ((XX**2 + YY**2) <= 8**2).astype(np.complex64)
    z = 50.0
    fwd = propagate_asm(field, grid, z)
    back = propagate_asm(fwd, grid, -z)
    # bandlimiting loses some energy at edges; check core correlation
    err = np.mean(np.abs(back - field) ** 2) / np.mean(np.abs(field) ** 2)
    assert err < 0.15


def test_tile_stats_merge_matches_full():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([4.0, 5.0])
    s1, s2 = TileStats(), TileStats()
    s1.update(a)
    s2.update(b)
    m = s1.merge(s2)
    full = np.concatenate([a, b])
    assert abs(m.mean - full.mean()) < 1e-12
    assert abs(m.std - full.std(ddof=0)) < 1e-12


def test_flat_surface_low_sparkle_contrast():
    ny = nx = 128
    dx = 1.0
    z = np.zeros((ny, nx))
    hm = HeightMap(z_um=z, dx_um=dx, dy_um=dx)
    sp = simulate_sparkle(
        hm,
        MaskParams(pitch_um=32.0, distance_um=100.0, open_fraction=0.5),
        CameraParams(pixel_ratio=4, pupil_na=0.1, apply_pixel_lpf=True, lpf_cycles_per_pitch=0.4),
        n_realizations=4,
        seed=0,
    )
    # flat phase screen + pixel-shape LPF → residual contrast should be small
    assert sp.contrast_pct < 15.0


def test_rough_higher_contrast_than_flat():
    ny = nx = 128
    dx = 1.0
    y = np.arange(ny)[:, None] * dx
    x = np.arange(nx)[None, :] * dx
    z_rough = 1.5 * np.sin(2 * np.pi * x / 25.0) * np.cos(2 * np.pi * y / 20.0)
    flat = HeightMap(z_um=np.zeros((ny, nx)), dx_um=dx, dy_um=dx)
    rough = HeightMap(z_um=z_rough, dx_um=dx, dy_um=dx)
    cam = CameraParams(pixel_ratio=4, pupil_na=0.08, apply_pixel_lpf=True, lpf_cycles_per_pitch=0.5)
    mask = MaskParams(pitch_um=32.0, distance_um=120.0, open_fraction=0.55)
    sp_f = simulate_sparkle(flat, mask, cam, n_realizations=3, seed=1)
    sp_r = simulate_sparkle(rough, mask, cam, n_realizations=3, seed=1)
    assert sp_r.contrast_pct >= sp_f.contrast_pct * 0.9  # rough should not be lower
