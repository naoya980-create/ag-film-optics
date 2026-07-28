from pathlib import Path

import numpy as np

from ag_film_optics.fileio.heightmap_vertscan import load_vertscan, write_synthetic_vertscan


def test_vertscan_roundtrip(tmp_path: Path):
    z = np.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.2, np.nan, 0.4, 0.5],
            [0.3, 0.4, 0.5, 0.6],
        ],
        dtype=float,
    )
    path = tmp_path / "t.csv"
    write_synthetic_vertscan(path, z, dx_um=1.5, dy_um=1.5)
    hm = load_vertscan(path)
    assert hm.nx == 4 and hm.ny == 3
    assert abs(hm.dx_um - 1.5) < 1e-9
    assert abs(hm.dy_um - 1.5) < 1e-9
    assert np.isnan(hm.z_um[1, 1])
    assert abs(hm.z_um[0, 0] - 0.1) < 1e-6
    assert hm.bad_fraction > 0
    assert hm.header.get("NumPoint") == 4
    assert "MAGLABE" in hm.footer or "Maglabe" in {k for k in hm.footer}


def test_vertscan_override_pitch(tmp_path: Path):
    z = np.ones((2, 2))
    path = tmp_path / "t.csv"
    write_synthetic_vertscan(path, z, dx_um=1.0, dy_um=1.0)
    hm = load_vertscan(path, dx_um=2.0, dy_um=3.0)
    assert hm.dx_um == 2.0 and hm.dy_um == 3.0
