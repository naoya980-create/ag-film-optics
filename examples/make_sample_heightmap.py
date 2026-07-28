"""サンプル VertScan aISO と合成高さマップ生成。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ag_film_optics.fileio.heightmap_vertscan import write_synthetic_vertscan


def make_wavy_height(ny: int = 64, nx: int = 64, dx_um: float = 1.46, amp_um: float = 0.8) -> np.ndarray:
    y = np.arange(ny)[:, None] * dx_um
    x = np.arange(nx)[None, :] * dx_um
    z = amp_um * (
        np.sin(2 * np.pi * x / 40.0) * np.cos(2 * np.pi * y / 35.0)
        + 0.3 * np.sin(2 * np.pi * x / 12.0)
    )
    return z


def main() -> None:
    root = Path(__file__).resolve().parent
    z = make_wavy_height()
    # inject a few BAD pixels
    z[10, 10] = np.nan
    z[20, 30] = np.nan
    out = root / "sample_vertscan_aISO.csv"
    write_synthetic_vertscan(out, z, dx_um=1.46, dy_um=1.46)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
