"""マスクピッチ・処方・表面条件のスイープ。"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

import numpy as np

from ag_film_optics.core.ray_engine import MaterialParams, ScatterMode, run_engine
from ag_film_optics.core.sparkle import CameraParams, MaskParams, simulate_sparkle
from ag_film_optics.fileio.heightmap_vertscan import HeightMap


def sweep_mask_pitch(
    height: HeightMap,
    pitches_um: list[float],
    mat: MaterialParams,
    *,
    base_mask: MaskParams | None = None,
    camera: CameraParams | None = None,
    n_realizations: int = 4,
    seed: int = 0,
) -> list[dict[str, Any]]:
    base_mask = base_mask or MaskParams()
    camera = camera or CameraParams()
    rows = []
    for p in pitches_um:
        mask = replace(base_mask, pitch_um=p)
        sp = simulate_sparkle(
            height,
            mask,
            camera,
            n_binder=mat.n_m,
            wavelength_um=mat.wavelength_um,
            n_realizations=n_realizations,
            seed=seed,
        )
        rows.append(
            {
                "pitch_um": p,
                "contrast_pct": sp.contrast_pct,
                "sparkle_value_ref": sp.sparkle_value_ref,
                "equiv_f_number": sp.equiv_f_number,
            }
        )
    return rows


def sweep_phi(
    mat: MaterialParams,
    phis: list[float],
    *,
    n_rays: int = 10_000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    rows = []
    for phi in phis:
        m = replace(mat, phi=phi)
        r = run_engine(ScatterMode.INTERNAL, m, n_rays=n_rays, seed=seed)
        rows.append({"phi": phi, "haze_pct": r.haze.haze_pct, "Tt": r.haze.Tt, "Td": r.haze.Td})
    return rows
