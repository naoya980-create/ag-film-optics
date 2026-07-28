"""JIS K 7136 相当ヘイズ指標。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ag_film_optics.units import HAZE_CUTOFF_RAD


@dataclass(frozen=True)
class HazeResult:
    Tt: float
    Td: float
    haze_pct: float
    ballistic_Tt: float
    note: str = "JIS K 7136 equivalent (simplified, no T1-T4 aperture compensation)"


def directions_to_haze(
    dirs: NDArray,
    weights: NDArray,
    *,
    ballistic_power: float = 0.0,
    optical_axis: NDArray | None = None,
    cutoff_rad: float = HAZE_CUTOFF_RAD,
) -> HazeResult:
    """出射方向ヒストグラムから Tt / Td / haze を算出。

    バリスティック成分は解析的に ``ballistic_power`` として ±cutoff 内に加算する。
    """
    axis = np.array([0.0, 0.0, 1.0]) if optical_axis is None else np.asarray(optical_axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    if len(dirs) == 0:
        Tt = float(ballistic_power)
        Td = 0.0
        haze = 0.0 if Tt <= 0 else 0.0
        return HazeResult(Tt=Tt, Td=Td, haze_pct=haze, ballistic_Tt=float(ballistic_power))

    d = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    # only forward hemisphere relative to axis
    cosang = d @ axis
    forward = cosang > 0
    w = np.asarray(weights, dtype=float)
    w_f = w[forward]
    c_f = cosang[forward]
    ang = np.arccos(np.clip(c_f, -1.0, 1.0))

    scattered_Tt = float(w_f.sum())
    scattered_Td = float(w_f[ang > cutoff_rad].sum())
    # ballistic entirely within cutoff
    Tt = scattered_Tt + float(ballistic_power)
    Td = scattered_Td  # ballistic contributes to specular, not Td
    haze = 100.0 * Td / Tt if Tt > 0 else 0.0
    return HazeResult(Tt=Tt, Td=Td, haze_pct=haze, ballistic_Tt=float(ballistic_power))


def combine_haze_components(
    internal: HazeResult | None,
    surface: HazeResult | None,
    both: HazeResult | None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if internal is not None:
        out["haze_internal_pct"] = internal.haze_pct
        out["Tt_internal"] = internal.Tt
    if surface is not None:
        out["haze_external_pct"] = surface.haze_pct
        out["Tt_external"] = surface.Tt
    if both is not None:
        out["haze_total_pct"] = both.haze_pct
        out["Tt_total"] = both.Tt
        out["Td_total"] = both.Td
    return out
