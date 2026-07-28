"""単位・座標の規約。

長さは内部で µm。角度は内部ラジアン、表示は度。
波長 λ は常に真空波長。
高さマップは z が空気側に正、行方向 y・列方向 x。
"""

from __future__ import annotations

import math

UM_PER_M = 1e6
NM_PER_UM = 1e3
DEG_PER_RAD = 180.0 / math.pi
RAD_PER_DEG = math.pi / 180.0

# JIS K 7136 相当: 拡散透過の切り分け角（ライトトラップ）
HAZE_CUTOFF_DEG = 2.5
HAZE_CUTOFF_RAD = HAZE_CUTOFF_DEG * RAD_PER_DEG

# 既定の可視代表波長（真空, µm）
DEFAULT_WAVELENGTH_UM = 0.55


def deg2rad(deg: float) -> float:
    return deg * RAD_PER_DEG


def rad2deg(rad: float) -> float:
    return rad * DEG_PER_RAD


def m_to_um(value_m: float) -> float:
    return value_m * UM_PER_M


def um_to_m(value_um: float) -> float:
    return value_um / UM_PER_M
