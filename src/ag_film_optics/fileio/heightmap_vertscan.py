"""VertScan aISO-1.0 高さマップ読込。"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ag_film_optics.units import UM_PER_M


@dataclass
class HeightMap:
    """内部単位 µm の高さマップ。z 正 = 空気側。行=y, 列=x。"""

    z_um: NDArray[np.floating]
    dx_um: float
    dy_um: float
    header: dict[str, Any] = field(default_factory=dict)
    footer: dict[str, Any] = field(default_factory=dict)
    bad_fraction: float = 0.0
    warnings: list[str] = field(default_factory=list)
    source_path: str | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.z_um.shape)  # type: ignore[return-value]

    @property
    def ny(self) -> int:
        return int(self.z_um.shape[0])

    @property
    def nx(self) -> int:
        return int(self.z_um.shape[1])


_HEADER_ALIASES = {
    "numpoint": "NumPoint",
    "numprofil": "NumProfil",
    "xscale": "Xscale",
    "yscale": "Yscale",
    "zscale": "Zscale",
    "manufacl": "Manufacturer",
    "manufacturer": "Manufacturer",
    "createdat": "CreateDate",
    "moddate": "ModDate",
    "zresolutio": "Zresolution",
    "compress": "Compress",
    "datatype": "DataType",
    "checktyp": "CheckTyp",
}


def _normalize_key(raw: str) -> str:
    k = re.sub(r"[^A-Za-z0-9]", "", raw).lower()
    for prefix, canon in _HEADER_ALIASES.items():
        if k.startswith(prefix):
            return canon
    return raw.strip()


def _parse_value(raw: str) -> Any:
    s = raw.strip()
    if s == "":
        return ""
    try:
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        return float(s)
    except ValueError:
        return s


def _detect_delimiter(sample: str) -> str:
    for d in (",", "\t", ";", " "):
        if d in sample:
            return d if d != " " else None  # type: ignore[return-value]
    return ","


def _read_rows_text(path: Path) -> list[list[str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    # try common encodings if mojibake-heavy — still usable for numbers
    first = text.splitlines()[0] if text else ""
    delim = ","
    if "\t" in first:
        delim = "\t"
    elif ";" in first:
        delim = ";"
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.strip():
            rows.append([])
            continue
        rows.append(next(csv.reader([line], delimiter=delim)))
    return rows


def _read_rows_excel(path: Path) -> list[list[str]]:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows: list[list[str]] = []
    for row in ws.iter_rows(values_only=True):
        cells = [("" if c is None else str(c)) for c in row]
        # trim trailing empties
        while cells and cells[-1] == "":
            cells.pop()
        rows.append(cells)
    wb.close()
    return rows


def _parse_kv_row(row: list[str]) -> tuple[str, Any] | None:
    if not row:
        return None
    # formats: [key, '=', value] or [key, value] or ["key = value"]
    if len(row) >= 3 and row[1].strip() == "=":
        return _normalize_key(row[0]), _parse_value(row[2])
    if len(row) == 1 and "=" in row[0]:
        left, right = row[0].split("=", 1)
        return _normalize_key(left), _parse_value(right)
    if len(row) >= 2 and "=" not in row[0]:
        # key value without equals
        if row[0].strip() and not row[0].strip().replace(".", "", 1).replace("-", "", 1).replace("E", "").replace("e", "").isdigit():
            return _normalize_key(row[0]), _parse_value(row[1])
    return None


def _is_star(row: list[str]) -> bool:
    return len(row) == 1 and row[0].strip() == "*"


def _cell_to_float(cell: str) -> float:
    s = cell.strip()
    if s == "" or s.upper() == "BAD":
        return float("nan")
    return float(s)


def load_vertscan(
    path: str | Path,
    *,
    dx_um: float | None = None,
    dy_um: float | None = None,
    z_scale_override: float | None = None,
    raw_already_um: bool = False,
) -> HeightMap:
    """VertScan aISO ファイルを読み込む。

    優先順位: 明示 override > ファイルの X/Y/Zscale。
    既定では X/Y/Zscale を m 単位とみなし µm へ換算する。
    ``raw_already_um=True`` のとき高さは生値を µm とみなす（Zscale 無視）。
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        rows = _read_rows_excel(path)
    else:
        rows = _read_rows_text(path)

    if not rows:
        raise ValueError(f"empty file: {path}")

    header: dict[str, Any] = {}
    footer: dict[str, Any] = {}
    warnings: list[str] = []

    # optional first line aISO-1.0
    i = 0
    if rows[0] and rows[0][0].strip().lower().startswith("aiso"):
        header["format"] = rows[0][0].strip()
        i = 1

    while i < len(rows) and not _is_star(rows[i]):
        kv = _parse_kv_row(rows[i])
        if kv:
            header[kv[0]] = kv[1]
        i += 1

    if i >= len(rows) or not _is_star(rows[i]):
        raise ValueError("VertScan: missing '*' separator before height grid")
    i += 1  # skip first *

    # resolve dimensions
    nx = int(header.get("NumPoint", 0))
    ny = int(header.get("NumProfil", 0))
    if nx <= 0 or ny <= 0:
        # infer until next *
        grid_rows = []
        j = i
        while j < len(rows) and not _is_star(rows[j]):
            if rows[j]:
                grid_rows.append(rows[j])
            j += 1
        if not grid_rows:
            raise ValueError("VertScan: empty height grid")
        ny = len(grid_rows)
        nx = max(len(r) for r in grid_rows)
        warnings.append(f"NumPoint/NumProfil missing; inferred {nx}×{ny}")
    else:
        grid_rows = []
        for _ in range(ny):
            if i >= len(rows) or _is_star(rows[i]):
                raise ValueError(f"VertScan: expected {ny} profile rows, got {len(grid_rows)}")
            grid_rows.append(rows[i])
            i += 1

    z = np.full((ny, nx), np.nan, dtype=np.float64)
    for r, row in enumerate(grid_rows):
        for c in range(min(nx, len(row))):
            z[r, c] = _cell_to_float(row[c])

    # skip to second * if present and read footer
    while i < len(rows) and not _is_star(rows[i]):
        i += 1
    if i < len(rows) and _is_star(rows[i]):
        i += 1
        while i < len(rows):
            kv = _parse_kv_row(rows[i])
            if kv:
                footer[kv[0]] = kv[1]
            i += 1

    bad_fraction = float(np.isnan(z).mean())
    if bad_fraction > 0.05:
        warnings.append(f"BAD/missing fraction high: {bad_fraction:.1%}")

    xscale = float(header.get("Xscale", 1e-6))
    yscale = float(header.get("Yscale", 1e-6))
    zscale = float(header.get("Zscale", 1e-6))

    dx = float(dx_um) if dx_um is not None else xscale * UM_PER_M
    dy = float(dy_um) if dy_um is not None else yscale * UM_PER_M

    if raw_already_um:
        z_um = z
    elif z_scale_override is not None:
        z_um = z * z_scale_override
    else:
        # raw * Zscale [m] -> µm
        z_um = z * zscale * UM_PER_M

    if dx > 1.0 or dy > 1.0:
        warnings.append(f"lateral pitch coarse: dx={dx:.3f} um, dy={dy:.3f} um")

    manuf = str(header.get("Manufacturer", ""))
    if header.get("format") is None and "vert" not in manuf.lower():
        warnings.append("file may not be VertScan aISO (Manufacturer/format not recognized)")

    return HeightMap(
        z_um=z_um,
        dx_um=dx,
        dy_um=dy,
        header=header,
        footer=footer,
        bad_fraction=bad_fraction,
        warnings=warnings,
        source_path=str(path),
    )


def write_synthetic_vertscan(
    path: str | Path,
    z_um: NDArray[np.floating],
    dx_um: float,
    dy_um: float,
    *,
    zscale: float = 1e-6,
) -> None:
    """テスト／サンプル用の簡易 aISO テキストを書く。生値は µm（Zscale で m 換算復元可能）。"""
    path = Path(path)
    ny, nx = z_um.shape
    # store raw = z_um so that raw * zscale * 1e6 = z_um when zscale=1e-6
    raw = z_um  # with zscale=1e-6 -> z_um = raw * 1e-6 * 1e6 = raw
    lines = [
        "aISO-1.0",
        f"Manufacturer = VertScan",
        f"NumPoint = {nx}",
        f"NumProfil = {ny}",
        f"Xscale = {dx_um / UM_PER_M:.6E}",
        f"Yscale = {dy_um / UM_PER_M:.6E}",
        f"Zscale = {zscale:.6E}",
        "DataType = 7",
        "*",
    ]
    for row in raw:
        lines.append(",".join("BAD" if np.isnan(v) else f"{v:.6f}" for v in row))
    lines.append("*")
    lines.append("MAGLABE = 10XDI")
    lines.append("MODENAI = Wave")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
