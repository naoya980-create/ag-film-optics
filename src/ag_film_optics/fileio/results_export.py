"""結果の CSV / PNG エクスポート。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def export_results(
    out_dir: str | Path,
    *,
    haze: dict[str, float] | None = None,
    angular_T=None,
    angular_R=None,
    sparkle_image: np.ndarray | None = None,
    sparkle_metrics: dict[str, Any] | None = None,
    manifest_name: str = "manifest.json",
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if haze is not None:
        p = out_dir / "haze.csv"
        with p.open("w", encoding="utf-8") as f:
            f.write("metric,value\n")
            for k, v in haze.items():
                f.write(f"{k},{v}\n")
        written["haze"] = p

    if angular_T is not None:
        p = out_dir / "angular_transmission.csv"
        np.savetxt(
            p,
            np.column_stack([angular_T.angles_deg, angular_T.intensity]),
            delimiter=",",
            header=f"angle_deg,intensity_norm={angular_T.normalization}",
            comments="# ",
        )
        written["angular_T"] = p

    if angular_R is not None:
        p = out_dir / "angular_reflection.csv"
        np.savetxt(
            p,
            np.column_stack([angular_R.angles_deg, angular_R.intensity]),
            delimiter=",",
            header=f"angle_deg,intensity_norm={angular_R.normalization}",
            comments="# ",
        )
        written["angular_R"] = p

    if sparkle_metrics is not None:
        p = out_dir / "sparkle.csv"
        with p.open("w", encoding="utf-8") as f:
            f.write("metric,value\n")
            for k, v in sparkle_metrics.items():
                f.write(f"{k},{v}\n")
        written["sparkle"] = p

    if sparkle_image is not None:
        p = out_dir / "sparkle_image.csv"
        np.savetxt(p, sparkle_image, delimiter=",")
        written["sparkle_image"] = p
        try:
            import matplotlib.pyplot as plt

            png = out_dir / "sparkle_image.png"
            plt.imsave(png, sparkle_image, cmap="gray")
            written["sparkle_png"] = png
        except Exception:
            pass

    written["manifest_ref"] = out_dir / manifest_name
    return written
