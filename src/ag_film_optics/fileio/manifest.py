"""run manifest（JSON）出力。"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ag_film_optics import __version__


def git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def build_manifest(params: dict[str, Any], results: dict[str, Any], *, deviations: list[str] | None = None) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "git_commit": git_commit(),
        "parameters": params,
        "results": results,
        "standard_deviations": deviations
        or [
            "Haze: 550 nm monochromatic (JIS uses D65×V(λ)); no T1–T4 aperture compensation",
            "Sparkle primary metric is contrast σ/μ; JIS sparkle value is tone-scale dependent",
            "Pixel ratio camera model follows SMS-1000 practice, not JIS requirement",
        ],
    }


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
