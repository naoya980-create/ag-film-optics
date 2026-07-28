"""CLI: バッチ実行・スイープ。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ag_film_optics import __version__
from ag_film_optics.core.ray_engine import MaterialParams, ScatterMode, run_engine
from ag_film_optics.core.sparkle import CameraParams, MaskParams, simulate_sparkle
from ag_film_optics.core.surface import build_surface_field
from ag_film_optics.fileio.heightmap_vertscan import load_vertscan
from ag_film_optics.fileio.manifest import build_manifest, write_manifest
from ag_film_optics.fileio.results_export import export_results
from ag_film_optics.sweep import sweep_mask_pitch, sweep_phi


def _mat_from_args(args: argparse.Namespace) -> MaterialParams:
    return MaterialParams(
        n_m=args.n_m,
        n_p=args.n_p,
        diameter_um=args.diameter_um,
        size_distribution=args.size_dist,
        lognormal_sigma=args.ln_sigma,
        phi=args.phi,
        ag_thickness_um=args.thickness_um,
        wavelength_um=args.wavelength_um,
    )


def cmd_run(args: argparse.Namespace) -> int:
    mat = _mat_from_args(args)
    height = None
    if args.heightmap:
        height = load_vertscan(
            args.heightmap,
            dx_um=args.dx_um,
            dy_um=args.dy_um,
            raw_already_um=args.raw_um,
        )
        for w in height.warnings:
            print(f"warning: {w}")

    result = run_engine(
        args.mode,
        mat,
        height=height,
        sg_window=args.sg_window,
        n_rays=args.n_rays,
        seed=args.seed,
    )

    haze = {
        "haze_pct": result.haze.haze_pct,
        "Tt": result.haze.Tt,
        "Td": result.haze.Td,
        "ballistic_Tt": result.haze.ballistic_Tt,
    }
    if result.surface_rms_slope is not None:
        haze["rms_slope"] = result.surface_rms_slope
    if result.volume is not None:
        haze["tau_ext"] = result.volume.tau_ext
        haze["ballistic_T"] = result.volume.ballistic_T

    sparkle_metrics = None
    sparkle_image = None
    if args.sparkle and height is not None:
        sp = simulate_sparkle(
            height,
            MaskParams(
                pitch_um=args.mask_pitch,
                open_fraction=args.open_fraction,
                distance_um=args.mask_distance,
                n_stack=args.n_stack,
            ),
            CameraParams(pixel_ratio=args.pixel_ratio, pupil_na=args.pupil_na),
            n_binder=mat.n_m,
            wavelength_um=mat.wavelength_um,
            n_realizations=args.n_realizations,
            seed=args.seed,
        )
        sparkle_metrics = {
            "contrast_pct": sp.contrast_pct,
            "sparkle_value_ref": sp.sparkle_value_ref,
            "equiv_f_number": sp.equiv_f_number,
            "equiv_working_distance_um": sp.equiv_working_distance_um,
            "n_realizations": sp.n_realizations,
            "pixel_ratio": sp.pixel_ratio,
            "pupil_na": sp.pupil_na,
            "lpf_applied": sp.lpf_applied,
        }
        sparkle_image = sp.image
        print(f"sparkle contrast: {sp.contrast_pct:.3f} %")

    print(f"haze: {result.haze.haze_pct:.3f} %  (Tt={result.haze.Tt:.4g}, Td={result.haze.Td:.4g})")

    out = Path(args.out)
    export_results(
        out,
        haze=haze,
        angular_T=result.angular_T,
        angular_R=result.angular_R,
        sparkle_image=sparkle_image,
        sparkle_metrics=sparkle_metrics,
    )
    manifest = build_manifest(
        {
            "mode": args.mode,
            "material": mat.__dict__,
            "n_rays": args.n_rays,
            "seed": args.seed,
            "heightmap": args.heightmap,
            "sparkle": bool(args.sparkle),
        },
        {"haze": haze, "sparkle": sparkle_metrics},
    )
    write_manifest(out / "manifest.json", manifest)
    print(f"wrote results to {out}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    mat = _mat_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.kind == "phi":
        phis = [float(x) for x in args.values.split(",")]
        rows = sweep_phi(mat, phis, n_rays=args.n_rays, seed=args.seed)
    elif args.kind == "pitch":
        if not args.heightmap:
            raise SystemExit("--heightmap required for pitch sweep")
        height = load_vertscan(args.heightmap, raw_already_um=args.raw_um)
        pitches = [float(x) for x in args.values.split(",")]
        rows = sweep_mask_pitch(
            height,
            pitches,
            mat,
            n_realizations=args.n_realizations,
            seed=args.seed,
        )
    else:
        raise SystemExit(f"unknown sweep kind: {args.kind}")
    path = out / f"sweep_{args.kind}.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print(f"wrote {path}")
    return 0


def cmd_gui(_args: argparse.Namespace) -> int:
    from ag_film_optics.gui.main_window import run_app

    return run_app()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ag-film-optics", description="AG film optics research tool")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_mat(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--n-m", dest="n_m", type=float, default=1.50)
        sp.add_argument("--n-p", dest="n_p", type=float, default=1.55)
        sp.add_argument("--diameter-um", type=float, default=2.0)
        sp.add_argument("--size-dist", choices=["mono", "lognormal"], default="mono")
        sp.add_argument("--ln-sigma", type=float, default=0.3)
        sp.add_argument("--phi", type=float, default=0.05)
        sp.add_argument("--thickness-um", type=float, default=5.0)
        sp.add_argument("--wavelength-um", type=float, default=0.55)

    run_p = sub.add_parser("run", help="run haze / angular / optional sparkle")
    add_mat(run_p)
    run_p.add_argument("--mode", choices=[m.value for m in ScatterMode], default="internal")
    run_p.add_argument("--heightmap", type=str, default=None)
    run_p.add_argument("--dx-um", type=float, default=None)
    run_p.add_argument("--dy-um", type=float, default=None)
    run_p.add_argument("--raw-um", action="store_true", help="treat VertScan grid as already in µm")
    run_p.add_argument("--sg-window", type=int, default=11)
    run_p.add_argument("--n-rays", type=int, default=20000)
    run_p.add_argument("--seed", type=int, default=0)
    run_p.add_argument("--sparkle", action="store_true")
    run_p.add_argument("--mask-pitch", type=float, default=100.0)
    run_p.add_argument("--open-fraction", type=float, default=0.7)
    run_p.add_argument("--mask-distance", type=float, default=700.0)
    run_p.add_argument("--n-stack", type=float, default=1.5)
    run_p.add_argument("--pixel-ratio", type=int, default=6)
    run_p.add_argument("--pupil-na", type=float, default=0.05)
    run_p.add_argument("--n-realizations", type=int, default=8)
    run_p.add_argument("--out", type=str, default="results")
    run_p.set_defaults(func=cmd_run)

    sw = sub.add_parser("sweep", help="parameter sweep")
    add_mat(sw)
    sw.add_argument("--kind", choices=["phi", "pitch"], required=True)
    sw.add_argument("--values", required=True, help="comma-separated list")
    sw.add_argument("--heightmap", type=str, default=None)
    sw.add_argument("--raw-um", action="store_true")
    sw.add_argument("--n-rays", type=int, default=10000)
    sw.add_argument("--n-realizations", type=int, default=4)
    sw.add_argument("--seed", type=int, default=0)
    sw.add_argument("--out", type=str, default="results")
    sw.set_defaults(func=cmd_sweep)

    gui_p = sub.add_parser("gui", help="launch PySide6 GUI")
    gui_p.set_defaults(func=cmd_gui)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
