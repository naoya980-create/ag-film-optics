# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: Windows one-folder GUI build."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all

block_cipher = None

datas = []
binaries = []
hiddenimports = [
    "ag_film_optics",
    "ag_film_optics.cli",
    "ag_film_optics.core",
    "ag_film_optics.fileio",
    "ag_film_optics.gui",
    "ag_film_optics.gui.main_window",
    "ag_film_optics.gui.worker",
    "ag_film_optics.gui.widgets",
    "matplotlib.backends.backend_qtagg",
    "openpyxl",
    "scipy.signal",
    "scipy.ndimage",
]

for pkg in ("PySide6", "matplotlib", "scipy", "numpy"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

# Spec lives in packaging/; project root is parent
spec_dir = Path(SPECPATH)
project_root = spec_dir.parent
entry = str(spec_dir / "gui_entry.py")

a = Analysis(
    [entry],
    pathex=[str(project_root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ag-film-optics",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ag-film-optics",
)
