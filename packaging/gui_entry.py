"""PyInstaller 用 GUI エントリ（コンソールなし）。"""

from __future__ import annotations

from ag_film_optics.gui.main_window import run_app


if __name__ == "__main__":
    raise SystemExit(run_app())
