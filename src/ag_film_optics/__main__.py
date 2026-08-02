"""python -m ag_film_optics で GUI を起動する。"""

from __future__ import annotations

from ag_film_optics.gui.main_window import run_app


def main() -> int:
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
