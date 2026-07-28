"""PySide6 メインウィンドウ。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ag_film_optics.core.ray_engine import MaterialParams, run_engine
from ag_film_optics.core.sparkle import CameraParams, MaskParams, simulate_sparkle
from ag_film_optics.core.surface import build_surface_field, gradient_psd
from ag_film_optics.fileio.heightmap_vertscan import HeightMap, load_vertscan
from ag_film_optics.fileio.manifest import build_manifest, write_manifest
from ag_film_optics.fileio.results_export import export_results
from ag_film_optics.gui.widgets import FormPanel, spin_float, spin_int
from ag_film_optics.gui.worker import Worker


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self) -> None:
        self.fig = Figure(figsize=(5, 3), tight_layout=True)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ag-film-optics")
        self.resize(1100, 750)
        self.heightmap: HeightMap | None = None
        self._worker: Worker | None = None
        self._last_result = None

        tabs = QTabWidget()
        tabs.addTab(self._build_material_tab(), "材料")
        tabs.addTab(self._build_surface_tab(), "表面")
        tabs.addTab(self._build_mask_tab(), "マスク")
        tabs.addTab(self._build_run_tab(), "実行")
        tabs.addTab(self._build_result_tab(), "結果")
        self.setCentralWidget(tabs)

    def _build_material_tab(self) -> QWidget:
        panel = FormPanel()
        self.n_m = spin_float(1.50, 1.0, 3.0)
        self.n_p = spin_float(1.55, 1.0, 3.0)
        self.diameter = spin_float(2.0, 0.01, 50.0, 0.1, 3)
        self.size_dist = QComboBox()
        self.size_dist.addItems(["mono", "lognormal"])
        self.ln_sigma = spin_float(0.3, 0.01, 2.0)
        self.phi = spin_float(0.05, 0.0, 0.4, 0.005, 4)
        self.thickness = spin_float(5.0, 0.1, 100.0, 0.1, 2)
        self.wavelength = spin_float(0.55, 0.3, 0.8, 0.01, 3)
        panel.add("n_m (binder)", self.n_m)
        panel.add("n_p (filler)", self.n_p)
        panel.add("直径 / 中央値 [µm]", self.diameter)
        panel.add("粒径分布", self.size_dist)
        panel.add("lognormal σ_ln", self.ln_sigma)
        panel.add("体積分率 φ", self.phi)
        panel.add("AG 層厚 [µm]", self.thickness)
        panel.add("波長 λ_vac [µm]", self.wavelength)
        return panel

    def _build_surface_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        row = QHBoxLayout()
        self.surface_path = QLabel("（未読込）")
        btn = QPushButton("VertScan 読込…")
        btn.clicked.connect(self._load_heightmap)
        row.addWidget(btn)
        row.addWidget(self.surface_path, stretch=1)
        layout.addLayout(row)
        form = FormPanel()
        self.sg_window = spin_int(11, 3, 51, 2)
        self.raw_um = QCheckBox("高さ生値を µm として扱う")
        form.add("Savitzky–Golay 窓", self.sg_window)
        form.add("", self.raw_um)
        layout.addWidget(form)
        self.surface_info = QTextEdit()
        self.surface_info.setReadOnly(True)
        layout.addWidget(self.surface_info)
        self.surface_canvas = MplCanvas()
        layout.addWidget(self.surface_canvas)
        return w

    def _build_mask_tab(self) -> QWidget:
        panel = FormPanel()
        self.mask_pitch = spin_float(100.0, 10.0, 500.0, 1.0, 1)
        self.open_frac = spin_float(0.7, 0.1, 1.0, 0.05, 2)
        self.mask_dist = spin_float(700.0, 50.0, 5000.0, 10.0, 1)
        self.n_stack = spin_float(1.5, 1.0, 2.0)
        panel.add("マスクピッチ [µm]", self.mask_pitch)
        panel.add("開口率（線形）", self.open_frac)
        panel.add("マスク〜AG 距離 [µm]", self.mask_dist)
        panel.add("スタック屈折率", self.n_stack)
        return panel

    def _build_run_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        form = FormPanel()
        self.mode = QComboBox()
        self.mode.addItems(["internal", "surface", "both"])
        self.n_rays = spin_int(20000, 100, 2_000_000, 1000)
        self.n_realizations = spin_int(8, 1, 128)
        self.pixel_ratio = spin_int(6, 1, 20)
        self.pupil_na = spin_float(0.05, 0.001, 0.5, 0.005, 3)
        self.seed = spin_int(0, 0, 1_000_000)
        self.do_sparkle = QCheckBox("ぎらつきも計算")
        form.add("モード", self.mode)
        form.add("レイ本数", self.n_rays)
        form.add("ぎらつき実現数", self.n_realizations)
        form.add("ピクセル比", self.pixel_ratio)
        form.add("瞳 NA", self.pupil_na)
        form.add("乱数シード", self.seed)
        form.add("", self.do_sparkle)
        layout.addWidget(form)
        row = QHBoxLayout()
        self.run_btn = QPushButton("実行")
        self.cancel_btn = QPushButton("キャンセル")
        self.cancel_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._start_run)
        self.cancel_btn.clicked.connect(self._cancel_run)
        row.addWidget(self.run_btn)
        row.addWidget(self.cancel_btn)
        layout.addLayout(row)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        layout.addStretch(1)
        return w

    def _build_result_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        layout.addWidget(self.result_text)
        self.result_canvas = MplCanvas()
        layout.addWidget(self.result_canvas)
        export_btn = QPushButton("結果をエクスポート…")
        export_btn.clicked.connect(self._export)
        layout.addWidget(export_btn)
        return w

    def _material(self) -> MaterialParams:
        return MaterialParams(
            n_m=self.n_m.value(),
            n_p=self.n_p.value(),
            diameter_um=self.diameter.value(),
            size_distribution=self.size_dist.currentText(),
            lognormal_sigma=self.ln_sigma.value(),
            phi=self.phi.value(),
            ag_thickness_um=self.thickness.value(),
            wavelength_um=self.wavelength.value(),
        )

    def _load_heightmap(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "VertScan ファイル",
            "",
            "VertScan / Excel / CSV (*.csv *.txt *.xlsx);;All (*.*)",
        )
        if not path:
            return
        try:
            hm = load_vertscan(path, raw_already_um=self.raw_um.isChecked())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "読込エラー", str(exc))
            return
        self.heightmap = hm
        self.surface_path.setText(path)
        field = build_surface_field(hm, sg_window=self.sg_window.value())
        info = [
            f"サイズ: {hm.nx} × {hm.ny}",
            f"dx, dy: {hm.dx_um:.4g}, {hm.dy_um:.4g} µm",
            f"BAD 率: {hm.bad_fraction:.2%}",
            f"RMS 傾斜: {field.rms_slope:.4g}",
            f"warnings: {hm.warnings}",
            f"footer: {hm.footer}",
        ]
        self.surface_info.setText("\n".join(info))
        self.surface_canvas.ax.clear()
        self.surface_canvas.ax.imshow(hm.z_um, cmap="viridis", origin="lower")
        self.surface_canvas.ax.set_title("height [µm]")
        self.surface_canvas.draw()

    def _start_run(self) -> None:
        mode = self.mode.currentText()
        if mode in ("surface", "both") and self.heightmap is None:
            QMessageBox.warning(self, "入力不足", "表面／両方モードには高さマップが必要です")
            return
        if self.do_sparkle.isChecked() and self.heightmap is None:
            QMessageBox.warning(self, "入力不足", "ぎらつき計算には高さマップが必要です")
            return

        mat = self._material()
        hm = self.heightmap
        n_rays = self.n_rays.value()
        seed = self.seed.value()
        sg = self.sg_window.value()
        do_sp = self.do_sparkle.isChecked()
        mask = MaskParams(
            pitch_um=self.mask_pitch.value(),
            open_fraction=self.open_frac.value(),
            distance_um=self.mask_dist.value(),
            n_stack=self.n_stack.value(),
        )
        cam = CameraParams(pixel_ratio=self.pixel_ratio.value(), pupil_na=self.pupil_na.value())
        n_real = self.n_realizations.value()

        def job(cb):
            cb(0, 2, "haze")
            eng = run_engine(mode, mat, height=hm, sg_window=sg, n_rays=n_rays, seed=seed)
            sparkle = None
            if do_sp and hm is not None:
                def pcb(i, n):
                    cb(i, n, "sparkle")

                sparkle = simulate_sparkle(
                    hm,
                    mask,
                    cam,
                    n_binder=mat.n_m,
                    wavelength_um=mat.wavelength_um,
                    n_realizations=n_real,
                    seed=seed,
                    progress_cb=pcb,
                )
            cb(2, 2, "done")
            return {"engine": eng, "sparkle": sparkle, "material": mat}

        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setValue(0)
        self._worker = Worker(job)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _cancel_run(self) -> None:
        if self._worker:
            self._worker.cancel()

    def _on_progress(self, i: int, n: int, msg: str) -> None:
        self.progress.setMaximum(max(n, 1))
        self.progress.setValue(i)
        self.statusBar().showMessage(msg)

    def _on_finished(self, payload: object) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self._last_result = payload
        assert isinstance(payload, dict)
        eng = payload["engine"]
        sp = payload["sparkle"]
        lines = [
            f"mode: {eng.mode}",
            f"haze: {eng.haze.haze_pct:.3f} %",
            f"Tt={eng.haze.Tt:.4g}, Td={eng.haze.Td:.4g}, ballistic={eng.haze.ballistic_Tt:.4g}",
        ]
        if eng.volume is not None:
            lines.append(f"τ_ext={eng.volume.tau_ext:.4g}, φ={eng.volume.phi}")
            if eng.volume.high_loading_warning:
                lines.append("warning: φ>10% — dependent scattering may apply")
        if eng.reflection is not None:
            lines.append(
                f"reflection haze={eng.reflection.reflection_haze_pct:.3f} %, "
                f"relative 60° gloss={eng.reflection.gloss_60_relative:.4g}"
            )
        if sp is not None:
            lines += [
                f"sparkle contrast: {sp.contrast_pct:.3f} %",
                f"sparkle_value_ref (σ): {sp.sparkle_value_ref:.4g}",
                f"equiv F/{sp.equiv_f_number:.2f}, WD≈{sp.equiv_working_distance_um:.0f} µm",
                sp.note,
            ]
        self.result_text.setText("\n".join(lines))
        self.result_canvas.ax.clear()
        if sp is not None:
            self.result_canvas.ax.imshow(sp.image, cmap="gray", origin="lower")
            self.result_canvas.ax.set_title("sparkle camera image")
        else:
            self.result_canvas.ax.plot(eng.angular_T.angles_deg, eng.angular_T.intensity)
            self.result_canvas.ax.set_xlabel("angle [deg]")
            self.result_canvas.ax.set_ylabel("relative intensity")
            self.result_canvas.ax.set_title("transmission angular profile")
        self.result_canvas.draw()
        self.statusBar().showMessage("完了")

    def _on_failed(self, msg: str) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        QMessageBox.critical(self, "実行エラー", msg)

    def _export(self) -> None:
        if not self._last_result:
            QMessageBox.information(self, "エクスポート", "先に実行してください")
            return
        path = QFileDialog.getExistingDirectory(self, "出力フォルダ")
        if not path:
            return
        eng = self._last_result["engine"]
        sp = self._last_result["sparkle"]
        haze = {"haze_pct": eng.haze.haze_pct, "Tt": eng.haze.Tt, "Td": eng.haze.Td}
        sparkle_metrics = None
        sparkle_image = None
        if sp is not None:
            sparkle_metrics = {
                "contrast_pct": sp.contrast_pct,
                "sparkle_value_ref": sp.sparkle_value_ref,
                "equiv_f_number": sp.equiv_f_number,
            }
            sparkle_image = sp.image
        export_results(
            path,
            haze=haze,
            angular_T=eng.angular_T,
            angular_R=eng.angular_R,
            sparkle_image=sparkle_image,
            sparkle_metrics=sparkle_metrics,
        )
        write_manifest(
            Path(path) / "manifest.json",
            build_manifest({"material": self._last_result["material"].__dict__}, {"haze": haze, "sparkle": sparkle_metrics}),
        )
        QMessageBox.information(self, "エクスポート", f"保存しました: {path}")


def run_app() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run_app())
