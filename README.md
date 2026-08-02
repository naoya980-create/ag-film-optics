# ag-film-optics

防眩（AG）フィルムの光学特性を、**内部散乱（媒質中 Mie）＋表面散乱（VertScan 高さマップ）**のハイブリッドで予測する研究用ツールです。

主な出力:

- **ヘイズ**（JIS K 7136 相当の簡易定義）
- **耐ギラツキ**（JIS C 1006 相当。主指標はぎらつきコントラスト σ/μ）
- **変角光度**（透過・反射）、反射ヘイズ、相対 60° 光沢

実測との厳密一致より、処方・表面・マスク条件変更に対する**相対比較・傾向予測**を目的とします。

## Python 不要で GUI を使う（Windows）

[GitHub Releases](https://github.com/naoya980-create/ag-film-optics/releases) の `ag-film-optics-windows.zip` を使えば、**Python 未導入の PC でも** GUI を起動できます。

1. 最新 Release から `ag-film-optics-windows.zip` をダウンロード
2. 任意のフォルダに展開する（フォルダごと必要。EXE 単体のコピーでは動きません）
3. `ag-film-optics.exe` をダブルクリック

Windows の SmartScreen などで「不明な発行元」と出る場合は「詳細情報」→「実行」で起動できます（コード署名なしの研究用ビルドのため）。

### 開発者向け: スタンドアロンビルド

Python が入った開発機で:

```powershell
cd ag-film-optics
powershell -ExecutionPolicy Bypass -File packaging/build_windows.ps1
```

成果物:

- `dist/ag-film-optics/ag-film-optics.exe` … 起動用 EXE（同フォルダ一式が必要）
- `dist/ag-film-optics-windows.zip` … 配布用 ZIP

## セットアップ（開発用・Python あり）

```bash
cd ag-film-optics
py -3 -m pip install -e ".[dev,gui]"
```

Windows では `python` より `py -3` の方が確実なことがあります。

### コマンドが見つからない場合（Windows）

`ag-film-optics` は Python の `Scripts` フォルダに入ります。このフォルダが PATH に無いと、次のエラーになります。

```text
ag-film-optics: The term 'ag-film-optics' is not recognized ...
```

その場合は **モジュール起動**を使ってください（PATH 不要）。

```powershell
py -3 -m ag_film_optics.cli gui
py -3 -m ag_film_optics.cli run --mode internal --phi 0.05 --out results/internal
```

恒久対応するなら、例えば次をユーザー PATH に追加します。

`C:\Users\<ユーザー名>\AppData\Local\Programs\Python\Python313\Scripts`

## 使い方

### CLI

`ag-film-optics` が PATH にある場合:

```bash
# 内部散乱のみのヘイズ
ag-film-optics run --mode internal --phi 0.05 --thickness-um 5 --out results/internal

# VertScan 高さマップ＋表面散乱
ag-film-optics run --mode surface --heightmap examples/sample_vertscan_aISO.csv --out results/surface

# ぎらつき込み
ag-film-optics run --mode both --heightmap examples/sample_vertscan_aISO.csv --sparkle --out results/both

# 体積分率スイープ
ag-film-optics sweep --kind phi --values 0.01,0.03,0.05,0.08 --out results/sweep

# GUI
ag-film-optics gui
```

PATH に無い場合の同等コマンド（推奨・Windows）:

```powershell
py -3 -m ag_film_optics.cli run --mode internal --phi 0.05 --thickness-um 5 --out results/internal
py -3 -m ag_film_optics.cli run --mode surface --heightmap examples/sample_vertscan_aISO.csv --out results/surface
py -3 -m ag_film_optics.cli run --mode both --heightmap examples/sample_vertscan_aISO.csv --sparkle --out results/both
py -3 -m ag_film_optics.cli sweep --kind phi --values 0.01,0.03,0.05,0.08 --out results/sweep
py -3 -m ag_film_optics.cli gui
```

サンプル高さマップの生成:

```bash
py -3 examples/make_sample_heightmap.py
```

### VertScan 入力

aISO-1.0 エクスポート（`.csv` / `.txt` / `.xlsx`）を想定します。

- ヘッダの `NumPoint` / `NumProfil` / `Xscale` / `Yscale` / `Zscale`
- `*` 区切りの高さグリッド（無効点は `BAD`）
- 内部単位は **µm**（スケールはファイル値を m とみなして換算。GUI/CLI で上書き可）

## モデル仮定（抜粋）

- 真球・等方均質フィラー。体積分率 >10% では依存散乱により精度低下
- 表面は**空気／樹脂界面**（フィラー非露出）。凹凸は VertScan、体積散乱は Mie で役割分離
- ヘイズ・変角は幾何光学、ぎらつきは薄位相スクリーン＋角スペクトル伝搬
- ぎらつきの主指標は無次元コントラスト。規格の「ぎらつき値」は階調依存のため絶対比較しない
- ピクセル比カメラモデルは SMS-1000 運用に合わせたもので、JIS 要求そのものではない
- ヘイズは 550 nm 単色近似（規格は D65×V(λ)）、T1–T4 開口補償なし

詳細は `.cursor/plans/ag_film_optics.plan.md` を参照。

## テスト

```bash
py -3 -m pytest -q
```

## ライセンス

MIT
