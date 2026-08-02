# Build standalone Windows GUI (one-folder) with PyInstaller.
# Output: dist/ag-film-optics/ag-film-optics.exe
# Zip:    dist/ag-film-optics-windows.zip

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "==> Installing package + build deps"
py -3 -m pip install -e ".[gui,build]"

Write-Host "==> Running PyInstaller"
py -3 -m PyInstaller packaging/ag-film-optics.spec --noconfirm --distpath dist --workpath build

$Exe = Join-Path $Root "dist\ag-film-optics\ag-film-optics.exe"
if (-not (Test-Path $Exe)) {
    throw "Build failed: $Exe not found"
}

$Zip = Join-Path $Root "dist\ag-film-optics-windows.zip"
if (Test-Path $Zip) {
    Remove-Item $Zip -Force
}
Write-Host "==> Creating ZIP: $Zip"
Compress-Archive -Path (Join-Path $Root "dist\ag-film-optics\*") -DestinationPath $Zip

Write-Host ""
Write-Host "Done."
Write-Host "  EXE: $Exe"
Write-Host "  ZIP: $Zip"
