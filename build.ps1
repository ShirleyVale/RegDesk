$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$buildId = [guid]::NewGuid().ToString("N")
$work = Join-Path $PSScriptRoot "build/$buildId"
& .\.venv\Scripts\python.exe -m PyInstaller --workpath $work --noconfirm --windowed --onedir --name RegDesk --add-data "regdesk/style.qss:regdesk" --exclude-module tkinter --exclude-module PySide6.QtWebEngineCore main.py
if ($LASTEXITCODE) { throw "Packaging failed." }
$check = Join-Path $work "check"
& .\dist\RegDesk\RegDesk.exe --self-test $check | Out-Null
if ($LASTEXITCODE -or !(Test-Path -LiteralPath (Join-Path $check "OK.txt"))) {
    throw "Packaged application self-test failed. See $check"
}
