$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
& .\.venv\Scripts\python.exe -m PyInstaller --noconfirm --windowed --onedir --name RegDesk --add-data "regdesk/style.qss:regdesk" --exclude-module tkinter --exclude-module PySide6.QtWebEngineCore main.py
if ($LASTEXITCODE) { throw "Packaging failed." }
