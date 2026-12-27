@rem SPDX-FileCopyrightText: 2026 Hayate authors
@rem SPDX-License-Identifier: Apache-2.0
@echo off
rem Builds everything: denoise\bin, engine\hayate.exe, export\hyexp.dll. Needs Visual Studio 2022 (C++) and Windows SDK 10.0.26100 or later.
setlocal
cd /d "%~dp0"
call tools\msvc.bat || exit /b 1
call denoise\build.bat || exit /b 1
call engine\build.bat || exit /b 1
call export\build.bat || exit /b 1
echo.
echo Done. Try:  python hayate_render.py --help
