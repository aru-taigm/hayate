@rem SPDX-FileCopyrightText: 2026 Hayate authors
@rem SPDX-License-Identifier: Apache-2.0
@echo off
rem Builds d3drun.exe, the small compute shader runner of the compiler tests.
setlocal
cd /d "%~dp0"
call ..\..\tools\msvc.bat || exit /b 1
cl /nologo /O2 /EHsc /std:c++17 d3drun.cpp /Fe:d3drun.exe /Fo:d3drun.obj || exit /b 1
del d3drun.obj
