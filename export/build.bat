@rem SPDX-FileCopyrightText: 2026 Hayate authors
@rem SPDX-License-Identifier: Apache-2.0
@echo off
rem Builds hyexp.dll. A running exporter keeps the old file open, so the new one is swapped in by renaming.
setlocal
cd /d "%~dp0"
call ..\tools\msvc.bat || exit /b 1
cl /nologo /std:c++20 /O2 /arch:AVX2 /fp:precise /EHsc /MT /LD .\hyexp.cpp /Fe:hyexp_new.dll /link /NOIMPLIB /NOEXP || exit /b 1
del hyexp_new.obj hyexp.obj 2>nul
del hyexp_old*.dll 2>nul
if exist hyexp.dll ren hyexp.dll hyexp_old%RANDOM%.dll
ren hyexp_new.dll hyexp.dll
del hyexp_old*.dll 2>nul
exit /b 0
