@rem SPDX-FileCopyrightText: 2026 Hayate authors
@rem SPDX-License-Identifier: Apache-2.0
@echo off
rem Builds bin\hayate_denoise.exe, bin\hayate_denoise.lib (classes Oidn, Temporal) and bin\temporal2_*.cso
setlocal
cd /d "%~dp0"
call ..\tools\msvc.bat || exit /b 1
if "%HYDN_BIN%"=="" set "HYDN_BIN=bin"
if not exist %HYDN_BIN% mkdir %HYDN_BIN%
for %%S in (PACK:pack GUIDE:guide BEGIN:begin WARP:warp GATHER:gather POST:post RESOLVE:resolve ILLUM:illum) do for /f "tokens=1,2 delims=:" %%A in ("%%S") do (
  "%HY_SDK_BIN%\dxc.exe" -nologo -T cs_6_6 -E main -O3 -D %%A temporal\temporal.hlsl -Fo %HYDN_BIN%\temporal2_%%B.cso || exit /b 1
)
if "%1"=="shaders" exit /b 0
cl /nologo /std:c++20 /EHsc /O2 /MD /W3 /arch:AVX2 /I. /Fo%HYDN_BIN%\ /c oidn\oidn_denoiser.cpp temporal\temporal.cpp hayate_denoise.cpp main.cpp || exit /b 1
lib /nologo /out:%HYDN_BIN%\hayate_denoise.lib %HYDN_BIN%\oidn_denoiser.obj %HYDN_BIN%\temporal.obj %HYDN_BIN%\hayate_denoise.obj || exit /b 1
link /nologo /out:%HYDN_BIN%\hayate_denoise.exe %HYDN_BIN%\main.obj %HYDN_BIN%\hayate_denoise.lib d3d12.lib dxgi.lib user32.lib || exit /b 1
