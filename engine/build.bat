@rem SPDX-FileCopyrightText: 2026 Hayate authors
@rem SPDX-License-Identifier: Apache-2.0
@echo off
rem Builds engine\hayate.exe. The denoiser library (denoise\build.bat) is linked in.
rem The new program replaces the old one only when the build worked, also while the old one is running.
setlocal
cd /d "%~dp0"
call ..\tools\msvc.bat || exit /b 1
if not exist obj mkdir obj
if not exist ..\denoise\bin\hayate_denoise.lib call ..\denoise\build.bat || exit /b 1
cl /nologo /EHsc /std:c++20 /O2 /MD /MP /W3 /utf-8 /arch:AVX2 /wd4996 /wd4244 /wd4267 /Foobj\ src\main.cpp src\gpu.cpp src\scene.cpp src\render.cpp src\exr.cpp src\mesh.cpp src\motion.cpp /Fe:obj\hayate_new.exe /link ..\denoise\bin\hayate_denoise.lib d3d12.lib dxgi.lib dxguid.lib user32.lib shell32.lib || exit /b 1
rem the engine compiles its shaders at run time with these two libraries of the SDK
for %%D in (dxcompiler.dll dxil.dll) do if not exist %%D copy /y "%HY_SDK_BIN%\%%D" . >nul || exit /b 1
del /q obj\hayate_old*.exe 2>nul
if exist hayate.exe move /y hayate.exe obj\hayate_old%RANDOM%.exe >nul || exit /b 1
move /y obj\hayate_new.exe hayate.exe >nul
exit /b %errorlevel%
