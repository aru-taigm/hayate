@rem SPDX-FileCopyrightText: 2026 Hayate authors
@rem SPDX-License-Identifier: Apache-2.0
@echo off
rem Finds Visual Studio (C++ tools) and the newest Windows SDK that has d3d12.h and dxc.exe. Sets PATH, INCLUDE, LIB and HY_SDK_BIN for the caller.
rem This does what vcvars64.bat does, but in a moment instead of up to a minute.
if defined HY_SDK_BIN exit /b 0
set "HY_PF=%ProgramFiles(x86)%"
set "HY_VS="
if exist "%HY_PF%\Microsoft Visual Studio\Installer\vswhere.exe" (
  pushd "%HY_PF%\Microsoft Visual Studio\Installer"
  for /f "delims=" %%i in ('.\vswhere.exe -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "HY_VS=%%i"
  popd
)
if not defined HY_VS echo Visual Studio 2022 with "Desktop development with C++" was not found.& exit /b 1
set "HY_VC="
for /d %%V in ("%HY_VS%\VC\Tools\MSVC\14.*") do if exist "%%V\bin\Hostx64\x64\cl.exe" set "HY_VC=%%V"
if not defined HY_VC echo No x64 C++ compiler in "%HY_VS%".& exit /b 1
set "HY_KV="
for /d %%K in ("%HY_PF%\Windows Kits\10\Include\10.0.*") do if exist "%%K\um\d3d12.h" if exist "%HY_PF%\Windows Kits\10\bin\%%~nxK\x64\dxc.exe" set "HY_KV=%%~nxK"
if not defined HY_KV echo No Windows SDK with dxc.exe was found.& exit /b 1
if %HY_KV:~5,5% LSS 26100 echo Windows SDK 10.0.26100 or later is needed ^(newest found: %HY_KV%^).& exit /b 1
set "HY_KI=%HY_PF%\Windows Kits\10\Include\%HY_KV%"
set "HY_KL=%HY_PF%\Windows Kits\10\Lib\%HY_KV%"
set "INCLUDE=%HY_VC%\include;%HY_KI%\ucrt;%HY_KI%\um;%HY_KI%\shared;%HY_KI%\winrt"
set "LIB=%HY_VC%\lib\x64;%HY_KL%\ucrt\x64;%HY_KL%\um\x64"
set "PATH=%HY_VC%\bin\Hostx64\x64;%PATH%"
set "HY_SDK_BIN=%HY_PF%\Windows Kits\10\bin\%HY_KV%\x64"
exit /b 0
