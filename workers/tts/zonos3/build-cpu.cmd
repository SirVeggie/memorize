@echo off
rem Builds the zonos3.cpp server (CPU backend) with Visual Studio 2022's compiler, CMake and Ninja.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
cd /d "%~dp0repo\servers\ggml" || exit /b 1
cmake -G Ninja -B build-cpu -DCMAKE_BUILD_TYPE=Release %* || exit /b 1
cmake --build build-cpu -j 12 || exit /b 1
