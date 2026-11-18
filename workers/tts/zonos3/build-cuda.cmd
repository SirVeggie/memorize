@echo off
rem Builds the zonos3.cpp server with the CUDA backend for the RTX 3090 (sm_86), using Visual Studio 2022's
rem compiler, CMake and Ninja, and the CUDA 12.9 toolkit unpacked in .\cuda (NVIDIA's redistributable archives:
rem cuda_nvcc, cuda_cudart, libcublas, cuda_cccl; no system install needed).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA_PATH=%~dp0cuda"
set "PATH=%CUDA_PATH%\bin;%USERPROFILE%\.cargo\bin;%PATH%"
cd /d "%~dp0repo\servers\ggml" || exit /b 1
cmake -G Ninja -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DCUDAToolkit_ROOT="%CUDA_PATH%" -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" %* || exit /b 1
cmake --build build-cuda -j 12 || exit /b 1
rem The server needs the CUDA runtime and cuBLAS next to it.
copy /y "%CUDA_PATH%\bin\cudart64_12.dll" build-cuda\bin\ >nul
copy /y "%CUDA_PATH%\bin\cublas64_12.dll" build-cuda\bin\ >nul
copy /y "%CUDA_PATH%\bin\cublasLt64_12.dll" build-cuda\bin\ >nul
