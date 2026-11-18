#!/usr/bin/env bash
# Builds the zonos3.cpp server with the CUDA backend for the RTX 3090 (sm_86) on Linux: gcc, CMake, Ninja, the CUDA
# toolkit (pacman: cuda, in /opt/cuda) and Rust (rustup). If nvcc rejects the default gcc as too new, pass the gcc the
# toolkit supports: ./build-cuda.sh -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export CUDA_PATH="${CUDA_PATH:-/opt/cuda}"
export PATH="$CUDA_PATH/bin:$HOME/.cargo/bin:$PATH"
cd "$here/repo/servers/ggml"
cmake -G Ninja -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCUDAToolkit_ROOT="$CUDA_PATH" "$@"
cmake --build build-cuda -j "$(nproc)"
