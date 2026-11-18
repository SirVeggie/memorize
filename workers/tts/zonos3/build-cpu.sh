#!/usr/bin/env bash
# Builds the zonos3.cpp server (CPU backend) on Linux with gcc, CMake, Ninja and Rust (rustup).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
cd "$here/repo/servers/ggml"
cmake -G Ninja -B build-cpu -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build-cpu -j "$(nproc)"
