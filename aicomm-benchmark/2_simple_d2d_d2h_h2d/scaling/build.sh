#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_90 gate.cu -o gate.so
nvcc -O3 -std=c++17 -arch=sm_90 fanout.cu -lnuma -o build/fanout
