#!/bin/sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../.." && pwd)
OUT="$HERE/build"
python3 "$HERE/convert.py" "$SRC" "$OUT/src"
g++ -std=c++17 -O2 -g -x c++ -I "$HERE/include" -include "$HERE/emu_cuda.h" "$@" "$OUT/src/cuda_pp.cu" -o "$OUT/cuda_pp_emu"
echo "built $OUT/cuda_pp_emu"
