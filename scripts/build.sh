#!/usr/bin/env bash
# Build in a new directory. User-owned upstream checkouts are read-only.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
mode=${1:-full}
case "$mode" in
  --prepare|smoke|full) ;;
  *) echo "usage: scripts/build.sh [--prepare|smoke|full]" >&2; exit 2;;
esac
mkdir -p build
out=$(mktemp -d "$root/build/wt.XXXXXXXX")
printf 'Build directory: %s\n' "$out"
if [[ -n ${NCCL_SRC:-} ]]; then
  source_dir=$NCCL_SRC
else
  source_dir=$out/upstream
  git clone -q --depth 1 --branch v2.28.7-1 https://github.com/NVIDIA/nccl.git "$source_dir"
  [[ $(git -C "$source_dir" rev-parse HEAD) == ae7aed194dc63c65d1bf5c0385ba3d68d3b64c8c ]] ||
      { echo "Unexpected v2.28.7-1 upstream commit" >&2; exit 1; }
fi
python3 -B native/prepare.py "$source_dir" "$out/src"
[[ $mode != --prepare ]] || { echo "Verified and staged NCCL sources in $out/src"; exit 0; }
cuda=${CUDA_HOME:-/usr/local/cuda}
[[ $(uname -s) == Linux && -x $cuda/bin/nvcc ]] || { echo "Build requires Linux and CUDA_HOME/bin/nvcc" >&2; exit 1; }
sm=${SM:-80}
jobs=${JOBS:-4}
[[ $sm =~ ^[0-9]+$ && $jobs =~ ^[1-9][0-9]*$ ]] || { echo "invalid SM or JOBS" >&2; exit 2; }
funcs=""
if [[ $mode == smoke ]]; then
  funcs="AllReduce Sum f32 RING SIMPLE"
  echo "Smoke build: FP32 Ring/Simple AllReduce only. Use full for training."
fi
make -C "$out/src" -j"$jobs" src.lib BUILDDIR="$out" CUDA_HOME="$cuda" \
    "NVCC_GENCODE=-gencode=arch=compute_$sm,code=sm_$sm" "ONLY_FUNCS=$funcs" \
    > "$out/build.log" 2>&1 || { tail -40 "$out/build.log" >&2; exit 1; }
mkdir -p "$out/bin"
"$cuda/bin/nvcc" -arch="sm_$sm" -O2 -std=c++14 -I"$out/include" \
    examples/allreduce.cu -L"$out/lib" -lnccl -Xlinker -rpath -Xlinker '$ORIGIN/../lib' \
    -o "$out/bin/allreduce"
printf '%s\n' "$mode sm_$sm" > "$out/mode"
ln -s "$(basename "$out")" "$out/.current"
# Atomic rename, without ever following a pre-existing directory symlink.
python3 - "$out" <<'PY'
import os, sys
from pathlib import Path
p=Path(sys.argv[1])
os.replace(p / ".current", p.parent / "current")
PY
printf 'Built %s/build/current/lib/libnccl.so\n' "$root"
