#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
test_dir=$(mktemp -d "$PWD/build/test.XXXXXXXX")
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I native tests/native.cpp -o "$test_dir/native"
export WT_TEST_RECORDS="$test_dir/native.ndjson"
"$test_dir/native" > "$WT_TEST_RECORDS"
python3 -B -m unittest discover -s tests -v
if [[ -n ${NCCL_SRC:-} ]]; then
  python3 -B tests/verify_upstream.py "$NCCL_SRC" "$test_dir"
fi
