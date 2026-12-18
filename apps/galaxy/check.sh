#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
flags=(-O2 -std=c++17 -Wall -Wextra -pedantic -pthread)
cxx=${CXX:-g++}
args=()
far=()
case "${1:-host}" in
  host) replay=mock ;;
  opencl|cuda)
    flags+=(-DTEST_DEVICE -DTEST_SPIRAL_DEVICE)
    replay=$1
    args=("$1")
    far=("--$1")
    ;;
  *) echo 'Use bash apps/galaxy/check.sh [host|opencl|cuda]' >&2; exit 2 ;;
esac
"$cxx" "${flags[@]}" test.cpp -ldl -o "$tmp/near"
"$tmp/near" "${args[@]}"
"$cxx" "${flags[@]}" vector.cpp -o "$tmp/generate"
"$tmp/generate" > "$tmp/near.json"
cmp vector.json "$tmp/near.json"
"$cxx" "${flags[@]}" m2l/test.cpp -ldl -o "$tmp/far"
(cd m2l && "$tmp/far" "${far[@]}" && node test.cjs)
"$tmp/far" --vector > "$tmp/far.json"
cmp m2l/vector.json "$tmp/far.json"
"$cxx" "${flags[@]}" capture-test.cpp -o "$tmp/capture"
SPIRAL_CAPTURE="$tmp/example" "$tmp/capture"
node test.cjs "$tmp/example"
bash ../../native/replay.sh "$replay" galaxy "$tmp/example/near.json"
bash ../../native/replay.sh "$replay" galaxy/m2l "$tmp/example/m2l.json"
