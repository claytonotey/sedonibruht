#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} ]]; then source_dir=$(realpath "$1"); fi
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
flags=(-O2 -std=c++17 -Wall -Wextra)
if [[ ${1:-} ]]; then
    [[ -f "$source_dir/reelsort_motion.hpp" ]] || { echo 'Pass the path to ReelSort 2.2.6' >&2; exit 2; }
    sed 's/^class Between {/struct Between {/' "$source_dir/reelsort_motion.hpp" >"$work/reelsort_motion.hpp"
    flags+=(-DRS_TEST_ORIGINAL -I"$work" -I"$source_dir")
fi
args=()
if [[ ${2:-} ]]; then
    flags+=(-DRS_TEST_DEVICE)
    args=("$2" "$PWD/kernel")
fi
"${CXX:-g++}" "${flags[@]}" test.cpp -o "$work/test" -ldl
"$work/test" "${args[@]}"
if command -v node >/dev/null; then node test-packet.cjs; fi
