#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
case "${1:-}" in
    mock|opencl|cuda) ;;
    *) echo 'Usage: bash native/check.sh mock|opencl|cuda [device-index]' >&2; exit 2 ;;
esac
args=()
if [[ $# == 5 && $3 == --replay ]]; then
    args=("$4" "$5")
    set -- "$1" "$2"
fi
if (( $# > 2 )) || [[ $# == 2 && ! "$2" =~ ^[0-9]{1,6}$ ]]; then
    echo 'Expected an optional numeric device index.' >&2
    exit 2
fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
flags=(-std=c++17 -Wall -Wextra -Wpedantic -O2 -pthread)
cxx=${CXX:-g++}
node native/tests/fixtures.cjs "${args[@]}" > "$tmp/vectors.bin"
if (( ! ${#args[@]} )); then
    "$cxx" "${flags[@]}" native/check.cpp -ldl -o "$tmp/check"
fi
if [[ "$1" == mock ]]; then
    echo 'Simulated driver and CPU kernel checks only. No GPU is used.'
    if [[ -f "$tmp/check" ]]; then
        "$cxx" "${flags[@]}" -shared -fPIC native/tests/mock.cpp -o "$tmp/libsim.so"
        for soname in libOpenCL.so.1 libcuda.so.1 libnvrtc.so; do
            ln -s libsim.so "$tmp/$soname"
        done
    fi
    "$cxx" "${flags[@]}" -Wno-attributes -DSPIRAL_EMULATE native/tests/vectors.cpp -ldl -o "$tmp/vectors"
    for backend in opencl cuda; do
        if [[ -f "$tmp/check" ]]; then
            (cd native && LD_LIBRARY_PATH="$tmp" "$tmp/check" "$backend")
        fi
        "$tmp/vectors" "$backend" < "$tmp/vectors.bin"
    done
else
    "$cxx" "${flags[@]}" native/tests/vectors.cpp -ldl -o "$tmp/vectors"
    if [[ -f "$tmp/check" ]]; then
        (cd native && "$tmp/check" "$@")
    fi
    "$tmp/vectors" "$@" < "$tmp/vectors.bin"
fi
