#!/usr/bin/env bash
# Portable CPU checks. Does not select, install or require a GPU driver.
set -euo pipefail
cd -- "$(dirname -- "$0")"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cxx=${CXX:-g++}
node web/pack.mjs
node tests/web-math.cjs
node tests/runtime.cjs
node tests/ui.cjs
node tests/audio.cjs
node tests/colour.cjs
node tests/sampling.cjs
node apps/sedonibruht/test.cjs --native sedonibruht-2.1.9.cpp
node apps/sbsms/test.cjs
"$cxx" -std=c++17 -O2 -pthread apps/sbsms/test.cpp -o "$tmp/fft"
"$tmp/fft"
bash apps/reelsort/check.sh
bash apps/galaxy/check.sh
bash native/check.sh mock
"$cxx" -std=c++17 -pthread -O2 -DSEDONIBRUHT_NO_SDL sedonibruht-2.1.9.cpp -o "$tmp/scout"
node tests/flight.cjs --scout "$tmp/scout"
node tests/journey.cjs "$tmp/scout"
(cd "$tmp" && ./scout --self-test)
printf '%s\n' 'All host-side checks passed.'
