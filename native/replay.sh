#!/usr/bin/env bash
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
    echo 'Usage: bash native/replay.sh opencl|cuda|mock APP FILE.json [device-index]' >&2
    exit 2
fi
case "$3" in
    /*) capture=$3 ;;
    *) capture=$PWD/$3 ;;
esac
exec bash "$(dirname -- "$0")/check.sh" "$1" "${4:-0}" --replay "$2" "$capture"
