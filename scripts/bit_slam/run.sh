#!/usr/bin/env bash
set -e
root=${BIT_ROOT:-$HOME/remotecode-bit}
mode=${1:-}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
    fast) exec bash "$root/FAST-LIVO2/run.sh" "$@" ;;
    lightning) exec bash "$root/lightning-lm/run.sh" "$@" ;;
    lic2) exec bash "$root/Gaussian-LIC2/run.sh" "$@" ;;
    lic2-local) exec bash "$root/Gaussian-LIC2/run.sh" --local "$@" ;;
    *) echo "Usage: bash run.sh {fast|lightning|lic2|lic2-local} [bag] [Lightning YAML]" >&2; exit 2 ;;
esac
