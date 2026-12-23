#!/usr/bin/env bash
set -euo pipefail
root=$(realpath -e "${1:?MuxRT checkout}")
questions=$(realpath -e "${2:?question panel}")
cd "$(dirname "$(realpath -e "$0")")"
export PYTHONPATH="$(realpath ../../..)${PYTHONPATH:+:$PYTHONPATH}"
args=()
for size in 0.8 2 4; do
    args+=(--source "$size" "$PWD/verified$size.json")
done
bash ../prefill-boundaries/recheck.sh "$root" "$questions" "${args[@]}"
