#!/usr/bin/env bash
set -euo pipefail
root=$(realpath -e "${1:?MuxRT checkout}")
q=$(realpath -e "${2:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
export PYTHONPATH="$(realpath ../../..)${PYTHONPATH:+:$PYTHONPATH}"
args=()
for n in 0.8 2 4; do
    args+=(--source "$n" "$PWD/../source-panel/verified$n.json" --run split "$n" "$PWD/split$n.json")
done
bash ../prefill-boundaries/recheck.sh "$root" "$q" "${args[@]}" |
    jq -e '{checkpoints:(.checkpoints | map_values({source,control,checkpoint_sha256,quality_sha})),split:.workers.split}'
