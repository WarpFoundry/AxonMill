#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
base=$(realpath -e "${1:?MuxRT checkout}/replays/evidence/graph-checkpoint")
questions=$(realpath -e "${2:?questions.json}")
ref=$base/hyperflare-bf16
runs=$ref/block-policies
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    rc=0
    axonmill hybrid-screen "$questions" "$base/hyperflare-baseline/samples.json" \
        --peer "$ref/rebuilt-cores/$n/peer$n.json" --history "$ref/direct-2b-4b/peer$n.json" \
        --policy scalar "$runs/scalar$n.json.gz" --policy matrix "$runs/matrix$n.json.gz" \
        --policy delta-matrix "$runs/delta$n.json.gz" --policy delta-matrix "$runs/onnx$n.json.gz" \
        --policy gqa-matrix "$runs/gqa-matrix$n.json.gz" >"$work/$n.json" || rc=$?
    [[ $rc == 1 ]]
    diff -u "$here/$n.json" "$work/$n.json"
done
