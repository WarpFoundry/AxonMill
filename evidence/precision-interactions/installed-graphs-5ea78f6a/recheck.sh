#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
base=$(realpath -e "${1:?MuxRT checkout}/replays/evidence/graph-checkpoint")
questions=$(realpath -e "${2:?questions.json}")
ref=$base/hyperflare-bf16
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    mode=matrix
    if [[ $n == 4 ]]; then mode=mixer-matrix; fi
    graph=$ref/installed-graphs-5ea78f6a/$n
    rc=0
    axonmill hybrid-screen "$questions" "$base/hyperflare-baseline/samples.json" \
        --peer "$ref/rebuilt-cores/$n/peer$n.json" --history "$ref/direct-2b-4b/peer$n.json" \
        --policy scalar "$ref/block-policies/scalar$n.json.gz" \
        --pair "$mode" graph "$graph/build.json" "$graph/pt2.json.gz" "$graph/onnx.json.gz" \
        >"$work/$n.json" || rc=$?
    [[ $rc == 1 ]]
    diff -u "$here/$n.json" "$work/$n.json"
done
