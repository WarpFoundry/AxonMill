#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
base=$(realpath -e "${1:?MuxRT checkout}/replays/evidence/graph-checkpoint")
questions=$(realpath -e "${2:?questions.json}")
ref=$base/hyperflare-bf16
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    if [[ $n == 2 ]]; then
        mode=matrix
        graph=$ref/rounding-pairs/pair2
        build=$graph/build.json
    else
        mode=mixer-matrix
        graph=$ref/graph-rounding
        build=$graph/manifest4.json
    fi
    native=$ref/stage-tails
    native_mode=mixer-matrix
    if [[ $n == 2 ]]; then native_mode=ffn-matrix; fi
    rc=0
    axonmill hybrid-screen "$questions" "$base/hyperflare-baseline/samples.json" \
        --peer "$ref/rebuilt-cores/$n/peer$n.json" --history "$ref/direct-2b-4b/peer$n.json" \
        --policy scalar "$ref/block-policies/scalar$n.json.gz" \
        --pair "$native_mode" native "$native/manifest$n.json" "$native/pt2$n.json.gz" "$native/onnx$n.json.gz" \
        --pair "$mode" graph "$build" "$graph/pt2.json.gz" "$graph/onnx.json.gz" \
        >"$work/$n.json" || rc=$?
    [[ $rc == 1 ]]
    diff -u "$here/$n.json" "$work/$n.json"
done
