#!/usr/bin/env bash
set -euo pipefail
ref=$(realpath -e "$1/replays/evidence/graph-checkpoint/hyperflare-bf16")
questions=$(realpath -e "$2")
here=$(dirname "$(realpath -e "$0")")
cd "$here/../../.."
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
runs=$ref/block-policies
stage=$ref/stage-tails
for n in 2 4; do
    source=evidence/alternating-panels/source$n.json
    digest=$(sha256sum <"$ref/direct-2b-4b/checkpoint$n.sha256" | cut -d' ' -f1)
    jq -e --arg sha "$digest" '.checkpoint_sha256==$sha' "$source" >/dev/null
    if [[ $n == 2 ]]; then
        selected=ffn-matrix
        mode=matrix
        graph=$ref/rounding-pairs/pair2
        build=$graph/build.json
    else
        selected=mixer-matrix
        mode=mixer-matrix
        graph=$ref/graph-rounding
        build=$graph/manifest4.json
    fi
    screen() {
        local rc=0
        python3 -B -m axonmill hybrid-screen "$questions" "$ref/../hyperflare-baseline/samples.json" \
            --development-source "$source" --policy scalar "$runs/scalar$n.json.gz" \
            --peer "$ref/rebuilt-cores/$n/peer$n.json" --history "$ref/direct-2b-4b/peer$n.json" \
            "$@" >"$work/run" || rc=$?
        [[ $rc == 1 ]]
        jq -ce '{checkpoint_sha256,source_correct,shared_source_losses,replay,policies:(.policies|map_values(
            .captures|map({correct,lost_control,lost_peer,lost_source,lost_any}))) }' "$work/run"
    }
    screen --policy matrix "$runs/matrix$n.json.gz" \
        --policy delta-matrix "$runs/delta$n.json.gz" --policy delta-matrix "$runs/onnx$n.json.gz" \
        --policy gqa-matrix "$runs/gqa-matrix$n.json.gz" --policy ffn-matrix "$stage/ffn$n.json.gz" \
        --policy mixer-matrix "$stage/mixer$n.json.gz"
    screen --pair "$selected" native "$stage/manifest$n.json" "$stage/pt2$n.json.gz" "$stage/onnx$n.json.gz" \
        --pair "$mode" graph "$build" "$graph/pt2.json.gz" "$graph/onnx.json.gz"
done >"$work/summary"
diff -u "$here/summary.jsonl" "$work/summary"
