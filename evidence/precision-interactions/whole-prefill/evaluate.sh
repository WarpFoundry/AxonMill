#!/usr/bin/env bash
set -euo pipefail
root=$(realpath -e "${1:?MuxRT root}")
q=$(realpath -e "${2:?questions.json}")
ev=$root/replays/evidence/graph-checkpoint
base=$ev/hyperflare-bf16
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
jq -r '.local_source_sha256|to_entries[]|"\(.value)  \(.key)"' "$ev/hyperflare-baseline/samples.json" >"$work/source"
for kind in pt2 onnx; do
    jq '{quality_sha:.panel_sha256,tokenizer:.text_tokenizer_sha256,
         rows:[.samples[]|{id,answer,token:.peer,score:.peer_logprob}]}' \
        "$base/installed-0efcfcf2/bundle/paired/$kind/quality.json" >"$work/$kind"
done
args=()
for n in 0.8 2 4; do
    manifest=$base/direct-2b-4b/checkpoint$n.sha256
    peer=$base/rebuilt-cores/$n/peer$n.json
    prior=$base/direct-2b-4b/peer$n.json
    if [[ $n == 0.8 ]];then manifest=$work/source;peer=$work/pt2;prior=$work/onnx;fi
    args+=(--case "$n" "$q" "$manifest" "$base/staged-residual/local/local$n.json" "$peer"
           --history "$n" "$prior" --source "$n" "../source-panel/verified$n.json"
           --run balanced "$n" "balanced$n.json"
           --run split "$n" "../split-boundaries/split$n.json")
    for name in seq matrix;do args+=(--run "$name" "$n" "../cross-checkpoint/$name$n.json");done
    for name in combined deferred attention;do args+=(--run "$name" "$n" "../prefill-boundaries/$name$n.json");done
done
python3 -m axonmill.compilers.cross_checkpoint "${args[@]}"
