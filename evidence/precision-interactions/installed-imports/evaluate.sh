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
    gzip -dc "../cuda-shortlist/default$n.json.gz" >"$work/default$n.json"
    jq -es '.[0].rows==[.[1].rows[]|del(.answer)]' "$work/default$n.json" "$base/warp-tiles/local$n.json" >/dev/null
    manifest=$base/direct-2b-4b/checkpoint$n.sha256
    peer=$base/rebuilt-cores/$n/peer$n.json
    prior=$base/direct-2b-4b/peer$n.json
    if [[ $n == 0.8 ]];then manifest=$work/source;peer=$work/pt2;prior=$work/onnx;fi
    gzip -dc "$n.json.gz" >"$work/graphs$n.json"
    args+=(--case "$n" "$q" "$manifest" "$work/default$n.json" "$peer"
           --history "$n" "$prior" --source "$n" "../source-panel/verified$n.json"
           --run default "$n" "$work/default$n.json" --graph-pair default "$n" "$work/graphs$n.json")
done
for profile in full base; do
    for kind in pt2 onnx; do
        file=$work/$profile-$kind
        jq '{quality_sha:.panel_sha256,tokenizer:.text_tokenizer_sha256,
             rows:[.samples[]|{id,answer,token:.peer,score:.peer_logprob}]}' \
            "$base/paired-2b/$profile/$kind/quality.json" >"$file"
        args+=(--history 2 "$file")
    done
done
python3 -m axonmill.compilers.cross_checkpoint --timing-shortlist --score-boundary 256 "${args[@]}"
