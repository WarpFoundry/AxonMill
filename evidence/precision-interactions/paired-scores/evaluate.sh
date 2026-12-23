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
# These earlier archives predate reverse scores. Never use this conversion
# on new captures, where it would silently discard the reverse pass.
legacy() {
    jq -e 'if .mode!="quality" or any(.samples[];has("reverse")) then error("expected legacy quality")
           else {quality_sha:.panel_sha256,tokenizer:.text_tokenizer_sha256,
             rows:[.samples[]|{id,answer,token:.peer,score:.peer_logprob}]} end' "$1" >"$2"
}
gzip -dc "$base/scheduler-policies/balanced3/traces.jsonl.gz" |sed -n '3p' >"$work/live"
args=()
for kind in pt2 onnx; do
    legacy "$base/installed-0efcfcf2/bundle/paired/$kind/quality.json" "$work/$kind"
    args+=(--history 0.8 "$work/$kind")
done
for n in 0.8 2 4; do
    gzip -dc "../cuda-shortlist/default$n.json.gz" >"$work/default$n"
    gzip -dc "schedule$n.json.gz" >"$work/schedule$n"
    if [[ $n == 0.8 ]];then
        manifest=$work/source
        peer=$work/live
    else
        manifest=$base/direct-2b-4b/checkpoint$n.sha256
        peer=$base/rebuilt-cores/$n/peer$n.json
        args+=(--history "$n" "$base/direct-2b-4b/peer$n.json")
    fi
    args+=(--case "$n" "$q" "$manifest" "$work/default$n" "$peer"
           --source "$n" "../source-panel/verified$n.json"
           --run default "$n" "$work/default$n" --run schedule "$n" "$work/schedule$n")
done
for profile in full base; do
    for kind in pt2 onnx; do
        file=$work/$profile-$kind
        legacy "$base/paired-2b/$profile/$kind/quality.json" "$file"
        args+=(--history 2 "$file")
    done
done
python3 -m axonmill.compilers.cross_checkpoint --timing-shortlist --score-boundary 256 "${args[@]}"
