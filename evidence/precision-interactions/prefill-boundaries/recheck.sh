#!/usr/bin/env bash
set -euo pipefail
root=$(realpath -e "${1:?MuxRT checkout}")
q=$(realpath -e "${2:?questions.json}")
ev=$root/replays/evidence/graph-checkpoint
base=$ev/hyperflare-bf16
cd "$(dirname "$(realpath -e "$0")")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
jq -r '.local_source_sha256|to_entries[]|"\(.value)  \(.key)"' "$ev/hyperflare-baseline/samples.json" >"$tmp/source"
jq '{quality_sha:.panel_sha256,tokenizer:.text_tokenizer_sha256,
     rows:[.samples[]|{id,answer,token:.peer,score:.peer_logprob}]}' \
     "$base/fused-release/run-4/paired/pt2/quality.json" >"$tmp/peer"
args=()
for n in 0.8 2 4;do
    manifest=$base/direct-2b-4b/checkpoint$n.sha256
    peer=$base/direct-2b-4b/peer$n.json
    if [[ $n == 0.8 ]];then manifest=$tmp/source;peer=$tmp/peer;fi
    args+=(--case "$n" "$q" "$manifest" "$base/resident-views/local$n.json" "$peer")
    for name in combined deferred attention;do args+=(--run "$name" "$n" "$name$n.json");done
done
python3 -m axonmill.compilers.cross_checkpoint --score-boundary 256 --score-boundary 513 "${args[@]}" "${@:3}"
