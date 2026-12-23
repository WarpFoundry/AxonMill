#!/usr/bin/env bash
set -euo pipefail
root=$(realpath -e "${1:?MuxRT checkout}")
panel=$(realpath -e "${2:?questions.json}")
ev=$root/replays/evidence/graph-checkpoint
base=$ev/hyperflare-bf16
cd "$(dirname "$(realpath -e "$0")")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
jq '{quality_sha:.panel_sha256,tokenizer:.text_tokenizer_sha256,
     rows:[.samples[]|{id,answer,token:.peer,score:.peer_logprob}]}' \
     "$base/fused-release/run-4/paired/pt2/quality.json" >"$tmp/peer"
for n in 0.8 2 4; do
    peer=$base/direct-2b-4b/peer$n.json
    if [[ $n == 0.8 ]]; then peer=$tmp/peer; fi
    python3 -m axonmill.compilers.stage_effects "$panel" "$base/resident-views/local$n.json" \
        "$peer" "../prefill-boundaries/attention$n.json" "$n.json.gz" >"$tmp/$n.json"
    cmp "$n.json" "$tmp/$n.json"
done
jq -se 'map(.probe_sha256) | unique | length == 1' "$tmp"/{0.8,2,4}.json >/dev/null
