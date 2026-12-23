#!/usr/bin/env bash
set -euo pipefail
root=$(realpath -e "${1:?MuxRT checkout}")
panel=$(realpath -e "${2:?questions.json}")
base=$root/replays/evidence/graph-checkpoint/hyperflare-bf16
cd "$(dirname "$0")"
sha256sum -c captures.sha256 >&2
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
jq '{quality_sha:.panel_sha256,tokenizer:.text_tokenizer_sha256,
     rows:[.samples[]|{id,answer,token:.peer,score:.peer_logprob}]}' \
     "$base/fused-release/run-4/paired/pt2/quality.json" >"$tmp"
for name in decay uniform; do
    jq -se '(map(.worker_sha256)|unique|length)==1' "$name"*.json >/dev/null
    for n in 0.8 2 4; do
        if [[ "$n" == 4 && "$name" == uniform ]]; then continue; fi
        peer="$base/direct-2b-4b/peer$n.json"
        if [[ "$n" == 0.8 ]]; then peer=$tmp; fi
        python -m axonmill.compilers.ablation "$panel" "$base/resident-views/local$n.json" \
          "$peer" "$name$n.json" | jq --arg name "$name$n" '{($name):.}'
    done
done | jq -s 'add'
