#!/usr/bin/env bash
# Run with AxonMill installed and a MuxRT checkout containing the native evidence.
set -euo pipefail
root=$(realpath -e "${1:?MuxRT checkout}")
panel=$(realpath -e "${2:?questions.json}")
cd "$(dirname "$0")"
base="$root/replays/evidence/graph-checkpoint/hyperflare-bf16"
manifest=$(sha256sum "$base/direct-2b-4b/checkpoint4.sha256" | cut -d' ' -f1)
sha256sum -c captures.sha256
jq -se --arg manifest "$manifest" '
    all(.[]; .checkpoint_manifest_sha256==$manifest) and
    (map(.worker_sha256)|unique|length)==4
' control.json fused.json padded.json aligned.json >/dev/null
jq -se '.[0].rows==[.[1].rows[]|{id,token,score}]' \
    control.json "$base/resident-views/local4.json" >/dev/null
python -m axonmill.compilers.ablation "$panel" control.json "$base/direct-2b-4b/peer4.json" \
    fused.json padded.json aligned.json | cmp - summary.json
