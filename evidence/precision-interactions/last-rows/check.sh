#!/usr/bin/env bash
set -euo pipefail
base=$(realpath -e "$1")/replays/evidence/graph-checkpoint/hyperflare-bf16
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    cat "../../alternating-panels/source$n.json" "$base/holdout-5ea78f6a/$n/source.json" >"$work/source"
    gzip -dc "$base/paired-ranks/$n.json.gz" >"$work/native"
    gzip -dc "$n.json.gz" | jq -e --slurpfile source "$work/source" --slurpfile scores "$work/native" -f check.jq
done | jq -s . >"$work/result"
diff -u expected.json "$work/result"
cat "$work/result"
