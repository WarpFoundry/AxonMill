#!/usr/bin/env bash
# Compare reports for the frozen installation, including its failures.
set -euo pipefail
base=$(realpath -e "$1/replays/evidence/graph-checkpoint/hyperflare-bf16")
panels=$(realpath -e "$2")
cd "$(dirname "$(realpath -e "$0")")/../.."
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    pair=$base/fresh-panels-5ea78f6a/$n
    held=$base/holdout-5ea78f6a
    digest=$(sha256sum <"$base/direct-2b-4b/checkpoint$n.sha256" | cut -d" " -f1)
    jq -e --arg sha "$digest" '.checkpoint_sha256==$sha' "evidence/alternating-panels/source$n.json" >/dev/null
    rc=0
    python3 -B -m axonmill hybrid-screen "$panels/questions.json" "$base/../hyperflare-baseline/samples.json" \
        --alternating "$pair/questions" --history "$base/direct-2b-4b/peer$n.json" \
        --history "$base/rebuilt-cores/$n/peer$n.json" --policy scalar "$base/block-policies/scalar$n.json.gz" \
        --development-source "evidence/alternating-panels/source$n.json" \
        --alternating-holdout "$panels/holdout.json" "$held/$n/source.json" "$held/direct/$n.json.gz" \
        "$pair/holdout" >"$work/report" || rc=$?
    [[ $rc == 1 ]]
    diff -u "evidence/alternating-panels/ax$n.json" "$work/report"
done
