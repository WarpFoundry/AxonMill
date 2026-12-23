#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
base=$(realpath -e "${1:?MuxRT checkout}/replays/evidence/graph-checkpoint")
questions=$(realpath -e "${2:?questions.json}")
ref=$base/hyperflare-bf16
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
bash "$ref/process-alternation/recheck.sh" "$questions"
rc=0
axonmill hybrid-screen "$questions" "$base/hyperflare-baseline/samples.json" \
    --alternating "$ref/process-alternation/live" \
    --policy scalar "$ref/tied-allocation/local0.8.json" \
    --history "$ref/checkpoint-budget/solo-0.json.gz" >"$work/report" || rc=$?
[[ $rc == 1 ]]
diff -u "$here/report.json" "$work/report"
