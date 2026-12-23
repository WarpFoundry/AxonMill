#!/usr/bin/env bash
# Run with AxonMill installed, or from the source root.
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
base=$(realpath -e "${1:?MuxRT source directory}/replays/evidence/graph-checkpoint")
questions=$(realpath -e "${2:?questions.json}")
ref=$base/hyperflare-bf16
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
args=()
for n in 2 4; do
    args+=(--case "${n}B" "$ref/rebuilt-cores/local/local$n.json"
        "$ref/rebuilt-cores/$n/peer$n.json" "$ref/staged-residual/local/local$n.json"
        --history "${n}B" "$ref/direct-2b-4b/peer$n.json")
done
rc=0
python -m axonmill.compilers.sequential "$questions" "$base/hyperflare-baseline/samples.json" \
    "${args[@]}" >"$work/screen" || rc=$?
test "$rc" = 1
cmp "$work/screen" "$here/screen.json"
jq -es '
    .[0] as $screen | .[1].models | length==2 and all(.[];
        . as $item | $screen[.model | split("-") | last] as $s |
        $s.status=="rejected" and $s.peer_losses==$item.lost and
        ($s.required_losses | sort)==(($item.lost + $item.archived_lost) | unique) and
        $s.score_drift.peer==$item.score_drift.peer)
' "$work/screen" "$ref/staged-residual/fresh.json"
