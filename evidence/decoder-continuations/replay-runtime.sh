#!/bin/bash
# Independently check an installed bundle against the original's stored IDs.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
root=${1:?expected a report directory and decoder bundle}
bundle=$(realpath "${2:?expected a decoder bundle}")
cmp "$root/sources.json" "$bundle/sources.json"
jq -er '(.files + {"bin/muxrt":.host_sha256}) | to_entries[] | "\(.value)  \(.key)"' "$bundle/sources.json" | (cd "$bundle" && sha256sum --quiet -c -)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
for i in 0 1; do
    if [[ -f "$root/run-$i.json.gz" ]]; then gzip -dc "$root/run-$i.json.gz"; else cat "$root/run-$i.json"; fi | jq -ce '.check_tokens.original' >"$work/expected-$i"
done
cmp "$work/expected-0" "$work/expected-1"
jq -c 'to_entries[] | .key as $i | .value | (.check_steps // 1) as $n |
    {id:($i|tostring), model:"graph", task:"forward",
     input:({token_ids, max_new_tokens:1} + (if $n>1 then {more_generation:true} else {} end))},
    (if $n>1 then {sequence:0,end:true,data:{max_new_tokens:($n-1)}} else empty end)
' "$here/prompts.json" > "$work/requests"
env -i HOME="$work" PATH="$bundle/bin" MUXRT_CACHE="$work/cache" \
    "$bundle/bin/muxrt" stream "$bundle/deploy.json" --reuse <"$work/requests" >"$work/replies"
jq -es --slurpfile cases "$here/prompts.json" --slurpfile expected "$work/expected-0" '
    . as $actual | $cases[0] as $panel | $expected[0] as $ids |
    ($ids|length)==($panel|length) and
    all($panel|keys[]; . as $i | ($ids[$i]|length)==($panel[$i].check_steps // 1)) and
    ([$panel|to_entries[] | .key as $i | .value |
      (if (.check_steps // 1)>1 then {partial:{position:(.token_ids|length),token_ids:[$ids[$i][0]]}} else empty end),
      {ok:{token_ids:$ids[$i]}}] ==
      ($actual|map(if has("ok") then {ok:{token_ids:.ok.token_ids}} else . end)))
' "$work/replies"
