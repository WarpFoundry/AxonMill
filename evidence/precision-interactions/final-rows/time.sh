#!/usr/bin/env bash
# Compare two installed hosts with a fixed prefill panel.
set -euo pipefail
before=$(realpath -e "$1")
after=$(realpath -e "$2")
model=$(realpath -e "$3")
panel=$(realpath -e "$4")
mkdir "$5"
out=$(realpath "$5")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE=$work/cache MUXRT_LOCAL_STORAGE=reference
for side in before after; do
    "${!side}" import "$model" "$work/$side" --context-tokens 1024 --max-sessions 1 >&2
    sha256sum <"$work/$side/package/worker" >"$out/$side.sha256"
done
name=$(jq -er .model "$work/before/package/muxrt_model.json")
jq -ce --arg name "$name" '
    [.samples[]|select((.prompt|length)==512)] as $p |
    range(10) as $i | (16,128,512) as $n |
    {id:($n|tostring),model:$name,task:"generate",trace:true,
     input:{input_ids:$p[$i].prompt[:$n],max_new_tokens:1,temperature:0,top_k:1,return_logprobs:true}}' "$panel" >"$work/in"
for pass in before1 after1 after2 before2; do
    side=${pass%?}
    MUXRT_MEASURE_WORKER_STEPS=1 "${!side}" stream "$work/$side/deploy.json" --reuse <"$work/in" |
    jq -es --slurpfile request "$work/in" '
      if length!=30 or any(.[];(.ok.token_ids|length)!=1 or (.ok.token_logprobs|length)!=1)
      then error("incomplete stream") else
        to_entries|map({length:($request[.key].id|tonumber),token:.value.ok.token_ids[0],
            score:.value.ok.token_logprobs[0],ns:([.value.trace[] | select(.phase=="prefill") |
              .resources.generation_timing.steps[0].device_stream_ns]|add)})
      end' | gzip -n >"$out/$pass.json.gz"
done
