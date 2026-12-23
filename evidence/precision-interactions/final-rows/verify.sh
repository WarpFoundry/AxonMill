#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
for name in default delta graph matrix2 mixer4 serial2 serial4; do
    gzip -dc "$name.json.gz" | jq -ec --arg name "$name" --slurpfile outputs tokens.json '
        . as $report |
        if .allow_bf16_reduced_precision_reduction!=false or
           [.runs[].selected]!=$outputs[0][$name] or
           [.runs[].rows]!=(if $name|startswith("serial") then [16,128] else [13,16,127,128] end)
        then error("unexpected replay or selected ID") else . end |
        .runs[] | .rows as $n |
        (if $name=="delta" then "delta_filter" else "query" end) as $key |
        (if $name=="matrix2" or ($n%16==0) then (($n-1)%16+1) else 1 end) as $live |
        if .layers[-1][$key][1]*$n != $live*([.layers[][$key][1] | numbers][0]) or
           ([.layers[].delta_filter | arrays | .[0]]|add)!=.summary.delta_filter[0] or
           ([.layers[].delta_filter | arrays | .[1]]|add)!=.summary.delta_filter[1]
        then error("invalid terminal shape or summary") else . end |
        {plan:$name,rows:$n,terminal_rows:$live,selected,delta:.summary.delta_filter,gqa:.summary.gqa}
    '
done
for n in 2 4; do
    jq -e --arg n "$n" --slurpfile tokens tokens.json '
        .size==$n and (.checkpoint|test("^[a-f0-9]{64}$")) and
        [.runs[].rows]==[13,16,127,128] and
        all(.runs[]; (.margin|isfinite and .>=0)) and
        [.runs[1,3].selected]==$tokens[0]["serial"+$n] and
        (if $n=="2" then .runs[3].margin==0 else true end)
    ' "control$n.json" >/dev/null
done
