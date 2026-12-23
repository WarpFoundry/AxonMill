#!/usr/bin/env bash
set -euo pipefail
base=$(realpath -e "$1")/replays/evidence/graph-checkpoint/hyperflare-bf16
cd "$(dirname "$(realpath -e "$0")")"
for n in 2 4;do
    for mode in default metrics cand.metrics; do
        gzip -dc "$n.$mode.gz" | jq -ce --arg label "$n.$mode" '
            if length!=32 or any(.[];.[0]<16 or .[0]>512) then error("invalid inputs") else . end |
            group_by(.[0]%16==0)[] |
            if length!=16 then error("missing prompts") else . end |
            {label:$label,aligned:(.[0][0]%16==0),mixer_percent:
                (100*(([.[][1].out[2]]|add)/([.[][1].out[3]]|add)|sqrt)),
             z_different:([.[][1].z[0]]|add),out_local_different:([.[][1].out_local[0]]|add)}'
    done
    screen=../../alternating-panels/ax2.json
    if [[ $n == 4 ]]; then screen=../../activation-window/ax4.json; fi
    for mode in reduced isolated; do
        gzip -dc "$n.$mode.gz" | jq --slurpfile screen "$screen" -csf score.jq "../../alternating-panels/source$n.json" \
            "$base/holdout-5ea78f6a/$n/source.json" <(gzip -dc "$base/paired-ranks/$n.json.gz") - |
            jq -c --arg label "$n.$mode" '{label:$label}+.'
    done
done
