#!/usr/bin/env bash
set -euo pipefail
root=$(realpath -e "${1:?MuxRT root}")
q=$(realpath -e "${2:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
rc=0
bash evaluate.sh "$root" "$q" >"$work/report" || rc=$?
[[ $rc == 1 ]]
cmp "$work/report" report.json
base=$root/replays/evidence/graph-checkpoint/hyperflare-bf16
gzip -dc full2.json.gz >"$work/full"
for arm in raw2 unfused2 raw4; do
    n=${arm: -1}
    report=report.json
    if [[ $n == 4 ]]; then report=../paired-scores/report.json; fi
    plain=$base/tied-allocation/local$n.json
    if [[ $arm == unfused2 ]];then plain=$work/full;fi
    config=$(awk '$2=="pt2/config.json"{print $1}' "../../paired-checkpoints/$n.sha256")
    gzip -dc "$arm.json.gz" | jq -ec --arg config "$config" --slurpfile plain "$plain" \
        --slurpfile report "$report" --arg n "$n" --arg arm "$arm" '
        def fields: ["query","key","value","gqa_with_projections","gqa","gqa_projection_effect","delta_filter"];
        def valid($k):
            [.layers[] | .[$k] // empty] as $parts |
            ($parts|length)>0 and .summary[$k]==[($parts|map(.[0])|add),
                ($parts|map(.[1])|add),($parts|map(.[2])|max)];
        if .config_sha256!=$config or
           (.runs|map(.id)|sort)!=($report[0].workers.default.cases[$n].required_losses|sort) or
           any(.runs[]; . as $run |
               ([$plain[0].rows[]|select(.id==$run.id and .token==$run.selected and
                   [.token]==$run.response.token_ids and [.score]==$run.response.token_logprobs)]|length)!=1 or
               any(fields[]; . as $k | $run | valid($k)|not))
        then error("capture or summary mismatch") else
           {arm:$arm,totals:(.runs | . as $runs | [fields[] as $k |
              {key:$k,value:[($runs|map(.summary[$k][0])|add),($runs|map(.summary[$k][1])|add)]}]|from_entries)}
        end'
done
