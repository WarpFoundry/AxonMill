#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for size in 0.8 2 4;do
    case "$size" in
        0.8) ref=../qualified-0.1.0/report-08.json;;
        2) ref=../qwen35-2b/manifest.json;;
        4) ref=../qualified-0.1.0/report-4.json;;
    esac
    for kind in pt2 onnx;do
        jq -r --arg k "$kind" '.checkpoint|to_entries|sort_by(.key)[]|"\(.value)  \($k)/\(.key)"' "$ref" |
            cmp - <(grep "  $kind/" "$size.sha256")
    done
    for build in candidate ed26c93 activations geometry; do
        jq -er '.checkpoints | to_entries | sort_by(.key)[] |
            .key as $k | .value | to_entries | sort_by(.key)[] |
            "\(.value)  \($k)/\(.key)"' "$build/$size.json" |
            cmp - <(grep -v ' graphs/' "$size.sha256" | LC_ALL=C sort -k2)
    done
done
jq -r '(.exports|to_entries|sort_by(.key)[]|"\(.value)  graphs/\(.key)"),
       (.checkpoints|to_entries[]|.key as $k|.value|to_entries|sort_by(.key)[]|"\(.value)  \($k)/\(.key)")' \
       installed.json | cmp - 0.8.sha256
jq -e '.positions==88 and .matching_prefix==88 and .full_mismatches==[] and
       .incremental_mismatches==[] and .state_mismatches==[]' activations/comparison.json >/dev/null
cmp activations/pt2-windows.json activations/onnx-windows.json
jq -e '.requests==66 and .caps==[512,127,17,15,7,1] and .changed==[]' activations/pt2-windows.json >/dev/null
for size in 0.8 2 4; do
    jq -e --slurpfile previous "activations/$size.json" '
        .exports["decoder.onnx"]==$previous[0].exports["decoder.onnx"]' \
        "geometry/$size.json" >/dev/null
    gzip -dc "geometry/$size.trace.gz" | jq -e '
        .panel_sha256=="26f97780ddadc6a4ad9678dfcce80284bcb29f97d53d50f2fc792b45fe0a4af6" and
        .mode=="trace" and (.samples|length)==30 and
        all(.samples|to_entries[]; .key==.value.case and .value.length==[16,128,512][.key%3]
            and (.value.local.ids|length)==16 and (.value.local.token_logprobs|length)==16)
    ' >/dev/null
    digest=$(gzip -dc "geometry/$size.trace.gz" | sha256sum | cut -d' ' -f1)
    for route in raw pt2 onnx; do
        grep -Fxq "$digest  $size/$route.trace" geometry/traces.sha256
    done
done
