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
    for build in candidate ed26c93; do
        jq -er '.checkpoints | to_entries | sort_by(.key)[] |
            .key as $k | .value | to_entries | sort_by(.key)[] |
            "\(.value)  \($k)/\(.key)"' "$build/$size.json" |
            cmp - <(grep -v ' graphs/' "$size.sha256" | LC_ALL=C sort -k2)
    done
done
jq -r '(.exports|to_entries|sort_by(.key)[]|"\(.value)  graphs/\(.key)"),
       (.checkpoints|to_entries[]|.key as $k|.value|to_entries|sort_by(.key)[]|"\(.value)  \($k)/\(.key)")' \
       installed.json | cmp - 0.8.sha256
