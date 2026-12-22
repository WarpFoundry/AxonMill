#!/bin/bash
# Verify one report directory, without importing a graph or starting a GPU worker.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
optimizer=${1:?expected optimizer and report directory}
root=${2:?expected report directory}
"$optimizer" select-graph-v1 "$root/run-0.json.gz" --repeat "$root/run-1.json.gz" \
    --check-prompts "$here/prompts.json" --max-session-mib 512 --min-speedup 1 \
    --require-top-scores --verify-policy "$root/policy.json" |
    jq -e --slurpfile source "$root/sources.json" '
        . as $p | $source[0] as $s |
        if ($s.schema == "decoder-sources-v1" and $s.planned_from == "onnx" and
            $s.checked.format == "pt2" and $p.host_sha256 == $s.host_sha256 and
            $p.artifact.weights_sha256 == $s.checked.weights_sha256 and
            $p.artifact.worker_sha256 == $s.files["package/worker"] and
            $p.artifact.manifest_sha256 == $s.files["package/muxrt_model.json"] and
            $p.artifact.graph_sha256 == $s.physical_plan_sha256 and
            $p.selected == $s.tuning.selected and
            $p.check_cases_sha256 == $s.tuning.check_cases_sha256)
        then {selected, check_cases_sha256, candidates:(.scores.screen|length)}
        else error("inconsistent bundle receipt") end'
