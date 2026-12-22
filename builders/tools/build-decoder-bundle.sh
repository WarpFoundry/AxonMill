#!/bin/sh
# Build a local preview from trusted release archives on a CUDA machine.
set -eu
here=$(dirname -- "$(realpath -e -- "$0")")
if [ "${0##*/}" = muxrt-build-decoder ]; then
    host=$here/muxrt
    tools=$here/../libexec/muxrt-graph
    prefix=
else
    host=
    prefix="VERSION DIST "
fi
usage() {
    echo "usage: $0 ${prefix}OPTIMIZER CHECKPOINT_OR_TEXT_ASSETS OUTPUT [--attention eager|sdpa | --from-graph FILE | --from-graphs PRIMARY PEER] [--reserve-session | --measure-widths SESSIONS SESSION_MIB WIDTH... | --auto-tune SESSION_MIB [--reserve-session] [--linear-provider MODE [--linear-min-rows N]] [--decode-first] [--event-trials | --calibrate-with COLLECTOR] [--protect-from RECEIPT] [--strategy-file FILE] [--check-texts FILE] [--save-trials DIRECTORY]]" >&2
    exit 2
}
if [ -n "$host" ]; then
    version=$(cat "$tools/version")
    smoke=$here/../libexec/axonmill/smoke-decoder-bundle.sh
else
    [ "$#" -ge 5 ] || usage
    version=$1
    case "$version" in ''|*[!a-zA-Z0-9._-]*) echo "invalid version" >&2; exit 2;; esac
    dist=$(realpath -e -- "$2")
    smoke=$here/smoke-decoder-bundle.sh
    shift 2
fi
[ "$#" -ge 3 ] || usage
optimizer=$(realpath -e -- "$1")
checkpoint=$(realpath -e -- "$2")
if [ -e "$3" ] || [ -L "$3" ]; then
    echo "output already exists" >&2
    exit 2
fi
output=$(realpath -- "$3")
shift 3
primary=
peer=
if [ "${1:-}" = --from-graph ]; then
    [ "$#" -ge 2 ] || usage
    primary=$(realpath -e -- "$2")
    shift 2
elif [ "${1:-}" = --from-graphs ]; then
    [ "$#" -ge 3 ] || usage
    primary=$(realpath -e -- "$2")
    peer=$(realpath -e -- "$3")
    shift 3
fi
attention=
if [ "${1:-}" = --attention ]; then
    [ -z "$primary" ] && [ "$#" -ge 2 ] || usage
    case "$2" in eager|sdpa) attention=$2;; *) usage;; esac
    shift 2
fi
decode=
protected=
collector=
strategy=
checks=
reports=
events=
reserve=
provider=
minimum=
sessions=
if [ "${1:-}" = --measure-widths ]; then
    [ "$#" -ge 4 ] || usage
    [ -z "$primary" ] || [ -n "$peer" ] || usage
    sessions=$2
    budget=$3
    shift 3
    for number in "$sessions" "$budget" "$@"; do
        case "$number" in ''|0*|*[!0-9]*) usage;; esac
    done
    widths=$(jq -nc --args '$ARGS.positional | map(tonumber)' 1 "$@")
    set -- --max-sessions "$sessions" --max-session-mib "$budget" --measure-widths "$@"
else
case "$#" in
    0)
        # Older standalone optimizers only understand the original fixed plan.
        help=$("$optimizer" decoder-v1 --help)
        case "$help" in
            *--fast-decode*) set -- --fast-decode;;
            *) set -- --prefill-rows 512 --stream-turns 16;;
        esac;;
    1) [ "$1" = --reserve-session ] || usage;;
    *)
        [ "$1" = --auto-tune ] || usage
        case "$2" in ''|0*|*[!0-9]*) usage;; esac
        budget=$2
        shift 2
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --reserve-session)
                    [ -z "$reserve" ] || usage
                    reserve=yes
                    shift
                    continue;;
                --linear-provider)
                    [ "$#" -ge 2 ] && [ -z "$provider" ] || usage
                    case "$2" in ''|-*) usage;; esac
                    provider=$2;;
                --linear-min-rows)
                    [ "$#" -ge 2 ] && [ -z "$minimum" ] || usage
                    case "$2" in ''|0*|*[!0-9]*) usage;; esac
                    minimum=$2;;
                --decode-first)
                    [ -z "$decode" ] || usage
                    decode=yes
                    shift
                    continue;;
                --event-trials)
                    [ -z "$collector$events" ] || usage
                    events=yes
                    shift
                    continue;;
                --calibrate-with)
                    [ "$#" -ge 2 ] && [ -z "$collector$events" ] || usage
                    collector=$(realpath -e -- "$2")
                    test -f "$collector";;
                --save-trials)
                    [ "$#" -ge 2 ] && [ -z "$reports" ] && [ -n "$2" ] || usage
                    [ ! -e "$2" ] && [ ! -L "$2" ] || usage
                    reports=$(realpath -- "$2")
                    case "$reports/" in "$output/"*) usage;; esac
                    case "$output/" in "$reports/"*) usage;; esac;;
                --check-texts)
                    [ "$#" -ge 2 ] && [ -z "$checks" ] || usage
                    checks=$(realpath -e -- "$2")
                    test -f "$checks";;
                --strategy-file)
                    [ "$#" -ge 2 ] && [ -z "$strategy" ] || usage
                    strategy=$(realpath -e -- "$2")
                    test -f "$strategy";;
                --protect-from)
                    [ "$#" -ge 2 ] && [ -z "$protected" ] || usage
                    # The source graph digest omits the chosen physical plan.
                    previous=$(jq -er -s '
                        select(length == 1) | .[0] |
                        if .schema == "graph-decoder-v1" then .artifact
                        elif .schema == "decoder-sources-v1" then
                            if (.checked.weights_sha256 != .files["package/weights.bin"]) or
                               (has("physical_plan_sha256") and has("tuning") and
                                .physical_plan_sha256 != .tuning.graph_sha256) then empty
                            else {graph_sha256: (.physical_plan_sha256 // .tuning.graph_sha256),
                                  weights_sha256: .checked.weights_sha256} end
                        else empty end |
                        [.graph_sha256, .weights_sha256] |
                        select(all(type == "string" and test("^[a-f0-9]{64}$"))) | join(" ")
                    ' < "$2") || { echo "invalid protected decoder receipt" >&2; exit 2; }
                    protected=${previous% *}
                    weights=${previous#* };;
                *) usage;;
            esac
            shift 2
        done
        if [ -n "$minimum" ]; then
            [ -n "$provider" ] || usage
            set -- --linear-min-rows "$minimum"
        fi
        if [ -n "$provider" ]; then set -- --linear-provider "$provider" "$@"; fi
        if [ -n "$reserve" ]; then set -- --reserve-session "$@"; fi
        if [ -n "$reports" ]; then set -- --save-trials "$reports" "$@"; fi
        if [ -n "$checks" ]; then set -- --check-texts "$checks" "$@"; fi
        if [ -n "$strategy" ]; then set -- --strategy-file "$strategy" "$@"; fi
        if [ -n "$protected" ]; then set -- --protect-graph "$protected" "$@"; fi
        if [ -n "$decode" ]; then set -- --decode-first "$@"; fi
        if [ -n "$events" ]; then set -- --event-trials "$@"; fi
        if [ -n "$collector" ]; then set -- --calibrate-with "$collector" "$@"; fi
        set -- --auto-tune --max-session-mib "$budget" "$@";;
esac
fi
work=$(mktemp -d -- "$(dirname -- "$output")/.decoder.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/build"
if [ -z "$host" ]; then
    for kind in runtime builder; do
        archive=muxrt-decoder-$kind-$version-linux-x86_64.tar.gz
        (cd "$dist" && sha256sum -- "$archive" | cmp - "$archive.sha256")
        tar -C "$work/build" -xzf "$dist/$archive"
    done
    "$here/install.sh" "$work/build/muxrt-$version-linux-x86_64"
    host=$work/build/muxrt-$version-linux-x86_64/bin/muxrt
fi
test "$("$host" --version)" = "MuxRT $version"
(
    cd "$work/build"
    export MUXRT_CACHE="$PWD/cache"
    if [ -n "$primary" ]; then
        set -- --text-assets "$checkpoint" "$@"
        if [ -n "$peer" ]; then set -- --peer-graph "$peer" "$@"; fi
        "$optimizer" decoder-v1 --muxrt "$host" --graph "$primary" "$@" --bundle-runtime --output decoder
    else
        if [ -n "$attention" ]; then set -- --attention "$attention" "$@"; fi
        "$optimizer" decoder-v1 --muxrt "$host" --checkpoint "$checkpoint" \
            --capacity 640 "$@" --bundle-runtime --audit-weights --output decoder
    fi
)
if [ -n "$sessions" ]; then
    jq -e --argjson widths "$widths" '.widths == $widths' "$work/build/decoder/width-report.json" >/dev/null
    jq -e --argjson sessions "$sessions" --argjson budget "$budget" '
        .max_sessions == $sessions and .max_session_mib == $budget
    ' "$work/build/decoder/width-policy.json" >/dev/null
fi
if [ -n "$reports" ]; then
    cmp "$reports/sources.json" "$work/build/decoder/sources.json"
    jq -e --slurpfile receipt "$reports/sources.json" '
        .selected == $receipt[0].tuning.selected and
        .artifact.graph_sha256 == $receipt[0].tuning.graph_sha256
    ' "$reports/policy.json" >/dev/null
fi
if [ -n "$checks" ]; then
    jq -e '.tuning.check_cases_sha256 | test("^[0-9a-f]{64}$")' "$work/build/decoder/sources.json" >/dev/null
fi
if [ -n "$decode" ]; then
    jq -e '.tuning.ranking == "decode-first"' "$work/build/decoder/sources.json" >/dev/null
fi
if [ -n "$protected" ]; then
    jq -e --arg graph "$protected" --arg weights "$weights" '
        .tuning.protected_graph_sha256 == $graph and .checked.weights_sha256 == $weights
    ' "$work/build/decoder/sources.json" >/dev/null || {
        echo "protected graph or checkpoint weights mismatch" >&2
        exit 1
    }
fi
mv "$work/build/decoder" "$work/preview"
rm -rf -- "$work/build"
"$smoke" "$work/preview"
mv -nT -- "$work/preview" "$output"
test ! -d "$work/preview"
