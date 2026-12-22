#!/bin/sh
# Install the offline frontends into a private build prefix, never a serving bundle.
set -eu
tools=$(dirname "$(realpath "$0")")
src=$tools/../graph
root=${1:?usage: install.sh BUILD_PREFIX}
dest=$root/libexec/muxrt-graph
test -x "$root/bin/muxrt"
test -x "$dest/worker"
test "$(cat "$dest/target-ir-v1")" = graph-target-v1
mkdir -p "$dest/graph"
for module in onnx_source torch_source torch_attention device batch group routes bindings libraries measure widths wire graph_bursts matrix_bursts native cli frontends ir; do
    cp "$src/$module.py" "$dest/graph/"
done
echo 'EXTRA_POLICIES = {}' > "$dest/graph/policies.py"
: > "$dest/graph/__init__.py"
cp "$src/installed.py" "$dest/__main__.py"
install "$src/stage_runtime.py" "$dest/stage-runtime-v1"
install "$tools/smoke-decoder-bundle.sh" "$dest/"
install "$tools/build-decoder-bundle.sh" "$root/bin/muxrt-build-decoder"
cat > "$dest/import" <<'LAUNCH'
#!/bin/sh
exec python3 -I -B "$(dirname "$0")" "$@"
LAUNCH
chmod +x "$dest/import"
