#!/bin/sh
# Install the offline frontends into a private build prefix, never a serving bundle.
set -eu
tools=$(dirname "$(realpath "$0")")
src=$tools/../graph
root=${1:?usage: install.sh BUILD_PREFIX}
native=$root/libexec/muxrt-graph
dest=$root/libexec/axonmill
test -x "$root/bin/muxrt"
test -x "$native/worker"
test "$(cat "$native/target-ir-v1")" = graph-target-v1
mkdir -p "$dest/graph"
mkdir -p "$dest/axonmill/compilers"
: > "$dest/axonmill/__init__.py"
: > "$dest/axonmill/compilers/__init__.py"
cp "$tools/../../axonmill/compilers/check_panel.py" "$dest/axonmill/compilers/"
cp "$tools/../../axonmill/compilers/delta_scan.py" "$dest/axonmill/compilers/"
for module in onnx_source torch_source torch_attention device batch group routes bindings libraries measure widths wire graph_bursts matrix_bursts native cli frontends ir; do
    cp "$src/$module.py" "$dest/graph/"
done
echo 'EXTRA_POLICIES = {}' > "$dest/graph/policies.py"
: > "$dest/graph/__init__.py"
cp "$src/installed.py" "$dest/__main__.py"
install "$src/stage_runtime.py" "$dest/stage-runtime-v1"
install "$tools/smoke-decoder-bundle.sh" "$dest/"
install "$tools/build-decoder-bundle.sh" "$root/bin/muxrt-build-decoder"
cat > "$root/bin/axonmill-graph" <<'LAUNCH'
#!/bin/sh
exec python3 -I -B "$(dirname "$(realpath "$0")")/../libexec/axonmill" "$@"
LAUNCH
chmod +x "$root/bin/axonmill-graph"
