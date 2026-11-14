#!/usr/bin/env bash
# Copy the browser spotter into the guest app, which serves it from public/wake/.
#
# The guest app is built and shipped on its own (desktop, Android), so it carries
# a copy rather than a link; rerun after web/build.sh or a change to wake.js.
#   web/publish.sh [path/to/EvolveJarvis/frontend]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
APP=${1:-$HERE/../../EvolveJarvis/frontend}
[ -f "$APP/package.json" ] || { echo "no guest app at $APP" >&2; exit 1; }
mkdir -p "$APP/public/wake"
cp "$HERE"/{wake.js,wake-worker.js,sherpa-onnx-kws.js,sherpa-onnx-wasm-kws-main.js,sherpa-onnx-wasm-kws-main.wasm,sherpa-onnx-wasm-kws-main.data} "$APP/public/wake/"
echo "copied the spotter into $APP/public/wake"
