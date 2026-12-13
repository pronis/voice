#!/usr/bin/env bash
# Rebuild the browser keyword spotter in this directory from a pinned sherpa-onnx.
#
# Writes sherpa-onnx-wasm-kws-main.{js,wasm,data} and sherpa-onnx-kws.js here:
# sherpa-onnx's WebAssembly KWS target with the gigaspeech 3.3M int8 model
# (the one voice's sherpa_kws.py downloads) baked into the .data file.
# Only needed to change the model or the sherpa-onnx version: the built files
# are committed, so no box builds them. Takes ~2 GB under ~/.cache/pronis/voice/build
# (emsdk and the checkout) and 15-25 minutes.
set -euo pipefail

SHERPA_COMMIT=78022953788ff05f62f4a733c6268a5689efeb86
EMSDK_VERSION=4.0.23  # the version sherpa-onnx's build script names as known to work
HERE=$(cd "$(dirname "$0")" && pwd)
# The cache folder moved from ~/.cache/hai-voice: the new one when it exists, else the old one
# when it exists, else the new one (the rule of sherpa_kws.cache_dir).
CACHE=$HOME/.cache/pronis/voice
if [ ! -e "$CACHE" ] && [ ! -L "$CACHE" ] && { [ -e "$HOME/.cache/hai-voice" ] || [ -L "$HOME/.cache/hai-voice" ]; }; then
  CACHE=$HOME/.cache/hai-voice
fi
WORK=${PRONIS_VOICE_BUILD:-$CACHE/build}
MODEL=$WORK/../sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
GRAPH=epoch-12-avg-2-chunk-16-left-64

mkdir -p "$WORK"
cd "$WORK"
[ -d emsdk ] || git clone --depth 1 https://github.com/emscripten-core/emsdk.git
(cd emsdk && ./emsdk install "$EMSDK_VERSION" && ./emsdk activate "$EMSDK_VERSION") >/dev/null
# shellcheck disable=SC1091
source emsdk/emsdk_env.sh >/dev/null 2>&1

if [ ! -d sherpa-onnx ]; then
  git init -q sherpa-onnx
  git -C sherpa-onnx remote add origin https://github.com/k2-fsa/sherpa-onnx.git
fi
git -C sherpa-onnx fetch -q --depth 1 origin "$SHERPA_COMMIT"
git -C sherpa-onnx checkout -q --force "$SHERPA_COMMIT"

if [ ! -d "$MODEL" ]; then
  # the same fetch sherpa_kws.py does, so both use one cached model
  (cd "$HERE/.." && .venv-live/bin/python -c "from voice.engines import sherpa_kws; sherpa_kws.fetch_model()")
fi

cd sherpa-onnx
assets=wasm/kws/assets
for part in encoder decoder joiner; do
  # the build expects the fp32 names; int8 scored the same and is a quarter the size
  cp "$MODEL/$part-$GRAPH.int8.onnx" "$assets/$part-$GRAPH.onnx"
done
cp "$MODEL/tokens.txt" "$assets/"
# 512 MB up front is more than a phone's WebView grants a worker; the model needs ~30
sed -i 's/INITIAL_MEMORY=512MB/INITIAL_MEMORY=64MB/' wasm/kws/CMakeLists.txt
./build-wasm-simd-kws.sh

out=build-wasm-simd-kws/install/bin/wasm
cp "$out"/sherpa-onnx-wasm-kws-main.{js,wasm,data} "$out"/sherpa-onnx-kws.js "$HERE/"
echo "built from sherpa-onnx $SHERPA_COMMIT into $HERE"
